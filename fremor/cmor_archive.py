"""
``fremor archive``
==================

Move CMORized output into a long-term archive directory, and list the datasets an archive
holds. The archive is the CMOR yaml's optional ``directories.archive_dir``, unless
``-a/--archive-dir`` names another; ``fremor yaml --continue`` and ``fremor stage
--continue`` also count the outputs already in it.

- ``fremor archive move`` moves every output file under a CMOR output directory into the
  archive, dropping the leading directories above the CMIP directory structure (``fremor
  yaml`` writes ``<outdir>/<component>/<table>/<CMIP dirs>/``). Every file is checked before
  anything is moved. A file is copied under a hidden partial name when the archive is on
  another filesystem, and only renamed into place once it is complete, so an interrupted
  move never leaves a truncated output that ``fremor yaml --continue`` would take as done.
- ``fremor archive list`` groups the archive's files into datasets, one per directory and
  filename without its date range, and reports each one's years, file count, size and any
  years missing between its chunks.

Functions
---------
- ``archive_destination(...)``
- ``archive_outputs(...)``
- ``list_archived_datasets(...)``
- ``format_datasets(...)``
- ``datasets_report(...)``
- ``cmor_archive_move_subtool(...)``
- ``cmor_archive_list_subtool(...)``
"""

from collections import Counter
from dataclasses import dataclass, field
import errno
import json
import logging
import os
from pathlib import Path
import re
import shutil
from typing import Dict, List, Optional, Sequence, Tuple

import yaml

from .cmor_helpers import get_json_file_data, yaml_archive_dir
from .cmor_mixer import index_existing_outputs, output_identity

fre_logger = logging.getLogger(__name__)

# CMOR's work area under an output directory; its contents are never archived
CMOR_TMP_DIR = 'CMOR_tmp'
# `fremor yaml` writes <outdir>/<component>/<table>/<CMIP dirs>/, `fremor run` <outdir>/<CMIP dirs>/
YAML_OUTDIR_LEVELS = 2
RUN_OUTDIR_LEVELS = 0
# a file being copied into the archive is named .<name>.part until it is complete
PARTIAL_SUFFIX = '.part'
# <dataset>_<first date>-<last date>.nc; a time-invariant (fx) output has no date range
_DATED_NAME_RE = re.compile(r'^(?P<dataset>.+)_(?P<first>\d{4,})-(?P<last>\d{4,})$')


@dataclass
class ArchiveResult:
    """What ``archive_outputs`` moved, or would move in a dry run."""
    moved: List[Tuple[Path, Path]] = field(default_factory=list)
    archive_dir: Optional[str] = None
    overwritten: List[Path] = field(default_factory=list)
    skipped_empty: List[Path] = field(default_factory=list)


@dataclass
class ArchivedDataset:
    """One dataset of an archive: the files in one directory sharing a name up to the date range."""
    name: str
    directory: str
    files: List[str] = field(default_factory=list)
    first: Optional[str] = None
    last: Optional[str] = None
    missing_years: List[str] = field(default_factory=list)
    size: int = 0

    @property
    def variable(self) -> str:
        """The dataset's variable_id, its name's first field."""
        return self.name.split('_', 1)[0]

    def as_dict(self) -> dict:
        """JSON-ready form."""
        return {'dataset': self.name, 'variable': self.variable, 'directory': self.directory,
                'first': self.first, 'last': self.last, 'missing_years': self.missing_years,
                'n_files': len(self.files), 'bytes': self.size, 'files': self.files}


def _output_files(outdir: Path) -> List[Path]:
    """Every ``.nc`` file under ``outdir``, outside CMOR's work area."""
    return sorted(path for path in outdir.rglob('*.nc')
                  if CMOR_TMP_DIR not in path.relative_to(outdir).parts[:-1])


def archive_destination(path: Path, outdir: Path, archive_dir: Path, levels: int) -> Path:
    """
    Where output file ``path`` under ``outdir`` goes in ``archive_dir``: its path below
    ``outdir`` with the first ``levels`` directories dropped, so only the CMIP directory
    structure remains.

    :raises ValueError: If ``path`` has no directory left above it after dropping ``levels``.
    """
    parts = path.relative_to(outdir).parts
    if len(parts) <= levels + 1:
        raise ValueError(f'unexpected output layout, expected {levels} directory levels above the '
                         f'CMIP directories: {path}')
    return archive_dir.joinpath(*parts[levels:])


def _move_file(src: Path, dest: Path) -> None:
    """Move ``src`` to ``dest``, replacing it. Across filesystems, copy to a partial name first."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    try:
        os.replace(src, dest)
        return
    except OSError as exc:
        if exc.errno != errno.EXDEV:
            raise
    partial = dest.with_name(f'.{dest.name}{PARTIAL_SUFFIX}')
    try:
        shutil.copy2(src, partial)
        os.replace(partial, dest)
    except BaseException:
        partial.unlink(missing_ok=True)
        raise
    src.unlink()


def _remove_empty_dirs(root: Path) -> None:
    """Remove the empty directories below ``root``, deepest first; ``root`` itself stays."""
    for dirpath, _, _ in os.walk(root, topdown=False):
        if Path(dirpath) != root:
            try:
                os.rmdir(dirpath)
            except OSError:
                pass  # not empty


def archive_outputs(outdir: str, archive_dir: str, levels: int = RUN_OUTDIR_LEVELS,
                    dry_run: bool = False) -> ArchiveResult:
    """
    Move every non-empty output file under ``outdir`` (outside ``CMOR_tmp``) into
    ``archive_dir``, keeping its CMIP directory structure (see ``archive_destination``).
    Files already in the archive are replaced, and reported as overwritten. Empty files are
    left where they are. Afterwards the empty directories left in ``outdir`` are removed.

    :param outdir: CMOR output directory to archive.
    :param archive_dir: Archive root.
    :param levels: Leading directories below ``outdir`` to drop, e.g. 2 for ``fremor yaml``'s
                   ``<component>/<table>``.
    :param dry_run: Only report what would be moved.
    :raises FileNotFoundError: If ``outdir`` does not exist.
    :raises ValueError: If a file does not fit the layout, or two files would land on the same
                        archive path. Nothing is moved then.
    :return: The moves, overwritten archive files and skipped empty files.
    :rtype: ArchiveResult
    """
    outdir_path, archive_path = Path(outdir), Path(archive_dir)
    if not outdir_path.is_dir():
        raise FileNotFoundError(f'output directory does not exist: {outdir}')
    if levels < 0:
        raise ValueError(f'levels must not be negative, got {levels}')

    result = ArchiveResult(archive_dir=archive_dir)
    for path in _output_files(outdir_path):
        if path.stat().st_size == 0:
            fre_logger.warning('not archiving empty file %s', path)
            result.skipped_empty.append(path)
            continue
        result.moved.append((path, archive_destination(path, outdir_path, archive_path, levels)))

    clashes = [dest for dest, count in Counter(dest for _, dest in result.moved).items() if count > 1]
    if clashes:
        raise ValueError('several output files would be archived to the same path, e.g. from '
                         'different components: ' + ', '.join(map(str, clashes)))
    result.overwritten = [dest for _, dest in result.moved if dest.exists()]
    if dry_run:
        return result

    for src, dest in result.moved:
        _move_file(src, dest)
    _remove_empty_dirs(outdir_path)
    fre_logger.info('archived %d files to %s', len(result.moved), archive_dir)
    if result.overwritten:
        fre_logger.warning('overwrote %d existing archive files', len(result.overwritten))
    return result


def _year_ranges(years: Sequence[int]) -> List[str]:
    """Collapse ascending years into 'YYYY' / 'YYYY-YYYY' runs."""
    runs: List[List[int]] = []
    for year in years:
        if runs and runs[-1][1] == year - 1:
            runs[-1][1] = year
        else:
            runs.append([year, year])
    return [f'{first:04d}' if first == last else f'{first:04d}-{last:04d}' for first, last in runs]


def list_archived_datasets(archive_dir: str, identity: Optional[Dict[str, str]] = None,
                           variables: Sequence[str] = ()) -> List[ArchivedDataset]:
    """
    The datasets under ``archive_dir``: its non-empty ``.nc`` files grouped by directory and
    filename up to the date range, each with its first and last date and the years missing
    between its chunks.

    :param archive_dir: Archive root.
    :param identity: If given (see ``output_identity``), only files named with these
                     identifiers, i.e. of one experiment and ensemble member.
    :param variables: If given, only datasets of these variable_ids.
    :raises FileNotFoundError: If ``archive_dir`` does not exist.
    :return: The datasets, sorted by name, then directory.
    :rtype: list of ArchivedDataset
    """
    root = Path(archive_dir)
    if not root.is_dir():
        raise FileNotFoundError(f'archive directory does not exist: {archive_dir}')

    datasets: Dict[Tuple[str, str], ArchivedDataset] = {}
    years: Dict[Tuple[str, str], set] = {}
    for path in index_existing_outputs(str(root), identity):
        match = _DATED_NAME_RE.match(path.stem)
        name = match.group('dataset') if match else path.stem
        if variables and name.split('_', 1)[0] not in variables:
            continue
        key = (name, str(path.parent.relative_to(root)))
        dataset = datasets.setdefault(key, ArchivedDataset(name=key[0], directory=key[1]))
        dataset.files.append(path.name)
        dataset.size += path.stat().st_size
        if match:
            first, last = match.group('first'), match.group('last')
            dataset.first = first if dataset.first is None or first < dataset.first else dataset.first
            dataset.last = last if dataset.last is None or last > dataset.last else dataset.last
            years.setdefault(key, set()).update(range(int(first[:4]), int(last[:4]) + 1))

    for key, dataset in datasets.items():
        dataset.files.sort()
        covered = years.get(key)
        if covered:
            dataset.missing_years = _year_ranges(
                [year for year in range(min(covered), max(covered) + 1) if year not in covered])
    return [datasets[key] for key in sorted(datasets)]


def _human_size(size: float) -> str:
    for unit in ('B', 'KiB', 'MiB', 'GiB', 'TiB'):
        if size < 1024 or unit == 'TiB':
            return f'{size:.0f} {unit}' if unit == 'B' else f'{size:.1f} {unit}'
        size /= 1024
    return f'{size:.1f} TiB'  # unreachable


def format_datasets(datasets: Sequence[ArchivedDataset], archive_dir: str) -> str: # pylint: disable=too-many-locals
    """A plain-text report of ``datasets``, one line per dataset plus a summary line."""
    n_files = sum(len(dataset.files) for dataset in datasets)
    total = sum(dataset.size for dataset in datasets)
    lines = [f'{archive_dir}: {len(datasets)} datasets, {n_files} files, {_human_size(total)}']
    if not datasets:
        return lines[0]
    rows = []
    for dataset in datasets:
        span = 'fx' if dataset.first is None else \
            f'{dataset.first[:4]}' + ('' if dataset.first[:4] == dataset.last[:4] else f'-{dataset.last[:4]}')
        n_dataset_files = len(dataset.files)
        rows.append((dataset.name, span, f'{n_dataset_files} file{"" if n_dataset_files == 1 else "s"}',
                     _human_size(dataset.size),
                     dataset.directory, dataset.missing_years))
    widths = [max(len(row[col]) for row in rows) for col in range(4)]
    for name, span, files, size, directory, missing in rows:
        line = (f'  {name:<{widths[0]}}  {span:<{widths[1]}}  {files:>{widths[2]}}  '
                f'{size:>{widths[3]}}  {directory}')
        lines.append(line)
        if missing:
            lines.append(f'  {"":<{widths[0]}}  missing years: {", ".join(missing)}')
    return '\n'.join(lines)


def _load_cmor_yaml(yamlfile: str) -> dict:
    """The ``cmor`` mapping of a self-contained CMOR yaml."""
    with open(yamlfile, encoding='utf-8') as handle:
        document = yaml.safe_load(handle)
    if not isinstance(document, dict) or not isinstance(document.get('cmor'), dict):
        raise ValueError(f"invalid CMOR YAML file '{yamlfile}': expected a top-level cmor mapping")
    return document['cmor']


def _resolve_archive_dir(archive_dir: Optional[str], cmor_yaml: Optional[dict]) -> str:
    """``archive_dir`` if given, else the yaml's ``directories.archive_dir``."""
    if archive_dir is None and cmor_yaml is not None:
        archive_dir = yaml_archive_dir(cmor_yaml.get('directories'))
    if archive_dir is None:
        raise ValueError('no archive directory: give one, or set directories.archive_dir in the CMOR yaml')
    return os.path.expandvars(archive_dir)


def cmor_archive_move_subtool(archive_dir: Optional[str] = None, yamlfile: Optional[str] = None,
                              outdir: Optional[str] = None, levels: Optional[int] = None,
                              overwritten_list: Optional[str] = None,
                              dry_run: bool = False) -> ArchiveResult:
    """
    ``fremor archive move``: archive the output directory of ``yamlfile`` (dropping
    ``<component>/<table>``, unless ``levels`` says otherwise) or ``outdir`` (dropping
    ``levels`` directories, none by default), see ``archive_outputs``.

    :param archive_dir: The archive. If None, the yaml's ``directories.archive_dir``.
    :param overwritten_list: If given, write the archive files that were replaced to this
                             file, one per line (empty if none). Not in a dry run.
    :raises ValueError: Unless exactly one of ``yamlfile`` and ``outdir`` is given, or if there
                        is no archive directory.
    :return: The moves; ``archive_dir`` is set to the archive used.
    """
    if (yamlfile is None) == (outdir is None):
        raise ValueError('give exactly one of a CMOR yaml or an output directory')
    cmor_yaml = None
    if yamlfile is not None:
        cmor_yaml = _load_cmor_yaml(yamlfile)
        outdir = os.path.expandvars(cmor_yaml['directories']['outdir'])
        levels = YAML_OUTDIR_LEVELS if levels is None else levels
    levels = RUN_OUTDIR_LEVELS if levels is None else levels
    archive_dir = _resolve_archive_dir(archive_dir, cmor_yaml)

    result = archive_outputs(outdir, archive_dir, levels, dry_run)
    result.archive_dir = archive_dir
    if overwritten_list is not None and not dry_run:
        with open(overwritten_list, 'w', encoding='utf-8') as handle:
            handle.writelines(f'{path}\n' for path in result.overwritten)
    return result


def cmor_archive_list_subtool(archive_dir: Optional[str] = None, yamlfile: Optional[str] = None,
                              variables: Sequence[str] = ()
                              ) -> Tuple[str, List[ArchivedDataset], Optional[dict]]:
    """
    ``fremor archive list``: the datasets under ``archive_dir`` (by default the yaml's
    ``directories.archive_dir``), with ``yamlfile`` only those of its experiment and ensemble
    member -- named with its exp config's source_id, experiment_id and variant label (any
    frequency).

    :raises ValueError: If there is no archive directory.
    :return: The archive listed, its datasets, and the identity they were filtered by (None
             without a yaml).
    """
    identity, cmor_yaml = None, None
    if yamlfile is not None:
        cmor_yaml = _load_cmor_yaml(yamlfile)
        exp_json = os.path.expandvars(cmor_yaml['exp_json'])
        identity = output_identity(get_json_file_data(exp_json))
        # a yaml's table targets have different frequencies; list them all
        identity.pop('frequency', None)
    archive_dir = _resolve_archive_dir(archive_dir, cmor_yaml)
    return archive_dir, list_archived_datasets(archive_dir, identity, variables), identity


def datasets_report(datasets: Sequence[ArchivedDataset], archive_dir: str,
                    identity: Optional[dict] = None) -> str:
    """``datasets`` as a JSON document."""
    return json.dumps({'archive_dir': archive_dir, 'experiment': identity,
                       'datasets': [dataset.as_dict() for dataset in datasets]}, indent=2)
