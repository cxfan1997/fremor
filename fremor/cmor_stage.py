"""
Discover and stage archive-resident inputs for a YAML-driven fremor run.
"""

import json
import logging
import os
from dataclasses import dataclass
from pathlib import Path
import subprocess
import sys
from typing import Callable, List, Optional, Sequence

import yaml

from .cmor_constants import STATIC_FREQ
from .cmor_helpers import ( cmip7_brands, component_input_path, conv_bronx_to_cmip7_freq,
                            get_bronx_freq_from_mip_table, get_json_file_data, is_static_component,
                            resolve_named_ps_source, yaml_archive_dir )
from .cmor_mixer import ( STATIC_ISO_DATETIME, expected_output_prefix, find_existing_output,
                          index_existing_outputs, matches_output_identity, output_identity )
from .cmor_reduce import parse_varlist_value, varlist_target


fre_logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class _StageConfig:
    """
    Resolved configuration used while collecting staging paths.
    """

    document: dict
    pp_dir: Path
    table_dir: Path
    mip_era: str
    start: Optional[int]
    stop: Optional[int]


def _year_bound(value: Optional[str],
                name: str) -> Optional[int]:
    """
    Validate and convert an optional four-digit year bound.
    """
    if value is None:
        return None
    value_text = str(value)
    if len(value_text) != 4 or not value_text.isdigit():
        raise ValueError(f'{name} must be a four-digit year (YYYY), got {value!r}')
    return int(value_text)


def _in_year_range(path: Path,
                   start: Optional[int],
                   stop: Optional[int]) -> bool:
    """
    Return whether a FRE time-series filename is wholly within the bounds.
    """
    if start is None and stop is None:
        return True

    parts = path.name.split('.')
    try:
        date_range = parts[-3]
        first_date, last_date = date_range.split('-', maxsplit=1)
        first_year = int(first_date[:4])
        last_year = int(last_date[:4])
    except (IndexError, TypeError, ValueError) as exc:
        raise ValueError(
            f'cannot read a start-end date range from input filename {path}'
        ) from exc

    return not ((start is not None and first_year < start) or
                (stop is not None and last_year > stop))


def _table_json_prefix(mip_era: str) -> str:
    """
    MIP table JSON filename prefix: 'MIP' for cmip6plus, whose mip-cmor-tables repo uses
    a bare 'MIP_' prefix instead of an era-specific one, else the era itself. Matches
    _mip_table_paths in cmor_check.py.
    """
    return 'MIP' if mip_era == 'CMIP6PLUS' else mip_era


def _table_local_variables(table_path: Path,
                           variable_list_path: Path,
                           mip_era: str) -> set[str]:
    """
    Return local variables whose targets occur in the selected MIP table.
    """
    if not table_path.is_file():
        raise FileNotFoundError(f'MIP table does not exist: {table_path}')
    if not variable_list_path.is_file():
        raise FileNotFoundError(f'variable list does not exist: {variable_list_path}')

    with table_path.open(encoding='utf-8') as handle:
        table = json.load(handle)
    with variable_list_path.open(encoding='utf-8') as handle:
        variable_list = json.load(handle)

    table_variables = table.get('variable_entry')
    if not isinstance(table_variables, dict):
        raise ValueError(f'MIP table has no variable_entry mapping: {table_path}')
    if not isinstance(variable_list, dict):
        raise ValueError(f'variable list must contain a JSON mapping: {variable_list_path}')

    if mip_era == 'CMIP7':
        valid_targets = {name.split('_')[0] for name in table_variables}
    else:
        valid_targets = set(table_variables)

    return {
        local_var for local_var, value in variable_list.items()
        if isinstance(local_var, str) and varlist_target(value) in valid_targets
    }


def _frequency(table_target: dict,
               table_path: Path,
               mip_era: str) -> Optional[str]:
    """
    Resolve a shared table frequency, or None when component frequencies differ.
    """
    freq = table_target.get('freq')
    if freq is not None:
        return freq
    components = table_target.get('target_components') or []
    if components and all(is_static_component(component) for component in components):
        return STATIC_FREQ
    component_freqs = {component.get('freq') for component in components
                       if not is_static_component(component)}
    if component_freqs and None not in component_freqs:
        return next(iter(component_freqs)) if len(component_freqs) == 1 else None
    if mip_era == 'CMIP7':
        raise ValueError(
            f"freq is required for CMIP7 table target {table_target.get('table_name')!r}"
        )
    freq = get_bronx_freq_from_mip_table(str(table_path))
    if freq is None:
        raise ValueError(
            f"could not derive freq for table target {table_target.get('table_name')!r}"
        )
    return freq


def _load_stage_config(yamlfile: str,
                       start: Optional[str],
                       stop: Optional[str]) -> _StageConfig:
    """
    Load and validate the shared configuration needed for file discovery.
    """
    yaml_path = Path(yamlfile)
    if not yaml_path.is_file():
        raise FileNotFoundError(f'YAML file does not exist: {yamlfile}')

    with yaml_path.open(encoding='utf-8') as handle:
        document = yaml.safe_load(handle)
    if not isinstance(document, dict) or not isinstance(document.get('cmor'), dict):
        raise ValueError(
            f"invalid CMOR YAML file '{yamlfile}': expected a top-level cmor mapping"
        )

    config = document['cmor']
    directories = config.get('directories')
    if not isinstance(directories, dict):
        raise ValueError(f"invalid CMOR YAML file '{yamlfile}': missing directories mapping")

    pp_dir = Path(os.path.expandvars(directories['pp_dir']))
    table_dir = Path(os.path.expandvars(directories['table_dir']))
    if not pp_dir.is_dir():
        raise FileNotFoundError(f'pp_dir does not exist: {pp_dir}')
    if not table_dir.is_dir():
        raise FileNotFoundError(f'MIP table directory does not exist: {table_dir}')

    mip_era = str(config['mip_era']).upper()
    if mip_era not in {'CMIP6', 'CMIP6PLUS', 'CMIP7'}:
        raise ValueError(f'unsupported mip_era: {mip_era}')

    start_year = _year_bound(start if start is not None else config.get('start'), 'start')
    stop_year = _year_bound(stop if stop is not None else config.get('stop'), 'stop')
    if start_year is not None and stop_year is not None and start_year > stop_year:
        raise ValueError(f'start year {start_year} is later than stop year {stop_year}')
    return _StageConfig(config, pp_dir, table_dir, mip_era, start_year, stop_year)


def _component_stage_files(input_dir: Path,
                           local_variables: set[str],
                           start: Optional[int],
                           stop: Optional[int],
                           is_done: Optional[Callable[[Path, str], bool]] = None) -> set[Path]:
    """
    Collect mapped primary and auxiliary files from one component directory. A primary file
    for which ``is_done(path, local_var)`` holds is left out, together with its ps companion.
    """
    if not input_dir.is_dir():
        raise FileNotFoundError(f'input directory does not exist: {input_dir}')

    input_files = set()
    for path in input_dir.glob('*.nc'):
        parts = path.name.split('.')
        if len(parts) < 4 or parts[-2] not in local_variables:
            continue
        if not _in_year_range(path, start, stop):
            continue
        if is_done is not None and is_done(path, parts[-2]):
            continue

        input_files.add(path.resolve())
        ps_path = path.with_name('.'.join((*parts[:-2], 'ps', 'nc')))
        if ps_path.is_file():
            input_files.add(ps_path.resolve())
    return input_files


def _static_stage_files(static_file: Path,
                        local_variables: set[str],
                        is_done: Optional[Callable[[Path, str], bool]] = None) -> set[Path]:
    """
    The static file a static component's mapped variables are all read from, if any are
    mapped. Its fields are time-invariant, so the run's year bounds do not apply. Left out
    when ``is_done(static_file, local_var)`` holds for every one of them.
    """
    if not local_variables:
        return set()
    if not static_file.is_file():
        raise FileNotFoundError(f'static file does not exist: {static_file}')
    if is_done is not None and all(is_done(static_file, local_var) for local_var in local_variables):
        return set()
    return {static_file.resolve()}


class _ExistingOutputs: # pylint: disable=too-few-public-methods
    """
    Tells, for ``fremor stage --continue``, whether an input file's CMORized output already
    exists -- the way ``fremor yaml --continue`` does, purely by filename -- under the run's
    ``<outdir>/<component>/<table>`` or, for files named with this experiment's identifiers,
    under the yaml's ``directories.archive_dir`` or any of ``existing_dirs``. Each directory
    is listed once.
    """

    def __init__(self, stage_config: _StageConfig, existing_dirs: Optional[Sequence[str]]):
        directories = stage_config.document['directories']
        self.outdir = Path(os.path.expandvars(directories['outdir']))
        self.exp_cfg = get_json_file_data(os.path.expandvars(stage_config.document['exp_json']))
        self.mip_era = stage_config.mip_era
        self.extra_outputs: List[Path] = []
        archive_dir = yaml_archive_dir(directories)
        dirs = list(existing_dirs or [])
        if archive_dir is not None and archive_dir not in dirs:
            dirs.insert(0, archive_dir)
        for existing_dir in dirs:
            found = index_existing_outputs(os.path.expandvars(existing_dir))
            fre_logger.info('found %d output file(s) under %s', len(found), existing_dir)
            self.extra_outputs.extend(found)

    def checker(self, table_name: str, table_path: Path, component: dict,
                component_freq: str) -> Callable[[Path, str], bool]:
        """``is_done(path, local_var)`` for one component of one table target."""
        table_cfgs = get_json_file_data(str(table_path))
        with open(os.path.expandvars(component['variable_list']), encoding='utf-8') as handle:
            variable_list = json.load(handle)
        overrides = {}
        if self.mip_era == 'CMIP7':
            overrides['frequency'] = conv_bronx_to_cmip7_freq(component_freq)
        identity = output_identity(self.exp_cfg, overrides)
        outputs = index_existing_outputs(
            str(self.outdir / component['component_name'] / table_name)) + \
            [path for path in self.extra_outputs if matches_output_identity(path, identity)]

        def is_done(path: Path, local_var: str) -> bool:
            if not outputs:
                return False
            try:
                target_var, reduce = parse_varlist_value(variable_list.get(local_var))
            except ValueError:
                return False
            # several brands: only the file's header tells which one it gets, and reading it
            # would recall the file from tape, which is what is being avoided
            if self.mip_era == 'CMIP7' and len(cmip7_brands(table_cfgs, target_var)) != 1:
                return False
            prefix = expected_output_prefix(str(path), local_var, target_var, table_cfgs,
                                            str(table_path), self.mip_era, reduce)
            iso_datetime = STATIC_ISO_DATETIME if is_static_component(component) \
                else path.name.split('.')[-3]
            existing = find_existing_output(prefix, iso_datetime, outputs)
            if existing is not None:
                fre_logger.info('output already exists, not staging %s: %s', path, existing)
            return existing is not None

        return is_done


def collect_stage_files(yamlfile: str, # pylint: disable=too-many-locals
                        start: Optional[str] = None,
                        stop: Optional[str] = None,
                        skip_existing: bool = False,
                        existing_dirs: Optional[Sequence[str]] = None) -> list[str]:
    """
    Collect the unique input files that a YAML-driven fremor run can consume.

    The returned paths include mapped primary variables and an existing same-date
    ``ps`` file, which is an auxiliary input used for hybrid vertical coordinates, plus the
    surface-pressure files of a table target's optional ``ps_component``.
    Year bounds follow ``fremor yaml`` semantics: a chunk is selected only when its
    complete filename date range falls within the requested bounds. A static component's
    static file, ``<component>.static.nc``, is selected regardless of them.

    With ``skip_existing``, the inputs ``fremor yaml --continue`` would skip are left out:
    those whose output already exists under the yaml's ``<outdir>/<component>/<table>``, or,
    named with this experiment's identifiers, under its ``directories.archive_dir`` or any of
    ``existing_dirs`` (see
    ``cmor_run_subtool``). A ``ps_component`` file is then kept only for the date ranges still
    to run. A CMIP7 variable with several brands in its table is always kept: telling its
    brand would mean reading the input file.
    """
    stage_config = _load_stage_config(yamlfile, start, stop)
    existing = _ExistingOutputs(stage_config, existing_dirs) if skip_existing else None

    input_files: set[Path] = set()
    for table_target in stage_config.document.get('table_targets') or []:
        if table_target.get('disabled'):
            fre_logger.info('skipping disabled MIP table %s', table_target.get('table_name'))
            continue
        table_name = table_target['table_name']
        table_path = (stage_config.table_dir /
                     f'{_table_json_prefix(stage_config.mip_era)}_{table_name}.json')
        freq = _frequency(table_target, table_path, stage_config.mip_era)
        table_files: set[Path] = set()

        for component in table_target.get('target_components') or []:
            variable_list_path = Path(os.path.expandvars(component['variable_list']))
            local_variables = _table_local_variables(
                table_path, variable_list_path, stage_config.mip_era
            )
            component_freq = component.get('freq') or freq
            if component_freq is None:
                raise ValueError(
                    f"freq is required for component {component['component_name']!r} in "
                    f"CMIP7 table target {table_name!r}")
            input_path = Path(component_input_path(stage_config.pp_dir, component_freq, component))
            is_done = None if existing is None or not local_variables else \
                existing.checker(table_name, table_path, component, component_freq)
            if is_static_component(component):
                table_files.update(_static_stage_files(input_path, local_variables, is_done))
                continue
            input_dir = input_path
            table_files.update(
                _component_stage_files(
                    input_dir, local_variables, stage_config.start, stage_config.stop, is_done
                )
            )
        input_files.update(table_files)

        ps_fallback = resolve_named_ps_source(
            table_target, stage_config.document.get('table_targets') or [], stage_config.pp_dir, freq)
        if ps_fallback is not None:
            if Path(ps_fallback['indir']).is_dir():
                ps_files = _component_stage_files(
                    Path(ps_fallback['indir']), {ps_fallback['local_var']},
                    stage_config.start, stage_config.stop
                )
                if existing is not None:
                    # only the date ranges some input still to run has
                    pending = {path.name.split('.')[-3] for path in table_files}
                    ps_files = {path for path in ps_files if path.name.split('.')[-3] in pending}
                input_files.update(ps_files)
            else:
                fre_logger.warning('ps_component directory %s for table %s does not exist',
                                   ps_fallback['indir'], table_name)

    return sorted(str(path) for path in input_files)


def cmor_stage_subtool(yamlfile: str, # pylint: disable=too-many-arguments, too-many-positional-arguments
                       start: Optional[str] = None,
                       stop: Optional[str] = None,
                       dmget_bin: str = 'dmget',
                       dry_run: bool = False,
                       log_file: Optional[str] = None,
                       skip_existing: bool = False,
                       existing_dirs: Optional[Sequence[str]] = None) -> list[str]:
    """
    Collect YAML run inputs and submit all of them in one ``dmget`` call. With
    ``skip_existing``, inputs whose output already exists are left out (see
    ``collect_stage_files``), and finding none left to stage is not an error.
    """
    input_files = collect_stage_files(yamlfile=yamlfile, start=start, stop=stop,
                                      skip_existing=skip_existing, existing_dirs=existing_dirs)
    if not input_files:
        if skip_existing:
            fre_logger.info('every mapped input file of %s already has its output', yamlfile)
            return input_files
        raise ValueError(f'no mapped input files found for {yamlfile}')

    fre_logger.info('found %d unique input files to stage', len(input_files))
    if dry_run:
        return input_files

    command: Sequence[str] = [dmget_bin, *input_files]
    try:
        if log_file is None:
            subprocess.run(command, check=True)
        else:
            result = subprocess.run(command, check=False, stdout=subprocess.PIPE, text=True)
            stdout = result.stdout or ''
            if stdout:
                sys.stdout.write(stdout)
                sys.stdout.flush()
                with open(log_file, mode='a', encoding='utf-8') as handle:
                    handle.write(stdout)
                    handle.flush()
            if result.returncode:
                raise subprocess.CalledProcessError(result.returncode, command, output=stdout)
    except FileNotFoundError as exc:
        raise FileNotFoundError(
            f'dmget executable not found: {dmget_bin!r}'
        ) from exc
    return input_files
