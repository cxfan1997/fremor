"""Tests for ``fremor archive``: moving outputs into an archive, and listing its datasets."""

import errno
import json
import os
from pathlib import Path
from unittest.mock import patch

from click.testing import CliRunner
import pytest
import yaml

from fremor.cli import fremor
from fremor.cmor_archive import (archive_outputs, cmor_archive_list_subtool, cmor_archive_move_subtool,
                                 format_datasets, list_archived_datasets)

runner = CliRunner()

CMIP_DIRS = ('CMIP6', 'CMIP', 'NOAA-GFDL', 'SRC', 'EXP', 'r1i1p1f1', 'Amon', 'tas', 'gn', 'v20260101')


def _write(path: Path, content: bytes = b'data') -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(content)
    return path


def _yaml_outdir(tmp_path: Path) -> Path:
    """A fremor yaml outdir: <outdir>/<component>/<table>/<CMIP dirs>/, plus CMOR_tmp."""
    outdir = tmp_path / 'out'
    leaf = outdir.joinpath('atmos', 'Amon', *CMIP_DIRS)
    for dates in ('185001-185412', '185501-185912'):
        _write(leaf / f'tas_Amon_SRC_EXP_r1i1p1f1_gn_{dates}.nc')
    _write(outdir / 'atmos' / 'Amon' / 'CMOR_tmp' / 'leftover.nc')
    return outdir


# ── move ──────────────────────────────────────────────────────────────────────

def test_archive_outputs_drops_levels_and_cleans_up(tmp_path):
    """Outputs land under their CMIP dirs; CMOR_tmp stays, empty directories go."""
    outdir = _yaml_outdir(tmp_path)
    archive = tmp_path / 'archive'

    result = archive_outputs(str(outdir), str(archive), levels=2)

    archived = sorted(p.relative_to(archive) for p in archive.rglob('*.nc'))
    assert archived == [Path(*CMIP_DIRS, f'tas_Amon_SRC_EXP_r1i1p1f1_gn_{d}.nc')
                        for d in ('185001-185412', '185501-185912')]
    assert len(result.moved) == 2 and result.overwritten == []
    assert (outdir / 'atmos' / 'Amon' / 'CMOR_tmp' / 'leftover.nc').exists()
    assert not (outdir / 'atmos' / 'Amon' / 'CMIP6').exists()
    assert outdir.is_dir()


def test_archive_outputs_reports_overwritten_and_skips_empty(tmp_path):
    """An archive file of the same path is replaced and reported; empty outputs stay put."""
    outdir = _yaml_outdir(tmp_path)
    archive = tmp_path / 'archive'
    old = _write(archive.joinpath(*CMIP_DIRS, 'tas_Amon_SRC_EXP_r1i1p1f1_gn_185001-185412.nc'), b'old')
    empty = _write(outdir.joinpath('atmos', 'Amon', *CMIP_DIRS, 'pr_Amon_SRC_EXP_r1i1p1f1_gn_185001-185412.nc'), b'')

    result = archive_outputs(str(outdir), str(archive), levels=2)

    assert result.overwritten == [old]
    assert old.read_bytes() == b'data'
    assert result.skipped_empty == [empty] and empty.exists()


def test_archive_outputs_dry_run_moves_nothing(tmp_path):
    """A dry run reports the plan only."""
    outdir = _yaml_outdir(tmp_path)
    result = archive_outputs(str(outdir), str(tmp_path / 'archive'), levels=2, dry_run=True)
    assert len(result.moved) == 2
    assert not (tmp_path / 'archive').exists()
    assert all(src.exists() for src, _ in result.moved)


def test_archive_outputs_checks_layout_before_moving(tmp_path):
    """A file too shallow for the levels stops the move before any file is moved."""
    outdir = _yaml_outdir(tmp_path)
    _write(outdir / 'atmos' / 'Amon' / 'stray.nc')

    with pytest.raises(ValueError, match='unexpected output layout'):
        archive_outputs(str(outdir), str(tmp_path / 'archive'), levels=2)
    assert not (tmp_path / 'archive').exists()


def test_archive_outputs_refuses_clashing_destinations(tmp_path):
    """Two components writing the same CMIP path would overwrite each other: refused."""
    outdir = _yaml_outdir(tmp_path)
    _write(outdir.joinpath('atmos_cmip', 'Amon', *CMIP_DIRS, 'tas_Amon_SRC_EXP_r1i1p1f1_gn_185001-185412.nc'))

    with pytest.raises(ValueError, match='same path'):
        archive_outputs(str(outdir), str(tmp_path / 'archive'), levels=2)
    assert not (tmp_path / 'archive').exists()


def test_archive_outputs_across_filesystems_copies_then_renames(tmp_path):
    """Across filesystems a file is copied to a partial name and renamed once complete."""
    outdir = _yaml_outdir(tmp_path)
    archive = tmp_path / 'archive'
    real_replace = os.replace
    renamed = []

    def replace(src, dest):
        if Path(src).parent.name == 'v20260101' and str(outdir) in str(src):
            raise OSError(errno.EXDEV, 'cross-device link')
        renamed.append(Path(src).name)
        return real_replace(src, dest)

    with patch('fremor.cmor_archive.os.replace', side_effect=replace):
        archive_outputs(str(outdir), str(archive), levels=2)

    assert renamed == ['.tas_Amon_SRC_EXP_r1i1p1f1_gn_185001-185412.nc.part',
                       '.tas_Amon_SRC_EXP_r1i1p1f1_gn_185501-185912.nc.part']
    assert len(list(archive.rglob('*.nc'))) == 2 and not list(archive.rglob('*.part'))
    assert not list(outdir.joinpath('atmos', 'Amon').glob('CMIP6'))


def test_archive_outputs_failed_copy_leaves_no_partial(tmp_path):
    """A copy that fails midway leaves neither a partial nor a truncated output."""
    outdir = _yaml_outdir(tmp_path)
    archive = tmp_path / 'archive'

    def copy(_src, dest):
        Path(dest).write_bytes(b'da')
        raise OSError(errno.ENOSPC, 'no space left')

    with patch('fremor.cmor_archive.os.replace', side_effect=OSError(errno.EXDEV, 'x')), \
         patch('fremor.cmor_archive.shutil.copy2', side_effect=copy):
        with pytest.raises(OSError, match='no space'):
            archive_outputs(str(outdir), str(archive), levels=2)
    assert not [p for p in archive.rglob('*') if p.is_file()]


def test_move_subtool_from_yaml_and_overwritten_list(tmp_path):
    """-y takes the yaml's outdir and drops <component>/<table>; the overwritten list is written."""
    outdir = _yaml_outdir(tmp_path)
    yamlfile = tmp_path / 'cmor.yaml'
    yamlfile.write_text(yaml.safe_dump({'cmor': {'directories': {'outdir': str(outdir)}}}), encoding='utf-8')
    overwritten = tmp_path / 'overwritten.txt'

    result = cmor_archive_move_subtool(str(tmp_path / 'archive'), yamlfile=str(yamlfile),
                                       overwritten_list=str(overwritten))

    assert {dest.parent for _, dest in result.moved} == {tmp_path.joinpath('archive', *CMIP_DIRS)}
    assert overwritten.read_text(encoding='utf-8') == ''
    with pytest.raises(ValueError, match='exactly one'):
        cmor_archive_move_subtool(str(tmp_path / 'archive'))


def test_cli_archive_move(tmp_path):
    """fremor archive move --outdir --levels, dry run then for real."""
    outdir = _yaml_outdir(tmp_path)
    archive = tmp_path / 'archive'

    result = runner.invoke(fremor, ['archive', 'move', '-a', str(archive), '--outdir', str(outdir),
                                    '--levels', '2', '--dry-run'])
    assert result.exit_code == 0, result.output
    assert 'Would archive 2 files' in result.output and not archive.exists()

    result = runner.invoke(fremor, ['archive', 'move', '-a', str(archive), '--outdir', str(outdir), '--levels', '2'])
    assert result.exit_code == 0, result.output
    assert 'Archived 2 files' in result.output

    result = runner.invoke(fremor, ['archive', 'move', '--archive-dir', str(archive), '--outdir', str(outdir)])
    assert result.exit_code == 0 and 'Archived 0 files' in result.output


def test_cli_archive_move_needs_one_source(tmp_path):
    """Exactly one of -y and --outdir; a bad layout is a clean error."""
    result = runner.invoke(fremor, ['archive', 'move', '-a', str(tmp_path / 'archive')])
    assert result.exit_code != 0 and 'exactly one' in result.output

    outdir = _yaml_outdir(tmp_path)
    result = runner.invoke(fremor, ['archive', 'move', '-a', str(tmp_path / 'archive'), '--outdir', str(outdir),
                                    '--levels', '12'])
    assert result.exit_code != 0 and 'unexpected output layout' in result.output

    # --outdir has no yaml to take the archive from
    result = runner.invoke(fremor, ['archive', 'move', '--outdir', str(outdir)])
    assert result.exit_code != 0 and 'no archive directory' in result.output


def test_cli_archive_move_takes_archive_dir_from_yaml(tmp_path, monkeypatch):
    """-y alone uses the yaml's directories.archive_dir (env vars expanded); -a overrides it."""
    outdir = _yaml_outdir(tmp_path)
    monkeypatch.setenv('ARCHIVE_ROOT', str(tmp_path))
    yamlfile = tmp_path / 'cmor.yaml'
    yamlfile.write_text(yaml.safe_dump({'cmor': {'directories': {
        'outdir': str(outdir), 'archive_dir': '${ARCHIVE_ROOT}/from_yaml'}}}), encoding='utf-8')

    result = runner.invoke(fremor, ['archive', 'move', '-y', str(yamlfile), '--dry-run'])
    assert result.exit_code == 0, result.output
    assert f'Would archive 2 files to {tmp_path}/from_yaml' in result.output

    result = runner.invoke(fremor, ['archive', 'move', '-y', str(yamlfile), '-a', str(tmp_path / 'override')])
    assert result.exit_code == 0, result.output
    assert len(list((tmp_path / 'override').rglob('*.nc'))) == 2
    assert not (tmp_path / 'from_yaml').exists()


# ── list ──────────────────────────────────────────────────────────────────────

def _archive(tmp_path: Path) -> Path:
    archive = tmp_path / 'archive'
    leaf = archive.joinpath(*CMIP_DIRS)
    for dates in ('185001-185412', '185501-185912', '187001-187412'):
        _write(leaf / f'tas_Amon_SRC_EXP_r1i1p1f1_gn_{dates}.nc', b'x' * 10)
    other_member = archive.joinpath(*CMIP_DIRS[:5], 'r2i1p1f1', *CMIP_DIRS[6:])
    _write(other_member / 'tas_Amon_SRC_EXP_r2i1p1f1_gn_185001-185412.nc')
    _write(archive.joinpath(*CMIP_DIRS[:6], 'fx', 'areacella', 'gn', 'v20260101',
                            'areacella_fx_SRC_EXP_r1i1p1f1_gn.nc'))
    _write(leaf / '.tas_Amon_SRC_EXP_r1i1p1f1_gn_188001-188412.nc.part')
    return archive


def test_list_archived_datasets_groups_and_finds_gaps(tmp_path):
    """Files group into datasets per directory; fx has no dates; partial copies are ignored."""
    archive = _archive(tmp_path)

    datasets = {(d.name, d.directory): d for d in list_archived_datasets(str(archive))}

    tas = datasets[('tas_Amon_SRC_EXP_r1i1p1f1_gn', str(Path(*CMIP_DIRS)))]
    assert (tas.first, tas.last, len(tas.files), tas.size) == ('185001', '187412', 3, 30)
    assert tas.missing_years == ['1860-1869']
    fx = datasets[('areacella_fx_SRC_EXP_r1i1p1f1_gn',
                   str(Path(*CMIP_DIRS[:6], 'fx', 'areacella', 'gn', 'v20260101')))]
    assert fx.first is None and fx.missing_years == []
    assert len(datasets) == 3


def test_list_archived_datasets_filters(tmp_path):
    """An identity keeps one member's datasets; variables keep those variables'."""
    archive = _archive(tmp_path)
    identity = {'source_id': 'SRC', 'experiment_id': 'EXP', 'variant_label': 'r2i1p1f1'}
    assert [d.name for d in list_archived_datasets(str(archive), identity)] == \
        ['tas_Amon_SRC_EXP_r2i1p1f1_gn']
    assert [d.name for d in list_archived_datasets(str(archive), variables=['areacella'])] == \
        ['areacella_fx_SRC_EXP_r1i1p1f1_gn']


def test_format_datasets(tmp_path):
    """The text report has a summary line, one line per dataset and its missing years."""
    archive = _archive(tmp_path)
    text = format_datasets(list_archived_datasets(str(archive)), str(archive))
    assert text.splitlines()[0] == f'{archive}: 3 datasets, 5 files, 38 B'
    assert 'missing years: 1860-1869' in text
    assert format_datasets([], 'x') == 'x: 0 datasets, 0 files, 0 B'


def test_list_subtool_from_yaml_ignores_frequency(tmp_path):
    """-y filters by the exp config's experiment and member, but not its frequency."""
    archive = _archive(tmp_path)
    exp_json = tmp_path / 'exp.json'
    exp_json.write_text(json.dumps({'mip_era': 'CMIP7', 'source_id': 'SRC', 'experiment_id': 'EXP',
                                    'realization_index': 'r1', 'initialization_index': 'i1',
                                    'physics_index': 'p1', 'forcing_index': 'f1', 'frequency': 'day'}),
                        encoding='utf-8')
    yamlfile = tmp_path / 'cmor.yaml'
    yamlfile.write_text(yaml.safe_dump({'cmor': {'exp_json': str(exp_json),
                                                 'directories': {'archive_dir': str(archive)}}}),
                        encoding='utf-8')

    archive_dir, datasets, identity = cmor_archive_list_subtool(yamlfile=str(yamlfile))

    assert archive_dir == str(archive)
    assert 'frequency' not in identity
    assert sorted(d.name for d in datasets) == ['areacella_fx_SRC_EXP_r1i1p1f1_gn',
                                                'tas_Amon_SRC_EXP_r1i1p1f1_gn']


def test_cli_archive_list(tmp_path):
    """Text by default, --json on request, -o writes the JSON report too."""
    archive = _archive(tmp_path)
    report = tmp_path / 'report.json'

    result = runner.invoke(fremor, ['archive', 'list', '-a', str(archive), '--variable', 'tas'])
    assert result.exit_code == 0, result.output
    assert '2 datasets, 4 files' in result.output

    result = runner.invoke(fremor, ['archive', 'list', '-a', str(archive), '--json', '-o', str(report)])
    assert result.exit_code == 0, result.output
    document = json.loads(result.output)
    assert document == json.loads(report.read_text(encoding='utf-8'))
    assert len(document['datasets']) == 3 and document['experiment'] is None

    result = runner.invoke(fremor, ['archive', 'list', '-a', str(tmp_path / 'nope')])
    assert result.exit_code != 0 and 'does not exist' in result.output

    result = runner.invoke(fremor, ['archive', 'list'])
    assert result.exit_code != 0 and 'no archive directory' in result.output
