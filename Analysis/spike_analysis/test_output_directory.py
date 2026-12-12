"""Exercise cleanup races without hiding filesystem errors."""

import os
from pathlib import Path

import pytest

from spike_analysis.io import prepare_output_directory


def test_disappearing_metadata_during_cleanup(tmp_path, monkeypatch):
    output = tmp_path / 'syn'
    nested = output / 'nested'
    nested.mkdir(parents=True)
    (nested / 'figure.svg').write_text('generated figure')
    (nested / '._figure.svg').write_text('metadata')
    source = tmp_path / 'recording.csv'
    source.write_text('original recording')
    unlink = os.unlink
    races = []

    def racing_unlink(name, *args, **kwargs):
        unlink(name, *args, **kwargs)
        if Path(name).name.startswith('._'):
            races.append(name)
            raise FileNotFoundError(2, 'Metadata already disappeared', str(name))

    monkeypatch.setattr(os, 'unlink', racing_unlink)
    assert prepare_output_directory(output, clear=True) == output
    assert races
    assert output.is_dir() and not list(output.iterdir())
    assert source.read_text() == 'original recording'


def test_cleanup_preserves_permission_errors(tmp_path, monkeypatch):
    output = tmp_path / 'syn'
    output.mkdir()
    figure = output / 'figure.svg'
    figure.write_text('generated figure')

    def denied(*args, **kwargs):
        raise PermissionError('Cannot remove this figure')

    monkeypatch.setattr(os, 'unlink', denied)
    with pytest.raises(PermissionError, match='Cannot remove'):
        prepare_output_directory(output, clear=True)
    assert figure.is_file()


def test_missing_directory_and_no_clear(tmp_path):
    output = tmp_path / 'analysis' / 'syn'
    prepare_output_directory(output, clear=True)
    retained = output / 'existing.svg'
    retained.write_text('retain')
    prepare_output_directory(output, clear=False)
    assert retained.read_text() == 'retain'
