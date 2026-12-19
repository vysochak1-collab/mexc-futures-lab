"""lab/paths.py: шляхи за замовчуванням, змінні середовища, збірка C-бібліотек."""
import importlib
import os

import pytest

import paths


@pytest.fixture
def fresh_paths(monkeypatch):
    """Після тесту повертає змінні середовища й перечитує модуль, щоб не вплинути на інші тести."""
    yield monkeypatch
    monkeypatch.undo()
    importlib.reload(paths)


def test_defaults_are_inside_repo(fresh_paths):
    for var in ('MEXC_DATA', 'LAB_WORK', 'LAB_RESULTS', 'LAB_LOGS'):
        fresh_paths.delenv(var, raising=False)
    p = importlib.reload(paths)
    root = os.path.dirname(os.path.dirname(os.path.abspath(p.__file__)))
    assert p.ROOT == root
    assert p.WORK == f'{root}/work' and p.RES == f'{root}/results_rerun' and p.LOGS == f'{root}/logs_rerun'
    assert p.S1TRADES == f'{root}/inputs/s1_replay'
    assert p.DATA == os.path.normpath(f'{root}/../mexc-data-3y-ua/data')


def test_environment_overrides(fresh_paths, tmp_path):
    fresh_paths.setenv('MEXC_DATA', str(tmp_path / 'd'))
    fresh_paths.setenv('LAB_WORK', str(tmp_path / 'w'))
    fresh_paths.setenv('LAB_RESULTS', str(tmp_path / 'r'))
    fresh_paths.setenv('LAB_LOGS', str(tmp_path / 'l'))
    p = importlib.reload(paths)
    assert (p.DATA, p.WORK, p.RES, p.LOGS) == tuple(str(tmp_path / x) for x in 'dwrl')


def test_all_values_are_plain_strings():
    for name in ('ROOT', 'LAB', 'TOOLS', 'SCANNER', 'S1TRADES', 'DATA', 'WORK', 'RES', 'LOGS'):
        assert type(getattr(paths, name)) is str, name


def test_build_lib_compiles_once(monkeypatch, tmp_path):
    monkeypatch.setattr(paths, 'WORK', str(tmp_path / 'work'))
    so = paths.build_lib('hsim')
    assert os.path.isfile(so) and so.startswith(str(tmp_path))
    m1 = os.path.getmtime(so)
    assert paths.build_lib('hsim') == so
    assert os.path.getmtime(so) == m1                      # вдруге не перекомпілюється
