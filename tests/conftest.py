"""Спільні налаштування тестів: шляхи імпорту й фікстури. Тести не потребують пакета даних і мережі."""
import os
import sys

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for sub in ('lab', 'tools', 'scanner', 'data_tools', 'scripts'):
    p = os.path.join(ROOT, sub)
    if p not in sys.path:
        sys.path.insert(0, p)


@pytest.fixture(scope='session')
def A(tmp_path_factory):
    """Модуль tools/analyze_v281: у лабораторії він бере каталоги з sys.argv під час імпорту, тут — тимчасові."""
    d = tmp_path_factory.mktemp('analyze')
    old = sys.argv
    sys.argv = ['x', str(d / 'out'), str(d / 'data'), str(d / 'res')]
    try:
        import analyze_v281
    finally:
        sys.argv = old
    return analyze_v281
