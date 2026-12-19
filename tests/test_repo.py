"""Цілісність репозиторію: еталонні файли на місці, посилання й шляхи в документації існують, секретів і залишків підстановок немає,
залежності з requirements.txt покривають імпорти."""
import ast
import os
import py_compile
import re
import sys

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SKIP_DIRS = {'.git', 'work', 'results_rerun', 'logs_rerun', '__pycache__', '.pytest_cache', '.ruff_cache', 'mexc_log', 'node_modules'}
TEXT_EXT = {'.py', '.md', '.yml', '.yaml', '.txt', '.c', '.ini', '.toml', '.cfg', '.sh', '.gitignore', ''}
CODE_DIRS = ('lab', 'tools', 'scanner', 'data_tools', 'scripts')


def walk():
    for dp, dn, fn in os.walk(ROOT):
        dn[:] = [d for d in dn if d not in SKIP_DIRS and not d.startswith('.venv')]
        for f in fn:
            yield os.path.join(dp, f)


def rel(p):
    return os.path.relpath(p, ROOT).replace(os.sep, '/')


def read(p):
    with open(p, encoding='utf-8', errors='replace') as fh:
        return fh.read()


def python_files():
    return [p for p in walk() if p.endswith('.py')]


def test_python_files_compile(tmp_path):
    for p in python_files():
        py_compile.compile(p, cfile=str(tmp_path / 'x.pyc'), doraise=True)


def test_no_leftover_path_placeholders():
    pat = re.compile(r'@(WORK|DATA|RES|TOOLS|S1TRADES)@')
    bad = [rel(p) for p in walk() if os.path.splitext(p)[1] in ('.py', '.md', '.yml', '.sh') and pat.search(read(p))]
    assert not bad, bad


def test_reference_files_are_complete():
    logs = sorted(f for f in os.listdir(f'{ROOT}/logs') if f.endswith('.txt'))
    assert [f[:2] for f in logs] == [f'{i:02d}' for i in range(1, 19)]
    for name in ('bootstrap_S1Q2_vs_S1', 'ci_q1_q2', 'cumR_by_quarter', 'grid_q1_q2', 'market_entry_report', 'portfolio_sets',
                 'q2_variants_portfolio', 'risk_sensitivity'):
        assert os.path.isfile(f'{ROOT}/results/{name}.csv'), name
    assert len(os.listdir(f'{ROOT}/results/old_lab')) == 3
    inputs = set(os.listdir(f'{ROOT}/inputs/s1_replay'))
    assert inputs == {'signals.csv'} | {f'trades_{sc}.csv' for sc in ('app_optimistic', 'realistic', 'tiered_stress', 'market_normal', 'market_stress')}


def test_runner_steps_match_reference_logs_and_scripts():
    sys.path.insert(0, f'{ROOT}/scripts')
    import reproduce
    logs = sorted(f for f in os.listdir(f'{ROOT}/logs') if f.endswith('.txt'))
    assert sorted(s[2] for s in reproduce.STEPS) == logs
    for num, script, log, _ in reproduce.STEPS:
        assert os.path.isfile(f'{ROOT}/lab/{script}'), script
        assert log.startswith(num)


def test_markdown_links_and_paths_exist():
    docs = [p for p in walk() if p.endswith('.md')]
    assert docs
    link = re.compile(r'\]\(([^)\s#]+)(?:#[^)]*)?\)')
    path = re.compile(r'`((?:lab|tools|scanner|data_tools|scripts|inputs|results|logs|docs|tests|\.github)/[\w./-]*\.(?:py|c|md|csv|txt|yml|yaml|json|sh))`')
    missing = []
    for p in docs:
        text = read(p)
        base = os.path.dirname(p)
        for m in link.finditer(text):
            target = m.group(1)
            if re.match(r'[a-z]+:', target):
                continue
            if not os.path.exists(os.path.normpath(os.path.join(base, target))):
                missing.append(f'{rel(p)} → {target}')
        for m in path.finditer(text):
            if not os.path.exists(f'{ROOT}/{m.group(1)}'):
                missing.append(f'{rel(p)} → `{m.group(1)}`')
    assert not missing, missing


SECRET_PATTERNS = [
    re.compile(r'AKIA[0-9A-Z]{16}'),
    re.compile(r'gh[pousr]_[A-Za-z0-9]{30,}'),
    re.compile(r'-----BEGIN [A-Z ]*PRIVATE KEY-----'),
    re.compile(r'\b\d{8,10}:[A-Za-z0-9_-]{35}\b'),                                              # токен Telegram-бота
    re.compile(r'(?i)(api[_-]?key|api[_-]?secret|secret[_-]?key|passw(?:or)?d|token|keystore)\s*[=:]\s*[\'"][^\'"\s]{8,}[\'"]'),
]


def test_no_secrets_in_text_files():
    hits = []
    for p in walk():
        ext = os.path.splitext(p)[1]
        top = rel(p).split('/')[0]
        if ext not in TEXT_EXT or top in ('inputs', 'results') or os.path.getsize(p) > 2_000_000:
            continue
        text = read(p)
        for pat in SECRET_PATTERNS:
            m = pat.search(text)
            if m:
                hits.append(f'{rel(p)}: {pat.pattern[:30]}…')
    assert not hits, hits


def test_no_oversized_files():
    big = [(rel(p), os.path.getsize(p)) for p in walk() if os.path.getsize(p) > 25_000_000]
    assert not big, big


def test_gitignore_keeps_generated_files_out():
    ign = read(f'{ROOT}/.gitignore').splitlines()
    for need in ('work/', 'results_rerun/', 'logs_rerun/', '__pycache__/', '*.so', 'q2_signals_log.csv', 'mexc_log/'):
        assert need in ign, need


def test_requirements_cover_third_party_imports():
    local = set()
    for d in CODE_DIRS:
        local |= {os.path.splitext(f)[0] for f in os.listdir(f'{ROOT}/{d}') if f.endswith('.py')}
    third = set()
    for p in python_files():
        if rel(p).startswith('tests/'):
            continue
        for node in ast.walk(ast.parse(read(p))):
            names = []
            if isinstance(node, ast.Import):
                names = [a.name for a in node.names]
            elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
                names = [node.module]
            for n in names:
                top = n.split('.')[0]
                if top not in sys.stdlib_module_names and top not in local:
                    third.add(top)
    req = {re.split(r'[<>=!~\[ ;]', ln.strip(), maxsplit=1)[0].lower() for ln in read(f'{ROOT}/requirements.txt').splitlines() if ln.strip() and not ln.startswith('#')}
    assert third <= req, third - req
    assert {'pyarrow'} <= req                                                                    # потрібен pandas для читання parquet


def test_workflows_are_valid_yaml_with_pinned_actions():
    yaml = pytest.importorskip('yaml')
    files = [p for p in walk() if rel(p).startswith('.github/workflows/') and p.endswith(('.yml', '.yaml'))]
    assert {os.path.basename(p) for p in files} == {'ci.yml', 'scanner.yml'}
    for p in files:
        data = yaml.safe_load(read(p))
        assert data['jobs'] and (True in data or 'on' in data)                                   # PyYAML читає ключ on як True
        for uses in re.findall(r'uses:\s*(\S+)', read(p)):
            assert re.fullmatch(r'[\w.-]+/[\w.-]+@v\d+', uses), uses                             # дії закріплено на мажорній версії
    assert 'permissions' in read(f'{ROOT}/.github/workflows/ci.yml')
