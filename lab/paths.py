"""Єдине місце шляхів проєкту: решта коду шляхів не містить.

Змінні середовища (усі необов'язкові):
  MEXC_DATA    каталог data/ пакета даних mexc-data-3y-ua (candles_1h.parquet, funding_*.parquet, ...)
               за замовчуванням: ../mexc-data-3y-ua/data відносно кореня репозиторію
  LAB_WORK     проміжні файли (угоди по двигунах) і зібрані C-бібліотеки; за замовчуванням <репозиторій>/work
  LAB_RESULTS  куди писати CSV-результати повторного запуску; за замовчуванням <репозиторій>/results_rerun

Усі значення — звичайні рядки (str), щоб працювали f-рядки й os.path у старих скриптах.
"""
import os
import subprocess

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LAB = f'{ROOT}/lab'
TOOLS = f'{ROOT}/tools'
SCANNER = f'{ROOT}/scanner'
S1TRADES = f'{ROOT}/inputs/s1_replay'          # угоди й сигнали реплею застосунку v28.1 (вхід для портфельних тестів)
REFERENCE_RESULTS = f'{ROOT}/results'          # еталонні таблиці звіту
REFERENCE_LOGS = f'{ROOT}/logs'                # еталонні журнали звіту

DATA = os.environ.get('MEXC_DATA') or os.path.normpath(f'{ROOT}/../mexc-data-3y-ua/data')
WORK = os.environ.get('LAB_WORK') or f'{ROOT}/work'
RES = os.environ.get('LAB_RESULTS') or f'{ROOT}/results_rerun'
LOGS = os.environ.get('LAB_LOGS') or f'{ROOT}/logs_rerun'


def build_lib(name):
    """Збирає lab/<name>.c у спільну бібліотеку WORK/<name>.so (.dll у Windows), якщо її немає або вона старіша за джерело.
    Повертає шлях до бібліотеки. Компілятор береться зі змінної CC (за замовчуванням gcc).
    Прапорів -march=native немає навмисно, а злиття множення з додаванням (FMA) вимкнено:
    так числа не залежать від процесора й збираються також на macOS/ARM."""
    src = f'{LAB}/{name}.c'
    out = f'{WORK}/{name}' + ('.dll' if os.name == 'nt' else '.so')
    os.makedirs(WORK, exist_ok=True)
    if (not os.path.exists(out)) or os.path.getmtime(out) < os.path.getmtime(src):
        cc = os.environ.get('CC') or 'gcc'
        subprocess.check_call([cc, '-O3', '-ffp-contract=off', '-shared', '-fPIC', '-o', out, src, '-lm'])
    return out
