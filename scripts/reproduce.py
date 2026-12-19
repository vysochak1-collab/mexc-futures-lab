#!/usr/bin/env python3
"""Відтворення результатів звіту: запускає кроки 01–18 по черзі й пише журнали в logs_rerun/, таблиці — в results_rerun/.

Потрібні: Python 3.11+ з numpy, pandas, scipy, pyarrow; компілятор C (gcc/clang); пакет даних mexc-data-3y-ua (див. docs/dani-ua.md).

    python scripts/reproduce.py                          # усі 18 кроків (≈2,5 хвилини на 2 ядрах: 146 с у нашому прогоні)
    python scripts/reproduce.py --data D:/mexc-data-3y-ua/data
    python scripts/reproduce.py --only 02 04 07          # окремі кроки (кроки 07–18 потребують результатів 02 і 04 у work/)
    python scripts/reproduce.py --list                   # показати кроки

Після завершення порівняйте з еталоном:  python scripts/compare_reference.py
Шляхи задаються змінними середовища MEXC_DATA, LAB_WORK, LAB_RESULTS, LAB_LOGS (див. lab/paths.py) або параметрами нижче.
Скрипт нічого не видаляє поза work/out_*, а журнали й таблиці лише перезаписує."""
import argparse
import os
import shutil
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)

# (номер, скрипт у lab/, файл журналу, що перевіряє) — порядок як у звіті; кроки не залежать від порядку лише там, де це видно з назв
STEPS = [
    ('01', 'validate_port.py', '01_validate_port.txt', 'порт симулятора = Kotlin-реплей застосунку (21 795 сигналів S1 × 5 сценаріїв)'),
    ('02', 'q1_run.py', '02_q1_new_data.txt', 'Q1* на нових даних, 5 сценаріїв'),
    ('03', 'control_oldsim.py', '03_q1_control_old_simulator.txt', 'контроль: старий симулятор лабораторії на нових даних'),
    ('04', 'q2_run.py', '04_q2_new_data.txt', 'Q2* (довгий рукав), 5 сценаріїв'),
    ('05', 'placebo5.py', '05_placebo.txt', 'плацебо: зсув дат входу'),
    ('06', 'grid5.py', '06_parameter_grid.txt', 'сітки параметрів Q1* (54) і Q2* (81)'),
    ('07', 'ci5.py', '07_confidence_intervals.txt', 'довірчі інтервали (блоковий бутстреп за тижнями)'),
    ('08', 'combo_run.py', '08_portfolio_S1_Q1.txt', 'портфель за правилами застосунку: S1 і S1+Q1*'),
    ('09', 'combo2_run.py', '09_portfolio_S1_Q2.txt', 'портфель S1+Q2*'),
    ('10', 'final_tables.py', '10_portfolio_sets_bootstrap.txt', 'набори двигунів і бутстреп приросту S1+Q2* над S1'),
    ('11', 'risk_sens.py', '11_risk_sensitivity.txt', 'чутливість до базового ризику на угоду'),
    ('12', 'q2_variants_portfolio.py', '12_q2_random_variants.txt', 'стійкість до вибору параметрів Q2* (випадкові варіанти)'),
    ('13', 'mech_chart.py', '13_limit_vs_market_and_quarterly.txt', 'лімітний vs ринковий вхід; ΣR по кварталах'),
    ('16', 'mech_unique.py', '16_limit_vs_market_unique_setups.txt', 'лімітний vs ринковий вхід на унікальних сетапах'),
    ('14', 'h1_breadth.py', '14_breadth_hypothesis_rejected.txt', 'гіпотеза «ширина ринку» (відхилена)'),
    ('15', 'parity_scanner.py', '15_scanner_parity.txt', 'сканер = лабораторні сигнали'),
    ('17', 'corr_weekly.py', '17_weekly_correlation.txt', 'кореляція тижневого R: S1 з Q1* та Q2*'),
    ('18', 'market_report.py', '18_market_entry_report.txt', 'S1 і S1+Q2*: ринковий вхід по роках і місяцях'),
]
NEED_DATA = ('candles_1h.parquet', 'funding_mexc.parquet', 'funding_binance.parquet')


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--data', help='каталог data/ пакета даних (або змінна MEXC_DATA)')
    ap.add_argument('--work', help='каталог проміжних файлів (або LAB_WORK)')
    ap.add_argument('--results', help='куди писати таблиці (або LAB_RESULTS)')
    ap.add_argument('--logs', help='куди писати журнали (або LAB_LOGS)')
    ap.add_argument('--only', nargs='+', metavar='NN', help='виконати лише ці кроки, напр. 02 04')
    ap.add_argument('--list', action='store_true', help='показати кроки й вийти')
    a = ap.parse_args()
    if a.list:
        for n, script, log, what in STEPS:
            print(f'{n}  {script:28s} {what}')
        return 0
    for arg, var in ((a.data, 'MEXC_DATA'), (a.work, 'LAB_WORK'), (a.results, 'LAB_RESULTS'), (a.logs, 'LAB_LOGS')):
        if arg:
            os.environ[var] = os.path.abspath(arg)
    sys.path.insert(0, f'{ROOT}/lab')
    import paths

    missing = [f for f in NEED_DATA if not os.path.isfile(os.path.join(paths.DATA, f))]
    if missing:
        print(f'Не знайдено {", ".join(missing)} у {paths.DATA}\nВкажіть каталог data/ пакета даних: --data ШЛЯХ або змінна MEXC_DATA (docs/dani-ua.md).')
        return 1
    cc = os.environ.get('CC') or 'gcc'
    if shutil.which(cc) is None:
        print(f'Не знайдено компілятор C ({cc}). Встановіть gcc/clang або задайте змінну CC.')
        return 1
    want = None
    if a.only:
        want = {x.zfill(2) for x in a.only}
        bad = want - {s[0] for s in STEPS}
        if bad:
            print('Невідомі кроки:', ', '.join(sorted(bad)))
            return 1
    for d in (paths.WORK, paths.RES, paths.LOGS):
        os.makedirs(d, exist_ok=True)
    if want is None:                                   # повний запуск: прибираємо лише власні проміжні каталоги
        for sub in ('out_q1', 'out_q2', 'out_all', 'out_tmp'):
            shutil.rmtree(os.path.join(paths.WORK, sub), ignore_errors=True)

    env = dict(os.environ, MEXC_DATA=paths.DATA, LAB_WORK=paths.WORK, LAB_RESULTS=paths.RES, LAB_LOGS=paths.LOGS,
               PYTHONIOENCODING='utf-8', PYTHONUTF8='1')
    t_all = time.time()
    for n, script, log, what in STEPS:
        if want is not None and n not in want:
            continue
        print(f'>> {n} {script}  — {what}', flush=True)
        t0 = time.time()
        logpath = os.path.join(paths.LOGS, log)
        with open(logpath, 'w', encoding='utf-8') as fh:
            rc = subprocess.run([sys.executable, os.path.join(paths.LAB, script)], cwd=paths.LAB, env=env, stdout=fh, stderr=subprocess.STDOUT).returncode
        if rc != 0:
            print(f'ПОМИЛКА у {script} (код {rc}), журнал: {logpath}')
            with open(logpath, encoding='utf-8', errors='replace') as fh:
                print(''.join(fh.readlines()[-15:]))
            return 1
        print(f'   готово за {time.time() - t0:.0f} с', flush=True)
    print(f'Готово за {time.time() - t_all:.0f} с. Таблиці: {paths.RES}\nЖурнали: {paths.LOGS}\nЗвірка з еталоном: python scripts/compare_reference.py')
    return 0


if __name__ == '__main__':
    sys.exit(main())
