#!/usr/bin/env python3
"""Порівнює результати повторного запуску (logs_rerun/, results_rerun/) з еталонними журналами й таблицями звіту (logs/, results/).

    python scripts/compare_reference.py            # усе
    python scripts/compare_reference.py --tol 1e-9 # допуск для чисел у CSV (журнали порівнюються текстом, рядок за рядком)

Код виходу 0 — усе збіглося; 1 — є розбіжності (перші з них показано).
Маленькі відмінності в останніх знаках на іншому процесорі чи іншій версії numpy/pandas можливі; якщо журнал відрізняється,
дивіться, чи змінилося число у висновку (ΣR, avgR, maxDD), а не лише хвіст десяткових знаків."""
import argparse
import glob
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, f'{ROOT}/lab')
import paths  # noqa: E402


def read_lines(path):
    with open(path, encoding='utf-8', errors='replace') as fh:
        return [ln.rstrip() for ln in fh.read().splitlines()]


def compare_logs(ref_dir, new_dir, show):
    ok = bad = 0
    for ref in sorted(glob.glob(os.path.join(ref_dir, '*.txt'))):
        name = os.path.basename(ref)
        new = os.path.join(new_dir, name)
        if not os.path.exists(new):
            print(f'  немає  {name}')
            bad += 1
            continue
        a, b = read_lines(ref), read_lines(new)
        if a == b:
            print(f'  збіг   {name} ({len(a)} рядків)')
            ok += 1
            continue
        diffs = [(i + 1, x, y) for i, (x, y) in enumerate(zip(a, b)) if x != y]
        print(f'  ВІДМІННІСТЬ {name}: рядків {len(a)} vs {len(b)}, різних рядків {len(diffs)}')
        for i, x, y in diffs[:show]:
            print(f'      рядок {i}\n        еталон: {x[:200]}\n        запуск: {y[:200]}')
        bad += 1
    return ok, bad


def compare_csv(ref_dir, new_dir, tol, show):
    import numpy as np
    import pandas as pd
    ok = bad = 0
    for ref in sorted(glob.glob(os.path.join(ref_dir, '*.csv'))):        # лише верхній рівень: old_lab/ — довідкові журнали старої лабораторії
        name = os.path.basename(ref)
        new = os.path.join(new_dir, name)
        if not os.path.exists(new):
            print(f'  немає  {name}')
            bad += 1
            continue
        a, b = pd.read_csv(ref), pd.read_csv(new)
        problems = []
        if list(a.columns) != list(b.columns):
            problems.append(f'колонки: {list(a.columns)} vs {list(b.columns)}')
        elif len(a) != len(b):
            problems.append(f'рядків {len(a)} vs {len(b)}')
        else:
            for c in a.columns:
                x, y = a[c], b[c]
                if pd.api.types.is_numeric_dtype(x) and pd.api.types.is_numeric_dtype(y):
                    xv, yv = x.to_numpy(float), y.to_numpy(float)
                    same = np.isclose(xv, yv, rtol=tol, atol=tol, equal_nan=True)
                    if not same.all():
                        i = int(np.flatnonzero(~same)[0])
                        problems.append(f'{c}: {int((~same).sum())} відмінностей, перша в рядку {i + 2}: {xv[i]!r} vs {yv[i]!r}')
                elif not x.astype(str).equals(y.astype(str)):
                    i = int(np.flatnonzero(x.astype(str).to_numpy() != y.astype(str).to_numpy())[0])
                    problems.append(f'{c}: перша відмінність у рядку {i + 2}: {x.iloc[i]!r} vs {y.iloc[i]!r}')
        if problems:
            print(f'  ВІДМІННІСТЬ {name}')
            for p in problems[:show]:
                print('      ' + p)
            bad += 1
        else:
            print(f'  збіг   {name} ({len(a)} рядків)')
            ok += 1
    return ok, bad


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--tol', type=float, default=1e-9, help='відносний і абсолютний допуск для чисел у CSV (за замовчуванням 1e-9)')
    ap.add_argument('--show', type=int, default=3, help='скільки перших відмінностей показувати для кожного файлу')
    a = ap.parse_args()
    for d in (paths.LOGS, paths.RES):
        if not os.path.isdir(d):
            print(f'Немає каталогу {d}: спершу запустіть  python scripts/reproduce.py')
            return 1
    print('Журнали (logs/ ↔ logs_rerun/):')
    lo, lb = compare_logs(paths.REFERENCE_LOGS, paths.LOGS, a.show)
    print('Таблиці (results/ ↔ results_rerun/):')
    co, cb = compare_csv(paths.REFERENCE_RESULTS, paths.RES, a.tol, a.show)
    print(f'Підсумок: журналів збіглося {lo}, відрізняється {lb}; таблиць збіглося {co}, відрізняється {cb}')
    return 0 if (lb == 0 and cb == 0) else 1


if __name__ == '__main__':
    sys.exit(main())
