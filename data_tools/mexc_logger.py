#!/usr/bin/env python3
"""Запис власної історії MEXC: спред, глибина стакана, OI, фандинг і обіг. Публічний API MEXC, ключі НЕ потрібні, торгових дій немає.

Навіщо: MEXC не віддає історію стаканів і OI, тому єдиний спосіб мати їх за ваш період — писати самому. Запустіть на ПК, VPS або Termux
і залиште працювати. Через кілька місяців матимете реальну історію саме MEXC для калібрування проковзування.

Приклади:
  python3 mexc_logger.py --top 60 --interval 60                 # топ-60 монет за обігом, раз на хвилину
  python3 mexc_logger.py --symbols BTC_USDT,ETH_USDT --interval 30
  python3 mexc_logger.py --top 40 --interval 120 --raw-levels 50  # додатково зберігати по 50 рівнів стакана (jsonl.gz)

Результат у папці mexc_log/: book_РРРР-ММ-ДД.csv (по рядку на монету на цикл) і funding_log.csv (нові розрахунки фандингу, раз на добу).
Колонки book_*.csv: ts_ms, symbol, price, spread_pct, bid/ask depth USD у смугах ±0.1/0.25/0.5/1% від mid, oi_usd, funding_rate, turnover24_usd.
Глибина рахується за видимою частиною книги (до 200 рівнів) — для найліквідніших монет смуга ±1% може бути обрізана."""
import argparse, csv, gzip, json, os, sys, time, datetime, urllib.request

API = 'https://contract.mexc.com/api/v1/contract'
BANDS = (0.001, 0.0025, 0.005, 0.01)


def get(path, tries=4):
    for i in range(tries):
        try:
            with urllib.request.urlopen(API + path, timeout=25) as r:
                return json.load(r)
        except Exception:
            time.sleep(1 + 2 * i)
    return None


def book_row(sym, ticker, cs):
    d = get('/depth/%s?limit=200' % sym)
    D = (d or {}).get('data') or {}
    if not D.get('asks') or not D.get('bids'): return None, None
    a = sorted(([float(x[0]), float(x[1])] for x in D['asks']), key=lambda z: z[0]); b = sorted(([float(x[0]), float(x[1])] for x in D['bids']), key=lambda z: -z[0])
    ba, bb = a[0][0], b[0][0]
    if ba <= bb: return None, None
    mid = (ba + bb) / 2; row = [int(D.get('timestamp') or time.time() * 1000), sym, ticker.get('lastPrice'), round(100 * (ba - bb) / mid, 5)]
    for x in BANDS:
        row.append(round(sum(p * v * cs for p, v in b if p >= mid * (1 - x)), 2)); row.append(round(sum(p * v * cs for p, v in a if p <= mid * (1 + x)), 2))
    row += [round(float(ticker.get('holdVol') or 0) * cs * float(ticker.get('lastPrice') or 0), 2), ticker.get('fundingRate'), ticker.get('amount24')]
    return row, D


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--symbols', default='', help='список через кому, напр. BTC_USDT,ETH_USDT')
    ap.add_argument('--top', type=int, default=60, help='якщо symbols не задано: N монет з найбільшим обігом за 24 год')
    ap.add_argument('--min-turnover', type=float, default=2e6, help='мінімальний обіг за 24 год, USD (для --top)')
    ap.add_argument('--interval', type=int, default=60, help='період циклу, секунд (мінімум 15)')
    ap.add_argument('--outdir', default='mexc_log')
    ap.add_argument('--raw-levels', type=int, default=0, help='зберігати сирі N рівнів стакана у raw_РРРР-ММ-ДД.jsonl.gz')
    ap.add_argument('--cycles', type=int, default=0, help='зупинитись після N циклів (0 = безкінечно)')
    args = ap.parse_args()
    os.makedirs(args.outdir, exist_ok=True)
    cons = {c['symbol']: c for c in (get('/detail') or {}).get('data', [])}
    if not cons: sys.exit('Не вдалося отримати список контрактів MEXC (мережа?).')
    fixed = [s.strip() for s in args.symbols.split(',') if s.strip()]
    hdr = ['ts_ms', 'symbol', 'price', 'spread_pct'] + [h for x in BANDS for h in ('bid_%g_usd' % (x * 100), 'ask_%g_usd' % (x * 100))] + ['oi_usd', 'funding_rate', 'turnover24_usd']
    seen_f = set(); last_f_day = None; cycle = 0
    ff = os.path.join(args.outdir, 'funding_log.csv')
    if os.path.exists(ff):
        for r in csv.reader(open(ff)): seen_f.add((r[0], r[1]))
    while True:
        t0 = time.time(); tk = {x['symbol']: x for x in (get('/ticker') or {}).get('data', []) if x.get('symbol') in cons}
        if not tk: time.sleep(5); continue
        syms = fixed or [s for s, x in sorted(tk.items(), key=lambda kv: -float(kv[1].get('amount24') or 0)) if float(x.get('amount24') or 0) >= args.min_turnover and cons[s].get('state') == 0][:args.top]
        day = datetime.datetime.now(datetime.timezone.utc).strftime('%Y-%m-%d'); path = os.path.join(args.outdir, 'book_%s.csv' % day); new = not os.path.exists(path)
        raw = gzip.open(os.path.join(args.outdir, 'raw_%s.jsonl.gz' % day), 'at') if args.raw_levels else None
        n = 0
        with open(path, 'a', newline='') as fo:
            w = csv.writer(fo)
            if new: w.writerow(hdr)
            for s in syms:
                row, D = book_row(s, tk[s], float(cons[s]['contractSize']))
                if row: w.writerow(row); n += 1
                if row and raw: raw.write(json.dumps({'s': s, 'ts': row[0], 'a': D['asks'][:args.raw_levels], 'b': D['bids'][:args.raw_levels]}, separators=(',', ':')) + '\n')
                time.sleep(0.1)
        if raw: raw.close()
        if day != last_f_day:                                   # раз на добу — нові розрахунки фандингу
            with open(ff, 'a', newline='') as fo:
                w = csv.writer(fo)
                for s in syms:
                    d = ((get('/funding_rate/history?symbol=%s&page_num=1&page_size=100' % s) or {}).get('data') or {}).get('resultList') or []
                    for x in d:
                        k = (s, str(x['settleTime']))
                        if k not in seen_f: seen_f.add(k); w.writerow([s, x['settleTime'], x['fundingRate'], x.get('collectCycle')])
                    time.sleep(0.1)
            last_f_day = day
        cycle += 1
        print('%s цикл %d: записано %d монет за %.1f с' % (datetime.datetime.now().strftime('%H:%M:%S'), cycle, n, time.time() - t0), flush=True)
        if args.cycles and cycle >= args.cycles: break
        time.sleep(max(1.0, max(15, args.interval) - (time.time() - t0)))


if __name__ == '__main__':
    try:
        main()
    except KeyboardInterrupt:
        print('Зупинено.')
