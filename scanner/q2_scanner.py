#!/usr/bin/env python3
"""Сканер сигналів Q2* (довгий пробій 4H на найліквідніших монетах) для РУЧНОЇ торгівлі.
Лише публічні дані MEXC (contract API), ключі НЕ потрібні, жодних ордерів скрипт не надсилає.

Правила (ті самі, що в тесті; усі умови перевіряються на ЗАКРИТІЙ 4H-свічці):
  монета входить у топ-10 за 30-денним середнім добовим оборотом (відомим на початок доби);
  close(4H) > max(high) попередніх 42 4H-свічок;  close(4H) > EMA50(4H);
  z-оцінка обігу 4H-свічки ≥ 1.0 (базис — середнє/σ попередніх 42 свічок);
  обіг за 24 год ≥ $2 млн;  BTC НЕ в «ведмежому» режимі (1H: close < EMA200 і < EMA50 із «вікном» 209 свічок, як у застосунку).
Вхід: ринковий, одразу після закриття 4H-свічки (відкриття наступної 1H).
Початковий стоп: ціна_входу×0.9992×(1 − d), d = clip(1.45×ATR14(4H)/close, 1.3%, 3.6%).
Супровід (раз на годину, після закриття 1H-свічки): новий_стоп = close − 2.6×ATR14(1H, проста середня TR, не менше 0.4% ціни);
  стоп лише підтягується вгору (змінювати, якщо новий вищий за поточний щонайменше на 0.05%).
Вихід за часом: на закритті 1H-свічки через 240 годин після входу (≈241 год після відкриття свічки входу).

Запуск:
  python3 q2_scanner.py                       # сигнали на останній закритій 4H-свічці
  python3 q2_scanner.py --risk-usd 10         # + розмір позиції для ризику 10 USDT на угоду
  python3 q2_scanner.py --manage SOL_USDT 2026-12-19T08:00:00 142.35 137.9
                                              # монета, час відкриття свічки входу (UTC), ціна входу, початковий стоп -> поточний трейлінг-стоп
Скрипт дописує кожен сигнал у q2_signals_log.csv (для форвард-тесту на папері). Це не фінансова порада."""
import sys, os, json, time, math, argparse, csv, datetime, urllib.request
import numpy as np

API = 'https://contract.mexc.com/api/v1/contract'
K_TOP, N_DON, VZMIN, MINT = 10, 42, 1.0, 2e6
W1 = 209
UNIVERSE = set('''1INCH AAVE ACH ADA AEVO AGLD AIXBT AKT ALGO ALICE ALPHA ANKR APE API3 APT ARB ARKM ARK ARPA AR ASR ASTER ASTR ATA ATOM AVAX AXS BAND BARD BAR BASED BAT BCH BEL BIGTIME BLESS BLUR BNB BNT BOME BRETT BR BSW BTC BTW C98 CAKE CELO CELR CFG CFX CHR CHZ CITY CKB CLO COMP COTI CRO CRV CTSI CVC CVX CYBER DENT DODO DOGE DOT DUSK DYDX DYM EDEN EDGE EDU EGLD EIGEN ENA ENJ ENS EOS ETC ETHFI ETH EVAA FARTCOIN FET FF FIGHT FILECOIN FIS FLOKI FLOW FRAX GALA GHST GMT GMX GRASS GRT GTC HBAR HNT HOOK HOT HYPE ICNT ICP ID IMX INIT INJ IOST IOTA IOTX IO JASMY JELLYJELLY JOE JTO JUP KAS KAVA KNC KSM LDO LINK LIT LPT LQTY LSK LTC LUNC MAGIC MANA MANTA MASK MAV MEW MINA MOVR MTL MUBARAK NEAR NEO NKN NMR NOT OGN OG OMG ONDO ONE ONT OP ORDI O PENDLE PEOPLE PEPE PHB PIEVERSE PI POLYX PONS POPCAT POWER PUMPFUN PYTH QNT QTUM RARE RAY RDNT RENDER RIVER RLC ROSE RSR RUNE RVN SAND SC SEI SFP SHIB SKL SKY SLP SNX SOL SPELL SPX SSV STEEM STRK STX SUI SUN SUPER SUSHI SXP SYS S TAO THETA TIA TLM TRB TRUMPOFFICIAL TRU TRX TURBO TWT UMA UNI USELESS USTC VET VIRTUAL VTHO VVV WIF WLD WLFI WOO W XCH XLM XPL XRP XTZ XVG XVS YFI YGG ZEC ZEN ZIL ZKSYNC ZRO ZRX'''.split())   # 241 монета тестового набору (ранжування топ-10 — лише серед них)
STABLE = {'USDC_USDT', 'USD1_USDT', 'USDE_USDT', 'USDGO_USDT', 'FDUSD_USDT', 'TUSD_USDT', 'DAI_USDT', 'USDD_USDT', 'USDP_USDT', 'PAXG_USDT'}


# ------------------------------------------------------------------ індикатори (чистий numpy)
def ema_global(c, k):
    e = np.empty(len(c)); e[0] = c[0]
    for i in range(1, len(c)): e[i] = k * c[i] + (1 - k) * e[i - 1]
    return e


def ema_win(c, period, L):
    """EMA, засіяна першим закриттям вікна довжиною L (як calcEma у застосунку)"""
    k = 2.0 / (period + 1.0); E = ema_global(c, k)
    idx = np.arange(len(c)); s = np.maximum(0, idx - (L - 1)); w = (1.0 - k) ** (idx - s)
    return E - w * (E[s] - c[s])


def wilder(x, n=14):
    a = 1.0 / n; y = np.empty(len(x)); y[0] = x[0]
    for i in range(1, len(x)): y[i] = a * x[i] + (1 - a) * y[i - 1]
    return y


def atr_wilder(h, l, c, n=14):
    pc = np.r_[c[0], c[:-1]]
    return wilder(np.maximum(h - l, np.maximum(np.abs(h - pc), np.abs(l - pc))), n)


def roll(x, n, fn):
    out = np.full(len(x), np.nan)
    if len(x) >= n:
        w = np.lib.stride_tricks.sliding_window_view(x, n)
        out[n - 1:] = fn(w, axis=1)
    return out


def shift1(x):
    y = np.full(len(x), np.nan); y[1:] = x[:-1]; return y


def btc_regime(c):
    """bull/bear для кожної 1H-свічки BTC (відомі на її закритті)"""
    e50 = ema_win(c, 50, W1); e200 = ema_win(c, 200, W1)
    return (c > e200) & (c > e50), (c < e200) & (c < e50)


def agg4(t, o, h, l, c, amt):
    g = t // 14400
    chg = np.flatnonzero(np.diff(g)) + 1
    st = np.r_[0, chg]; en = np.r_[chg, len(t)] - 1
    ok = ((en - st + 1) == 4) & ((t[en] - t[st]) == 3 * 3600)
    return dict(t=t[st][ok], o=o[st][ok], h=np.maximum.reduceat(h, st)[ok], l=np.minimum.reduceat(l, st)[ok], c=c[en][ok],
                tv=np.add.reduceat(amt, st)[ok], end=en[ok])


def signals_coin(t, o, h, l, c, amt, N=N_DON, vzmin=VZMIN):
    """масив булевих сигналів по 4H-свічках монети + допоміжні поля"""
    r = agg4(t, o, h, l, c, amt)
    c4, h4, l4, tv = r['c'], r['h'], r['l'], r['tv']
    atr = atr_wilder(h4, l4, c4, 14); e50 = ema_global(c4, 2.0 / 51)
    hiN = shift1(roll(h4, N, np.max))
    bm = shift1(roll(tv, 42, np.mean)); bs = shift1(roll(tv, 42, np.std))
    vz = (tv - bm) / np.maximum(bs, 1e-9)
    sig = (c4 > hiN) & (c4 > e50) & (vz >= vzmin) & ~np.isnan(hiN)
    sig[:210] = False
    dist = np.clip(1.45 * atr / c4, 0.013, 0.036)
    r.update(sig=sig, dist=dist, vz=vz, atr4=atr)
    return r


def turn24_series(t, amt):
    """24-год обіг на кожній 1H-свічці (години без даних = 0), як у тесті"""
    idx = ((t - t[0]) // 3600).astype(np.int64)
    dense = np.zeros(idx[-1] + 1); dense[idx] = amt
    cs = np.concatenate([[0.0], np.cumsum(dense)])
    return cs[idx + 1] - cs[np.maximum(idx - 23, 0)]


def daily_turnover(t, amt, day0, nd):
    d = (t // 86400 - day0).astype(np.int64)
    ok = (d >= 0) & (d < nd)
    return np.bincount(d[ok], weights=amt[ok], minlength=nd)


def r30_matrix(tvd):
    """tvd: [монети, доби]; 30-денне середнє (мін. 20 діб), зсунуте на добу: відоме на початок доби"""
    ns, nd = tvd.shape
    cs = np.concatenate([np.zeros((ns, 1)), np.cumsum(tvd, axis=1)], axis=1)
    out = np.zeros((ns, nd))
    for d in range(nd - 1):                                  # значення за добу d стає відомим на початок доби d+1
        lo = max(d - 29, 0); n = d + 1 - lo
        if d + 1 >= 20: out[:, d + 1] = (cs[:, d + 1] - cs[:, lo]) / min(30, d + 1)
    return out


# ------------------------------------------------------------------ мережа (публічний API)
def _get(path, tries=5):
    for i in range(tries):
        try:
            with urllib.request.urlopen(API + path, timeout=25) as r:
                return json.load(r)
        except Exception:
            time.sleep(1 + 2 * i)
    return None


def klines(sym, start, end):
    """1H-свічки [start, end) у секундах: t, o, h, l, c, amount(USD)"""
    rows = {}; cur = start
    while cur < end:
        nxt = min(cur + 1900 * 3600, end)
        d = _get('/kline/%s?interval=Min60&start=%d&end=%d' % (sym, cur, nxt))
        D = ((d or {}).get('data')) or {}
        for i, tt in enumerate(D.get('time') or []):
            rows[int(tt)] = (float(D['open'][i]), float(D['high'][i]), float(D['low'][i]), float(D['close'][i]), float((D.get('amount') or [0] * 10 ** 6)[i]))
        cur = nxt
    ks = sorted(rows)
    a = np.array([rows[k] for k in ks], dtype=np.float64).reshape(-1, 5)
    return np.array(ks, dtype=np.int64), a[:, 0], a[:, 1], a[:, 2], a[:, 3], a[:, 4]


def closed_only(arrs, now):
    t = arrs[0]; m = t + 3600 <= now
    return tuple(x[m] for x in arrs)


# ------------------------------------------------------------------ сканування
def scan_live(risk_usd=0.0, days=70, log='q2_signals_log.csv'):
    now = int(time.time()); day0 = now // 86400 - days - 1
    tk = (_get('/ticker') or {}).get('data') or []
    det = (_get('/detail') or {}).get('data') or []
    bad = {x['symbol'] for x in det if 'mc-trade-zone-tradfi' in (x.get('conceptPlate') or [])} | STABLE   # акції/метали/індекси та стейблкоїни не входили в дослідження
    cand = sorted([x for x in tk if str(x.get('symbol', '')).endswith('_USDT') and x['symbol'] not in bad and x['symbol'].replace('_USDT', '') in UNIVERSE], key=lambda x: -float(x.get('amount24') or 0))[:60]
    syms = [x['symbol'] for x in cand]
    if 'BTC_USDT' not in syms: syms.append('BTC_USDT')
    data = {}
    for s in syms:
        a = klines(s, (now // 3600) * 3600 - days * 86400, (now // 3600) * 3600 + 3600)
        a = closed_only(a, now)
        if len(a[0]) > 300: data[s] = a
    if 'BTC_USDT' not in data: sys.exit('Не вдалося отримати свічки BTC (мережа?).')
    nd = (now // 86400) - day0 + 1
    names = list(data)
    tvd = np.vstack([daily_turnover(data[s][0], data[s][5], day0, nd) for s in names])
    R30 = r30_matrix(tvd); today = now // 86400 - day0
    order = np.argsort(-R30[:, today]); top = [names[i] for i in order[:K_TOP] if R30[i, today] > 0]
    bt = data['BTC_USDT']; bull, bear = btc_regime(bt[4])
    print('UTC зараз: %s | BTC режим на закритті останньої години: %s' % (datetime.datetime.fromtimestamp(now, datetime.timezone.utc).strftime('%Y-%m-%d %H:%M'), 'ВЕДМЕЖИЙ (лонги вимкнено)' if bear[-1] else ('бичачий' if bull[-1] else 'нейтральний')))
    print('Топ-10 за 30-денним оборотом:', ', '.join(s.replace('_USDT', '') for s in top))
    found = []
    for s in top:
        t, o, h, l, c, amt = data[s]
        r = signals_coin(t, o, h, l, c, amt)
        if not len(r['t']): continue
        k = len(r['t']) - 1
        last4_end = r['t'][k] + 4 * 3600
        age_h = (now - last4_end) / 3600.0
        if not r['sig'][k]: continue
        if turn24_series(t, amt)[r['end'][k]] < MINT: continue
        if bear[-1]: continue
        d = r['dist'][k]; ref = c[-1]; entry_ref = ref; stop = entry_ref * 0.9992 * (1 - d)
        found.append((s, r['t'][k], age_h, ref, d, stop, r['vz'][k]))
    if not found:
        print('Сигналів Q2* на останній закритій 4H-свічці немає.'); return
    newfile = not os.path.exists(log)
    with open(log, 'a', newline='') as f:
        w = csv.writer(f)
        if newfile: w.writerow(['utc_now', 'symbol', 'bar4h_open_utc', 'age_h', 'ref_price', 'dist', 'stop', 'vz', 'btc_bear'])
        for s, t4, age, ref, d, stop, vz in found:
            iso = datetime.datetime.fromtimestamp(t4, datetime.timezone.utc).strftime('%Y-%m-%dT%H:%M')
            w.writerow([datetime.datetime.fromtimestamp(now, datetime.timezone.utc).strftime('%Y-%m-%dT%H:%M'), s, iso, round(age, 2), ref, round(d, 5), round(stop, 8), round(vz, 2), int(bear[-1])])
            print('\nСИГНАЛ LONG %s | 4H-свічка від %s UTC | z-обігу %.1f | остання ціна %.8g' % (s, iso, vz, ref))
            print('   ринковий вхід після закриття 4H; початковий стоп %.8g (відстань %.2f%%); потім підтягування стопу щогодини: close − 2.6×ATR14(1H)' % (stop, d * 100))
            if age > 1.5: print('   УВАГА: свічка закрилась %.1f год тому — сигнал міг вже відпрацювати; тест входив у перші хвилини після закриття.' % age)
            if risk_usd > 0:
                notional = risk_usd / (d + 0.0012)
                print('   для ризику %.2f USDT: номінал ≈ %.2f USDT (qty ≈ %.6g), комісії й проковзування враховано запасом 0.12%%' % (risk_usd, notional, notional / ref))


def manage(sym, t_entry_iso, entry, stop0):
    now = int(time.time())
    t0 = int(datetime.datetime.fromisoformat(t_entry_iso).replace(tzinfo=datetime.timezone.utc).timestamp())
    t, o, h, l, c, amt = closed_only(klines(sym, t0 - 20 * 3600, (now // 3600) * 3600 + 3600), now)
    q = int(np.searchsorted(t, t0))
    if q >= len(t) or t[q] != t0: sys.exit('Не знайдено свічку входу з таким часом (потрібен час ВІДКРИТТЯ 1H-свічки входу, UTC).')
    eff = stop0; hit = None
    if l[q] <= eff: hit = q
    for j in range(q + 1, len(t)):
        if hit is not None: break
        if l[j] <= eff: hit = j; break
        tr = np.maximum(h[j - 13:j + 1] - l[j - 13:j + 1], np.maximum(np.abs(h[j - 13:j + 1] - c[j - 14:j]), np.abs(l[j - 13:j + 1] - c[j - 14:j])))
        atr = max(tr.mean(), c[j] * 0.004); cand = c[j] - 2.6 * atr
        if (c[j] - cand >= 0.35 * atr) and cand > eff * 1.0005: eff = cand
    if hit is not None:
        print('%s: за історією стоп %.8g вже був би зачеплений на свічці від %s UTC — позицію варто вважати закритою.' % (sym, eff, datetime.datetime.fromtimestamp(int(t[hit]), datetime.timezone.utc).strftime('%Y-%m-%d %H:%M')))
        return
    exit_t = t0 + 241 * 3600
    print('%s: поточний стоп-трейлінг %.8g (початковий %.8g, вхід %.8g); ціна закриття останньої години %.8g' % (sym, eff, stop0, entry, c[-1]))
    print('Вихід за часом: на закритті 1H-свічки близько %s UTC, якщо стоп не спрацює раніше.' % datetime.datetime.fromtimestamp(exit_t, datetime.timezone.utc).strftime('%Y-%m-%d %H:%M'))


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--risk-usd', type=float, default=0.0)
    ap.add_argument('--manage', nargs=4, metavar=('SYM', 'UTC_TIME', 'ENTRY', 'STOP'))
    a = ap.parse_args()
    if a.manage: manage(a.manage[0], a.manage[1], float(a.manage[2]), float(a.manage[3]))
    else: scan_live(a.risk_usd)
