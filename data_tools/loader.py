"""Приклади читання даних архіву. Потрібно: pip install pandas pyarrow
Усі часові мітки — UTC. У таблицях Parquet колонка t = секунди epoch (початок години/доби/розрахунку).

    import loader as L
    c = L.candles('WIF_USDT')                 # 1H-свічки MEXC (індекс — час UTC)
    c4 = L.candles('WIF_USDT', tf='4h')       # те саме, агреговано в 4H (межі 00/04/08… UTC)
    f = L.funding_daily('WIF_USDT')           # денна сума ставок фандингу: MEXC (факт) а до неї — Binance (проксі)
    o = L.oi('WIF_USDT')                      # OI і позиціонування Binance, 1 год
    d = L.depth('WIF_USDT')                   # глибина стакана Binance, 1 год (щодня для топ-20, інакше раз на тиждень)
    b = L.book_now()                          # реальний стакан MEXC зараз: спред, глибина, проковзування за розміром ордера

УВАГА щодо «заглядання в майбутнє»: значення OI/глибини за годину H — це останній (OI) або медіанний (глибина) зріз усередині [H, H+1 год).
Для сигналу, що відкриває угоду на початку години H+1, користуйтеся рядком години H (тобто зсуньте на 1 годину)."""
import os
import pandas as pd

DATA = os.environ.get('MEXC_DATA') or os.path.join(os.path.dirname(os.path.abspath(__file__)), 'data')   # каталог data/ пакета даних
_AGG = {'open': 'first', 'high': 'max', 'low': 'min', 'close': 'last', 'vol_contracts': 'sum', 'turnover_usd': 'sum'}


def _read(name, symbol=None, **kw):
    f = [('symbol', '==', symbol)] if symbol else None
    return pd.read_parquet(os.path.join(DATA, name + '.parquet'), filters=f, **kw)


def _idx(df, col='t'):
    df = df.copy(); df['time'] = pd.to_datetime(df[col], unit='s', utc=True); return df.set_index('time').sort_index()


def candles(symbol=None, tf='1h'):
    df = _idx(_read('candles_1h', symbol))
    if tf.lower() == '1h': return df
    out = []
    for s, g in df.groupby('symbol', observed=True):
        a = g.resample(tf, origin='epoch', label='left', closed='left').agg(_AGG).dropna(subset=['close']); a['symbol'] = s; out.append(a)
    return pd.concat(out)


def funding_daily(symbol):
    """Рядки за добу: mexc_sum, binance_sum, і готова колонка best = MEXC, якщо є, інакше Binance (проксі) + source."""
    df = _idx(_read('funding_daily', symbol))
    df['best'] = df['mexc_sum'].where(df['mexc_sum'].notna(), df['binance_sum']); df['source'] = df['mexc_sum'].notna().map({True: 'mexc', False: 'binance_proxy'})
    return df


def funding_mexc(symbol=None): return _idx(_read('funding_mexc', symbol))
def funding_binance(symbol=None): return _idx(_read('funding_binance', symbol))
def oi(symbol=None): return _idx(_read('oi_hourly', symbol))
def depth(symbol=None): return _idx(_read('depth_hourly', symbol))
def book_now(): return pd.read_csv(os.path.join(DATA, 'mexc_book_now.csv'))
def symbols(): return pd.read_csv(os.path.join(DATA, 'symbols.csv'))


def hours_to_day_cost(rate_per_settle, cycle_h):
    """Допоміжне: ставка за розрахунок -> за добу (для порівняння монет з різним циклом 8/4/1 год)."""
    return rate_per_settle * 24.0 / cycle_h
