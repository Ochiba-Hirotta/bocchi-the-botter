"""Pine Script v5 準拠の指標群（S2-6 工程1 §3 の凍結仕様の実装）.

翻訳対象は ``Machine Learning: kNN-based Strategy``（096, © capissimo, MPL 2.0）.
本モジュールは原著が使う ``ta.rsi`` / ``ta.cci`` / ``ta.roc`` / ``ta.highest`` /
``ta.lowest`` と、その上に載る ``minimax`` を Pine の定義どおりに実装する.
``ta.ema`` は原著に存在せず、S2-6 の自作リボン用に同じ慣行で追加したものである.

仕様正本:
    ``project/research/S2-6_工程1_データ契約継承と指標実装契約.md`` §3
    ``project/plans/S2-6_kNN_翻訳と検証設計.md`` C3

規律:
    - warmup 未達は ``NaN``. 0 埋め・前方埋めをしない
    - 0 除算の扱いは工程1 §3.7 の凍結表に従う（当方の規則であり、
      TradingView の表示挙動の再現ではない）
    - 指標はバー添字上で計算する. 暦時間の穴埋めをしない
"""
from __future__ import annotations

import numpy as np

__all__ = [
    "PineIndicatorError",
    "cci",
    "ema",
    "highest",
    "lowest",
    "minimax",
    "pine_atr",
    "rma",
    "roc",
    "rsi",
    "sma",
]


class PineIndicatorError(ValueError):
    """Pine 準拠指標の入力が仕様を満たさない."""


def _as_float_array(values: np.ndarray | list[float]) -> np.ndarray:
    array = np.asarray(values, dtype=np.float64)
    if array.ndim != 1:
        raise PineIndicatorError("入力は1次元系列である必要があります")
    return array


def _check_period(period: int, *, minimum: int = 1) -> int:
    period = int(period)
    if period < minimum:
        raise PineIndicatorError(
            f"period は {minimum} 以上の整数が必要です: period={period}"
        )
    return period


def _first_valid(array: np.ndarray) -> int:
    """先頭の NaN 区間を飛ばし、最初の有効添字を返す.

    内部（有効値の開始以降）に NaN が現れる入力は拒否する. S2-6 では
    complete M15 を昇順に並べた連続列だけを渡すため、内部 NaN は
    契約違反である.
    """
    valid = ~np.isnan(array)
    if not valid.any():
        return len(array)
    start = int(np.argmax(valid))
    if not valid[start:].all():
        raise PineIndicatorError("系列の内部に NaN があります（契約違反）")
    return start


def sma(values: np.ndarray | list[float], period: int) -> np.ndarray:
    """単純移動平均. 先頭 ``period - 1`` 個は NaN.

    数式:
        sma[i] = mean(x[i-period+1 .. i])
    """
    array = _as_float_array(values)
    period = _check_period(period)
    out = np.full(array.shape, np.nan, dtype=np.float64)
    start = _first_valid(array)
    usable = len(array) - start
    if usable < period:
        return out
    window = np.lib.stride_tricks.sliding_window_view(array[start:], period)
    out[start + period - 1 :] = window.mean(axis=1)
    return out


def rma(values: np.ndarray | list[float], period: int) -> np.ndarray:
    """Wilder 平滑（Pine の ``ta.rma``）.

    数式:
        rma[s+period-1] = mean(x[s .. s+period-1])          （seed = SMA）
        rma[i]          = ((period-1) * rma[i-1] + x[i]) / period

    ``s`` は先頭の NaN を飛ばした最初の有効添字. RSI の u/d のように
    先頭が NaN の系列では、seed 位置がその分だけ後ろへずれる.
    """
    array = _as_float_array(values)
    period = _check_period(period)
    out = np.full(array.shape, np.nan, dtype=np.float64)
    start = _first_valid(array)
    seed_index = start + period - 1
    if seed_index >= len(array):
        return out
    out[seed_index] = array[start : seed_index + 1].mean()
    coefficient = period - 1
    for index in range(seed_index + 1, len(array)):
        out[index] = (coefficient * out[index - 1] + array[index]) / period
    return out


def ema(values: np.ndarray | list[float], period: int) -> np.ndarray:
    """指数移動平均（Pine の ``ta.ema``）. **原著に存在しない自作リボン用**.

    数式:
        alpha = 2 / (period + 1)
        ema[s+period-1] = mean(x[s .. s+period-1])          （seed = SMA）
        ema[i]          = alpha * x[i] + (1 - alpha) * ema[i-1]
    """
    array = _as_float_array(values)
    period = _check_period(period)
    out = np.full(array.shape, np.nan, dtype=np.float64)
    start = _first_valid(array)
    seed_index = start + period - 1
    if seed_index >= len(array):
        return out
    out[seed_index] = array[start : seed_index + 1].mean()
    alpha = 2.0 / (period + 1.0)
    for index in range(seed_index + 1, len(array)):
        out[index] = alpha * array[index] + (1.0 - alpha) * out[index - 1]
    return out


def highest(values: np.ndarray | list[float], period: int) -> np.ndarray:
    """直近 ``period`` 本（**当該バーを含む**）の最大値."""
    array = _as_float_array(values)
    period = _check_period(period)
    out = np.full(array.shape, np.nan, dtype=np.float64)
    start = _first_valid(array)
    if len(array) - start < period:
        return out
    window = np.lib.stride_tricks.sliding_window_view(array[start:], period)
    out[start + period - 1 :] = window.max(axis=1)
    return out


def lowest(values: np.ndarray | list[float], period: int) -> np.ndarray:
    """直近 ``period`` 本（**当該バーを含む**）の最小値."""
    array = _as_float_array(values)
    period = _check_period(period)
    out = np.full(array.shape, np.nan, dtype=np.float64)
    start = _first_valid(array)
    if len(array) - start < period:
        return out
    window = np.lib.stride_tricks.sliding_window_view(array[start:], period)
    out[start + period - 1 :] = window.min(axis=1)
    return out


def rsi(values: np.ndarray | list[float], period: int) -> np.ndarray:
    """rma 基底の RSI（Pine の ``ta.rsi``）.

    数式:
        u[i] = max(x[i] - x[i-1], 0),  d[i] = max(x[i-1] - x[i], 0)   （u[0]=d[0]=NaN）
        rs   = rma(u, period) / rma(d, period)
        rsi  = 100 - 100 / (1 + rs)

    境界（工程1 §3.7）:
        rma(d) == 0 かつ rma(u) > 0  -> 100
        rma(u) == 0 かつ rma(d) == 0 -> NaN

    単純移動平均や EMA で代用しない. ここを取り違えると特徴量が変わり、
    シグナル列が全部変わる.
    """
    array = _as_float_array(values)
    period = _check_period(period)
    delta = np.full(array.shape, np.nan, dtype=np.float64)
    delta[1:] = np.diff(array)
    gain = np.where(np.isnan(delta), np.nan, np.maximum(delta, 0.0))
    loss = np.where(np.isnan(delta), np.nan, np.maximum(-delta, 0.0))

    average_gain = rma(gain, period)
    average_loss = rma(loss, period)

    out = np.full(array.shape, np.nan, dtype=np.float64)
    defined = ~np.isnan(average_gain) & ~np.isnan(average_loss)
    both_zero = defined & (average_gain == 0.0) & (average_loss == 0.0)
    saturated = defined & (average_loss == 0.0) & (average_gain > 0.0)
    regular = defined & ~both_zero & ~saturated

    out[saturated] = 100.0
    relative = average_gain[regular] / average_loss[regular]
    out[regular] = 100.0 - 100.0 / (1.0 + relative)
    return out


def cci(values: np.ndarray | list[float], period: int) -> np.ndarray:
    """平均絶対偏差基底の CCI（Pine の ``ta.cci``）.

    数式:
        ma  = sma(x, period)
        dev = mean(|x[i-j] - ma[i]|, j = 0 .. period-1)   ← 基準は当該バーの ma
        cci = (x - ma) / (0.015 * dev)

    境界（工程1 §3.7）:
        dev == 0 -> NaN

    標準偏差ではなく**平均絶対偏差**であること、偏差の基準が当該バーの
    SMA であることを固定する.
    """
    array = _as_float_array(values)
    period = _check_period(period)
    out = np.full(array.shape, np.nan, dtype=np.float64)
    start = _first_valid(array)
    if len(array) - start < period:
        return out

    moving_average = sma(array, period)
    window = np.lib.stride_tricks.sliding_window_view(array[start:], period)
    centres = moving_average[start + period - 1 :][:, None]
    deviation = np.abs(window - centres).mean(axis=1)

    tail = slice(start + period - 1, None)
    numerator = array[tail] - moving_average[tail]
    with np.errstate(divide="ignore", invalid="ignore"):
        result = numerator / (0.015 * deviation)
    result[deviation == 0.0] = np.nan
    out[tail] = result
    return out


def roc(values: np.ndarray | list[float], period: int) -> np.ndarray:
    """百分率の変化率（Pine の ``ta.roc``）.

    数式:
        roc[i] = 100 * (x[i] - x[i-period]) / x[i-period]

    境界（工程1 §3.7）:
        x[i-period] == 0 -> NaN（FX 価格では発生しない）
    """
    array = _as_float_array(values)
    period = _check_period(period)
    _first_valid(array)  # 内部 NaN の契約違反を弾く
    out = np.full(array.shape, np.nan, dtype=np.float64)
    if len(array) <= period:
        return out
    previous = array[:-period]
    current = array[period:]
    with np.errstate(divide="ignore", invalid="ignore"):
        result = 100.0 * (current - previous) / previous
    out[period:] = np.where(previous == 0.0, np.nan, result)
    return out


def minimax(
    values: np.ndarray | list[float],
    period: int,
    lower: float,
    upper: float,
) -> np.ndarray:
    """原著 line 69-71 の ``minimax``. 期間内 min/max の線形写像.

    数式:
        hi = highest(x, period), lo = lowest(x, period)      （当該バーを含む）
        minimax = (upper - lower) * (x - lo) / (hi - lo) + lower

    境界（工程1 §3.7）:
        hi == lo -> NaN

    原著の呼び出しは ``minimax(volume, period, 0, 99)`` なので値域は [0, 99].
    """
    array = _as_float_array(values)
    period = _check_period(period)
    high = highest(array, period)
    low = lowest(array, period)
    span = high - low
    with np.errstate(divide="ignore", invalid="ignore"):
        out = (upper - lower) * (array - low) / span + lower
    out = np.where(span == 0.0, np.nan, out)
    return np.asarray(out, dtype=np.float64)


def pine_atr(
    high: np.ndarray | list[float],
    low: np.ndarray | list[float],
    close: np.ndarray | list[float],
    period: int = 14,
) -> np.ndarray:
    """Pine の ``ta.atr``. 既存 ``wilder_atr`` をそのまま使う.

    ``ta.atr(p) = ta.rma(ta.tr(true), p)`` であり、TR 定義・seed・漸化式は
    ``indicators/atr.py`` と一致することを工程1 §3.5 で確認済み. 本関数は
    Pine 名での参照を可能にするだけの薄い別名であり、計算は再実装しない.
    """
    from .atr import wilder_atr

    return wilder_atr(high, low, close, period)
