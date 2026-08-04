# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.
#
# SPDX-License-Identifier: MPL-2.0
#
# This file is a translation and adaptation of:
#   "Machine Learning: kNN-based Strategy" (096-ML-kNN-based-Strategy-(s).pine)
#   Copyright (c) capissimo — licensed under MPL-2.0
#   https://github.com/capissimo/Pinescript-Laboratory
# The kNN core below is derived from that work; the strategy layer that follows
# is original to this repository. The whole file is offered under MPL-2.0 so the
# derived portion carries its licence conservatively.

"""S2-6 — kNN中核の翻訳（原著 096-ML-kNN-based-Strategy）.

翻訳対象:
    ``Machine Learning: kNN-based Strategy``（096, © capissimo, MPL 2.0）
    `project/research/S2-6_原著/096-ML-kNN-based-Strategy-(s).pine`
    SHA-256 ``4fb53d0ed69388d87b09864a476e13c236038306a6ce066d98355e63ea5a462a``

本モジュールは**原著の翻訳・改変物**であり、原著そのものではない。Pineコードの
再配布ではなくPython移植である。

仕様正本:
    ``project/plans/S2-6_kNN_翻訳と検証設計.md``（凍結版）§2, §4, §5

翻訳上、取り違えやすい点（工程1 §4）:
    - ラベルは**直前の足間の変化の符号を反転した値**（上昇→SELL、下降→BUY）
    - ``predictions`` は**足を越えて持続する**（原著の ``var`` 配列）。
      したがって prediction は「その足の近傍k個の合計」ではない
    - ``maxdist`` は足ごとに ``-999.0`` へ再初期化される
    - 訓練配列は中核ループより**前に**当該足をpushする（自己距離0を含む）
    - NaN距離は running-max を更新せず、pushもされない
"""
from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass
from typing import Literal

import numpy as np

from ..common.backtest.indicators.pine import cci, ema, minimax, roc, rsi

__all__ = [
    "BIAS_PERIOD",
    "BUY",
    "CLEAR",
    "NO_REGIME",
    "RIBBON_ALTERNATE",
    "RIBBON_MAIN",
    "SELL",
    "SELECTION_RUNNING_MAX",
    "SELECTION_TRUE_KNN",
    "TRADE_COLUMNS",
    "KnnConfig",
    "KnnError",
    "KnnResult",
    "Ribbon",
    "StrategyConfig",
    "StrategyResult",
    "build_features",
    "build_labels",
    "build_ribbon",
    "classify_regime",
    "detect_pullback",
    "neighbour_count",
    "run_knn",
    "simulate_knn_strategy",
]

BUY = 1
SELL = -1
CLEAR = 0

SELECTION_RUNNING_MAX = "running_max"
SELECTION_TRUE_KNN = "true_knn"

_MAXDIST_INIT = -999.0
"""原著 line 129 の初期値. 距離は非負なので実データでは常に更新されるが、
NaN距離だけがこの閾値を超えられない（NaN比較は偽）."""


class KnnError(ValueError):
    """kNN中核の入力が凍結仕様を満たさない."""


@dataclass(frozen=True)
class KnnConfig:
    """凍結仕様 §2・§4 の設定. 既定値が主版（A2・A3・A6）."""

    long_window: int = 28
    short_window: int = 14
    base_k: int = 252
    selection: Literal["running_max", "true_knn"] = SELECTION_RUNNING_MAX
    training_window: int | None = None
    """``None`` = 記事窓先頭から累積（主版・A6）. 整数 = 直近N本のローリング（V3・A16）."""

    def __post_init__(self) -> None:
        if self.long_window < 2 or self.short_window < 1:
            raise KnnError("long_window >= 2, short_window >= 1 が必要です")
        if self.base_k < 5:
            raise KnnError("base_k >= 5 が必要です（原著の入力下限）")
        if self.selection not in (SELECTION_RUNNING_MAX, SELECTION_TRUE_KNN):
            raise KnnError(f"未知の selection: {self.selection!r}")
        if self.training_window is not None and self.training_window < 1:
            raise KnnError("training_window は 1 以上が必要です")


@dataclass(frozen=True)
class KnnResult:
    """足ごとの中核出力. すべて入力と同じ長さ."""

    prediction: np.ndarray
    signal: np.ndarray
    changed: np.ndarray
    training_size: np.ndarray
    selected_count: np.ndarray
    distance_percentile: np.ndarray
    """選択された点の距離パーセンタイル順位（A18）. 記録しない場合は空配列."""
    distance_percentile_bar: np.ndarray
    """``distance_percentile`` の各要素が属する足の添字."""


def neighbour_count(base_k: int) -> int:
    """原著 line 51: ``k = math.floor(math.sqrt(BaseK))``. 既定 252 -> 15."""
    return int(math.floor(math.sqrt(int(base_k))))


def build_features(
    close: np.ndarray,
    volume: np.ndarray,
    *,
    long_window: int = 28,
    short_window: int = 14,
) -> tuple[np.ndarray, np.ndarray]:
    """原著 line 84-106 の ``Indicator='All'`` を組み立てる（A3）.

    ``f1`` は長期（既定28）、``f2`` は短期（既定14）の 4指標平均:
    RSI / CCI / ROC / minimax(volume, p, 0, 99).

    **正規化を追加しない.** 原著コメントの「normalized to [0,...,100]」は
    CCI・ROC が非有界であるため成立しないが、コードどおりに実装する
    （工程1 §4.5）.
    """
    close = np.asarray(close, dtype=np.float64)
    volume = np.asarray(volume, dtype=np.float64)
    if close.shape != volume.shape:
        raise KnnError("close と volume の長さが一致しません")
    if close.ndim != 1:
        raise KnnError("入力は1次元系列である必要があります")

    def _feature(period: int) -> np.ndarray:
        return np.vstack(
            [
                rsi(close, period),
                cci(close, period),
                roc(close, period),
                minimax(volume, period, 0.0, 99.0),
            ]
        ).mean(axis=0)

    return _feature(long_window), _feature(short_window)


def build_labels(close: np.ndarray) -> np.ndarray:
    """原著 line 109 のラベル（A4）.

    ``close[1]<close[0] ? SELL : close[1]>close[0] ? BUY : CLEAR``

    ``close[0]`` は当該足、``close[1]`` は前足なので:
        上昇（前足 < 当該足） -> SELL (-1)
        下降（前足 > 当該足） -> BUY  (+1)
        同値・先頭足           -> CLEAR (0)

    すなわち**直前に閉じた足間の変化の符号を反転した値**である. 将来足を
    使わないため先読みではない（工程1 §4.1）.
    """
    close = np.asarray(close, dtype=np.float64)
    labels = np.zeros(close.shape, dtype=np.int64)
    if len(close) < 2:
        return labels
    previous = close[:-1]
    current = close[1:]
    labels[1:] = np.where(previous > current, BUY, np.where(previous < current, SELL, CLEAR))
    return labels


def _select_running_max(distances: np.ndarray) -> np.ndarray:
    """原著 line 131-141 の選択（A2）. 走査中の最大を更新した点の添字を返す.

    NaN距離は ``-inf`` へ置き換えてから累積最大を取る. こうしないと
    ``np.maximum.accumulate`` がNaNを後方へ伝播させてしまう. ``-inf`` は
    ``_MAXDIST_INIT`` を超えられないため、Pineの「NaN比較は偽」と一致する.
    """
    filled = np.where(np.isnan(distances), -np.inf, distances)
    running = np.maximum.accumulate(filled)
    threshold = np.empty(filled.shape, dtype=np.float64)
    threshold[0] = _MAXDIST_INIT
    threshold[1:] = np.maximum(running[:-1], _MAXDIST_INIT)
    return np.flatnonzero(filled > threshold)


def _select_true_knn(distances: np.ndarray, k: int) -> np.ndarray:
    """V1: 距離が小さい順にk点（A19）. 同値は**添字の小さい側を優先**.

    作者が原著コメント line 144-149 に代案として書き残した方式にあたる.
    NaN距離は除外する. 有限距離がk未満なら、あるだけ返す.
    """
    finite = np.isfinite(distances)
    finite_count = int(finite.sum())
    if finite_count == 0:
        return np.empty(0, dtype=np.int64)
    if finite_count <= k:
        return np.flatnonzero(finite)

    filled = np.where(finite, distances, np.inf)
    kth_value = float(np.partition(filled, k - 1)[k - 1])
    below = np.flatnonzero(filled < kth_value)
    remaining = k - len(below)
    if remaining <= 0:
        return below[:k]
    tied = np.flatnonzero(filled == kth_value)
    return np.concatenate([below, tied[:remaining]])


def _percentile_ranks(
    distances: np.ndarray, selected: np.ndarray
) -> np.ndarray:
    """A18: 当該足の有限距離分布内での順位.

    ``100 * (距離が d 以下である点の数) / (有限距離の総数)``
    """
    total = int(np.count_nonzero(np.isfinite(distances)))
    if total == 0 or len(selected) == 0:
        return np.empty(0, dtype=np.float64)
    # 選択点ごとに1次元比較を回す。2次元行列を作ると
    # (選択数 × 訓練点数) の確保が本走規模で現実的でなくなる。
    # ``NaN <= d`` は偽なので、有限値だけが自動的に数えられる。
    ranks = np.empty(len(selected), dtype=np.float64)
    for position, index in enumerate(selected):
        ranks[position] = np.count_nonzero(distances <= distances[index])
    return 100.0 * ranks / total


def run_knn(
    feature1: np.ndarray,
    feature2: np.ndarray,
    labels: np.ndarray,
    *,
    config: KnnConfig | None = None,
    evaluation_start: int = 0,
    evaluation_end: int | None = None,
    record_distance_percentile: bool = False,
) -> KnnResult:
    """原著 line 112-170 の中核を走らせる.

    Args:
        feature1: 長期特徴量 ``f1``.
        feature2: 短期特徴量 ``f2``.
        labels: :func:`build_labels` の出力.
        config: 凍結設定. ``None`` なら主版の既定.
        evaluation_start: 訓練配列へのpushと評価を開始する添字（A6）.
            記事窓の最初の足を渡す. これより前の足は訓練配列へ入らず、
            シグナルは ``CLEAR`` のまま.
        evaluation_end: pushと評価を終える添字（**排他的**・C4）.
            凍結仕様 C4「訓練配列への push は窓内の足のみ」と A18「母集団は
            記事窓内の各足」を満たすために必要. ``None`` は系列末尾まで.
        record_distance_percentile: A18 の順位を記録するか. 工程7でのみ有効化する
            （足あたり追加のO(n)走査が入るため）.

    Returns:
        :class:`KnnResult`. ``signal`` は**足の確定値**であり、執行は次足
        始値で行う（A5）. 本関数は執行を行わない.
    """
    config = config or KnnConfig()
    f1 = np.asarray(feature1, dtype=np.float64)
    f2 = np.asarray(feature2, dtype=np.float64)
    directions = np.asarray(labels, dtype=np.int64)
    if not (f1.shape == f2.shape == directions.shape):
        raise KnnError("feature1 / feature2 / labels の長さが一致しません")
    if f1.ndim != 1:
        raise KnnError("入力は1次元系列である必要があります")
    total_bars = len(f1)
    if not 0 <= evaluation_start <= total_bars:
        raise KnnError("evaluation_start が系列の範囲外です")
    if evaluation_end is None:
        evaluation_end = total_bars
    if not evaluation_start <= evaluation_end <= total_bars:
        raise KnnError("evaluation_end が系列の範囲外です")

    k = neighbour_count(config.base_k)
    if k < 1:
        raise KnnError("k が 1 未満になりました")

    prediction = np.zeros(total_bars, dtype=np.float64)
    signal = np.full(total_bars, CLEAR, dtype=np.int64)
    changed = np.zeros(total_bars, dtype=bool)
    training_size = np.zeros(total_bars, dtype=np.int64)
    selected_count = np.zeros(total_bars, dtype=np.int64)

    # 訓練配列（pushされた順）. ローリング時は末尾N件だけを走査する.
    pushed_f1 = np.empty(total_bars, dtype=np.float64)
    pushed_f2 = np.empty(total_bars, dtype=np.float64)
    pushed_dir = np.empty(total_bars, dtype=np.int64)
    pushed = 0

    # 原著の ``var array<int> predictions``: 足を越えて持続する（A2）.
    buffer: deque[int] = deque(maxlen=k)

    percentile_values: list[np.ndarray] = []
    percentile_bars: list[np.ndarray] = []

    current_signal = CLEAR
    for bar in range(total_bars):
        if evaluation_start <= bar < evaluation_end:
            # 中核ループより前にpushする（原著 line 112-117 が 128-141 より前）
            pushed_f1[pushed] = f1[bar]
            pushed_f2[pushed] = f2[bar]
            pushed_dir[pushed] = directions[bar]
            pushed += 1

            if config.training_window is None:
                lower = 0
            else:
                lower = max(0, pushed - config.training_window)
            window_f1 = pushed_f1[lower:pushed]
            window_f2 = pushed_f2[lower:pushed]
            window_dir = pushed_dir[lower:pushed]
            training_size[bar] = len(window_f1)

            distances = np.sqrt(
                (f1[bar] - window_f1) ** 2 + (f2[bar] - window_f2) ** 2
            )
            if config.selection == SELECTION_RUNNING_MAX:
                selected = _select_running_max(distances)
                buffer.extend(int(value) for value in window_dir[selected])
            else:
                selected = _select_true_knn(distances, k)
                buffer.clear()
                buffer.extend(int(value) for value in window_dir[selected])
            selected_count[bar] = len(selected)

            if record_distance_percentile and len(selected):
                ranks = _percentile_ranks(distances, selected)
                percentile_values.append(ranks)
                percentile_bars.append(np.full(len(ranks), bar, dtype=np.int64))

            prediction[bar] = float(sum(buffer))
        else:
            prediction[bar] = 0.0

        # 原著 line 163: prediction == 0 なら前値を維持（CLEARへ戻らない）
        if prediction[bar] > 0:
            current_signal = BUY
        elif prediction[bar] < 0:
            current_signal = SELL
        signal[bar] = current_signal
        if bar > 0:
            changed[bar] = signal[bar] != signal[bar - 1]

    if percentile_values:
        distance_percentile = np.concatenate(percentile_values)
        distance_percentile_bar = np.concatenate(percentile_bars)
    else:
        distance_percentile = np.empty(0, dtype=np.float64)
        distance_percentile_bar = np.empty(0, dtype=np.int64)

    return KnnResult(
        prediction=prediction,
        signal=signal,
        changed=changed,
        training_size=training_size,
        selected_count=selected_count,
        distance_percentile=distance_percentile,
        distance_percentile_bar=distance_percentile_bar,
    )


# ==========================================================================
# 戦略層（工程5）— 凍結仕様 §3, C4, C5, C6
# ==========================================================================
#
# 原著は指標であり約定を持たない。以下はすべて動画由来（未確認）＋自作であり、
# 「原手法の再現」とは呼ばない。


NO_REGIME = 0

RIBBON_MAIN = (8, 13, 21, 34, 55)
"""A8 主版のリボン（フィボナッチ列）."""

RIBBON_ALTERNATE = (10, 20, 30, 40, 50)
"""A14 補助V2のリボン（等差列）. EMA200 は変更しない."""

BIAS_PERIOD = 200
"""A8 バイアスEMA."""


@dataclass(frozen=True)
class StrategyConfig:
    """凍結仕様 §3・C5・C6 の設定. 既定値が主版."""

    ribbon_periods: tuple[int, ...] = RIBBON_MAIN
    bias_period: int = BIAS_PERIOD
    rsi_period: int = 14
    rsi_long_max: float = 40.0
    rsi_short_min: float = 60.0
    grace_bars: int = 12
    target_r_multiple: float = 2.0
    breakeven_r_multiple: float = 0.5
    initial_cash: float = 1_000_000.0
    risk_pct: float = 0.01
    margin: float = 0.04

    def __post_init__(self) -> None:
        if not self.ribbon_periods:
            raise KnnError("ribbon_periods が空です")
        if min(self.ribbon_periods) < 1 or self.bias_period < 1:
            raise KnnError("EMA 期間は 1 以上が必要です")
        if self.grace_bars < 0:
            raise KnnError("grace_bars は 0 以上が必要です")
        if self.target_r_multiple <= 0 or self.breakeven_r_multiple <= 0:
            raise KnnError("R 倍数は正である必要があります")
        if self.breakeven_r_multiple >= self.target_r_multiple:
            raise KnnError("建値移動のトリガは TP より手前である必要があります")


@dataclass(frozen=True)
class Ribbon:
    """A8: バイアスEMAと帯（構成EMAの min / max）."""

    bias: np.ndarray
    band_low: np.ndarray
    band_high: np.ndarray


def build_ribbon(close: np.ndarray, config: StrategyConfig) -> Ribbon:
    """A8: バイアス EMA200 と、構成EMAの min/max による帯を作る."""
    close = np.asarray(close, dtype=np.float64)
    members = np.vstack([ema(close, period) for period in config.ribbon_periods])
    return Ribbon(
        bias=ema(close, config.bias_period),
        band_low=members.min(axis=0),
        band_high=members.max(axis=0),
    )


def classify_regime(close: np.ndarray, ribbon: Ribbon) -> np.ndarray:
    """A7: 終値と**帯全体**が200EMAの片側にあるか. 跨ぎは方向なし.

    long  = close > bias かつ band_low  > bias
    short = close < bias かつ band_high < bias
    """
    close = np.asarray(close, dtype=np.float64)
    defined = ~np.isnan(ribbon.bias) & ~np.isnan(ribbon.band_low) & ~np.isnan(
        ribbon.band_high
    )
    long_side = defined & (close > ribbon.bias) & (ribbon.band_low > ribbon.bias)
    short_side = defined & (close < ribbon.bias) & (ribbon.band_high < ribbon.bias)
    return np.where(long_side, BUY, np.where(short_side, SELL, NO_REGIME)).astype(
        np.int64
    )


def detect_pullback(
    bid_low: np.ndarray, bid_high: np.ndarray, ribbon: Ribbon
) -> np.ndarray:
    """A10: 足のレンジが帯と**交差**すること.

    終値が帯内にあることは要求しない（帯を突いて戻る押しを拾うため）.
    """
    bid_low = np.asarray(bid_low, dtype=np.float64)
    bid_high = np.asarray(bid_high, dtype=np.float64)
    defined = ~np.isnan(ribbon.band_low) & ~np.isnan(ribbon.band_high)
    return defined & (bid_low <= ribbon.band_high) & (bid_high >= ribbon.band_low)


TRADE_COLUMNS = (
    "side",
    "setup_ts_utc",
    "signal_ts_utc",
    "entry_ts_utc",
    "entry_date_et",
    "exit_ts_utc",
    "entry_price",
    "stop_loss",
    "breakeven_moved",
    "take_profit",
    "initial_risk",
    "exit_price",
    "exit_reason",
    "units",
    "pnl",
    "realized_r",
    "equity_after",
)

_COUNTER_KEYS = (
    "regime_none",
    "regime_flip",
    "no_signal",
    "position_open",
    "setup_replaced",
    "outside_window",
    "invalid_risk",
    "sizing_rejected",
)


@dataclass
class _PendingSetup:
    side: int
    setup_index: int
    extreme: float


@dataclass
class _OpenPosition:
    side: int
    setup_ts_utc: int
    signal_ts_utc: int
    entry_index: int
    entry_price: float
    initial_stop_loss: float
    stop_loss: float
    take_profit: float
    initial_risk: float
    units: int
    breakeven_armed: bool = False
    breakeven_active: bool = False


@dataclass(frozen=True)
class StrategyResult:
    """戦略層の出力."""

    trades: "pd.DataFrame"
    counters: dict[str, int]
    final_equity: float
    setup_count: int


def _resolve_exit(
    position: _OpenPosition, bar: "pd.Series"
) -> tuple[float, str] | None:
    """C5 の足内処理順 1〜4. 建値移動（手順5）は呼び出し側で次足から効かせる."""
    if position.side == BUY:
        opened = float(bar["bid_open"])
        if opened <= position.stop_loss:
            return opened, "gap_sl"
        if opened >= position.take_profit:
            return position.take_profit, "tp"
        if float(bar["bid_low"]) <= position.stop_loss:
            return position.stop_loss, "be" if position.breakeven_active else "sl"
        if float(bar["bid_high"]) >= position.take_profit:
            return position.take_profit, "tp"
        return None
    opened = float(bar["ask_open"])
    if opened >= position.stop_loss:
        return opened, "gap_sl"
    if opened <= position.take_profit:
        return position.take_profit, "tp"
    if float(bar["ask_high"]) >= position.stop_loss:
        return position.stop_loss, "be" if position.breakeven_active else "sl"
    if float(bar["ask_low"]) <= position.take_profit:
        return position.take_profit, "tp"
    return None


def _breakeven_reached(position: _OpenPosition, bar: "pd.Series", config: StrategyConfig) -> bool:
    """C5 手順5 のトリガ判定. 効力は次足から."""
    offset = config.breakeven_r_multiple * position.initial_risk
    if position.side == BUY:
        return float(bar["bid_high"]) >= position.entry_price + offset
    return float(bar["ask_low"]) <= position.entry_price - offset


def simulate_knn_strategy(
    frame: "pd.DataFrame",
    *,
    knn_signal: np.ndarray,
    knn_changed: np.ndarray,
    config: StrategyConfig | None = None,
    window_start: "dt.date | None" = None,
    window_end_exclusive: "dt.date | None" = None,
) -> StrategyResult:
    """凍結仕様 §3・C4・C5・C6 のとおりに戦略層を走らせる.

    Args:
        frame: complete M15（bid/ask OHLC、``ts_utc``、``ts_et``）を昇順で.
        knn_signal: :func:`run_knn` の ``signal``（足の確定値）.
        knn_changed: 同 ``changed``.
        config: 凍結設定. ``None`` なら主版の既定.
        window_start / window_end_exclusive: 記事窓（ET日付）. ``None`` なら
            S2-3/S2-4 の凍結値.

    Returns:
        :class:`StrategyResult`.
    """
    import datetime as _dt

    import pandas as pd

    from ..common.backtest.strategies.sizing import compute_units

    config = config or StrategyConfig()
    if window_start is None:
        window_start = _dt.date(2024, 1, 6)
    if window_end_exclusive is None:
        window_end_exclusive = _dt.date(2026, 7, 14)
    if window_start >= window_end_exclusive:
        raise KnnError("window_start は window_end_exclusive より前である必要があります")

    required = {
        "ts_utc",
        "ts_et",
        "bid_open",
        "bid_high",
        "bid_low",
        "bid_close",
        "ask_open",
        "ask_high",
        "ask_low",
        "ask_close",
    }
    missing = required.difference(frame.columns)
    if missing:
        raise KnnError(f"M15入力に列がありません: {sorted(missing)}")
    if not frame["ts_utc"].is_monotonic_increasing:
        raise KnnError("M15入力は ts_utc 昇順である必要があります")

    total_bars = len(frame)
    signal = np.asarray(knn_signal, dtype=np.int64)
    changed = np.asarray(knn_changed, dtype=bool)
    if len(signal) != total_bars or len(changed) != total_bars:
        raise KnnError("knn_signal / knn_changed の長さが M15 と一致しません")

    close = frame["bid_close"].to_numpy(dtype=np.float64)
    ribbon = build_ribbon(close, config)
    regime = classify_regime(close, ribbon)
    pullback = detect_pullback(
        frame["bid_low"].to_numpy(dtype=np.float64),
        frame["bid_high"].to_numpy(dtype=np.float64),
        ribbon,
    )
    strength = rsi(close, config.rsi_period)
    rsi_long = strength < config.rsi_long_max
    rsi_short = strength > config.rsi_short_min

    qualifies = pullback & (
        ((regime == BUY) & rsi_long) | ((regime == SELL) & rsi_short)
    )
    near_miss = pullback & (regime == NO_REGIME) & (rsi_long | rsi_short)

    dates = [value.date() for value in frame["ts_et"]]
    in_window = np.array(
        [window_start <= day < window_end_exclusive for day in dates], dtype=bool
    )

    counters = {key: 0 for key in _COUNTER_KEYS}
    trades: list[dict[str, object]] = []
    equity = float(config.initial_cash)
    setup_count = 0

    pending: _PendingSetup | None = None
    scheduled: _PendingSetup | None = None
    position: _OpenPosition | None = None

    rows = frame.reset_index(drop=True)
    for index in range(total_bars):
        bar = rows.iloc[index]

        # --- 1. 前足で予約された注文を当該足の始値で約定させる ---------------
        if scheduled is not None and position is None:
            side = scheduled.side
            entry_price = (
                float(bar["ask_open"]) if side == BUY else float(bar["bid_open"])
            )
            stop_loss = scheduled.extreme
            initial_risk = (
                entry_price - stop_loss if side == BUY else stop_loss - entry_price
            )
            if not in_window[index]:
                counters["outside_window"] += 1
            elif not math.isfinite(initial_risk) or initial_risk <= 0:
                counters["invalid_risk"] += 1
            else:
                units = compute_units(
                    equity=equity,
                    atr=initial_risk,
                    price=entry_price,
                    risk_pct=config.risk_pct,
                    sl_atr_mult=1.0,
                    margin=config.margin,
                    spread=0.0,
                )
                if units <= 0:
                    counters["sizing_rejected"] += 1
                else:
                    target = (
                        entry_price + config.target_r_multiple * initial_risk
                        if side == BUY
                        else entry_price - config.target_r_multiple * initial_risk
                    )
                    position = _OpenPosition(
                        side=side,
                        setup_ts_utc=int(rows.iloc[scheduled.setup_index]["ts_utc"]),
                        signal_ts_utc=int(rows.iloc[index - 1]["ts_utc"]),
                        entry_index=index,
                        entry_price=entry_price,
                        initial_stop_loss=stop_loss,
                        stop_loss=stop_loss,
                        take_profit=target,
                        initial_risk=initial_risk,
                        units=units,
                    )
        scheduled = None

        # --- 2. 保有中なら当該足で決済判定（エントリー足も対象）--------------
        if position is not None:
            if position.breakeven_armed and not position.breakeven_active:
                # 前足でトリガ済み: 本足から建値SLが効く（C5 手順5）
                position.stop_loss = position.entry_price
                position.breakeven_active = True
            outcome = _resolve_exit(position, bar)
            if outcome is not None:
                exit_price, reason = outcome
                if position.side == BUY:
                    per_unit = exit_price - position.entry_price
                else:
                    per_unit = position.entry_price - exit_price
                pnl = per_unit * position.units
                equity += pnl
                trades.append(
                    {
                        "side": "long" if position.side == BUY else "short",
                        "setup_ts_utc": position.setup_ts_utc,
                        "signal_ts_utc": position.signal_ts_utc,
                        "entry_ts_utc": int(rows.iloc[position.entry_index]["ts_utc"]),
                        "entry_date_et": dates[position.entry_index],
                        "exit_ts_utc": int(bar["ts_utc"]),
                        "entry_price": position.entry_price,
                        "stop_loss": position.initial_stop_loss,
                        "breakeven_moved": position.breakeven_active,
                        "take_profit": position.take_profit,
                        "initial_risk": position.initial_risk,
                        "exit_price": exit_price,
                        "exit_reason": reason,
                        "units": position.units,
                        "pnl": pnl,
                        "realized_r": per_unit / position.initial_risk,
                        "equity_after": equity,
                    }
                )
                position = None
            elif not position.breakeven_armed and _breakeven_reached(
                position, bar, config
            ):
                position.breakeven_armed = True

        # --- 3. 足の確定値でセットアップとシグナルを評価 ---------------------
        if position is not None:
            pending = None
            if bool(qualifies[index]) and in_window[index]:
                counters["position_open"] += 1
            continue
        if not in_window[index]:
            pending = None
            continue

        side_now = int(regime[index])

        if pending is not None:
            if index - pending.setup_index > config.grace_bars:
                counters["no_signal"] += 1
                pending = None
            elif side_now != pending.side:
                counters["regime_flip"] += 1
                pending = None

        if bool(qualifies[index]):
            if pending is not None:
                counters["setup_replaced"] += 1
            pending = _PendingSetup(
                side=side_now,
                setup_index=index,
                extreme=(
                    float(bar["bid_low"]) if side_now == BUY else float(bar["ask_high"])
                ),
            )
            setup_count += 1
        elif bool(near_miss[index]):
            counters["regime_none"] += 1

        if pending is not None:
            if pending.side == BUY:
                pending.extreme = min(pending.extreme, float(bar["bid_low"]))
            else:
                pending.extreme = max(pending.extreme, float(bar["ask_high"]))
            if bool(changed[index]) and int(signal[index]) == pending.side:
                scheduled = pending
                pending = None

    return StrategyResult(
        trades=pd.DataFrame(trades, columns=list(TRADE_COLUMNS)),
        counters=counters,
        final_equity=equity,
        setup_count=setup_count,
    )
