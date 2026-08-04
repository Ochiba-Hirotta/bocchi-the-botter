"""S2-6 — 主版・補助3本の本走と再現性検証（工程6・7）.

仕様正本:
    ``project/plans/S2-6_kNN_翻訳と検証設計.md``（凍結版）C1, C4, §4, §6

規律:
    - 入力は S2-2 固定の抽出SHA-256 と一致しなければ走らせない
    - 集計・区間分割・主判定は S2-3/S2-4 の型をそのまま継承する
    - **結果を見て凍結を変更しない**（工程書 §5）
"""
from __future__ import annotations

import datetime as dt
import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Literal

import numpy as np
import pandas as pd

from .knn_ml import (
    RIBBON_ALTERNATE,
    SELECTION_TRUE_KNN,
    KnnConfig,
    StrategyConfig,
    StrategyResult,
    build_features,
    build_labels,
    run_knn,
    simulate_knn_strategy,
)
from .minute_data import (
    SOURCE,
    aggregate_m5_to_m15,
    audit_m5_frame,
    load_m5_candles,
    parse_m5_boundary,
)
from .orb_m15 import (
    ARTICLE_WINDOW_END_EXCLUSIVE,
    ARTICLE_WINDOW_START,
    INITIAL_CASH,
    N_SEGMENTS,
    SEGMENT_DAYS,
    WINDOW_DAYS,
)

__all__ = [
    "EXPECTED_INPUT_SHA256",
    "EXTRACTION_END",
    "EXTRACTION_START",
    "INSTRUMENT",
    "MINIMUM_SAMPLE_SIZE",
    "VARIANTS",
    "FrozenInputError",
    "VariantResult",
    "VariantSummary",
    "evaluation_end_index",
    "fixed_segment_summary",
    "load_m15",
    "run_variant",
    "signal_sha256",
    "summarize",
    "trades_sha256",
]

INSTRUMENT = "USD_JPY"
EXTRACTION_START = "2024-01-01T22:00:00Z"
EXTRACTION_END = "2026-07-14T10:05:00Z"
EXPECTED_INPUT_SHA256 = (
    "f6d0e1cd1bd50ec11f7f3f0bd34e31b61a39970a687f3c5ac83682ae2ea1d512"
)
MINIMUM_SAMPLE_SIZE = 30
NEW_YORK = "America/New_York"

Criterion = Literal["passed", "failed", "insufficient_sample"]

VARIANTS: dict[str, tuple[KnnConfig, StrategyConfig]] = {
    "main": (KnnConfig(), StrategyConfig()),
    "v1_true_knn": (KnnConfig(selection=SELECTION_TRUE_KNN), StrategyConfig()),
    "v2_alt_ribbon": (KnnConfig(), StrategyConfig(ribbon_periods=RIBBON_ALTERNATE)),
    "v3_rolling": (KnnConfig(training_window=5_000), StrategyConfig()),
}
"""凍結仕様 §4. 一因子ずつ・事前宣言・全件掲載. 最良を選ばない."""


class FrozenInputError(RuntimeError):
    """入力が固定manifestと一致しない."""


@dataclass(slots=True)
class VariantSummary:
    """工程6・7の report 指標（S2-3/S2-4 の型を継承）."""

    variant: str
    setup_count: int
    trade_count: int
    final_equity: float
    return_pct: float
    win_rate_pct: float | None
    max_drawdown_pct: float
    profit_factor: float | None
    average_realized_r: float | None
    positive_segments: int
    long_count: int
    short_count: int
    sample_sufficient: bool
    criterion: Criterion


@dataclass(slots=True)
class VariantResult:
    """1本分の本走結果."""

    variant: str
    strategy: StrategyResult
    summary: VariantSummary
    segments: pd.DataFrame
    signal: np.ndarray
    changed: np.ndarray
    selected_count: np.ndarray
    training_size: np.ndarray
    distance_percentile: np.ndarray
    signal_sha256: str
    trades_sha256: str


def _canonical_line(record: dict[str, Any]) -> bytes:
    return (
        json.dumps(record, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
        + "\n"
    ).encode("utf-8")


def load_m15(db_path: Path) -> pd.DataFrame:
    """S2-2契約どおりに read-only 投影し、抽出SHA-256 の一致を要求する."""
    start = parse_m5_boundary(EXTRACTION_START)
    end = parse_m5_boundary(EXTRACTION_END)
    m5 = load_m5_candles(
        db_path,
        source=SOURCE,
        instrument=INSTRUMENT,
        start_inclusive=start,
        end_exclusive=end,
    )
    audit = audit_m5_frame(
        m5,
        source=SOURCE,
        instrument=INSTRUMENT,
        start_inclusive=start,
        end_exclusive=end,
    )
    if audit.extraction_sha256 != EXPECTED_INPUT_SHA256:
        raise FrozenInputError(
            "M5 抽出hashが固定manifestと一致しません: "
            f"{audit.extraction_sha256} != {EXPECTED_INPUT_SHA256}"
        )
    m15 = aggregate_m5_to_m15(m5, start_inclusive=start, end_exclusive=end).candles
    return m15.sort_values("ts_utc").reset_index(drop=True)


def signal_sha256(signal: np.ndarray, changed: np.ndarray) -> str:
    """シグナル列の正準hash（**G3** の再現性判定に使う）."""
    digest = hashlib.sha256()
    digest.update(_canonical_line({"series": "knn_signal", "length": len(signal)}))
    for index, (value, flag) in enumerate(zip(signal, changed, strict=True)):
        digest.update(
            _canonical_line({"i": index, "signal": int(value), "changed": bool(flag)})
        )
    return digest.hexdigest()


def trades_sha256(trades: pd.DataFrame) -> str:
    """トレード列の正準hash. 浮動小数は ``.17g`` で固定する."""
    digest = hashlib.sha256()
    digest.update(_canonical_line({"series": "trades", "length": len(trades)}))
    for row in trades.itertuples(index=False):
        record = {}
        for key, value in row._asdict().items():
            if isinstance(value, float):
                record[key] = format(value, ".17g")
            elif isinstance(value, (bool, np.bool_)):
                record[key] = bool(value)
            elif isinstance(value, (int, np.integer)):
                record[key] = int(value)
            else:
                record[key] = str(value)
        digest.update(_canonical_line(record))
    return digest.hexdigest()


def fixed_segment_edges(window_start: dt.date = ARTICLE_WINDOW_START) -> list[dt.date]:
    if WINDOW_DAYS != N_SEGMENTS * SEGMENT_DAYS:
        raise RuntimeError("記事窓の日数が区間分割と一致しません")
    return [
        window_start + dt.timedelta(days=SEGMENT_DAYS * index)
        for index in range(N_SEGMENTS + 1)
    ]


def fixed_segment_summary(
    trades: pd.DataFrame, *, window_start: dt.date = ARTICLE_WINDOW_START
) -> pd.DataFrame:
    """S2-3/S2-4 と同じ 5区間 × 184日. 割当は entry の ET 取引日."""
    edges = fixed_segment_edges(window_start)
    entry_dates = list(trades["entry_date_et"]) if len(trades) else []
    if any(day < edges[0] or day >= edges[-1] for day in entry_dates):
        raise ValueError("記事窓の外にトレードがあります")

    rows: list[dict[str, Any]] = []
    segment_start_equity = INITIAL_CASH
    assigned = 0
    for index, (lower, upper) in enumerate(zip(edges, edges[1:])):
        if len(trades):
            selected = trades[
                [lower <= day < upper for day in entry_dates]
            ]
        else:
            selected = trades
        pnl = float(selected["pnl"].sum()) if len(selected) else 0.0
        rows.append(
            {
                "segment": index + 1,
                "start": lower.isoformat(),
                "end_exclusive": upper.isoformat(),
                "trade_count": int(len(selected)),
                "pnl_jpy": pnl,
                "return_pct": pnl / segment_start_equity * 100.0,
            }
        )
        assigned += int(len(selected))
        segment_start_equity += pnl
    if assigned != len(trades):
        raise RuntimeError("区間割当に抜けか重複があります")
    return pd.DataFrame(
        rows,
        columns=["segment", "start", "end_exclusive", "trade_count", "pnl_jpy", "return_pct"],
    )


def summarize(
    variant: str, strategy: StrategyResult, segments: pd.DataFrame
) -> VariantSummary:
    """空サンプルに架空の値を作らない（S2-4 の規律を継承）."""
    trades = strategy.trades
    equity = [INITIAL_CASH, *list(trades["equity_after"])] if len(trades) else [INITIAL_CASH]
    peak = equity[0]
    max_drawdown = 0.0
    for value in equity:
        peak = max(peak, value)
        max_drawdown = min(max_drawdown, (value - peak) / peak * 100.0)

    pnl = trades["pnl"] if len(trades) else pd.Series(dtype=float)
    gains = float(pnl[pnl > 0].sum()) if len(trades) else 0.0
    losses = float(-pnl[pnl < 0].sum()) if len(trades) else 0.0
    trade_count = int(len(trades))
    sample_sufficient = trade_count >= MINIMUM_SAMPLE_SIZE
    return_pct = (strategy.final_equity / INITIAL_CASH - 1.0) * 100.0
    positive_segments = int((segments["pnl_jpy"] > 0).sum())
    if not sample_sufficient:
        criterion: Criterion = "insufficient_sample"
    elif return_pct > 0 and positive_segments >= 3:
        criterion = "passed"
    else:
        criterion = "failed"

    return VariantSummary(
        variant=variant,
        setup_count=strategy.setup_count,
        trade_count=trade_count,
        final_equity=strategy.final_equity,
        return_pct=return_pct,
        win_rate_pct=None if not trade_count else float((pnl > 0).sum()) / trade_count * 100.0,
        max_drawdown_pct=max_drawdown,
        profit_factor=None if losses == 0 else gains / losses,
        average_realized_r=(
            None if not trade_count else float(trades["realized_r"].mean())
        ),
        positive_segments=positive_segments,
        long_count=int((trades["side"] == "long").sum()) if trade_count else 0,
        short_count=int((trades["side"] == "short").sum()) if trade_count else 0,
        sample_sufficient=sample_sufficient,
        criterion=criterion,
    )


def evaluation_start_index(m15: pd.DataFrame, window_start: dt.date) -> int:
    """記事窓の最初の足の添字（A6: 訓練配列はここから累積）."""
    dates = [value.date() for value in m15["ts_et"]]
    for index, day in enumerate(dates):
        if day >= window_start:
            return index
    return len(dates)


def evaluation_end_index(m15: pd.DataFrame, window_end_exclusive: dt.date) -> int:
    """記事窓の終了後、最初の足の添字（**排他的**）.

    C4「訓練配列への push は窓内の足のみ」と A18「母集団は記事窓内の各足」を
    満たすために必要. これを渡さないと窓終了後の足まで訓練配列へ入り、
    距離統計の母集団が凍結仕様と食い違う.
    """
    dates = [value.date() for value in m15["ts_et"]]
    for index, day in enumerate(dates):
        if day >= window_end_exclusive:
            return index
    return len(dates)


def run_variant(
    m15: pd.DataFrame,
    variant: str,
    *,
    record_distance_percentile: bool = False,
    window_start: dt.date = ARTICLE_WINDOW_START,
    window_end_exclusive: dt.date = ARTICLE_WINDOW_END_EXCLUSIVE,
) -> VariantResult:
    """1本を凍結条件どおりに走らせる."""
    if variant not in VARIANTS:
        raise ValueError(f"未知の variant: {variant!r}")
    knn_config, strategy_config = VARIANTS[variant]

    close = m15["bid_close"].to_numpy(dtype=np.float64)
    volume = m15["volume"].to_numpy(dtype=np.float64)
    feature1, feature2 = build_features(
        close,
        volume,
        long_window=knn_config.long_window,
        short_window=knn_config.short_window,
    )
    labels = build_labels(close)
    start_index = evaluation_start_index(m15, window_start)
    end_index = evaluation_end_index(m15, window_end_exclusive)

    core = run_knn(
        feature1,
        feature2,
        labels,
        config=knn_config,
        evaluation_start=start_index,
        evaluation_end=end_index,
        record_distance_percentile=record_distance_percentile,
    )
    strategy = simulate_knn_strategy(
        m15,
        knn_signal=core.signal,
        knn_changed=core.changed,
        config=strategy_config,
        window_start=window_start,
        window_end_exclusive=window_end_exclusive,
    )
    segments = fixed_segment_summary(strategy.trades, window_start=window_start)
    return VariantResult(
        variant=variant,
        strategy=strategy,
        summary=summarize(variant, strategy, segments),
        segments=segments,
        signal=core.signal,
        changed=core.changed,
        selected_count=core.selected_count,
        training_size=core.training_size,
        distance_percentile=core.distance_percentile,
        signal_sha256=signal_sha256(core.signal, core.changed),
        trades_sha256=trades_sha256(strategy.trades),
    )
