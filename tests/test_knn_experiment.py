"""S2-6 工程6〜7 — 本走・比較レイヤのテスト（**G3**・**G4**）.

仕様正本:
    ``project/plans/S2-6_kNN_翻訳と検証設計.md`` §4（補助3本）, §6（主判定）, C4
"""
from __future__ import annotations

import dataclasses
import datetime as dt

import numpy as np
import pandas as pd
import pytest

from bocchi_the_botter_repro.season2.knn_experiment import (
    EXPECTED_INPUT_SHA256,
    MINIMUM_SAMPLE_SIZE,
    VARIANTS,
    fixed_segment_edges,
    fixed_segment_summary,
    run_variant,
    signal_sha256,
    summarize,
    trades_sha256,
)
from bocchi_the_botter_repro.season2.knn_ml import StrategyResult

WINDOW_START = dt.date(2024, 1, 6)


def synthetic_m15(bars: int = 700, seed: int = 20260801) -> pd.DataFrame:
    """EMA200 が立ち上がる長さの合成M15. 実データの代わりに決定性だけを見る."""
    rng = np.random.default_rng(seed)
    close = 150.0 + np.cumsum(rng.normal(0.0, 0.05, size=bars))
    start = pd.Timestamp("2024-06-03 00:00:00", tz="America/New_York")
    rows = []
    for index in range(bars):
        timestamp = start + pd.Timedelta(minutes=15 * index)
        mid = close[index]
        high = mid + abs(rng.normal(0.0, 0.03))
        low = mid - abs(rng.normal(0.0, 0.03))
        open_ = mid + rng.normal(0.0, 0.01)
        rows.append(
            {
                "ts_utc": int(timestamp.timestamp()),
                "ts_et": timestamp,
                "volume": int(rng.integers(100, 5000)),
                "bid_open": open_,
                "bid_high": max(high, open_, mid),
                "bid_low": min(low, open_, mid),
                "bid_close": mid,
                "ask_open": open_ + 0.01,
                "ask_high": max(high, open_, mid) + 0.01,
                "ask_low": min(low, open_, mid) + 0.01,
                "ask_close": mid + 0.01,
            }
        )
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------
# G4 — 比較の対称性
# --------------------------------------------------------------------------


def test_every_companion_differs_from_main_in_exactly_one_config_field() -> None:
    """**G4**: 設定フィールドの差が1つであることを保証する.

    片方にだけ有利な条件が混ざるのを、規約ではなくテストで止める.

    **保証の範囲**: これは dataclass の設定差が1フィールドであることの検査で
    あって、挙動としての一因子性までは保証しない. V1 は ``selection`` 一つの
    変更だが、距離昇順k点にすると持続バッファも同時に外れる（凍結仕様 §4 の
    非直交性）. その事実は Method に明記する.
    """
    main_knn, main_strategy = VARIANTS["main"]

    for name, (knn, strategy) in VARIANTS.items():
        if name == "main":
            continue
        differences = [
            field.name
            for field in dataclasses.fields(knn)
            if getattr(knn, field.name) != getattr(main_knn, field.name)
        ] + [
            field.name
            for field in dataclasses.fields(strategy)
            if getattr(strategy, field.name) != getattr(main_strategy, field.name)
        ]
        assert len(differences) == 1, f"{name} が変えている因子: {differences}"


def test_the_declared_companions_are_the_frozen_three() -> None:
    """§4: V1 真のk近傍 / V2 別リボン / V3 ローリング窓."""
    assert set(VARIANTS) == {"main", "v1_true_knn", "v2_alt_ribbon", "v3_rolling"}
    assert VARIANTS["v1_true_knn"][0].selection == "true_knn"
    assert VARIANTS["v2_alt_ribbon"][1].ribbon_periods == (10, 20, 30, 40, 50)
    assert VARIANTS["v3_rolling"][0].training_window == 5_000


def test_companions_keep_the_main_execution_model() -> None:
    """全4本に同一の約定モデル・コスト・サイズが適用されること."""
    main_strategy = VARIANTS["main"][1]

    for name, (_, strategy) in VARIANTS.items():
        assert strategy.target_r_multiple == main_strategy.target_r_multiple, name
        assert strategy.breakeven_r_multiple == main_strategy.breakeven_r_multiple, name
        assert strategy.grace_bars == main_strategy.grace_bars, name
        assert strategy.risk_pct == main_strategy.risk_pct, name
        assert strategy.margin == main_strategy.margin, name
        assert strategy.initial_cash == main_strategy.initial_cash, name
        assert strategy.bias_period == main_strategy.bias_period, name


# --------------------------------------------------------------------------
# G3 — 決定性
# --------------------------------------------------------------------------


def test_the_same_input_reproduces_the_same_hashes() -> None:
    frame = synthetic_m15()

    first = run_variant(frame, "main")
    second = run_variant(frame, "main")

    assert first.signal_sha256 == second.signal_sha256
    assert first.trades_sha256 == second.trades_sha256


def test_variants_do_not_share_a_signal_hash() -> None:
    """一因子でもシグナル列が変わる版は、hashが分かれること."""
    frame = synthetic_m15()

    main = run_variant(frame, "main")
    true_knn = run_variant(frame, "v1_true_knn")

    assert main.signal_sha256 != true_knn.signal_sha256


def test_signal_hash_changes_with_the_series() -> None:
    signal = np.array([1, 1, -1, -1])
    changed = np.array([False, False, True, False])

    assert signal_sha256(signal, changed) != signal_sha256(signal * -1, changed)


def test_trades_hash_is_stable_for_an_empty_table() -> None:
    from bocchi_the_botter_repro.season2.knn_ml import TRADE_COLUMNS

    empty = pd.DataFrame(columns=list(TRADE_COLUMNS))

    assert trades_sha256(empty) == trades_sha256(empty.copy())


def test_frozen_input_hash_is_the_s2_2_contract_value() -> None:
    assert EXPECTED_INPUT_SHA256 == (
        "f6d0e1cd1bd50ec11f7f3f0bd34e31b61a39970a687f3c5ac83682ae2ea1d512"
    )


# --------------------------------------------------------------------------
# 区間分割と主判定（C4・A17）
# --------------------------------------------------------------------------


def test_segment_edges_are_five_blocks_of_one_hundred_eighty_four_days() -> None:
    edges = fixed_segment_edges(WINDOW_START)

    assert len(edges) == 6
    assert edges[0] == WINDOW_START
    assert edges[-1] == dt.date(2026, 7, 14)
    for lower, upper in zip(edges, edges[1:]):
        assert (upper - lower).days == 184


def test_segment_summary_assigns_by_entry_date() -> None:
    trades = pd.DataFrame(
        [
            {"entry_date_et": dt.date(2024, 1, 10), "pnl": 100.0},
            {"entry_date_et": dt.date(2026, 7, 1), "pnl": -50.0},
        ]
    )

    segments = fixed_segment_summary(trades, window_start=WINDOW_START)

    assert segments.loc[0, "trade_count"] == 1
    assert segments.loc[0, "pnl_jpy"] == pytest.approx(100.0)
    assert segments.loc[4, "trade_count"] == 1
    assert segments.loc[4, "pnl_jpy"] == pytest.approx(-50.0)
    assert segments["trade_count"].sum() == 2


def test_a_trade_outside_the_window_is_rejected() -> None:
    trades = pd.DataFrame([{"entry_date_et": dt.date(2023, 1, 1), "pnl": 1.0}])

    with pytest.raises(ValueError):
        fixed_segment_summary(trades, window_start=WINDOW_START)


def _summary_for(pnls: list[float]) -> object:
    trades = pd.DataFrame(
        [
            {
                "side": "long",
                "entry_date_et": dt.date(2024, 1, 10),
                "pnl": value,
                "realized_r": value / 100.0,
                "equity_after": 1_000_000.0 + sum(pnls[: index + 1]),
            }
            for index, value in enumerate(pnls)
        ]
    )
    strategy = StrategyResult(
        trades=trades,
        counters={},
        final_equity=1_000_000.0 + sum(pnls),
        setup_count=len(pnls),
    )
    segments = fixed_segment_summary(trades, window_start=WINDOW_START)
    return summarize("test", strategy, segments)


def test_a_small_sample_is_reported_as_undecidable_not_as_a_verdict() -> None:
    """A17: 30決済未満は成立/不成立を言わない. **条件を緩めない.**"""
    summary = _summary_for([100.0] * (MINIMUM_SAMPLE_SIZE - 1))

    assert summary.trade_count == MINIMUM_SAMPLE_SIZE - 1
    assert not summary.sample_sufficient
    assert summary.criterion == "insufficient_sample"


def test_a_profitable_run_needs_three_positive_segments_to_pass() -> None:
    """全トレードが1区間に集中していれば、利益が出ていても成立しない."""
    summary = _summary_for([100.0] * MINIMUM_SAMPLE_SIZE)

    assert summary.sample_sufficient
    assert summary.return_pct > 0
    assert summary.positive_segments == 1
    assert summary.criterion == "failed"


def test_empty_trades_do_not_invent_metrics() -> None:
    from bocchi_the_botter_repro.season2.knn_ml import TRADE_COLUMNS

    empty = pd.DataFrame(columns=list(TRADE_COLUMNS))
    strategy = StrategyResult(
        trades=empty, counters={}, final_equity=1_000_000.0, setup_count=0
    )
    segments = fixed_segment_summary(empty, window_start=WINDOW_START)

    summary = summarize("empty", strategy, segments)

    assert summary.win_rate_pct is None
    assert summary.profit_factor is None
    assert summary.average_realized_r is None
    assert summary.criterion == "insufficient_sample"
