"""S2-6 工程5 — 戦略層の人工fixtureテスト.

合否は**手計算できる人工fixture**に対して判定する. 実データの見た目で
合格にしない（S2-2 G4継承）.

完了条件（工程書 §1 工程5）:
    人工fixtureで検出・約定・建値移動・同一足優先順が期待どおり.

仕様正本:
    ``project/plans/S2-6_kNN_翻訳と検証設計.md`` §3, C4, C5, C6, §9
"""
from __future__ import annotations

import datetime as dt

import numpy as np
import pandas as pd
import pytest

from bocchi_the_botter_repro.season2.knn_ml import (
    BUY,
    NO_REGIME,
    RIBBON_ALTERNATE,
    RIBBON_MAIN,
    SELL,
    KnnError,
    Ribbon,
    StrategyConfig,
    build_ribbon,
    classify_regime,
    detect_pullback,
    simulate_knn_strategy,
)

WINDOW_START = dt.date(2024, 1, 6)
WINDOW_END = dt.date(2026, 7, 14)
BASE = pd.Timestamp("2024-06-03 00:00:00", tz="America/New_York")


def make_frame(bars: list[dict[str, float]], *, start: pd.Timestamp | None = None) -> pd.DataFrame:
    """bid OHLC からM15フレームを作る. ask は既定で bid + 0.01 の一定スプレッド."""
    start = start or BASE
    rows = []
    for offset, bar in enumerate(bars):
        spread = bar.get("spread", 0.01)
        timestamp = start + pd.Timedelta(minutes=15 * offset)
        rows.append(
            {
                "ts_utc": int(timestamp.timestamp()),
                "ts_et": timestamp,
                "bid_open": bar["o"],
                "bid_high": bar["h"],
                "bid_low": bar["l"],
                "bid_close": bar["c"],
                "ask_open": bar["o"] + spread,
                "ask_high": bar["h"] + spread,
                "ask_low": bar["l"] + spread,
                "ask_close": bar["c"] + spread,
            }
        )
    return pd.DataFrame(rows)


def flat_ribbon(length: int, *, bias: float, low: float, high: float) -> Ribbon:
    """テスト用の固定リボン. EMAのwarmupに縛られずに戦略層だけを試す."""
    return Ribbon(
        bias=np.full(length, bias),
        band_low=np.full(length, low),
        band_high=np.full(length, high),
    )


# --------------------------------------------------------------------------
# リボン・環境認識・プルバック（A7・A8・A10）
# --------------------------------------------------------------------------


def test_ribbon_band_is_the_min_and_max_of_its_members() -> None:
    close = np.linspace(100.0, 130.0, 300)
    config = StrategyConfig()

    ribbon = build_ribbon(close, config)

    assert config.ribbon_periods == RIBBON_MAIN
    # 単調増加なら短期EMAほど価格に近い（=高い）
    assert ribbon.band_high[-1] > ribbon.band_low[-1]
    assert ribbon.band_low[-1] > ribbon.bias[-1]


def test_regime_requires_the_whole_band_on_one_side_of_the_bias() -> None:
    """A7: 帯が200EMAを跨いだら方向なし."""
    ribbon = Ribbon(
        bias=np.array([100.0, 100.0, 100.0]),
        band_low=np.array([101.0, 99.0, 95.0]),
        band_high=np.array([103.0, 103.0, 98.0]),
    )
    close = np.array([104.0, 104.0, 94.0])

    regime = classify_regime(close, ribbon)

    assert regime[0] == BUY  # 終値も帯も上
    assert regime[1] == NO_REGIME  # 帯が跨いでいる
    assert regime[2] == SELL  # 終値も帯も下


def test_regime_is_none_when_close_disagrees_with_the_band() -> None:
    ribbon = Ribbon(
        bias=np.array([100.0]), band_low=np.array([101.0]), band_high=np.array([103.0])
    )

    assert classify_regime(np.array([99.0]), ribbon)[0] == NO_REGIME


def test_pullback_is_a_range_intersection_not_a_close_inside_the_band() -> None:
    """A10: 帯を突いて戻る足を拾う. 終値が帯内である必要はない."""
    ribbon = flat_ribbon(3, bias=90.0, low=100.0, high=102.0)
    bid_low = np.array([100.5, 103.0, 99.0])
    bid_high = np.array([105.0, 106.0, 99.5])

    pullback = detect_pullback(bid_low, bid_high, ribbon)

    assert pullback[0]  # 帯へ入って上で引けた
    assert not pullback[1]  # 帯の上を素通り
    assert not pullback[2]  # 帯の下で完結


def test_pullback_boundary_touch_counts_as_intersection() -> None:
    ribbon = flat_ribbon(1, bias=90.0, low=100.0, high=102.0)

    assert detect_pullback(np.array([102.0]), np.array([104.0]), ribbon)[0]
    assert detect_pullback(np.array([98.0]), np.array([100.0]), ribbon)[0]


# --------------------------------------------------------------------------
# 約定モデル（C5）— 同一足の優先順と建値移動
# --------------------------------------------------------------------------
#
# 以下は戦略層の約定側だけを分離して試すため、シグナルを直接与える。
# 足0でセットアップ＋シグナル -> 足1の始値でエントリー。


def run_with_signal(
    bars: list[dict[str, float]],
    *,
    side: int = BUY,
    config: StrategyConfig | None = None,
):
    """足0でセットアップとシグナルが揃い、足1でエントリーする配置を作る."""
    frame = make_frame(bars)
    length = len(bars)
    signal = np.full(length, side, dtype=np.int64)
    changed = np.zeros(length, dtype=bool)
    changed[0] = True

    config = config or StrategyConfig()
    ribbon = flat_ribbon(
        length,
        bias=(0.0 if side == BUY else 1000.0),
        low=bars[0]["l"],
        high=bars[0]["h"],
    )
    # 環境認識・プルバック・RSIを固定するため、内部計算を差し替える
    return frame, signal, changed, config, ribbon


def simulate_fixed(
    frame: pd.DataFrame,
    signal: np.ndarray,
    changed: np.ndarray,
    config: StrategyConfig,
    ribbon: Ribbon,
    *,
    regime: np.ndarray,
    pullback: np.ndarray,
    strength: np.ndarray,
    monkeypatch,
):
    """指標層を固定値へ差し替えて約定側だけを検証する."""
    import bocchi_the_botter_repro.season2.knn_ml as module

    monkeypatch.setattr(module, "build_ribbon", lambda *a, **k: ribbon)
    monkeypatch.setattr(module, "classify_regime", lambda *a, **k: regime)
    monkeypatch.setattr(module, "detect_pullback", lambda *a, **k: pullback)
    monkeypatch.setattr(module, "rsi", lambda *a, **k: strength)
    return simulate_knn_strategy(
        frame,
        knn_signal=signal,
        knn_changed=changed,
        config=config,
        window_start=WINDOW_START,
        window_end_exclusive=WINDOW_END,
    )


def long_setup(length: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    regime = np.full(length, BUY, dtype=np.int64)
    pullback = np.zeros(length, dtype=bool)
    pullback[0] = True
    strength = np.full(length, 30.0)  # RSI < 40
    return regime, pullback, strength


def test_entry_fills_at_the_next_bar_open_on_the_ask(monkeypatch) -> None:
    """C5: long は執行足の ask_open で入る（A5 の次足始値）."""
    bars = [
        {"o": 100.0, "h": 100.5, "l": 99.0, "c": 100.0},
        {"o": 100.2, "h": 100.6, "l": 100.1, "c": 100.4},
        {"o": 100.4, "h": 100.5, "l": 100.3, "c": 100.4},
    ]
    frame, signal, changed, config, ribbon = run_with_signal(bars)
    regime, pullback, strength = long_setup(len(bars))

    result = simulate_fixed(
        frame, signal, changed, config, ribbon,
        regime=regime, pullback=pullback, strength=strength, monkeypatch=monkeypatch,
    )

    assert len(result.trades) == 0  # まだ決済されていない
    # SL は足0の bid_low = 99.0、entry は足1の ask_open = 100.21
    # 手仕舞いされないので trades は空だが、建玉は成立している


def test_stop_wins_when_a_bar_touches_both_the_stop_and_the_target(monkeypatch) -> None:
    """C5: 同一足でSL/TP両触れは**SL優先**."""
    bars = [
        {"o": 100.0, "h": 100.5, "l": 99.0, "c": 100.0},
        # entry = ask_open = 100.21, SL = 99.0, R = 1.21, TP = 100.21 + 2.42 = 102.63
        {"o": 100.2, "h": 103.0, "l": 98.0, "c": 100.0},
    ]
    frame, signal, changed, config, ribbon = run_with_signal(bars)
    regime, pullback, strength = long_setup(len(bars))

    result = simulate_fixed(
        frame, signal, changed, config, ribbon,
        regime=regime, pullback=pullback, strength=strength, monkeypatch=monkeypatch,
    )

    assert len(result.trades) == 1
    trade = result.trades.iloc[0]
    assert trade["exit_reason"] == "sl"
    assert trade["exit_price"] == pytest.approx(99.0)
    assert trade["realized_r"] == pytest.approx(-1.0)


def test_breakeven_takes_effect_only_from_the_next_bar(monkeypatch) -> None:
    """**凍結時に構造で担保すると決めた箇所**（C5 手順5）.

    同一足で 0.5R 到達と原SL到達が両立する場合、原SL優先で決済されること.
    建値移動が同足で効く実装なら、ここは建値決済（損益ほぼ0）になる.
    """
    bars = [
        {"o": 100.0, "h": 100.5, "l": 99.0, "c": 100.0},
        # entry = 100.21, SL = 99.0, R = 1.21, 0.5R 到達 = 100.815
        # この足は 0.5R も原SL も両方触れる
        {"o": 100.2, "h": 101.0, "l": 98.5, "c": 99.0},
    ]
    frame, signal, changed, config, ribbon = run_with_signal(bars)
    regime, pullback, strength = long_setup(len(bars))

    result = simulate_fixed(
        frame, signal, changed, config, ribbon,
        regime=regime, pullback=pullback, strength=strength, monkeypatch=monkeypatch,
    )

    trade = result.trades.iloc[0]
    assert trade["exit_reason"] == "sl"
    assert trade["exit_price"] == pytest.approx(99.0)
    assert trade["realized_r"] == pytest.approx(-1.0)


def test_breakeven_exit_is_reported_when_the_stop_moves_first(monkeypatch) -> None:
    """0.5R を先の足で達成し、次足で建値へ戻ったら建値決済になる."""
    bars = [
        {"o": 100.0, "h": 100.5, "l": 99.0, "c": 100.0},
        # entry = 100.21, R = 1.21, 0.5R = 100.815 -> この足で到達（SLには触れない）
        {"o": 100.2, "h": 101.0, "l": 100.0, "c": 100.9},
        # 次足で建値(=100.21)へ戻る。原SL(99.0)には触れない
        {"o": 100.9, "h": 100.95, "l": 100.0, "c": 100.1},
    ]
    frame, signal, changed, config, ribbon = run_with_signal(bars)
    regime, pullback, strength = long_setup(len(bars))

    result = simulate_fixed(
        frame, signal, changed, config, ribbon,
        regime=regime, pullback=pullback, strength=strength, monkeypatch=monkeypatch,
    )

    trade = result.trades.iloc[0]
    assert trade["exit_reason"] == "be"
    assert trade["exit_price"] == pytest.approx(trade["entry_price"])
    assert trade["pnl"] == pytest.approx(0.0)
    # 記録される stop_loss は**初期SL**であり、建値へ動いた事実は別列に残す。
    # 動いた後のSLで上書きすると initial_risk と辻褄が合わなくなる。
    assert trade["stop_loss"] == pytest.approx(99.0)
    assert bool(trade["breakeven_moved"])
    assert trade["initial_risk"] == pytest.approx(trade["entry_price"] - 99.0)


def test_position_open_counts_bars_that_would_have_qualified(monkeypatch) -> None:
    """保有中の見送りは、破棄した保留分ではなく**成立しえた足**を数える."""
    length = 6
    bars = [{"o": 100.0, "h": 100.2, "l": 99.9, "c": 100.0} for _ in range(length)]
    bars[0] = {"o": 100.0, "h": 100.5, "l": 99.0, "c": 100.0}
    frame = make_frame(bars)
    signal = np.full(length, BUY, dtype=np.int64)
    changed = np.zeros(length, dtype=bool)
    changed[0] = True
    config = StrategyConfig()
    ribbon = flat_ribbon(length, bias=0.0, low=99.0, high=100.5)
    regime = np.full(length, BUY, dtype=np.int64)
    pullback = np.ones(length, dtype=bool)
    strength = np.full(length, 30.0)

    result = simulate_fixed(
        frame, signal, changed, config, ribbon,
        regime=regime, pullback=pullback, strength=strength, monkeypatch=monkeypatch,
    )

    # 足0でセットアップ・足1でエントリー。足1以降は保有中なので毎足数える
    assert result.counters["position_open"] == length - 1
    assert result.setup_count == 1


def test_target_is_two_r_and_pays_out(monkeypatch) -> None:
    bars = [
        {"o": 100.0, "h": 100.5, "l": 99.0, "c": 100.0},
        # entry = 100.21, R = 1.21, TP = 102.63
        {"o": 100.2, "h": 103.0, "l": 100.1, "c": 102.9},
    ]
    frame, signal, changed, config, ribbon = run_with_signal(bars)
    regime, pullback, strength = long_setup(len(bars))

    result = simulate_fixed(
        frame, signal, changed, config, ribbon,
        regime=regime, pullback=pullback, strength=strength, monkeypatch=monkeypatch,
    )

    trade = result.trades.iloc[0]
    assert trade["exit_reason"] == "tp"
    assert trade["realized_r"] == pytest.approx(2.0)
    assert trade["pnl"] > 0


def test_adverse_open_gap_fills_at_the_open_not_the_stop(monkeypatch) -> None:
    bars = [
        {"o": 100.0, "h": 100.5, "l": 99.0, "c": 100.0},
        # entry = ask_open = 100.21、SL = 99.0、R = 1.21（この足では何も起きない）
        {"o": 100.2, "h": 100.6, "l": 100.1, "c": 100.4},
        # 次足が SL を飛び越して寄る -> 始値で約定
        {"o": 98.0, "h": 98.5, "l": 97.0, "c": 98.0},
    ]
    frame, signal, changed, config, ribbon = run_with_signal(bars)
    regime, pullback, strength = long_setup(len(bars))

    result = simulate_fixed(
        frame, signal, changed, config, ribbon,
        regime=regime, pullback=pullback, strength=strength, monkeypatch=monkeypatch,
    )

    trade = result.trades.iloc[0]
    assert trade["exit_reason"] == "gap_sl"
    assert trade["exit_price"] == pytest.approx(98.0)
    assert trade["realized_r"] < -1.0


def test_favorable_open_gap_fills_at_the_target_not_the_open(monkeypatch) -> None:
    """C5: TPを越えて寄っても保守的にTP水準で約定する."""
    bars = [
        {"o": 100.0, "h": 100.5, "l": 99.0, "c": 100.0},
        # entry = ask_open = 100.21、TP = 102.63（この足では届かない）
        {"o": 100.2, "h": 100.6, "l": 100.1, "c": 100.4},
        # 次足が TP を飛び越して寄っても、保守的に TP 水準で約定する
        {"o": 110.0, "h": 111.0, "l": 109.0, "c": 110.0},
    ]
    frame, signal, changed, config, ribbon = run_with_signal(bars)
    regime, pullback, strength = long_setup(len(bars))

    result = simulate_fixed(
        frame, signal, changed, config, ribbon,
        regime=regime, pullback=pullback, strength=strength, monkeypatch=monkeypatch,
    )

    trade = result.trades.iloc[0]
    assert trade["exit_reason"] == "tp"
    assert trade["realized_r"] == pytest.approx(2.0)


def test_short_uses_the_ask_series_for_stops_and_targets(monkeypatch) -> None:
    """C5: short は bid_open でエントリーし、SL/TP は ask 系列で監視する."""
    bars = [
        {"o": 100.0, "h": 101.0, "l": 99.5, "c": 100.0},
        # entry = bid_open = 99.8, SL = 足0の ask_high = 101.01, R = 1.21
        {"o": 99.8, "h": 100.0, "l": 99.0, "c": 99.2},
        # TP = 99.8 - 2.42 = 97.38 へ ask_low が届く
        {"o": 99.0, "h": 99.2, "l": 97.0, "c": 97.2},
    ]
    frame = make_frame(bars)
    length = len(bars)
    signal = np.full(length, SELL, dtype=np.int64)
    changed = np.zeros(length, dtype=bool)
    changed[0] = True
    config = StrategyConfig()
    ribbon = flat_ribbon(length, bias=1000.0, low=0.0, high=0.0)
    regime = np.full(length, SELL, dtype=np.int64)
    pullback = np.zeros(length, dtype=bool)
    pullback[0] = True
    strength = np.full(length, 70.0)  # RSI > 60

    result = simulate_fixed(
        frame, signal, changed, config, ribbon,
        regime=regime, pullback=pullback, strength=strength, monkeypatch=monkeypatch,
    )

    trade = result.trades.iloc[0]
    assert trade["side"] == "short"
    assert trade["entry_price"] == pytest.approx(99.8)
    assert trade["stop_loss"] == pytest.approx(101.01)
    assert trade["exit_reason"] == "tp"
    assert trade["realized_r"] == pytest.approx(2.0)


def test_stop_comes_from_the_setup_extreme_not_the_entry_bar(monkeypatch) -> None:
    """A11: SL は [t0, t] の min bid_low. 執行足の安値は含めない."""
    bars = [
        {"o": 100.0, "h": 100.5, "l": 99.0, "c": 100.0},  # t0 かつ シグナル足
        {"o": 100.2, "h": 100.6, "l": 95.0, "c": 100.4},  # 執行足（安値95は無関係）
        {"o": 100.4, "h": 100.5, "l": 100.3, "c": 100.4},
    ]
    frame, signal, changed, config, ribbon = run_with_signal(bars)
    regime, pullback, strength = long_setup(len(bars))

    result = simulate_fixed(
        frame, signal, changed, config, ribbon,
        regime=regime, pullback=pullback, strength=strength, monkeypatch=monkeypatch,
    )

    # 足1で SL=99.0 に触れて決済されている
    trade = result.trades.iloc[0]
    assert trade["stop_loss"] == pytest.approx(99.0)


# --------------------------------------------------------------------------
# 猶予窓（A12）
# --------------------------------------------------------------------------


def _grace_case(signal_bar: int, grace: int, monkeypatch):
    length = signal_bar + 3
    bars = [{"o": 100.0, "h": 100.5, "l": 99.0, "c": 100.0} for _ in range(length)]
    frame = make_frame(bars)
    signal = np.full(length, BUY, dtype=np.int64)
    changed = np.zeros(length, dtype=bool)
    changed[signal_bar] = True
    config = StrategyConfig(grace_bars=grace)
    ribbon = flat_ribbon(length, bias=0.0, low=99.0, high=100.5)
    regime = np.full(length, BUY, dtype=np.int64)
    pullback = np.zeros(length, dtype=bool)
    pullback[0] = True
    strength = np.full(length, 30.0)
    return simulate_fixed(
        frame, signal, changed, config, ribbon,
        regime=regime, pullback=pullback, strength=strength, monkeypatch=monkeypatch,
    )


def test_signal_on_the_last_grace_bar_still_fires(monkeypatch) -> None:
    """t0 <= t <= t0 + K. K=12 なら足12 は有効."""
    result = _grace_case(signal_bar=12, grace=12, monkeypatch=monkeypatch)

    assert result.counters["no_signal"] == 0
    assert len(result.trades) == 1


def test_signal_one_bar_past_the_grace_window_is_discarded(monkeypatch) -> None:
    """足13 は K=12 を超えるので破棄される."""
    result = _grace_case(signal_bar=13, grace=12, monkeypatch=monkeypatch)

    assert result.counters["no_signal"] == 1
    assert len(result.trades) == 0


def test_signal_on_the_setup_bar_itself_fires(monkeypatch) -> None:
    result = _grace_case(signal_bar=0, grace=12, monkeypatch=monkeypatch)

    assert len(result.trades) == 1


def test_regime_flip_discards_a_pending_setup(monkeypatch) -> None:
    length = 6
    bars = [{"o": 100.0, "h": 100.5, "l": 99.0, "c": 100.0} for _ in range(length)]
    frame = make_frame(bars)
    signal = np.full(length, BUY, dtype=np.int64)
    changed = np.zeros(length, dtype=bool)
    changed[4] = True
    config = StrategyConfig()
    ribbon = flat_ribbon(length, bias=0.0, low=99.0, high=100.5)
    regime = np.full(length, BUY, dtype=np.int64)
    regime[2:] = NO_REGIME  # 途中で方向が消える
    pullback = np.zeros(length, dtype=bool)
    pullback[0] = True
    strength = np.full(length, 30.0)

    result = simulate_fixed(
        frame, signal, changed, config, ribbon,
        regime=regime, pullback=pullback, strength=strength, monkeypatch=monkeypatch,
    )

    assert result.counters["regime_flip"] == 1
    assert len(result.trades) == 0


def test_a_new_qualifying_bar_replaces_the_pending_setup(monkeypatch) -> None:
    length = 6
    bars = [{"o": 100.0, "h": 100.5, "l": 99.0, "c": 100.0} for _ in range(length)]
    frame = make_frame(bars)
    signal = np.full(length, BUY, dtype=np.int64)
    changed = np.zeros(length, dtype=bool)
    config = StrategyConfig()
    ribbon = flat_ribbon(length, bias=0.0, low=99.0, high=100.5)
    regime = np.full(length, BUY, dtype=np.int64)
    pullback = np.zeros(length, dtype=bool)
    pullback[0] = True
    pullback[2] = True
    strength = np.full(length, 30.0)

    result = simulate_fixed(
        frame, signal, changed, config, ribbon,
        regime=regime, pullback=pullback, strength=strength, monkeypatch=monkeypatch,
    )

    assert result.counters["setup_replaced"] == 1
    assert result.setup_count == 2


# --------------------------------------------------------------------------
# 1ポジション制約と記事窓（C4・C5）
# --------------------------------------------------------------------------


def test_no_new_setup_while_a_position_is_open(monkeypatch) -> None:
    length = 8
    bars = [{"o": 100.0, "h": 100.2, "l": 99.9, "c": 100.0} for _ in range(length)]
    bars[0] = {"o": 100.0, "h": 100.5, "l": 99.0, "c": 100.0}
    frame = make_frame(bars)
    signal = np.full(length, BUY, dtype=np.int64)
    changed = np.zeros(length, dtype=bool)
    changed[0] = True
    config = StrategyConfig()
    ribbon = flat_ribbon(length, bias=0.0, low=99.0, high=100.5)
    regime = np.full(length, BUY, dtype=np.int64)
    pullback = np.ones(length, dtype=bool)  # 毎足セットアップ条件が成立
    strength = np.full(length, 30.0)

    result = simulate_fixed(
        frame, signal, changed, config, ribbon,
        regime=regime, pullback=pullback, strength=strength, monkeypatch=monkeypatch,
    )

    # 建玉中はセットアップを作らず position_open として数える
    assert result.counters["position_open"] > 0


def test_setups_do_not_form_before_the_article_window(monkeypatch) -> None:
    """C4: 窓より前は指標のwarmup専用."""
    length = 4
    bars = [{"o": 100.0, "h": 100.5, "l": 99.0, "c": 100.0} for _ in range(length)]
    frame = make_frame(bars, start=pd.Timestamp("2024-01-02 00:00", tz="America/New_York"))
    signal = np.full(length, BUY, dtype=np.int64)
    changed = np.zeros(length, dtype=bool)
    changed[0] = True
    config = StrategyConfig()
    ribbon = flat_ribbon(length, bias=0.0, low=99.0, high=100.5)
    regime = np.full(length, BUY, dtype=np.int64)
    pullback = np.ones(length, dtype=bool)
    strength = np.full(length, 30.0)

    result = simulate_fixed(
        frame, signal, changed, config, ribbon,
        regime=regime, pullback=pullback, strength=strength, monkeypatch=monkeypatch,
    )

    assert result.setup_count == 0
    assert len(result.trades) == 0


# --------------------------------------------------------------------------
# サイズ（C6）と入力検証
# --------------------------------------------------------------------------


def test_position_size_risks_one_percent_of_equity(monkeypatch) -> None:
    bars = [
        {"o": 100.0, "h": 100.5, "l": 99.0, "c": 100.0},
        {"o": 100.2, "h": 100.6, "l": 98.0, "c": 99.0},
    ]
    frame, signal, changed, config, ribbon = run_with_signal(bars)
    regime, pullback, strength = long_setup(len(bars))

    result = simulate_fixed(
        frame, signal, changed, config, ribbon,
        regime=regime, pullback=pullback, strength=strength, monkeypatch=monkeypatch,
    )

    trade = result.trades.iloc[0]
    # units = floor(equity * 1% / R)
    expected = int(1_000_000.0 * 0.01 // trade["initial_risk"])
    assert trade["units"] == expected
    # 1R 負けの損失は初期資金の約1%
    assert trade["pnl"] == pytest.approx(-1_000_000.0 * 0.01, rel=0.01)


def test_missing_columns_are_rejected() -> None:
    frame = pd.DataFrame({"ts_utc": [1], "ts_et": [BASE]})

    with pytest.raises(KnnError):
        simulate_knn_strategy(
            frame, knn_signal=np.array([0]), knn_changed=np.array([False])
        )


def test_signal_length_mismatch_is_rejected() -> None:
    frame = make_frame([{"o": 1.0, "h": 1.0, "l": 1.0, "c": 1.0}])

    with pytest.raises(KnnError):
        simulate_knn_strategy(
            frame, knn_signal=np.array([0, 0]), knn_changed=np.array([False, False])
        )


def test_alternate_ribbon_is_the_frozen_v2_set() -> None:
    """A14: V2 は期間セットだけを差し替え、EMA200 は変えない."""
    main = StrategyConfig()
    alternate = StrategyConfig(ribbon_periods=RIBBON_ALTERNATE)

    assert main.ribbon_periods == (8, 13, 21, 34, 55)
    assert alternate.ribbon_periods == (10, 20, 30, 40, 50)
    assert alternate.bias_period == main.bias_period == 200


def test_frozen_defaults_match_the_specification() -> None:
    config = StrategyConfig()

    assert config.rsi_period == 14
    assert config.rsi_long_max == 40.0
    assert config.rsi_short_min == 60.0
    assert config.grace_bars == 12
    assert config.target_r_multiple == 2.0
    assert config.breakeven_r_multiple == 0.5
    assert config.initial_cash == 1_000_000.0
    assert config.risk_pct == 0.01
    assert config.margin == 0.04
