"""S2-6 工程3 — Pine 準拠指標の人工 fixture テスト（G2 の前半）.

合否は**手計算できる人工 fixture** に対して判定する. 実データの見た目で
合格にしない（S2-2 G4 継承）.

仕様正本:
    ``project/research/S2-6_工程1_データ契約継承と指標実装契約.md`` §3
    ``project/plans/S2-6_kNN_翻訳と検証設計.md`` §9 の 1（指標）
"""
from __future__ import annotations

import numpy as np
import pytest

from bocchi_the_botter_repro.common.backtest.indicators.atr import wilder_atr
from bocchi_the_botter_repro.common.backtest.indicators.pine import (
    PineIndicatorError,
    cci,
    ema,
    highest,
    lowest,
    minimax,
    pine_atr,
    rma,
    roc,
    rsi,
    sma,
)


# --------------------------------------------------------------------------
# 基底: sma / rma / ema
# --------------------------------------------------------------------------


def test_sma_warmup_is_nan_and_value_is_the_window_mean() -> None:
    result = sma([1.0, 2.0, 3.0, 4.0], 3)

    assert np.isnan(result[:2]).all()
    # (1+2+3)/3 = 2, (2+3+4)/3 = 3
    assert result[2] == pytest.approx(2.0)
    assert result[3] == pytest.approx(3.0)


def test_rma_seeds_with_the_sma_then_applies_wilder_smoothing() -> None:
    result = rma([1.0, 2.0, 3.0, 4.0], 3)

    assert np.isnan(result[:2]).all()
    # seed = (1+2+3)/3 = 2
    assert result[2] == pytest.approx(2.0)
    # ((3-1)*2 + 4)/3 = 8/3
    assert result[3] == pytest.approx(8.0 / 3.0)


def test_rma_skips_a_leading_nan_so_the_seed_moves_back() -> None:
    """RSI の u/d のように先頭が NaN の系列では seed 位置がずれる."""
    result = rma([np.nan, 1.0, 2.0, 3.0, 4.0], 3)

    assert np.isnan(result[:3]).all()
    # seed は添字 3 = (1+2+3)/3 = 2
    assert result[3] == pytest.approx(2.0)
    assert result[4] == pytest.approx(8.0 / 3.0)


def test_ema_seeds_with_the_sma_then_applies_alpha_two_over_p_plus_one() -> None:
    result = ema([1.0, 2.0, 3.0, 4.0], 3)

    assert np.isnan(result[:2]).all()
    # seed = 2, alpha = 2/(3+1) = 0.5 -> 0.5*4 + 0.5*2 = 3
    assert result[2] == pytest.approx(2.0)
    assert result[3] == pytest.approx(3.0)


def test_ema_and_rma_differ_so_the_smoothings_are_not_interchangeable() -> None:
    values = [1.0, 2.0, 3.0, 4.0]

    assert ema(values, 3)[3] != pytest.approx(rma(values, 3)[3])


def test_interior_nan_is_rejected_as_a_contract_violation() -> None:
    with pytest.raises(PineIndicatorError):
        rma([1.0, 2.0, np.nan, 4.0, 5.0], 2)


def test_period_below_one_is_rejected() -> None:
    with pytest.raises(PineIndicatorError):
        sma([1.0, 2.0], 0)


def test_series_shorter_than_the_period_is_all_nan() -> None:
    assert np.isnan(sma([1.0, 2.0], 3)).all()
    assert np.isnan(rma([1.0, 2.0], 3)).all()
    assert np.isnan(ema([1.0, 2.0], 3)).all()


# --------------------------------------------------------------------------
# highest / lowest — 当該バーを含む
# --------------------------------------------------------------------------


def test_highest_and_lowest_include_the_current_bar() -> None:
    values = [5.0, 1.0, 9.0, 3.0]

    assert highest(values, 3)[2] == pytest.approx(9.0)
    assert lowest(values, 3)[2] == pytest.approx(1.0)
    # 当該バーを含まない実装なら添字 3 は 9 のままになる
    assert highest(values, 3)[3] == pytest.approx(9.0)
    assert lowest(values, 3)[3] == pytest.approx(1.0)


def test_highest_window_excludes_bars_older_than_the_period() -> None:
    values = [50.0, 1.0, 2.0, 3.0]

    # 添字 3 の窓は [1, 2, 3] なので 50 は入らない
    assert highest(values, 3)[3] == pytest.approx(3.0)


# --------------------------------------------------------------------------
# RSI — rma 基底と境界
# --------------------------------------------------------------------------


def test_rsi_matches_the_hand_computed_wilder_values() -> None:
    """closes = [10, 11, 10, 12, 11], period = 3.

    u = [-, 1, 0, 2, 0] / d = [-, 0, 1, 0, 1]
    seed（添字 3）: rma_u = (1+0+2)/3 = 1, rma_d = (0+1+0)/3 = 1/3
        rs = 3        -> 100 - 100/4 = 75
    添字 4: rma_u = (2*1+0)/3 = 2/3, rma_d = (2*(1/3)+1)/3 = 5/9
        rs = 1.2      -> 100 - 100/2.2
    """
    result = rsi([10.0, 11.0, 10.0, 12.0, 11.0], 3)

    assert np.isnan(result[:3]).all()
    assert result[3] == pytest.approx(75.0)
    assert result[4] == pytest.approx(100.0 - 100.0 / 2.2)


def test_rsi_first_value_lands_one_bar_later_than_an_sma_of_the_same_period() -> None:
    """u/d が添字 1 から始まるため、RSI(p) の初出は添字 p."""
    values = [10.0, 11.0, 12.0, 13.0, 14.0]

    assert np.isnan(rsi(values, 3)[2])
    assert not np.isnan(rsi(values, 3)[3])
    assert not np.isnan(sma(values, 3)[2])


def test_rsi_saturates_at_one_hundred_when_there_is_no_downward_movement() -> None:
    result = rsi([1.0, 2.0, 3.0, 4.0, 5.0], 3)

    assert result[3] == pytest.approx(100.0)
    assert result[4] == pytest.approx(100.0)


def test_rsi_is_nan_when_the_series_is_flat() -> None:
    """rma(u) と rma(d) がともに 0 の境界（工程1 §3.7）."""
    result = rsi([7.0, 7.0, 7.0, 7.0, 7.0], 3)

    assert np.isnan(result).all()


def test_rsi_is_not_reproduced_by_an_sma_based_implementation() -> None:
    """rma 基底を SMA 基底へ取り違えると値が変わることを固定する."""
    values = [10.0, 11.0, 10.0, 12.0, 11.0, 13.0, 12.0, 14.0]
    period = 3

    delta = np.diff(values, prepend=np.nan)
    gain = np.where(np.isnan(delta), np.nan, np.maximum(delta, 0.0))
    loss = np.where(np.isnan(delta), np.nan, np.maximum(-delta, 0.0))
    sma_based = 100.0 - 100.0 / (1.0 + sma(gain, period) / sma(loss, period))

    actual = rsi(values, period)
    comparable = ~np.isnan(actual) & ~np.isnan(sma_based)

    assert comparable.any()
    assert not np.allclose(actual[comparable], sma_based[comparable])


# --------------------------------------------------------------------------
# CCI — 平均絶対偏差基底
# --------------------------------------------------------------------------


def test_cci_matches_the_hand_computed_mean_deviation_value() -> None:
    """closes = [10, 11, 12], period = 3.

    ma = 11, dev = (|10-11| + |11-11| + |12-11|)/3 = 2/3
    cci = (12 - 11) / (0.015 * 2/3) = 1 / 0.01 = 100
    """
    result = cci([10.0, 11.0, 12.0], 3)

    assert np.isnan(result[:2]).all()
    assert result[2] == pytest.approx(100.0)


def test_cci_uses_mean_absolute_deviation_not_standard_deviation() -> None:
    values = [10.0, 11.0, 12.0, 20.0, 13.0]
    period = 3

    moving_average = sma(values, period)
    window = np.lib.stride_tricks.sliding_window_view(np.asarray(values), period)
    std_based = (values - moving_average)[period - 1 :] / (
        0.015 * window.std(axis=1)
    )

    actual = cci(values, period)[period - 1 :]

    assert not np.allclose(actual, std_based)


def test_cci_is_nan_when_the_window_is_flat() -> None:
    """dev == 0 の境界（工程1 §3.7）."""
    result = cci([5.0, 5.0, 5.0, 5.0], 3)

    assert np.isnan(result).all()


# --------------------------------------------------------------------------
# ROC
# --------------------------------------------------------------------------


def test_roc_is_a_percentage_change_over_the_period() -> None:
    result = roc([10.0, 11.0, 12.0], 2)

    assert np.isnan(result[:2]).all()
    # 100 * (12 - 10) / 10 = 20
    assert result[2] == pytest.approx(20.0)


def test_roc_is_negative_when_price_falls() -> None:
    result = roc([10.0, 11.0, 8.0], 2)

    assert result[2] == pytest.approx(-20.0)


def test_roc_is_nan_when_the_reference_price_is_zero() -> None:
    result = roc([0.0, 1.0, 2.0], 2)

    assert np.isnan(result[2])


# --------------------------------------------------------------------------
# minimax — 原著 line 69-71
# --------------------------------------------------------------------------


def test_minimax_maps_the_window_range_onto_the_target_range() -> None:
    """原著の呼び出しは minimax(volume, p, 0, 99)."""
    result = minimax([10.0, 11.0, 12.0], 3, 0.0, 99.0)

    assert np.isnan(result[:2]).all()
    # hi = 12, lo = 10, x = 12 -> 99 * (12-10)/2 + 0 = 99
    assert result[2] == pytest.approx(99.0)


def test_minimax_returns_the_lower_bound_at_the_window_low() -> None:
    result = minimax([12.0, 11.0, 10.0], 3, 0.0, 99.0)

    assert result[2] == pytest.approx(0.0)


def test_minimax_is_bounded_by_the_target_range() -> None:
    rng = np.random.default_rng(20260730)
    values = rng.integers(1, 5000, size=200).astype(np.float64)

    result = minimax(values, 28, 0.0, 99.0)
    defined = result[~np.isnan(result)]

    assert defined.size > 0
    assert defined.min() >= 0.0
    assert defined.max() <= 99.0


def test_minimax_is_nan_when_the_window_is_flat() -> None:
    """hi == lo の境界（工程1 §3.7）."""
    result = minimax([3.0, 3.0, 3.0, 3.0], 3, 0.0, 99.0)

    assert np.isnan(result).all()


# --------------------------------------------------------------------------
# ATR — 既存実装の再利用であることの固定
# --------------------------------------------------------------------------


def test_pine_atr_delegates_to_the_existing_wilder_atr() -> None:
    """工程1 §3.5: 再実装せず ``wilder_atr`` をそのまま使う."""
    high = [2.0, 3.0, 4.0, 5.0, 6.0]
    low = [1.0, 2.0, 3.0, 4.0, 5.0]
    close = [1.5, 2.5, 3.5, 4.5, 5.5]

    np.testing.assert_array_equal(
        pine_atr(high, low, close, 3), wilder_atr(high, low, close, 3)
    )


def test_pine_atr_seed_is_the_mean_of_the_first_true_ranges() -> None:
    high = [2.0, 3.0, 4.0]
    low = [1.0, 2.0, 3.0]
    close = [1.5, 2.5, 3.5]

    # TR = [2-1, max(3-2, |3-1.5|, |2-1.5|), max(4-3, |4-2.5|, |3-2.5|)]
    #    = [1, 1.5, 1.5] -> seed(3) = 4/3
    result = pine_atr(high, low, close, 3)

    assert np.isnan(result[:2]).all()
    assert result[2] == pytest.approx(4.0 / 3.0)


# --------------------------------------------------------------------------
# 特徴量の組み立て（原著 line 84-106）に効く性質
# --------------------------------------------------------------------------


def test_feature_average_is_nan_until_every_component_is_defined() -> None:
    """f1 = avg(rsi, cci, roc, minimax) は NaN 伝播する（工程1 §4.4）.

    period=28 の 4 指標では、最後に定義されるのが RSI（添字 28）であり、
    f1 の初出もそこになる.
    """
    rng = np.random.default_rng(20260730)
    close = 150.0 + np.cumsum(rng.normal(0.0, 0.05, size=60))
    volume = rng.integers(100, 5000, size=60).astype(np.float64)
    period = 28

    components = np.vstack(
        [
            rsi(close, period),
            cci(close, period),
            roc(close, period),
            minimax(volume, period, 0.0, 99.0),
        ]
    )
    feature = components.mean(axis=0)

    assert np.isnan(feature[:period]).all()
    assert not np.isnan(feature[period])
    # RSI が最後発であることの確認（取り違えると初出位置が動く）
    assert np.isnan(rsi(close, period)[period - 1])
    assert not np.isnan(cci(close, period)[period - 1])


def test_feature_average_is_not_bounded_to_zero_hundred() -> None:
    """原著コメントの「normalized to [0,...,100]」は成立しない（工程1 §4.5）.

    正規化を追加しない凍結（A3）を、性質として固定する.
    """
    rng = np.random.default_rng(4)
    close = 150.0 + np.cumsum(rng.normal(0.0, 0.2, size=400))
    volume = rng.integers(100, 5000, size=400).astype(np.float64)
    period = 28

    components = np.vstack(
        [
            rsi(close, period),
            cci(close, period),
            roc(close, period),
            minimax(volume, period, 0.0, 99.0),
        ]
    )
    feature = components.mean(axis=0)
    defined = feature[~np.isnan(feature)]

    assert defined.size > 0
    assert defined.min() < 0.0 or defined.max() > 100.0
