"""S2-6 工程4 — kNN中核の人工fixtureテスト（**G2**）.

合否は**手計算できる人工fixture**に対して判定する. 実データの見た目で
合格にしない（S2-2 G4継承）.

中心の要求（工程書 §4 G2）:
    kNN中核は、手計算できる小標本で**コードどおり版と真のk近傍版が
    異なる点を選ぶこと**をテストで固定する.

仕様正本:
    ``project/plans/S2-6_kNN_翻訳と検証設計.md`` §2, §4, §5, §9
"""
from __future__ import annotations

import numpy as np
import pytest

from bocchi_the_botter_repro.season2.knn_ml import (
    BUY,
    CLEAR,
    SELL,
    SELECTION_RUNNING_MAX,
    SELECTION_TRUE_KNN,
    KnnConfig,
    KnnError,
    build_features,
    build_labels,
    neighbour_count,
    run_knn,
)

# base_k=5 -> floor(sqrt(5)) = 2. 手計算できる小さな k.
SMALL_K = KnnConfig(base_k=5)


def _flat(f1: list[float], labels: list[int]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """f2 を 0 に固定した1次元配置. 距離が |f1 差| に一致し手計算できる."""
    array = np.asarray(f1, dtype=np.float64)
    return array, np.zeros_like(array), np.asarray(labels, dtype=np.int64)


# --------------------------------------------------------------------------
# k とラベル
# --------------------------------------------------------------------------


def test_k_is_floor_sqrt_of_base_k() -> None:
    """原著 line 51. 既定 BaseK=252 -> k=15."""
    assert neighbour_count(252) == 15
    assert neighbour_count(5) == 2


def test_label_inverts_the_sign_of_the_last_completed_move() -> None:
    """A4: 上昇 -> SELL、下降 -> BUY、同値 -> CLEAR.

    ここを「同足の方向」と取り違えると符号が逆になる（工程1 §4.1）.
    """
    labels = build_labels([10.0, 11.0, 10.0, 10.0])

    assert labels[0] == CLEAR  # 先頭足は close[1] が無い
    assert labels[1] == SELL  # 10 -> 11 は上昇
    assert labels[2] == BUY  # 11 -> 10 は下降
    assert labels[3] == CLEAR  # 同値


def test_label_never_uses_a_future_bar() -> None:
    """先頭を除き、ラベルを1本ずらすと将来足由来の系列と一致しないこと."""
    close = np.array([10.0, 11.0, 12.0, 11.0, 13.0])
    labels = build_labels(close)
    forward = np.where(close[:-1] < close[1:], BUY, SELL)

    assert not np.array_equal(labels[1:], forward)


# --------------------------------------------------------------------------
# G2 の中心 — 二つの中核が異なる点を選ぶ
# --------------------------------------------------------------------------
#
# fixture: f1 = [0, 1, 2, 3, 100], f2 = 0, labels = [+1, -1, -1, -1, -1]
#
# 最終足（f1=100）での訓練配列との距離は [100, 99, 98, 97, 0].
#   コードどおり版: 走査中の最大を更新するのは添字0だけ -> {0}（ラベル +1）
#   真のk近傍(k=2): 最も近い2点は添字4(d=0)と添字3(d=97) -> {4, 3}（ともに -1）
# 選ぶ点も prediction の符号も逆になる.


FAR_FIXTURE_F1 = [0.0, 1.0, 2.0, 3.0, 100.0]
FAR_FIXTURE_LABELS = [BUY, SELL, SELL, SELL, SELL]


def test_running_max_selects_only_the_farthest_point_on_the_last_bar() -> None:
    f1, f2, labels = _flat(FAR_FIXTURE_F1, FAR_FIXTURE_LABELS)

    result = run_knn(f1, f2, labels, config=SMALL_K)

    # 各足で添字0（最遠側）だけが選ばれる
    assert result.selected_count[4] == 1
    # buffer には +1 だけが入り続ける
    assert result.prediction[4] == pytest.approx(2.0)
    assert result.signal[4] == BUY


def test_true_knn_selects_the_nearest_points_on_the_last_bar() -> None:
    f1, f2, labels = _flat(FAR_FIXTURE_F1, FAR_FIXTURE_LABELS)

    result = run_knn(
        f1, f2, labels, config=KnnConfig(base_k=5, selection=SELECTION_TRUE_KNN)
    )

    assert result.selected_count[4] == 2
    assert result.prediction[4] == pytest.approx(-2.0)
    assert result.signal[4] == SELL


def test_the_two_cores_disagree_on_the_same_fixture() -> None:
    """**G2の中心**: 同じ入力から選択点も符号も逆になる."""
    f1, f2, labels = _flat(FAR_FIXTURE_F1, FAR_FIXTURE_LABELS)

    as_written = run_knn(f1, f2, labels, config=SMALL_K)
    true_knn = run_knn(
        f1, f2, labels, config=KnnConfig(base_k=5, selection=SELECTION_TRUE_KNN)
    )

    assert as_written.signal[4] != true_knn.signal[4]
    assert np.sign(as_written.prediction[4]) == -np.sign(true_knn.prediction[4])


# --------------------------------------------------------------------------
# 持続バッファと maxdist のリセット（工程1 §4.2）
# --------------------------------------------------------------------------


def test_maxdist_resets_every_bar() -> None:
    """f1 = [0, 10, 1].

    足2（f1=1）の距離は [1, 9, 0]. 足ごとに maxdist が -999 へ戻るなら
    添字0（d=1）と添字1（d=9）の2点が選ばれる. もし maxdist が足を越えて
    持続していれば、足1で 10 に達しているため足2では何も選ばれない.
    """
    f1, f2, labels = _flat([0.0, 10.0, 1.0], [BUY, BUY, BUY])

    result = run_knn(f1, f2, labels, config=SMALL_K)

    assert result.selected_count[2] == 2


def test_predictions_buffer_persists_across_bars() -> None:
    """当該足の特徴量が NaN なら選択は0件になり、prediction は前足のまま.

    バッファが足ごとにクリアされる実装なら、ここで prediction は 0 になる.
    """
    f1, f2, labels = _flat([0.0, 1.0, np.nan, 3.0], [BUY, BUY, BUY, BUY])

    result = run_knn(f1, f2, labels, config=SMALL_K)

    assert result.selected_count[2] == 0
    assert result.prediction[2] == pytest.approx(result.prediction[1])
    assert result.prediction[2] != pytest.approx(0.0)


def test_true_knn_does_not_carry_a_buffer_between_bars() -> None:
    """V1 は足ごとに選び直す（A19）. NaN足では選択0件のまま prediction が 0 になる."""
    f1, f2, labels = _flat([0.0, 1.0, np.nan, 3.0], [BUY, BUY, BUY, BUY])

    result = run_knn(
        f1, f2, labels, config=KnnConfig(base_k=5, selection=SELECTION_TRUE_KNN)
    )

    assert result.selected_count[2] == 0
    assert result.prediction[2] == pytest.approx(0.0)


def test_nan_training_entries_are_never_selected() -> None:
    """訓練配列に入った NaN 点は running-max を更新せず push もされない.

    f1 = [NaN, 1, 2]、labels = [+1, -1, -1].
        足0: 距離 [NaN] -> 選択0件、buffer 空
        足1: 距離 [NaN, 0] -> 添字1 のみ選択、buffer = [-1]
        足2: 距離 [NaN, 1, 0] -> 添字1 のみ選択、buffer = [-1, -1]

    NaN のラベル(+1)は一度も入らない. 足2 の prediction が -2 になるのは
    バッファが足を越えて持続するためであり、選択件数は1件のままである.
    """
    f1, f2, labels = _flat([np.nan, 1.0, 2.0], [BUY, SELL, SELL])

    result = run_knn(f1, f2, labels, config=SMALL_K)

    assert result.selected_count.tolist() == [0, 1, 1]
    assert result.prediction[1] == pytest.approx(-1.0)
    assert result.prediction[2] == pytest.approx(-2.0)


# --------------------------------------------------------------------------
# 訓練配列（A6）
# --------------------------------------------------------------------------


def test_training_array_includes_the_current_bar_before_the_scan() -> None:
    """原著 line 112-117 が 128-141 より前にある（工程1 §4.3）."""
    f1, f2, labels = _flat([0.0, 1.0, 2.0], [BUY, BUY, BUY])

    result = run_knn(f1, f2, labels, config=SMALL_K)

    assert result.training_size.tolist() == [1, 2, 3]


def test_first_bar_selects_its_own_label_because_self_distance_is_zero() -> None:
    f1, f2, labels = _flat([5.0, 6.0], [SELL, BUY])

    result = run_knn(f1, f2, labels, config=SMALL_K)

    assert result.selected_count[0] == 1
    assert result.prediction[0] == pytest.approx(float(SELL))


def test_bars_before_evaluation_start_are_not_pushed_and_stay_clear() -> None:
    """A6: warmup区間は訓練配列へ入らない."""
    f1, f2, labels = _flat([0.0, 1.0, 2.0, 3.0], [BUY, BUY, SELL, SELL])

    result = run_knn(f1, f2, labels, config=SMALL_K, evaluation_start=2)

    assert result.training_size.tolist() == [0, 0, 1, 2]
    assert result.signal[0] == CLEAR
    assert result.signal[1] == CLEAR
    assert result.prediction[1] == pytest.approx(0.0)


def test_rolling_training_window_caps_the_array(
) -> None:
    """V3（A16）: 直近N本だけを走査する."""
    f1, f2, labels = _flat([0.0, 1.0, 2.0, 3.0, 4.0], [BUY] * 5)

    result = run_knn(f1, f2, labels, config=KnnConfig(base_k=5, training_window=2))

    assert result.training_size.tolist() == [1, 2, 2, 2, 2]


# --------------------------------------------------------------------------
# シグナル（A5・工程1 §4.7）
# --------------------------------------------------------------------------


def test_signal_holds_the_previous_value_when_prediction_is_zero() -> None:
    """原著 line 163 の ``nz(signal[1])``. CLEAR へ戻らない."""
    f1, f2, labels = _flat([0.0, 1.0], [BUY, SELL])

    result = run_knn(
        f1, f2, labels, config=KnnConfig(base_k=5, selection=SELECTION_TRUE_KNN)
    )

    # 足1 は最近傍2点 = 添字0(+1) と 添字1(-1) -> prediction 0
    assert result.prediction[1] == pytest.approx(0.0)
    assert result.signal[1] == BUY  # 足0 の BUY を維持し CLEAR へ戻らない


def test_changed_marks_only_transitions() -> None:
    f1, f2, labels = _flat(FAR_FIXTURE_F1, FAR_FIXTURE_LABELS)

    result = run_knn(
        f1, f2, labels, config=KnnConfig(base_k=5, selection=SELECTION_TRUE_KNN)
    )

    transitions = np.flatnonzero(result.changed)
    for index in transitions:
        assert result.signal[index] != result.signal[index - 1]
    assert not result.changed[0]


def test_signal_is_evaluated_on_the_closing_bar_and_not_shifted(
) -> None:
    """A5: 本関数は執行を行わない. signal は評価足の添字に載る.

    執行（次足始値）は戦略層の責務であり、ここで先にずらさない.
    """
    f1, f2, labels = _flat([0.0, 1.0, 2.0], [SELL, SELL, SELL])

    result = run_knn(f1, f2, labels, config=SMALL_K)

    assert result.signal[0] == SELL  # 足0 の情報だけで足0 に載る


# --------------------------------------------------------------------------
# 距離パーセンタイル（A18）
# --------------------------------------------------------------------------


def test_distance_percentile_matches_the_hand_computed_ranks() -> None:
    """最終足の距離は [100, 99, 98, 97, 0]、有限5点.

    コードどおり版が選ぶのは d=100 -> 100以下は5点 -> 100.0
    真のk近傍が選ぶのは d=0 -> 1点 -> 20.0、d=97 -> 2点 -> 40.0
    """
    f1, f2, labels = _flat(FAR_FIXTURE_F1, FAR_FIXTURE_LABELS)

    as_written = run_knn(
        f1, f2, labels, config=SMALL_K, record_distance_percentile=True
    )
    true_knn = run_knn(
        f1,
        f2,
        labels,
        config=KnnConfig(base_k=5, selection=SELECTION_TRUE_KNN),
        record_distance_percentile=True,
    )

    last = as_written.distance_percentile_bar == 4
    assert as_written.distance_percentile[last].tolist() == [100.0]

    last = true_knn.distance_percentile_bar == 4
    assert sorted(true_knn.distance_percentile[last].tolist()) == [20.0, 40.0]


def test_distance_percentile_is_not_recorded_by_default() -> None:
    f1, f2, labels = _flat(FAR_FIXTURE_F1, FAR_FIXTURE_LABELS)

    result = run_knn(f1, f2, labels, config=SMALL_K)

    assert result.distance_percentile.size == 0


# --------------------------------------------------------------------------
# 特徴量（A3）
# --------------------------------------------------------------------------


def test_features_are_nan_until_every_component_exists() -> None:
    rng = np.random.default_rng(20260731)
    close = 150.0 + np.cumsum(rng.normal(0.0, 0.05, size=60))
    volume = rng.integers(100, 5000, size=60).astype(np.float64)

    f1, f2 = build_features(close, volume, long_window=28, short_window=14)

    assert np.isnan(f1[:28]).all()
    assert not np.isnan(f1[28])
    assert np.isnan(f2[:14]).all()
    assert not np.isnan(f2[14])


def test_build_features_rejects_mismatched_inputs() -> None:
    with pytest.raises(KnnError):
        build_features(np.zeros(5), np.zeros(4))


def test_run_knn_rejects_mismatched_inputs() -> None:
    with pytest.raises(KnnError):
        run_knn(np.zeros(5), np.zeros(5), np.zeros(4, dtype=np.int64))


def test_unknown_selection_is_rejected() -> None:
    with pytest.raises(KnnError):
        KnnConfig(selection="nearest")


def test_default_config_is_the_frozen_main_version() -> None:
    """A2・A3・A6 の既定値が主版であることを固定する."""
    config = KnnConfig()

    assert config.long_window == 28
    assert config.short_window == 14
    assert config.base_k == 252
    assert config.selection == SELECTION_RUNNING_MAX
    assert config.training_window is None
    assert neighbour_count(config.base_k) == 15


# --------------------------------------------------------------------------
# 評価の終了境界（C4・A18） — T12-01 の回帰
# --------------------------------------------------------------------------


def test_bars_after_evaluation_end_are_not_pushed() -> None:
    """C4: 訓練配列への push は窓内の足のみ.

    終了添字を渡さないと系列末尾まで push され、A18 の母集団
    （記事窓内の各足）と食い違う。
    """
    f1, f2, labels = _flat([0.0, 1.0, 2.0, 3.0, 4.0], [BUY] * 5)

    result = run_knn(f1, f2, labels, config=SMALL_K, evaluation_start=1, evaluation_end=3)

    assert result.training_size.tolist() == [0, 1, 2, 0, 0]


def test_bars_after_evaluation_end_are_not_recorded_in_the_distance_stats() -> None:
    """A18: 母集団は記事窓内の各足のみ."""
    f1, f2, labels = _flat([0.0, 1.0, 2.0, 3.0, 4.0], [BUY] * 5)

    result = run_knn(
        f1,
        f2,
        labels,
        config=SMALL_K,
        evaluation_start=0,
        evaluation_end=3,
        record_distance_percentile=True,
    )

    assert result.distance_percentile_bar.size > 0
    assert int(result.distance_percentile_bar.max()) < 3
    assert result.selected_count[3:].tolist() == [0, 0]


def test_signal_holds_its_last_value_after_evaluation_end() -> None:
    """評価を終えた足では新しい情報が無いので、シグナルは前値のまま."""
    f1, f2, labels = _flat([0.0, 1.0, 2.0, 3.0], [SELL, SELL, SELL, BUY])

    result = run_knn(f1, f2, labels, config=SMALL_K, evaluation_start=0, evaluation_end=2)

    assert result.signal[1] == SELL
    assert result.signal[2] == SELL
    assert result.signal[3] == SELL
    assert not result.changed[2:].any()


def test_evaluation_end_outside_the_series_is_rejected() -> None:
    f1, f2, labels = _flat([0.0, 1.0], [BUY, BUY])

    with pytest.raises(KnnError):
        run_knn(f1, f2, labels, config=SMALL_K, evaluation_start=1, evaluation_end=99)
    with pytest.raises(KnnError):
        run_knn(f1, f2, labels, config=SMALL_K, evaluation_start=1, evaluation_end=0)


def test_omitting_evaluation_end_still_runs_to_the_series_end() -> None:
    """fixture 用の既定. 本走は必ず終了添字を渡す（knn_experiment 側で強制）."""
    f1, f2, labels = _flat([0.0, 1.0, 2.0], [BUY] * 3)

    result = run_knn(f1, f2, labels, config=SMALL_K, evaluation_start=0)

    assert result.training_size.tolist() == [1, 2, 3]
