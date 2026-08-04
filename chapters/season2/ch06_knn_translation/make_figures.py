"""S2-6 — 記事図の生成（工程13〜14）.

入力は **evidence pack の manifest**（`results/reference/ch06_knn_translation/
manifest.json`）のみ。manifest は版管理され分離hashで固定されているので、
図は「一つの正本」から何度でも同じものを再生成できる。

図1: 選ばれた点の距離パーセンタイル分布（主版 / V1）
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

# 検証済みパレット（validate_palette.js: ALL CHECKS PASS）
SURFACE = "#fcfcfb"
INK = "#0b0b0b"
INK_SECONDARY = "#52514e"
MUTED = "#898781"
GRID = "#e1e0d9"
AXIS = "#c3c2b7"
SERIES_MAIN = "#2a78d6"   # categorical slot 1 (blue)
SERIES_V1 = "#eb6834"     # categorical slot 2 (orange)

FONT = ["Hiragino Sans", "Yu Gothic", "Noto Sans CJK JP", "system-ui", "sans-serif"]

PANELS = (
    ("main", "コードどおり（走査中の最大を更新した点）", SERIES_MAIN),
    ("v1_true_knn", "距離の小さい順にk個", SERIES_V1),
)


def _as_histogram_input(payload: dict) -> dict:
    """manifest からヒストグラム入力を取り出す（旧形式の素材JSONも受ける）."""
    if "bin_edges" in payload:
        return payload
    variants = payload["variants"]
    first = variants[PANELS[0][0]]["distance_percentile"]["histogram"]
    return {
        "bin_edges": first["bin_edges"],
        "variants": {
            key: {
                "total": variants[key]["distance_percentile"]["count"],
                "share_pct": variants[key]["distance_percentile"]["histogram"]["share_pct"],
            }
            for key, _, _ in PANELS
        },
    }


def build(data: dict, out_path: Path) -> None:
    edges = np.asarray(data["bin_edges"], dtype=float)
    centres = (edges[:-1] + edges[1:]) / 2.0
    width = (edges[1] - edges[0]) * 0.86  # 2px相当の間隙をビン間に残す

    plt.rcParams["font.family"] = FONT
    plt.rcParams["axes.unicode_minus"] = False

    figure, axes = plt.subplots(
        2, 1, figsize=(8.4, 5.6), sharex=True, sharey=True,
        facecolor=SURFACE, gridspec_kw={"hspace": 0.42},
    )

    for axis, (key, label, colour) in zip(axes, PANELS):
        series = data["variants"][key]
        share = np.asarray(series["share_pct"], dtype=float)

        axis.set_facecolor(SURFACE)
        axis.bar(centres, share, width=width, color=colour, linewidth=0, zorder=3)

        axis.set_title(
            f"{label}（{series['total']:,} 回）",
            fontsize=11, color=INK, loc="left", pad=8,
        )
        axis.set_ylim(0, 100)
        axis.set_yticks([0, 25, 50, 75, 100])
        axis.yaxis.grid(True, color=GRID, linewidth=0.8, zorder=0)
        axis.set_axisbelow(True)
        for side in ("top", "right"):
            axis.spines[side].set_visible(False)
        for side in ("left", "bottom"):
            axis.spines[side].set_color(AXIS)
            axis.spines[side].set_linewidth(0.8)
        axis.tick_params(colors=MUTED, labelsize=9, length=0)

        # 最頻ビンだけを直接ラベルする（全点に数字を置かない）
        peak = int(np.argmax(share))
        label_text = f"{share[peak]:.1f}%"
        if share[peak] > 85.0:
            # 天井近くのバーは、上へ出すとタイトルへ衝突する。ビン幅は2%しか
            # ないので棒の内側にも入らない。棒の**横**へ、頭を揃えて置く。
            axis.annotate(
                label_text,
                xy=(centres[peak], share[peak]),
                xytext=(10 if centres[peak] < 50 else -10, 0),
                textcoords="offset points",
                ha="left" if centres[peak] < 50 else "right", va="top",
                fontsize=10, color=INK, fontweight="bold",
            )
        else:
            # 端のビンは中央揃えだと図の外へはみ出すので、内向きへ寄せる
            align = "right" if centres[peak] > 90 else "left" if centres[peak] < 10 else "center"
            axis.annotate(
                label_text,
                xy=(centres[peak], share[peak]),
                xytext=(0, 5), textcoords="offset points",
                ha=align, va="bottom",
                fontsize=10, color=INK, fontweight="bold",
            )

    axes[-1].set_xlim(0, 100)
    axes[-1].set_xticks([0, 25, 50, 75, 100])
    axes[-1].set_xlabel(
        "その足の距離分布のなかでの順位（パーセンタイル）",
        fontsize=10, color=INK_SECONDARY, labelpad=8,
    )
    axes[0].set_ylabel("選択の割合 (%)", fontsize=10, color=INK_SECONDARY)
    axes[1].set_ylabel("選択の割合 (%)", fontsize=10, color=INK_SECONDARY)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(out_path, dpi=200, facecolor=SURFACE, bbox_inches="tight")
    plt.close(figure)


def main() -> int:
    repo_root = Path(__file__).resolve().parents[3]
    default_in = (
        repo_root / "results" / "reference" / "ch06_knn_translation" / "manifest.json"
    )
    parser = argparse.ArgumentParser(description="Rebuild the S2-6 figures.")
    parser.add_argument("--input", type=Path, default=default_in)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()

    payload = json.loads(args.input.read_text(encoding="utf-8"))
    data = _as_histogram_input(payload)
    build(data, args.out)
    for key, label, _ in PANELS:
        series = data["variants"][key]
        share = np.asarray(series["share_pct"], dtype=float)
        edges = np.asarray(data["bin_edges"], dtype=float)
        peak = int(np.argmax(share))
        print(
            f"{key:12s} n={series['total']:>9,}  "
            f"peak bin [{edges[peak]:.0f},{edges[peak+1]:.0f}) = {share[peak]:.1f}%"
        )
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
