"""S2-6 工程7 — 補助3本の本走と距離パーセンタイル測定（G4）.

主版と補助3本へ**同一の約定モデル・期間・データ**を適用し、一因子ずつの
差だけを比較する。距離パーセンタイル（A18）は主版とV1を同一定義で測る。

**最良を選ばない。** 全件を掲載する。
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np


def find_repo_root(start: Path) -> Path:
    for candidate in (start, *start.parents):
        if (candidate / "pyproject.toml").is_file() and (candidate / "src").is_dir():
            return candidate
    raise RuntimeError("Could not find repository root")


REPO_ROOT = find_repo_root(Path(__file__).resolve().parent)
SRC_ROOT = REPO_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from bocchi_the_botter_repro.season2.knn_experiment import (  # noqa: E402
    VARIANTS,
    load_m15,
    run_variant,
)

PERCENTILE_VARIANTS = ("main", "v1_true_knn")


def describe(values: np.ndarray) -> dict[str, float | int]:
    """A18 の順位分布. 中央値・四分位・90以上の割合を出す."""
    if values.size == 0:
        return {"count": 0}
    return {
        "count": int(values.size),
        "min": float(values.min()),
        "p25": float(np.percentile(values, 25)),
        "median": float(np.median(values)),
        "p75": float(np.percentile(values, 75)),
        "max": float(values.max()),
        "mean": float(values.mean()),
        "share_at_or_above_90": float((values >= 90.0).mean() * 100.0),
        "share_at_or_below_10": float((values <= 10.0).mean() * 100.0),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Run all four S2-6 variants.")
    parser.add_argument("--db", required=True, type=Path)
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()

    before = args.db.expanduser().resolve().stat()
    m15 = load_m15(args.db)
    print(f"complete M15 bars: {len(m15)}")

    variants: dict[str, object] = {}
    for name in VARIANTS:
        record_percentile = name in PERCENTILE_VARIANTS
        result = run_variant(m15, name, record_distance_percentile=record_percentile)
        summary = result.summary
        variants[name] = {
            "signal_sha256": result.signal_sha256,
            "trades_sha256": result.trades_sha256,
            "summary": {key: getattr(summary, key) for key in summary.__slots__},
            "counters": result.strategy.counters,
            "segments": result.segments.to_dict(orient="records"),
            "exit_reasons": (
                result.strategy.trades["exit_reason"].value_counts().to_dict()
                if len(result.strategy.trades)
                else {}
            ),
            "selected_per_bar_mean": float(
                result.selected_count[result.training_size > 0].mean()
            ),
            "distance_percentile": (
                describe(result.distance_percentile) if record_percentile else None
            ),
        }
        print(
            f"{name:14s} trades={summary.trade_count:4d} "
            f"return={summary.return_pct:8.3f}%  "
            f"pos_seg={summary.positive_segments}/5  "
            f"criterion={summary.criterion}"
        )
        if record_percentile:
            stats = variants[name]["distance_percentile"]
            print(
                f"{'':14s} distance percentile: median={stats['median']:.1f} "
                f"p25={stats['p25']:.1f} p75={stats['p75']:.1f} "
                f">=90: {stats['share_at_or_above_90']:.1f}%  "
                f"<=10: {stats['share_at_or_below_10']:.1f}%"
            )

    after = args.db.expanduser().resolve().stat()
    if (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
        parser.error("SQLite changed during the run; retry a stable snapshot")

    payload = {"m15_bars": int(len(m15)), "variants": variants}
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(
            json.dumps(payload, indent=2, ensure_ascii=False, default=str) + "\n",
            encoding="utf-8",
        )
        print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
