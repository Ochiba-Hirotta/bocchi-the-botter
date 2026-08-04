"""S2-6 工程8 — 全4本を二度走らせ、row-free evidence pack を固定する（G5）.

出力は集計値のみ。SQLite・市場行・個別価格・個別timestamp・credential・
絶対path を manifest へ入れない。
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np


def find_repo_root(start: Path) -> Path:
    for candidate in (start, *start.parents):
        if (candidate / "pyproject.toml").is_file() and (candidate / "src").is_dir():
            return candidate
    raise RuntimeError("Could not find repository root")


CHAPTER_DIR = Path(__file__).resolve().parent
REPO_ROOT = find_repo_root(CHAPTER_DIR)
SRC_ROOT = REPO_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from bocchi_the_botter_repro.season2.knn_evidence import (  # noqa: E402
    build_evidence_manifest,
    stage8_code_paths,
    variant_evidence,
    verify_evidence_pack,
    write_evidence_pack,
)
from bocchi_the_botter_repro.season2.knn_experiment import (  # noqa: E402
    EXTRACTION_END,
    EXTRACTION_START,
    INSTRUMENT,
    MINIMUM_SAMPLE_SIZE,
    VARIANTS,
    load_m15,
    run_variant,
)
from bocchi_the_botter_repro.season2.knn_ml import (  # noqa: E402
    RIBBON_ALTERNATE,
    RIBBON_MAIN,
    KnnConfig,
    StrategyConfig,
    neighbour_count,
)
from bocchi_the_botter_repro.season2.minute_data import (  # noqa: E402
    SOURCE,
    audit_m5_frame,
    git_code_commit,
    load_m5_candles,
    parse_m5_boundary,
)
from bocchi_the_botter_repro.season2.orb_m15 import (  # noqa: E402
    ARTICLE_WINDOW_END_EXCLUSIVE,
    ARTICLE_WINDOW_START,
    N_SEGMENTS,
    SEGMENT_DAYS,
    WINDOW_DAYS,
)

DEFAULT_REFERENCE_DIR = REPO_ROOT / "results" / "reference" / CHAPTER_DIR.name
PERCENTILE_VARIANTS = ("main", "v1_true_knn")


HISTOGRAM_BIN_EDGES = np.arange(0, 101, 2.0)


def describe(values: np.ndarray) -> dict[str, float | int]:
    counts, _ = np.histogram(values, bins=HISTOGRAM_BIN_EDGES)
    return {
        "count": int(values.size),
        "histogram": {
            "bin_edges": HISTOGRAM_BIN_EDGES.tolist(),
            "share_pct": (counts / max(int(values.size), 1) * 100.0).round(6).tolist(),
        },
        "min": float(values.min()),
        "p25": float(np.percentile(values, 25)),
        "median": float(np.median(values)),
        "p75": float(np.percentile(values, 75)),
        "max": float(values.max()),
        "mean": float(values.mean()),
        "share_at_or_above_90": float((values >= 90.0).mean() * 100.0),
        "share_at_or_below_10": float((values <= 10.0).mean() * 100.0),
    }


def frozen_parameters() -> dict[str, object]:
    knn = KnnConfig()
    strategy = StrategyConfig()
    return {
        "spec": "project/plans/S2-6_kNN_翻訳と検証設計.md",
        "knn": {
            "indicator_set": "All (RSI/CCI/ROC/minimax volume)",
            "long_window": knn.long_window,
            "short_window": knn.short_window,
            "base_k": knn.base_k,
            "k": neighbour_count(knn.base_k),
            "selection": knn.selection,
            "training": "cumulative from the first in-window bar",
            "label": "sign of the previous close minus the current close",
            "causality": "evaluated on the closed bar, executed at the next open",
            "normalisation_added": False,
        },
        "strategy": {
            "bias_period": strategy.bias_period,
            "ribbon_periods_main": list(RIBBON_MAIN),
            "ribbon_periods_alternate": list(RIBBON_ALTERNATE),
            "rsi_period": strategy.rsi_period,
            "rsi_long_max": strategy.rsi_long_max,
            "rsi_short_min": strategy.rsi_short_min,
            "grace_bars": strategy.grace_bars,
            "target_r_multiple": strategy.target_r_multiple,
            "breakeven_r_multiple": strategy.breakeven_r_multiple,
            "breakeven_effective_from": "next bar",
            "stop": "setup extreme over [t0, t], no buffer",
            "risk_pct": strategy.risk_pct,
            "margin": strategy.margin,
            "initial_cash": strategy.initial_cash,
            "costs": "spread only; commission, slippage and swap are zero",
        },
        "window": {
            "start_inclusive": ARTICLE_WINDOW_START.isoformat(),
            "end_exclusive": ARTICLE_WINDOW_END_EXCLUSIVE.isoformat(),
            "calendar_days": WINDOW_DAYS,
            "segments": N_SEGMENTS,
            "segment_days": SEGMENT_DAYS,
        },
        "criterion": {
            "minimum_sample": MINIMUM_SAMPLE_SIZE,
            "rule": "return_pct > 0 and positive_segments >= 3",
            "applies_to": "main only; companions are reported, not judged",
        },
    }


def main() -> int:
    parser = argparse.ArgumentParser(
        description="S2-6 stage 8: rebuild every variant twice and pin a row-free manifest."
    )
    parser.add_argument("--db", required=True, type=Path)
    parser.add_argument("--reference-dir", type=Path, default=DEFAULT_REFERENCE_DIR)
    args = parser.parse_args()

    before = args.db.expanduser().resolve().stat()

    start = parse_m5_boundary(EXTRACTION_START)
    end = parse_m5_boundary(EXTRACTION_END)
    m5 = load_m5_candles(
        args.db, source=SOURCE, instrument=INSTRUMENT,
        start_inclusive=start, end_exclusive=end,
    )
    m5_audit = audit_m5_frame(
        m5, source=SOURCE, instrument=INSTRUMENT,
        start_inclusive=start, end_exclusive=end,
    )
    m15 = load_m15(args.db)

    variants: dict[str, dict] = {}
    reproducible = True
    for name in VARIANTS:
        record = name in PERCENTILE_VARIANTS
        first = run_variant(m15, name, record_distance_percentile=record)
        second = run_variant(m15, name, record_distance_percentile=False)
        identical = (
            first.signal_sha256 == second.signal_sha256
            and first.trades_sha256 == second.trades_sha256
        )
        reproducible = reproducible and identical
        variants[name] = variant_evidence(
            first,
            distance_percentile=describe(first.distance_percentile) if record else None,
        )
        print(
            f"{name:14s} trades={first.summary.trade_count:4d} "
            f"return={first.summary.return_pct:8.3f}%  reproducible={identical}"
        )

    code_paths = stage8_code_paths(REPO_ROOT, CHAPTER_DIR)
    chapter = f"chapters/season2/{CHAPTER_DIR.name}"
    commands = {
        "main": (
            f"python {chapter}/run_main.py --db \"$SOURCE_DB\" --variant main "
            f"--out outputs/{CHAPTER_DIR.name}/main_run.json"
        ),
        "comparison": (
            f"python {chapter}/run_comparison.py --db \"$SOURCE_DB\" "
            f"--out outputs/{CHAPTER_DIR.name}/comparison.json"
        ),
        "manifest": f"python {chapter}/build_manifest.py --db \"$SOURCE_DB\"",
    }

    manifest = build_evidence_manifest(
        db_path=args.db,
        m5_audit=m5_audit,
        m15_bar_count=len(m15),
        frozen=frozen_parameters(),
        variants=variants,
        reproducible=reproducible,
        code_commit=git_code_commit(REPO_ROOT),
        code_paths=code_paths,
        commands=commands,
    )

    after = args.db.expanduser().resolve().stat()
    if (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
        parser.error("SQLite changed during the evidence run; retry a stable snapshot")

    digest = write_evidence_pack(args.reference_dir, manifest)
    verify_evidence_pack(args.reference_dir, code_paths=code_paths)
    label = args.reference_dir.resolve().relative_to(REPO_ROOT).as_posix()
    print(f"wrote evidence pack: {label} sha256={digest}")
    print("verifier: passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
