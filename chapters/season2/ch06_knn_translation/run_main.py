"""S2-6 工程6 — 主版の本走と再現性検証（G3）.

同一DB・同一条件で**二度**走らせ、シグナル列とトレード列の SHA-256 が
一致することを要求する。
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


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
    load_m15,
    run_variant,
)


def main() -> int:
    parser = argparse.ArgumentParser(description="Run the S2-6 main version twice.")
    parser.add_argument("--db", required=True, type=Path, help="Read-only SQLite path")
    parser.add_argument("--variant", default="main")
    parser.add_argument("--out", type=Path, default=None, help="Summary JSON path")
    args = parser.parse_args()

    before = args.db.expanduser().resolve().stat()
    m15 = load_m15(args.db)
    print(f"complete M15 bars: {len(m15)}")

    runs = []
    for attempt in (1, 2):
        result = run_variant(m15, args.variant)
        runs.append(result)
        print(
            f"run {attempt}: trades={result.summary.trade_count} "
            f"setups={result.summary.setup_count} "
            f"signal_sha={result.signal_sha256[:16]} "
            f"trades_sha={result.trades_sha256[:16]}"
        )

    identical = (
        runs[0].signal_sha256 == runs[1].signal_sha256
        and runs[0].trades_sha256 == runs[1].trades_sha256
    )
    print(f"G3 reproducible: {identical}")

    after = args.db.expanduser().resolve().stat()
    if (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
        parser.error("SQLite changed during the run; retry a stable snapshot")

    summary = runs[0].summary
    payload = {
        "variant": summary.variant,
        "reproducible": identical,
        "signal_sha256": runs[0].signal_sha256,
        "trades_sha256": runs[0].trades_sha256,
        "m15_bars": int(len(m15)),
        "summary": {
            key: getattr(summary, key) for key in summary.__slots__
        },
        "counters": runs[0].strategy.counters,
        "segments": runs[0].segments.to_dict(orient="records"),
        "exit_reasons": (
            runs[0].strategy.trades["exit_reason"].value_counts().to_dict()
            if len(runs[0].strategy.trades)
            else {}
        ),
    }
    print(json.dumps(payload, indent=2, ensure_ascii=False, default=str))
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(
            json.dumps(payload, indent=2, ensure_ascii=False, default=str) + "\n",
            encoding="utf-8",
        )
    return 0 if identical else 1


if __name__ == "__main__":
    raise SystemExit(main())
