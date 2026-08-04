"""S2-6 工程8 — row-free evidence pack の検証テスト（**G5**）.

verifier は「行データをGitへ入れない」境界そのものなので、**通る例だけでなく
弾く例**を固定する.

仕様正本:
    ``project/plans/S2-6_kNN_翻訳と検証設計.md`` §8 / 工程書 §4 G5
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from bocchi_the_botter_repro.season2.knn_evidence import (
    MANIFEST_FILENAME,
    MANIFEST_HASH_FILENAME,
    KnnEvidenceError,
    verify_evidence_pack,
    write_evidence_pack,
)

SHA = "0" * 64


def valid_manifest() -> dict:
    """集計値だけで構成された最小の manifest."""
    segments = [
        {"segment": 1, "start": "2024-01-06", "end_exclusive": "2024-07-08",
         "trade_count": 20, "pnl_jpy": -1000.0, "return_pct": -0.1},
        {"segment": 2, "start": "2024-07-08", "end_exclusive": "2025-01-08",
         "trade_count": 20, "pnl_jpy": -1000.0, "return_pct": -0.1},
        {"segment": 3, "start": "2025-01-08", "end_exclusive": "2025-07-11",
         "trade_count": 0, "pnl_jpy": 0.0, "return_pct": 0.0},
        {"segment": 4, "start": "2025-07-11", "end_exclusive": "2026-01-11",
         "trade_count": 0, "pnl_jpy": 0.0, "return_pct": 0.0},
        {"segment": 5, "start": "2026-01-11", "end_exclusive": "2026-07-14",
         "trade_count": 0, "pnl_jpy": 0.0, "return_pct": 0.0},
    ]
    final_equity = 1_000_000.0 - 2000.0
    return {
        "schema_version": 1,
        "episode": "S2-6",
        "generated_at_utc": "2026-08-01T00:00:00Z",
        "code_commit": "abc123",
        "environment": {
            "python_version": ".".join(str(p) for p in sys.version_info[:3]),
            "pandas_version": pd.__version__,
            "numpy_version": np.__version__,
        },
        "input": {"m5": {"extraction_sha256": SHA}},
        "reproducibility": {"runs": 2, "identical_hashes": True},
        "commands": {"main": 'python chapters/season2/ch06/run_main.py --db "$SOURCE_DB"'},
        "code": {"pyproject.toml": SHA},
        "variants": {
            "main": {
                "signal_sha256": SHA,
                "trades_sha256": SHA,
                "summary": {
                    "trade_count": 40,
                    "final_equity": final_equity,
                    "return_pct": (final_equity / 1_000_000.0 - 1.0) * 100.0,
                    "positive_segments": 0,
                    "long_count": 18,
                    "short_count": 22,
                    "sample_sufficient": True,
                    "criterion": "failed",
                },
                "segments": segments,
                "exit_reasons": {"sl": 25, "tp": 10, "be": 5},
            }
        },
    }


def write(tmp_path: Path, manifest: dict) -> Path:
    write_evidence_pack(tmp_path, manifest)
    return tmp_path


def rewrite_without_fixing_hash(tmp_path: Path, manifest: dict) -> None:
    (tmp_path / MANIFEST_FILENAME).write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False, sort_keys=True) + "\n",
        encoding="utf-8",
    )


# --------------------------------------------------------------------------
# 通る例
# --------------------------------------------------------------------------


def test_a_well_formed_pack_verifies(tmp_path: Path) -> None:
    write(tmp_path, valid_manifest())

    manifest = verify_evidence_pack(tmp_path)

    assert manifest["episode"] == "S2-6"


def test_the_detached_hash_matches_the_manifest(tmp_path: Path) -> None:
    write(tmp_path, valid_manifest())

    text = (tmp_path / MANIFEST_HASH_FILENAME).read_text(encoding="ascii")

    assert text.endswith(f"  {MANIFEST_FILENAME}\n")


# --------------------------------------------------------------------------
# 弾く例 — row-free 境界
# --------------------------------------------------------------------------


def test_tampering_with_the_manifest_is_detected(tmp_path: Path) -> None:
    manifest = valid_manifest()
    write(tmp_path, manifest)
    manifest["variants"]["main"]["summary"]["return_pct"] = 99.0
    rewrite_without_fixing_hash(tmp_path, manifest)

    with pytest.raises(KnnEvidenceError, match="hash"):
        verify_evidence_pack(tmp_path)


def test_a_row_artifact_beside_the_manifest_is_rejected(tmp_path: Path) -> None:
    write(tmp_path, valid_manifest())
    (tmp_path / "trades.csv").write_text("entry,exit\n1,2\n", encoding="utf-8")

    with pytest.raises(KnnEvidenceError, match="行データ"):
        verify_evidence_pack(tmp_path)


def test_an_absolute_path_in_the_manifest_is_rejected(tmp_path: Path) -> None:
    manifest = valid_manifest()
    manifest["code_commit"] = "/Users/someone/secret/repo"
    write(tmp_path, manifest)

    with pytest.raises(KnnEvidenceError, match="絶対path"):
        verify_evidence_pack(tmp_path)


def test_a_credential_in_the_manifest_is_rejected(tmp_path: Path) -> None:
    manifest = valid_manifest()
    manifest["code_commit"] = "OANDA_API_TOKEN=xyz"
    write(tmp_path, manifest)

    with pytest.raises(KnnEvidenceError, match="credential"):
        verify_evidence_pack(tmp_path)


def test_a_command_with_an_absolute_path_is_rejected(tmp_path: Path) -> None:
    manifest = valid_manifest()
    manifest["commands"]["main"] = "python run.py --db /Users/someone/rates.sqlite"
    write(tmp_path, manifest)

    with pytest.raises(KnnEvidenceError, match="絶対path"):
        verify_evidence_pack(tmp_path)


def test_a_missing_pack_is_reported(tmp_path: Path) -> None:
    with pytest.raises(KnnEvidenceError, match="ありません"):
        verify_evidence_pack(tmp_path)


# --------------------------------------------------------------------------
# 弾く例 — 集計不変条件
# --------------------------------------------------------------------------


def test_segment_trade_counts_must_sum_to_the_total(tmp_path: Path) -> None:
    manifest = valid_manifest()
    manifest["variants"]["main"]["segments"][0]["trade_count"] = 19
    write(tmp_path, manifest)

    with pytest.raises(KnnEvidenceError, match="区間別決済数"):
        verify_evidence_pack(tmp_path)


def test_final_equity_must_match_the_segment_pnl(tmp_path: Path) -> None:
    manifest = valid_manifest()
    manifest["variants"]["main"]["summary"]["final_equity"] = 1_234_567.0
    write(tmp_path, manifest)

    with pytest.raises(KnnEvidenceError, match="final_equity|return_pct"):
        verify_evidence_pack(tmp_path)


def test_long_and_short_must_sum_to_the_trade_count(tmp_path: Path) -> None:
    manifest = valid_manifest()
    manifest["variants"]["main"]["summary"]["long_count"] = 1
    write(tmp_path, manifest)

    with pytest.raises(KnnEvidenceError, match="long/short"):
        verify_evidence_pack(tmp_path)


def test_exit_reasons_must_sum_to_the_trade_count(tmp_path: Path) -> None:
    manifest = valid_manifest()
    manifest["variants"]["main"]["exit_reasons"]["sl"] = 1
    write(tmp_path, manifest)

    with pytest.raises(KnnEvidenceError, match="決済理由"):
        verify_evidence_pack(tmp_path)


def test_the_criterion_must_follow_the_frozen_rule(tmp_path: Path) -> None:
    """成績を良く見せる書き換えを弾く."""
    manifest = valid_manifest()
    manifest["variants"]["main"]["summary"]["criterion"] = "passed"
    write(tmp_path, manifest)

    with pytest.raises(KnnEvidenceError, match="主判定"):
        verify_evidence_pack(tmp_path)


def test_a_small_sample_must_not_be_reported_as_a_verdict(tmp_path: Path) -> None:
    manifest = valid_manifest()
    variant = manifest["variants"]["main"]
    variant["summary"]["trade_count"] = 20
    variant["summary"]["long_count"] = 10
    variant["summary"]["short_count"] = 10
    variant["exit_reasons"] = {"sl": 15, "tp": 5}
    variant["segments"][0]["trade_count"] = 10
    variant["segments"][1]["trade_count"] = 10
    write(tmp_path, manifest)

    with pytest.raises(KnnEvidenceError, match="サンプル十分判定|主判定"):
        verify_evidence_pack(tmp_path)


def test_an_unreproduced_result_cannot_be_pinned(tmp_path: Path) -> None:
    manifest = valid_manifest()
    manifest["reproducibility"]["identical_hashes"] = False
    write(tmp_path, manifest)

    with pytest.raises(KnnEvidenceError, match="再現性"):
        verify_evidence_pack(tmp_path)


def test_environment_mismatch_is_detected(tmp_path: Path) -> None:
    """S2-5 で 3.13.7 が落ちたのと同じ関門."""
    manifest = valid_manifest()
    manifest["environment"]["python_version"] = "3.0.0"
    write(tmp_path, manifest)

    with pytest.raises(KnnEvidenceError, match="python_version"):
        verify_evidence_pack(tmp_path)

    # 環境照合を切れば通ること（別機体での再検証を許す）
    assert verify_evidence_pack(tmp_path, verify_environment=False)


def test_code_hash_mismatch_is_detected(tmp_path: Path) -> None:
    manifest = valid_manifest()
    write(tmp_path, manifest)
    target = tmp_path / "fake_module.py"
    target.write_text("print('changed')\n", encoding="utf-8")

    with pytest.raises(KnnEvidenceError, match="code hash"):
        verify_evidence_pack(tmp_path, code_paths={"pyproject.toml": target})
