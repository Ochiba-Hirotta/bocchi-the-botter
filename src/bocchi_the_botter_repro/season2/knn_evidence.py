"""S2-6 工程8 — row-free evidence pack（G5）.

記事で使いうる集計値を、抽出hash・期間・依存version・code hash・再実行command
へ結びつける。**行データを公開しない**: SQLite、市場行、個別価格、個別timestamp、
credential、絶対pathを manifest へ入れない。

仕様正本:
    ``project/plans/S2-6_kNN_翻訳と検証設計.md``（凍結版）§8
    工程書 §4 G5
"""
from __future__ import annotations

import datetime as dt
import hashlib
import json
import re
import sys
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import pandas as pd

__all__ = [
    "MANIFEST_FILENAME",
    "MANIFEST_HASH_FILENAME",
    "REFERENCE_SCHEMA_VERSION",
    "KnnEvidenceError",
    "build_evidence_manifest",
    "stage8_code_paths",
    "variant_evidence",
    "verify_evidence_pack",
    "write_evidence_pack",
]

REFERENCE_SCHEMA_VERSION = 1
MANIFEST_FILENAME = "manifest.json"
MANIFEST_HASH_FILENAME = "manifest.sha256"
REQUIRED_REPRODUCIBILITY_RUNS = 2
INITIAL_CASH = 1_000_000.0


class KnnEvidenceError(ValueError):
    """evidence pack が row-free 境界か集計不変条件を満たさない."""


def stage8_code_paths(repo_root: Path, chapter_dir: Path) -> dict[str, Path]:
    """manifest が hash で固定する実装ファイル."""
    season2 = repo_root / "src" / "bocchi_the_botter_repro" / "season2"
    indicators = repo_root / "src" / "bocchi_the_botter_repro" / "common" / "backtest" / "indicators"
    chapter = f"chapters/season2/{chapter_dir.name}"
    return {
        "pyproject.toml": repo_root / "pyproject.toml",
        f"{chapter}/run_main.py": chapter_dir / "run_main.py",
        f"{chapter}/run_comparison.py": chapter_dir / "run_comparison.py",
        f"{chapter}/build_manifest.py": chapter_dir / "build_manifest.py",
        f"{chapter}/make_figures.py": chapter_dir / "make_figures.py",
        "src/bocchi_the_botter_repro/common/backtest/indicators/pine.py": indicators / "pine.py",
        "src/bocchi_the_botter_repro/common/backtest/indicators/atr.py": indicators / "atr.py",
        "src/bocchi_the_botter_repro/season2/minute_data.py": season2 / "minute_data.py",
        "src/bocchi_the_botter_repro/season2/knn_ml.py": season2 / "knn_ml.py",
        "src/bocchi_the_botter_repro/season2/knn_experiment.py": season2 / "knn_experiment.py",
        "src/bocchi_the_botter_repro/season2/knn_evidence.py": season2 / "knn_evidence.py",
    }


def _json_ready(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {str(key): _json_ready(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_ready(item) for item in value]
    if isinstance(value, (dt.date, dt.datetime, pd.Timestamp)):
        return value.isoformat()
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.floating):
        return float(value)
    if isinstance(value, (np.bool_, bool)):
        return bool(value)
    return value


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _assert_sha256(value: object, *, label: str) -> None:
    if not isinstance(value, str) or re.fullmatch(r"[0-9a-f]{64}", value) is None:
        raise KnnEvidenceError(f"{label} が小文字SHA-256ではありません")


def _assert_safe_command(command: str) -> None:
    if not command.strip():
        raise KnnEvidenceError("再実行commandが空です")
    if "OANDA_API_TOKEN" in command or "Bearer " in command:
        raise KnnEvidenceError("再実行commandがcredentialに触れています")
    if re.search(r"(?:^|[\s\"'=])/(?!/)", command):
        raise KnnEvidenceError("再実行commandに絶対pathが含まれています")


def variant_evidence(result: Any, *, distance_percentile: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """1本分の**集計値のみ**を取り出す（行データを持ち出さない）.

    トレード表そのもの、個別の価格・timestamp は含めない. 区間は記事窓の
    境界日付であって市場行ではないため含めてよい.
    """
    summary = result.summary
    trades = result.strategy.trades
    return {
        "signal_sha256": result.signal_sha256,
        "trades_sha256": result.trades_sha256,
        "summary": {key: getattr(summary, key) for key in summary.__slots__},
        "counters": dict(result.strategy.counters),
        "segments": result.segments.to_dict(orient="records"),
        "exit_reasons": (
            {str(k): int(v) for k, v in trades["exit_reason"].value_counts().items()}
            if len(trades)
            else {}
        ),
        "selected_per_bar_mean": float(
            result.selected_count[result.training_size > 0].mean()
        ),
        "distance_percentile": dict(distance_percentile) if distance_percentile else None,
    }


def build_evidence_manifest(
    *,
    db_path: Path,
    m5_audit: Any,
    m15_bar_count: int,
    frozen: Mapping[str, Any],
    variants: Mapping[str, Mapping[str, Any]],
    reproducible: bool,
    code_commit: str,
    code_paths: Mapping[str, Path],
    commands: Mapping[str, str],
) -> dict[str, Any]:
    """記事時点の row-free manifest を作る."""
    for label, command in commands.items():
        _assert_safe_command(command)
    _assert_sha256(m5_audit.extraction_sha256, label="extraction_sha256")
    if not reproducible:
        raise KnnEvidenceError("再現性が確認できていない結果を固定できません")

    resolved_db = db_path.expanduser().resolve()
    manifest: dict[str, Any] = {
        "schema_version": REFERENCE_SCHEMA_VERSION,
        "episode": "S2-6",
        "generated_at_utc": dt.datetime.now(tz=dt.UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "code_commit": code_commit,
        "environment": {
            "python_version": ".".join(str(part) for part in sys.version_info[:3]),
            "pandas_version": pd.__version__,
            "numpy_version": np.__version__,
        },
        "translation_source": {
            "script": "096-ML-kNN-based-Strategy-(s).pine",
            "author": "capissimo",
            "license": "MPL-2.0",
            "sha256": (
                "4fb53d0ed69388d87b09864a476e13c236038306a6ce066d98355e63ea5a462a"
            ),
            "relationship": "translation_and_adaptation_not_redistribution",
            "selection_note": "096 was chosen by the author of this work; not an identification",
        },
        "input": {
            "source": "oanda_rest_v20",
            "environment": "practice",
            "instrument": "USD_JPY",
            "base_granularity": "M5",
            "price": "BA",
            "range": {
                "start_inclusive": "2024-01-01T22:00:00Z",
                "end_exclusive": "2026-07-14T10:05:00Z",
            },
            "db": {
                "role": "upstream_read_only_source",
                "basename": resolved_db.name,
                "sha256": file_sha256(resolved_db),
                "note": (
                    "The binding contract is the M5 extraction hash, not this "
                    "whole-file hash; the upstream database keeps appending."
                ),
            },
            "m5": {
                "row_count": int(m5_audit.row_count),
                "duplicate_count": int(m5_audit.duplicate_count),
                "gap_count": int(m5_audit.gap_count),
                "extraction_sha256": m5_audit.extraction_sha256,
            },
            "m15": {"complete_bar_count": int(m15_bar_count)},
        },
        "frozen": _json_ready(frozen),
        "reproducibility": {
            "runs": REQUIRED_REPRODUCIBILITY_RUNS,
            "identical_hashes": bool(reproducible),
        },
        "variants": _json_ready(variants),
        "commands": dict(commands),
        "code": {
            label: file_sha256(path) for label, path in sorted(code_paths.items())
        },
    }
    return manifest


def write_evidence_pack(reference_dir: Path, manifest: Mapping[str, Any]) -> str:
    """manifest.json と分離hashを書き出す."""
    reference_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = reference_dir / MANIFEST_FILENAME
    payload = json.dumps(_json_ready(manifest), indent=2, ensure_ascii=False, sort_keys=True)
    manifest_path.write_text(payload + "\n", encoding="utf-8")
    digest = file_sha256(manifest_path)
    (reference_dir / MANIFEST_HASH_FILENAME).write_text(
        f"{digest}  {MANIFEST_FILENAME}\n", encoding="ascii"
    )
    return digest


def _assert_close(actual: float, expected: float, *, label: str, tolerance: float = 1e-6) -> None:
    if abs(float(actual) - float(expected)) > tolerance:
        raise KnnEvidenceError(f"{label} が再計算と一致しません: {actual} != {expected}")


def verify_evidence_pack(
    reference_dir: Path,
    *,
    code_paths: Mapping[str, Path] | None = None,
    verify_environment: bool = True,
) -> dict[str, Any]:
    """分離hash・row-free境界・集計不変条件を検証する."""
    manifest_path = reference_dir / MANIFEST_FILENAME
    checksum_path = reference_dir / MANIFEST_HASH_FILENAME
    missing = [p.name for p in (manifest_path, checksum_path) if not p.is_file()]
    if missing:
        raise KnnEvidenceError(f"evidence ファイルがありません: {missing}")

    checksum_text = checksum_path.read_text(encoding="ascii")
    match = re.fullmatch(rf"([0-9a-f]{{64}})  {re.escape(MANIFEST_FILENAME)}\n", checksum_text)
    if match is None or file_sha256(manifest_path) != match.group(1):
        raise KnnEvidenceError("manifest hash が一致しません")

    raw_text = manifest_path.read_text(encoding="utf-8")
    if re.search(r"(?:^|[\s\"'=])/(?!/)", raw_text):
        raise KnnEvidenceError("絶対pathが manifest へ漏れています")
    for forbidden in ("OANDA_API_TOKEN", "Bearer "):
        if forbidden in raw_text:
            raise KnnEvidenceError("credential が manifest へ漏れています")

    row_artifacts = [
        path.name
        for path in reference_dir.iterdir()
        if path.suffix.lower() in {".csv", ".parquet", ".sqlite", ".db"}
    ]
    if row_artifacts:
        raise KnnEvidenceError(f"行データ成果物が置かれています: {row_artifacts}")

    manifest = json.loads(raw_text)
    _assert_sha256(manifest["input"]["m5"]["extraction_sha256"], label="extraction_sha256")
    if not manifest["reproducibility"]["identical_hashes"]:
        raise KnnEvidenceError("再現性フラグが立っていません")
    if manifest["reproducibility"]["runs"] < REQUIRED_REPRODUCIBILITY_RUNS:
        raise KnnEvidenceError("再現性の実行回数が不足しています")

    for label, command in manifest["commands"].items():
        _assert_safe_command(command)

    if verify_environment:
        environment = manifest["environment"]
        actual = ".".join(str(part) for part in sys.version_info[:3])
        if environment["python_version"] != actual:
            raise KnnEvidenceError(
                f"python_version が実行環境と一致しません: {environment['python_version']} != {actual}"
            )
        if environment["pandas_version"] != pd.__version__:
            raise KnnEvidenceError("pandas_version が実行環境と一致しません")
        if environment["numpy_version"] != np.__version__:
            raise KnnEvidenceError("numpy_version が実行環境と一致しません")

    if code_paths is not None:
        for label, path in code_paths.items():
            recorded = manifest["code"].get(label)
            if recorded is None:
                raise KnnEvidenceError(f"code hash が記録されていません: {label}")
            if recorded != file_sha256(path):
                raise KnnEvidenceError(f"code hash が一致しません: {label}")

    for name, payload in manifest["variants"].items():
        _verify_variant(name, payload)
    return manifest


def _verify_variant(name: str, payload: Mapping[str, Any]) -> None:
    """集計値を manifest 内部だけで再計算して突合する."""
    _assert_sha256(payload["signal_sha256"], label=f"{name}.signal_sha256")
    _assert_sha256(payload["trades_sha256"], label=f"{name}.trades_sha256")
    summary = payload["summary"]
    segments = payload["segments"]

    segment_trades = sum(int(row["trade_count"]) for row in segments)
    if segment_trades != int(summary["trade_count"]):
        raise KnnEvidenceError(f"{name}: 区間別決済数の合計が総数と一致しません")

    segment_pnl = sum(float(row["pnl_jpy"]) for row in segments)
    _assert_close(
        summary["final_equity"],
        INITIAL_CASH + segment_pnl,
        label=f"{name}.final_equity",
        tolerance=1e-3,
    )
    _assert_close(
        summary["return_pct"],
        (float(summary["final_equity"]) / INITIAL_CASH - 1.0) * 100.0,
        label=f"{name}.return_pct",
        tolerance=1e-6,
    )

    positive = sum(1 for row in segments if float(row["pnl_jpy"]) > 0)
    if positive != int(summary["positive_segments"]):
        raise KnnEvidenceError(f"{name}: プラス区間数が一致しません")

    if int(summary["long_count"]) + int(summary["short_count"]) != int(summary["trade_count"]):
        raise KnnEvidenceError(f"{name}: long/short の合計が決済数と一致しません")

    exits = payload["exit_reasons"]
    if sum(int(value) for value in exits.values()) != int(summary["trade_count"]):
        raise KnnEvidenceError(f"{name}: 決済理由の合計が決済数と一致しません")

    sample_sufficient = int(summary["trade_count"]) >= 30
    if bool(summary["sample_sufficient"]) != sample_sufficient:
        raise KnnEvidenceError(f"{name}: サンプル十分判定が一致しません")
    if not sample_sufficient:
        expected = "insufficient_sample"
    elif float(summary["return_pct"]) > 0 and positive >= 3:
        expected = "passed"
    else:
        expected = "failed"
    if summary["criterion"] != expected:
        raise KnnEvidenceError(
            f"{name}: 主判定が凍結式と一致しません: {summary['criterion']} != {expected}"
        )
