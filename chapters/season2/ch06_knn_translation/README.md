# ch06 — kNN指標の翻訳（S2-6）

TradingView公開スクリプト「Machine Learning: kNN-based Strategy」（capissimo、Pine v5、MPL 2.0）の中核を因果的なPython実装へ翻訳し、書かれていない部分を事前凍結の自作ルールで埋めて USD_JPY M15 で検証する。

**これは再現ではなく翻訳である。** 凍結19項目のうち原著だけで決まったのは5項目で、12項目には自作が入っている。原手法の優劣判定でも、実運用可能性の判定でもない。

## ライセンスと帰属

`src/bocchi_the_botter_repro/season2/knn_ml.py` は原著の**翻訳・改変物**であり、MPL-2.0 で提供する。原著・変更点・取得hashは repository root の `NOTICE`、ライセンス全文は同 `LICENSE-MPL-2.0` を参照。

同名系列から096を選んだのは**こちらの判断**（表題の完全一致が根拠）であって、動画が使ったスクリプトの同定ではない。

## 実行

実行の起点は**公開再現リポジトリのルート**（`pyproject.toml` がある階層）。

```bash
python -m venv .venv && .venv/bin/pip install -e ".[dev]"
export SOURCE_DB=/path/to/rates.sqlite    # 読み取り専用で開く
```

| 目的 | コマンド |
|---|---|
| 主版の本走（二度走らせhash一致を要求） | `python chapters/season2/ch06_knn_translation/run_main.py --db "$SOURCE_DB" --variant main --out outputs/ch06_knn_translation/main_run.json` |
| 主版＋補助3本と距離測定 | `python chapters/season2/ch06_knn_translation/run_comparison.py --db "$SOURCE_DB" --out outputs/ch06_knn_translation/comparison.json` |
| evidence pack の再構築と検証 | `python chapters/season2/ch06_knn_translation/build_manifest.py --db "$SOURCE_DB"` |
| テスト | `python -m pytest` |

## 入力について

**上流SQLiteはこのリポジトリに含まれない**（市場データの行を公開しないため）。`$SOURCE_DB` は各自で用意する。

入力は S2-2 で固定した抽出条件（`oanda_rest_v20 / USD_JPY / M5 / BA`、`[2024-01-01T22:00:00Z, 2026-07-14T10:05:00Z)`）と一致する必要があり、**抽出SHA-256 が `f6d0e1cd…512` でなければ実行を拒否する**。

DBが無くても確認できるもの:

- `results/reference/ch06_knn_translation/manifest.json` — 集計値・hash・依存version・code hash（**row-free**）
- `python -m pytest` — 人工fixtureによる指標・kNN中核・戦略層・evidence verifier の検査
- row-free verifier — `verify_evidence_pack(reference_dir, verify_environment=False)` で別環境からも検証できる

## 環境

manifest に記録した固定version: Python 3.13.14 / pandas 3.0.2 / numpy 2.4.4。
verifier は既定で実行環境との一致を要求する。別環境で検証するときは `verify_environment=False` を渡す。

## 構成

| ファイル | 役割 |
|---|---|
| `run_main.py` | 主版を二度走らせ、シグナル列とトレード列のhash一致を確認（G3） |
| `run_comparison.py` | 4本を同一条件で走らせ、距離パーセンタイルを測定（G4） |
| `build_manifest.py` | 全4本を二度走らせ、row-free manifest を固定・検証（G5） |
| `../../../src/bocchi_the_botter_repro/season2/knn_ml.py` | kNN中核（原著の翻訳）と戦略層（自作） |
| `../../../src/bocchi_the_botter_repro/season2/knn_experiment.py` | 本走・集計・区間分割・主判定 |
| `../../../src/bocchi_the_botter_repro/season2/knn_evidence.py` | evidence pack の構築と検証 |
| `../../../src/bocchi_the_botter_repro/common/backtest/indicators/pine.py` | Pine準拠の指標群 |
