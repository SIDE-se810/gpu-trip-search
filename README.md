# GPU Trip Search

5ch のトリップ（◆）を GPU / CPU で高速に探索するツール。
探したい文字列（パターン）を指定すると、条件に一致するトリップになる鍵を総当たりで探す。

- **方式B（12桁）**: SHA-1 ベース
- **方式A（10桁）**: 伝統的 DES crypt ベース
- パターン記法は「まあ、待て屋。」互換（部分一致、`^` 前方一致、`$` 後方一致、`[Aa]` 文字クラス）
- 探索は CSV/TXT に随時保存され、中断しても**再開可能**（途中経過・ヒット一覧・条件ハッシュを検証してから再開）

## 構成

| ディレクトリ | 内容 |
|---|---|
| `src/` (trip-core) | トリップ生成の参照実装、ビットスライス DES（スカラ / SIMD）、パターンエンジン |
| `trip-gpu/` | CLI 本体。OpenCL GPU エンジン＋ネイティブ CPU エンジン、セッション保存/再開 |
| `kernels/` | OpenCL C カーネル（方式A / 方式B） |
| `app/` | Tauri 2 + React の GUI（Windows） |
| `tests/` | テストベクタ（`test-vectors.csv` が実装の正） |

## 性能（実測）

| 環境 | 方式B（SHA-1） | 方式A（DES crypt） |
|---|---|---|
| Radeon RX 7800 XT（OpenCL） | 約 1.94 G trips/s | 約 185 M trips/s |
| Ryzen 7 5700X（CPU、AVX2、16スレッド） | 約 204 M trips/s | 約 41 M trips/s |
| Core i5-4310U（CPU、AVX2） | 約 8.2 M trips/s | 約 4.6 M trips/s |
| Cortex-A55 ×4（CPU、スカラ） | 約 3.2 M trips/s | 約 0.85 M trips/s |

方式B の CPU 実装は AVX2 で 8 鍵を並列処理する SIMD SHA-1 を使う（`src/sha1_simd.rs`、非 AVX2 環境では SHA-NI 経路にフォールバック）。
方式A の CPU 実装はビットスライス DES を核に、鍵プレーンの直接合成と salt の配線への畳み込みで転置コストを消去している（`src/des_search.rs`）。
Cortex-A55 では NEON がスカラ実装に勝てないため、aarch64 の既定はスカラ経路。

## ビルド

### CLI（Linux / Windows）

```sh
cargo build --release
# CPU エンジンで方式Aベンチマーク
./target/release/trip-gpu bench-cpu
```

GPU（OpenCL）を使う場合は OpenCL ランタイムが必要。Windows ではインポートライブラリ `OpenCL.lib` が要るが、本リポジトリには含めていない（生成手順は `opencl-lib/README.md` 参照）。

Mint / aarch64 等での AVX2 有効化ビルド:

```sh
RUSTFLAGS="-C target-feature=+avx2" cargo build --release
```

### GUI（Windows）

前提: Rust、Node.js、Visual Studio 2022 Build Tools（MSVC + Windows SDK）。

```sh
cd app
npm install
npm run tauri build
```

GUI からは GPU（OpenCL）と CPU の両エンジンで探索できる（Phase 11）。
エンジンはセッションに記録され、再開時は記録と同じエンジンが必要
（スレッド数は変更可）。

※ Windows リリースビルドは `.cargo/config.toml` で
`target-cpu=znver3` に固定されている（Phase 12-1-lite:
Phase 12-0 の A/B で +avx2 のみより方式A +3.6% / 方式B +2.6%）。
追加の RUSTFLAGS は不要で、生成されるバイナリは **AVX2 級の
CPU が必要**（最適化対象は Zen 3）。この指定は Windows/MSVC
ターゲット専用で、Linux ビルドには影響しない。

※ アイコン画像（`app/src-tauri/icons/`）は本リポジトリに含めていない。ビルド前に任意の PNG から `cargo tauri icon` で生成すること。

## 使い方（CLI の要点）

- 桁数で方式が決まる: 10桁 → 方式A、12桁 → 方式B
- 鍵の文字種は英数字62種が既定（記号は未対応で、指定すると明示エラーになる）。SJIS 列挙モードも選べ、1バイト文字と2バイト文字の組み合わせ（形状）を列挙する（方式Bは12バイト固定、方式Aは8バイトの接頭辞を列挙）
- 探索結果はセッションディレクトリに `session.csv` / `status.txt` / `hits.csv` / `hits.txt` として保存され、同じ条件でのみ再開できる

## ライセンス

GPL-3.0-or-later — 詳細は [LICENSE](LICENSE) を参照。
Copyright (C) 2025-2026 Shun Yokoo
