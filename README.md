# vk-onion-miner

[日本語](#日本語) | [English](#english)

---

## 日本語

Vulkan Compute を用いた **Tor v3 (Ed25519)** `.onion` アドレスの高速 vanity マイナーです。Apple Silicon（M2 / Asahi Linux・Mesa Honeykrisp）向けに 4 ステージパイプライン（`FWD` / `INV` / `STEP` / `BWD`）と 16 乗算プリフィルタを実装しています。

### ベンチマーク（Apple M2 G14G B0 / Asahi Linux / Mesa 27）

| 構成 | Mesa | 実効速度 | 備考 |
|---|---|---:|---|
| **標準版（ルート）** | 未パッチ標準 Mesa | **~482 Mkeys/s** | pure 32-bit 演算、標準環境でそのまま動作 |
| **ハイブリッド版（`opt/imadd64-hybrid/`）** | パッチ済み Mesa AGX | **~637 Mkeys/s**（平均 ~635 Mkeys/s） | `imadd64` + 32-bit `uaddCarry`（+32%） |

### ビルドと実行

```bash
make BATCH_N=511 INV_CHUNK=16
./vk-onion-miner -p aaaaaaaa 65536 1
```

生成された鍵の独立検証（外部依存なし）：

```bash
python3 verify_key.py ./<generated>.onion
```

### `opt/imadd64-hybrid/` について

Mesa AGX コンパイラ（`agx_compile.c`）に 64-bit `imadd $dr` 融合パッチ（`opt/imadd64-hybrid/mesa-agx-imadd64.patch`）を当てた環境向けの実験的ハイブリッド版です。乗算＋1回目の加算を `IC` パイプの `imadd $dr`、2回目のキャリー加算を `SCIB` パイプの 32-bit `uaddCarry` に振り分けることで、M2 上で実効約 635 Mkeys/s を達成しています。パターン指定では `#`（Base32 数字 `2-7`）および `?`（Base32 全文字）のワイルドカードも利用できます。

```bash
cp Makefile verify_key.py opt/imadd64-hybrid/
cd opt/imadd64-hybrid
MESA_PATCHED_ICD=/path/to/asahi_devenv_icd.aarch64.json ./bench_v16.sh
```

### 注意事項（鍵管理）

- 生成される `*.onion` ディレクトリには秘密鍵（`hs_ed25519_secret_key`）が含まれます。絶対に Git へコミットせず、安全に保管してください。
- 生成された鍵ファイルは改変せずそのまま Tor へ渡してください。

---

## English

A high-speed **Tor v3 (Ed25519)** `.onion` vanity address miner powered by Vulkan Compute, featuring a 4-stage pipeline (`FWD` / `INV` / `STEP` / `BWD`) and a 16-multiply prefilter tuned for Apple Silicon (M2 on Asahi Linux / Mesa Honeykrisp).

### Benchmark (Apple M2 G14G B0 / Asahi Linux / Mesa 27)

| Variant | Mesa Driver | Throughput | Notes |
|---|---|---:|---|
| **Standard (Root)** | Stock Mesa | **~482 Mkeys/s** | Pure 32-bit arithmetic; works out of the box |
| **Hybrid (`opt/imadd64-hybrid/`)** | Patched Mesa AGX | **~637 Mkeys/s** (~635 Mkeys/s avg) | `imadd64` + 32-bit `uaddCarry` (+32%) |

### Build & Run

```bash
make BATCH_N=511 INV_CHUNK=16
./vk-onion-miner -p aaaaaaaa 65536 1
```

Verify a generated key directory (no external dependencies):

```bash
python3 verify_key.py ./<generated>.onion
```

### About `opt/imadd64-hybrid/`

An experimental hybrid variant paired with the included Mesa AGX compiler patch (`opt/imadd64-hybrid/mesa-agx-imadd64.patch`) that fuses 64-bit `imadd $dr` in `agx_compile.c`. Splitting the multiply-add into 64-bit `imadd` (`IC` pipe) and 32-bit `uaddCarry` (`SCIB` pipe) pushes throughput to ~635–637 Mkeys/s on Apple M2. Also supports `#` (Base32 digits `2-7`) and `?` (any Base32 char) wildcards with `-p`.

```bash
cp Makefile verify_key.py opt/imadd64-hybrid/
cd opt/imadd64-hybrid
MESA_PATCHED_ICD=/path/to/asahi_devenv_icd.aarch64.json ./bench_v16.sh
```

### Key Safety

- Generated `*.onion` directories contain secret keys (`hs_ed25519_secret_key`). Keep them private and never commit them to version control.
- Pass generated key files directly to Tor without altering their contents.

## License

MIT License — see [LICENSE](LICENSE).
