# Bread 4.0.0 — Android ARM64 build notes

This overlay preserves the newer Bread 4.0.0 search and NNUE-loading code and adds two Android ARM64 builds:

- **NEON baseline:** `armv8-a` — intended for normal 64-bit ARM Android devices.
- **DotProd:** `armv8.2-a+dotprod` — uses the explicit NEON `vdotq_s32` byte-dot-product kernel and requires a CPU with the ARM Dot Product extension.

Both builds target Android API 24, use the NDK Clang toolchain, and statically link the C++ runtime. Android Bionic remains the system runtime. No musl build is produced.

## Production NNUE required from the repository

The uploaded source archive omitted the network, but the workflow uses the copy already committed to the user's repository. Keep all six files at this exact path:

`neural_networks/NNUE_(768x8_1536pw)x2_(16dual_1)x8/`

| File | Required size |
|---|---:|
| `feature_transformer/weights.bin` | 18,874,368 bytes |
| `feature_transformer/bias.bin` | 3,072 bytes |
| `layer_1/weights.bin` | 196,608 bytes |
| `layer_1/bias.bin` | 512 bytes |
| `layer_2/weights.bin` | 512 bytes |
| `layer_2/bias.bin` | 32 bytes |

The workflow checks every component before compilation and records SHA-256 hashes. It fails clearly if files are absent, Git LFS pointers have not been hydrated, or a size differs. No replacement or synthetic net is included in these deliverables.

## Files modified

- `.github/workflows/android.yml`
- `src/nnue/nnue.hpp`
- `src/nnue/simd.hpp`

The source changes adapt the AVX2-style NNUE intrinsic API to SIMDe on AArch64, retain the runtime shift semantics required by the NEON translation, and specialize the sparse L1 byte-dot-product on DotProd CPUs with SDOT. The original x86 AVX2/AVX-512 paths are retained.
