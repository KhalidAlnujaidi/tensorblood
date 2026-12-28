# tensorblood

**Early-stage native Blood deep learning framework (v0.1) with CPU-only VAE benchmarks, auditable pure vs. Accelerate backends, and low-RSS multi-tenant packing.**

> Native Blood tensors and autograd—built for auditable CPU-only VAE training and dense, low-RSS packing.

## Trust boundaries

- **`pure` Blood / portable path:** zero FFI and no native BLAS dependency; packed `std.simd.f32x8` GEMM and scalar reference kernels keep the baseline fully auditable.
- **`CBLAS/Accelerate` opt-in path:** trusted native Apple Accelerate (macOS) or OpenBLAS (Linux) through `pkg/blas/cblas`, explicitly enabled with `allow_ffi: true` at the dependency and root wiring. It is not sandboxed; do not treat it as an audited boundary.

## Benchmarks

- **[VAE benchmark and reproduction guide](bench/vae/BENCHMARK.md)** — Jackson-Kang MNIST VAE (`N=5` baseline), batch/thread/multi-tenant packing sweeps, CIFAR-10/CIFAR-100 Conv-VAE stress, and the native-primitives upgrade (strided views, mmap streaming loader, im2col/col2im GEMM lowering, no-grad, fused helpers).
- **[Multi-Head Self-Attention benchmark and reproduction guide](bench/attn/BENCHMARK.md)** — CPU-only Float32 causal MHA forward/backward/Adam on `B=32, H=4, DH=64, S∈{64,128,256}` plus `S=512, B=16` stress; pure vs. CBLAS vs. PyTorch eager/SDPA, parity guardrails, GEMM-only FLOPs accounting, and online-softmax comparison.

Compact machine-readable artifacts are preserved under `bench/vae/results/` and `bench/attn/results/` (`benchmark-summary.csv`, `benchmark-summary.json`, plus `parity.json` for MHA).

## Build and reproduce

Requires Blood `0.0.23` (tested on Apple M3, macOS arm64, CPU-only Float32). Commands below run from this repository root:

```sh
# VAE checks, parity suites, and release build
blood check bench/vae/
blood lint bench/vae/
BLOOD_THREADS=1 blood test --engine native bench/vae/behavior_tests.blood bench/vae/layers_tests.blood \
  bench/vae/model_tests.blood bench/vae/train_tests.blood bench/vae/fullcov_tests.blood
BLOOD_THREADS=4 blood test --engine native bench/vae/behavior_tests.blood bench/vae/layers_tests.blood \
  bench/vae/model_tests.blood bench/vae/train_tests.blood bench/vae/fullcov_tests.blood
BLOOD_THREADS=1 blood test --engine native bench/vae/primitives_tests.blood
BLOOD_THREADS=4 blood test --engine native bench/vae/primitives_tests.blood
blood build --release --lto thin vae.main -o /tmp/vae-demo

# MHA checks, parity tests, and release build
blood check bench/attn/
blood lint bench/attn/
BLOOD_THREADS=1 blood test --engine native bench/attn/parity_tests.blood
BLOOD_THREADS=4 blood test --engine native bench/attn/parity_tests.blood
blood build --release --lto thin attn.main -o /tmp/attn-blood
```

Example MNIST VAE run (dataset artifacts stay outside the repository under `/tmp`, as documented in the benchmark guides):

```sh
BLOOD_THREADS=4 VAE_BACKEND=pure VAE_MODE=train VAE_CONFIG=tutorial \
  DATA_DIR=/tmp/vae-data TRAIN_N=60000 BATCH=100 EPOCHS=30 LR=0.001 SEED=42 \
  EVAL_EVERY=5 EVAL_N=10000 /tmp/vae-demo

BLOOD_THREADS=4 VAE_BACKEND=cblas VAE_MODE=train VAE_CONFIG=tutorial \
  DATA_DIR=/tmp/vae-data TRAIN_N=60000 BATCH=100 EPOCHS=30 LR=0.001 SEED=42 \
  EVAL_EVERY=5 EVAL_N=10000 /tmp/vae-demo
```

Example MHA run:

```sh
ATTN_BACKEND=pure ATTN_B=32 ATTN_H=4 ATTN_DH=64 ATTN_S=256 ATTN_STEPS=3 ATTN_WARMUP=1 \
  ATTN_EVAL_STEPS=2 ATTN_EVAL_WARMUP=1 BLOOD_THREADS=4 /tmp/attn-blood

ATTN_BACKEND=cblas ATTN_B=32 ATTN_H=4 ATTN_DH=64 ATTN_S=256 ATTN_STEPS=3 ATTN_WARMUP=1 \
  ATTN_EVAL_STEPS=2 ATTN_EVAL_WARMUP=1 BLOOD_THREADS=4 VECLIB_MAXIMUM_THREADS=4 /tmp/attn-blood
```

## Repository layout

- `bench/vae/` — VAE port, frozen `N=5` MNIST baseline, CIFAR stress, native primitives, tests, and `BENCHMARK.md`.
- `bench/attn/` — native MHA kernels, parity suite, tests, and `BENCHMARK.md`.
- `pkg/blas/` — pure-Blood BLAS service and portable SIMD/reference providers.
- `pkg/blas/cblas/` — opt-in native CBLAS/Accelerate provider (`allow_ffi: true`).

## License

MIT; see [LICENSE](LICENSE).
