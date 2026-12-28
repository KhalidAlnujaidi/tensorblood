# `bench/attn` — CPU MHA forward/backward benchmark

Standalone CPU-only Float32 Multi-Head Self-Attention benchmark using the `tensorblood` library
attention lowering (`src/lowering/attention.blood`) and the same GEMM backend contract as `bench/vae`
(`ATTN_BACKEND=pure` zero-FFI portable `f32x8`; opt-in `ATTN_BACKEND=cblas` through
`backends/accelerate` (`tensorblood.accelerate`) with `allow_ffi: true`).
See [BENCHMARK.md](BENCHMARK.md) for workload shapes, protocol, FLOPs accounting, parity data,
raw-log locations, and results.

Build/run:

```sh
blood build --release --lto thin attn.main -o /tmp/attn-blood
ATTN_BACKEND=pure ATTN_B=32 ATTN_H=4 ATTN_DH=64 ATTN_S=256 ATTN_STEPS=3 ATTN_WARMUP=1 \
  ATTN_EVAL_STEPS=2 ATTN_EVAL_WARMUP=1 BLOOD_THREADS=4 /tmp/attn-blood
```

Modes/env: `ATTN_MODE=train|parity`, `ATTN_BACKEND=pure|cblas`,
`ATTN_B/H/DH/S`, `ATTN_CAUSAL=1|0`, `ATTN_SOFTMAX=unfused|online`, `ATTN_STEPS`,
`ATTN_WARMUP`, `ATTN_EVAL_STEPS`, `ATTN_EVAL_WARMUP`, `ATTN_LR`, `BLOOD_THREADS`,
`VECLIB_MAXIMUM_THREADS`.
