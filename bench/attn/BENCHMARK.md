# Multi-Head Self-Attention (MHA) CPU benchmark

Standalone CPU-only Float32 benchmark for causal Multi-Head Self-Attention forward + backward +
Adam, comparing portable pure-Blood GEMMs, opt-in BLAS/Accelerate GEMMs, and PyTorch CPU eager
math / SDPA. The `bench/vae` baseline tables and parity contracts are untouched.

## Environment and protocol

- **Hardware:** Apple M3, 16 GiB RAM, CPU-only Float32, 4 worker threads (`BLOOD_THREADS=4`,
  `VECLIB_MAXIMUM_THREADS=4`, `TORCH_THREADS=4` / OMP/OpenBLAS/MKL 4)
- **Blood:** 0.0.23 release build with thin LTO; reuses `bench/vae/gemm.blood` via the `vae`
  package dependency so the GEMM dispatcher and trust boundary are identical
- **PyTorch:** 2.16.0 CPU; `pytorch_eager` is explicit scaled-dot-product math with a causal
  `-inf` mask; `pytorch_sdpa` uses `F.scaled_dot_product_attention(..., is_causal=True)`.
  There is no DataLoader and no worker process in this benchmark (`NUM_WORKERS=0`; inputs/targets
  are resident tensors; `ATTN_SETUP ... workers=0`, while `ATTN_SUMMARY ... workers=4` prints the
  4 intra-op threads). PyTorch's 389–764 MiB is therefore runtime/allocator/thread overhead, not
  loader workers.
- **Model:** deterministic weights from `det_value` (order `qkv.w, qkv.b, o.w, o.b`, scale 4;
  then `X` scale 32, `target` scale 16). Q/K/V share a `[3D,D]` projection weight whose rows are
  `[Q; K; V]`; O is `[D,D]`; biases included. `D = H * DH = 256` for all reported shapes
  (`263,168` parameters). Loss is mean squared error against the deterministic target; Adam
  `lr=0.001` (`betas 0.9/0.999`, `eps 1e-8`, no weight decay) runs every training step.
- **Workload shapes:** core `B=32, H=4, DH=64, D=256, S ∈ {64,128,256}`, causal mask enabled;
  optional stress slice `S=512, B=16` (same `D=256`, same token count `B*S=8192` as S=256) to
  exercise `O(B*H*S²)` scores/probability memory and bandwidth.
- **Protocol:** 1 outer warm-up process per shape/backend, then **N=3 measured process runs**.
  Each measured process allocates its model/workspace once, runs **1 internal warm-up training
  step** (untimed), times **3 training steps** (forward + backward + Adam; reported `ms/step` is
  the mean of those 3 step timings per process), then runs 1 warm-up eval pass and times 2
  `no_grad` forward+loss eval passes (reported `eval ms` is per pass). Statistics below are
  median `[IQR; min–max]` across the 3 measured process runs; wall includes process startup,
  allocation, warm-up, timed steps, and eval; CPU is `/usr/bin/time -l` user+sys; peak RSS is
  `max(sampled process-tree peak, parent maxRSS)` sampled every 50 ms.
- **Backends:** `Blood pure` = packed `f32x8` portable GEMM, zero FFI calls; `Blood + Accelerate`
  = opt-in `blas.cblas` GEMMs (`allow_ffi: true`, trusted Accelerate/OpenBLAS, not sandboxed);
  pure and CBLAS share all attention/softmax/mask/Adam logic.

## FLOPs accounting

Let `M = B*S` and `D = H*DH`. Counting only GEMM multiply-adds with FMA = 2 FLOPs:

- QKV forward projection: `M * (3D) * D` MACs; O forward projection: `M * D * D`; forward
  projection total = `4 * M * D²`
- Projection backward: dW + dX for QKV (`3D` out) and O (`D` out) = `8 * M * D²`
- Attention forward per head: `QKᵀ` (`S²*dh`) + `AV` (`S*dh*S`) = `2*S²*dh`; over `B*H` heads =
  `2 * M * D * S` MACs
- Attention backward per head: `dP`, `dV`, `dQ`, `dK` = `4*S²*dh`; over `B*H` heads =
  `4 * M * D * S` MACs
- **Total GEMM MACs per step** = `M * D * (12D + 6S)`
- **Total GEMM FLOPs per step** = `2 * M * D * (12D + 6S) = M * D * (24D + 12S)`

Per-shape GEMM FLOPs per step: S=64 → **3.624 GFLOP**; S=128 → **8.053 GFLOP**; S=256 →
**19.327 GFLOP**; S=512/B=16 → **25.770 GFLOP**. **Effective GFLOPS below is GEMM-only; it
excludes softmax max/exp/sum/div reductions, causal mask, score scaling, MSE loss, Adam weight
updates, and elementwise gradients** — do not compare it to a hardware-counter FLOP total.
`Effective GFLOPS = GEMM FLOPs / (ms_per_step/1000) / 1e9`.

## Core and stress results (unfused row-wise softmax baseline)

Training step = forward + backward + **Adam optimizer**. Eval = `no_grad` forward + MSE.
Every shape completed; no shapes were skipped and no OOM occurred.

| S | Runtime | ms/step train median [IQR; min–max] | Eval ms/pass median [IQR; min–max] | Wall s median [IQR; min–max] | CPU s median [IQR; min–max] | Peak RSS MiB median [IQR; min–max] | GEMM-only GFLOPS* | Train / eval loss |
|---:|---|---:|---:|---:|---:|---:|---:|---:|
| 64 | Blood pure | 25.572 [0.120; 25.436–25.676] | 7.613 [0.042; 7.593–7.677] | 0.136 [0.001; 0.135–0.137] | 0.330 [0.000; 0.330–0.330] | 39.312 [0.000; 39.312–39.312] | 141.7 | 1.262370 / 1.020564 |
| 64 | Blood + Accelerate | 9.231 [0.021; 9.230–9.272] | 2.605 [0.003; 2.602–2.608] | 0.066 [0.000; 0.066–0.066] | 0.040 [0.000; 0.040–0.040] | 28.203 [0.000; 28.203–28.203] | 392.6 | 1.262370 / 1.020564 |
| 64 | PyTorch eager | 7.725 [0.136; 7.512–7.784] | 3.040 [0.250; 2.720–3.219] | 1.180 [0.008; 1.165–1.181] | 1.190 [0.005; 1.180–1.190] | 389.031 [2.047; 386.984–391.078] | 469.1 | 1.262613 / 1.020730 |
| 64 | PyTorch SDPA | 6.058 [0.327; 5.987–6.641] | 1.883 [0.061; 1.793–1.916] | 1.204 [0.041; 1.160–1.242] | 1.210 [0.030; 1.180–1.240] | 386.828 [1.609; 383.875–387.094] | 598.2 | 1.262613 / 1.020730 |
| 128 | Blood pure | 55.112 [0.138; 54.932–55.208] | 17.448 [0.125; 17.279–17.529] | 0.285 [0.001; 0.284–0.286] | 0.710 [0.000; 0.710–0.710] | 73.703 [0.008; 73.703–73.719] | 146.1 | 1.357030 / 1.065800 |
| 128 | Blood + Accelerate | 21.925 [0.065; 21.837–21.967] | 6.901 [0.008; 6.898–6.915] | 0.120 [0.000; 0.120–0.121] | 0.110 [0.000; 0.110–0.110] | 53.953 [0.000; 53.953–53.953] | 367.3 | 1.357030 / 1.065800 |
| 128 | PyTorch eager | 19.323 [0.200; 19.261–19.661] | 8.565 [0.364; 7.957–8.686] | 1.242 [0.013; 1.237–1.264] | 1.300 [0.010; 1.300–1.320] | 485.328 [10.539; 478.562–499.641] | 416.8 | 1.357734 / 1.066292 |
| 128 | PyTorch SDPA | 17.240 [1.191; 16.396–18.778] | 6.668 [1.480; 6.588–9.547] | 1.234 [0.023; 1.231–1.277] | 1.300 [0.020; 1.290–1.330] | 424.734 [2.883; 424.062–429.828] | 467.1 | 1.357734 / 1.066292 |
| 256 | Blood pure | 128.734 [0.095; 128.596–128.786] | 40.062 [0.096; 40.057–40.250] | 0.655 [0.001; 0.654–0.657] | 1.670 [0.005; 1.670–1.680] | 154.766 [0.000; 154.766–154.766] | 150.1 | 1.473952 / 1.145767 |
| 256 | Blood + Accelerate | 56.103 [0.032; 56.060–56.125] | 18.596 [0.040; 18.594–18.674] | 0.296 [0.001; 0.295–0.296] | 0.280 [0.000; 0.280–0.280] | 116.969 [0.000; 116.969–116.969] | 344.5 | 1.473952 / 1.145767 |
| 256 | PyTorch eager | 53.326 [6.142; 51.436–63.721] | 24.073 [1.249; 21.805–24.303] | 1.553 [0.056; 1.443–1.554] | 1.770 [0.045; 1.700–1.790] | 681.141 [1.234; 678.906–681.375] | 362.4 | 1.476016 / 1.147339 |
| 256 | PyTorch SDPA | 44.884 [0.947; 43.062–44.956] | 19.351 [1.635; 16.086–19.357] | 1.365 [0.002; 1.364–1.367] | 1.590 [0.000; 1.590–1.590] | 543.625 [15.359; 540.781–571.500] | 430.6 | 1.476016 / 1.147339 |
| 512 (B=16 stress) | Blood pure | 184.969 [7.023; 171.288–185.334] | 61.272 [0.675; 60.230–61.579] | 0.942 [0.032; 0.882–0.945] | 2.260 [0.020; 2.230–2.270] | 188.016 [0.008; 188.000–188.016] | 139.3 | 1.527456 / 1.178190 |
| 512 (B=16 stress) | Blood + Accelerate | 82.176 [1.115; 80.708–82.939] | 28.607 [1.099; 28.473–30.670] | 0.436 [0.009; 0.425–0.443] | 0.420 [0.010; 0.410–0.430] | 150.484 [0.000; 150.484–150.484] | 313.6 | 1.527456 / 1.178190 |
| 512 (B=16 stress) | PyTorch eager | 75.924 [0.108; 75.833–76.049] | 34.945 [0.214; 34.829–35.257] | 1.556 [0.004; 1.553–1.560] | 2.000 [0.010; 1.980–2.000] | 764.188 [0.961; 762.328–764.250] | 339.4 | 1.529485 / 1.179833 |
| 512 (B=16 stress) | PyTorch SDPA | 60.198 [0.700; 59.209–60.610] | 24.373 [1.416; 23.028–25.860] | 1.509 [0.029; 1.453–1.512] | 1.890 [0.030; 1.830–1.890] | 562.797 [8.914; 554.719–572.547] | 428.1 | 1.529485 / 1.179833 |

\* `GEMM-only GFLOPS` excludes softmax/mask/scale/MSE/Adam elementwise work (see FLOPs section
above); it is not a hardware-counter total. Note: the S=64 CBLAS process finishes before the
first 50 ms tree sample; its reported peak uses the `/usr/bin/time -l` parent maximum (`28.2 MiB`).

## Online vs unfused softmax variant

`ATTN_SOFTMAX=online` is a clearly flagged online row-normalizer variant: one streaming
max/sum reduction pass updates the running normalizer (`sum = sum*exp(old_max-new_max)+1`), then
one materialization pass writes normalized probabilities. It is **not** blockwise FlashAttention
and still stores probabilities for backward. Unfused baseline performs max, exp+sum, divide passes.
Measured median ms/step and eval ms/pass:

| S | Runtime | Unfused ms/step | Online ms/step | Online Δ train | Unfused eval ms | Online eval ms | Online Δ eval |
|---:|---|---:|---:|---:|---:|---:|---:|
| 64 | Blood pure | 25.572 | 26.535 | +3.8% | 7.613 | 8.197 | +7.7% |
| 64 | Blood + Accelerate | 9.231 | 9.885 | +7.1% | 2.605 | 3.199 | +22.8% |
| 128 | Blood pure | 55.112 | 57.147 | +3.7% | 17.448 | 19.289 | +10.6% |
| 128 | Blood + Accelerate | 21.925 | 24.013 | +9.5% | 6.901 | 8.981 | +30.2% |
| 256 | Blood pure | 128.734 | 136.255 | +5.8% | 40.062 | 47.960 | +19.7% |
| 256 | Blood + Accelerate | 56.103 | 64.196 | +14.4% | 18.596 | 26.490 | +42.5% |
| 512 | Blood pure | 184.969 | 199.723 | +8.0% | 61.272 | 77.656 | +26.7% |
| 512 | Blood + Accelerate | 82.176 | 96.246 | +17.1% | 28.607 | 44.525 | +55.6% |

The online variant is slower everywhere on this CPU because it recomputes `exp` for the
materialization pass and does not fuse `AV`; the unfused baseline remains the default. Both pass
the parity tolerance test against each other (`online` preserves loss/gradients within `1e-5`).
Reduction overhead is visible in eval too and grows with S as attention becomes a larger share of
the step (attention GEMM fraction rises from ~11% at S=64 to ~50% at S=512).

## Crossover notes

- **Pure portable Blood:** lowest speed; `~140–150` GEMM-only effective GFLOPS across shapes
  (excludes softmax/mask/scale/MSE/Adam elementwise work); memory `39 / 74 / 155 / 188 MiB`
  (S=64/128/256/512). It uses four `std.tasks` workers (extra worker stack/scratch RSS explains
  part of the pure-vs-CBLAS memory gap) and does zero FFI calls.
- **Blood + Accelerate:** `2.25–2.77×` faster training and `2.14–2.92×` faster eval than pure;
  `314–393` GEMM-only effective GFLOPS; peak RSS `28 / 54 / 117 / 150 MiB`. It beats pure on
  every shape and stays below PyTorch memory, but is `~1.1–1.2×` slower per step than PyTorch
  eager math and `~1.25–1.52×` slower than PyTorch SDPA.
- **PyTorch:** `469–598` GFLOPS with SDPA (`362–469` eager); per-step fastest, but wall time is
  dominated by ~1.2 s import/setup on short runs: Blood CBLAS wall is `0.066–0.436 s` vs PyTorch
  `1.18–1.56 s`; Blood pure is `0.136–0.942 s`. Process-tree peak RSS is `387–764 MiB` for
  PyTorch vs `28–188 MiB` for Blood: **~3–14× lower peak RSS across shapes (3.7–13.8× for
  Accelerate vs. PyTorch; 3.0× pure vs. SDPA at S=512/B=16 and up to 9.9× pure vs. PyTorch at
  S=64)**. PyTorch has no DataLoader workers here, so this is pure runtime/allocator/thread
  footprint; Blood Accelerate's lower RSS than pure reflects pure's lazily started four
  `std.tasks` worker stacks/scratch, not a portability advantage.
- **Scale/bandwidth behavior:** S=64→256 increases attention terms `6*M*D*S` from 11% to 33% of
  GEMM FLOPs; stress S=512/B=16 raises attention to 50% and increases probability workspace to
  `B*H*S² = 16.8M` floats (~67 MiB), yet Blood peak RSS only rises to 150–188 MiB while PyTorch
  reaches 563–764 MiB. Pure and CBLAS both remain bandwidth-bound by scalar elementwise softmax/
  mask/gradient passes plus per-head transposes; CBLAS benefit narrows on the largest stress shape.
- **SDPA vs eager:** PyTorch eager and SDPA match final losses to printed precision
  (`1.262613 / 1.020730` at S=64; `1.529485 / 1.179833` at S=512) and SDPA is ~1.1–1.3× faster
  per step. The external gradient parity comparison below uses the explicit eager math path so
  the exact softmax/mask graph is auditable; SDPA is a fused kernel baseline and may have
  different floating accumulation order.

## Parity and correctness guardrails

- **Exact initialization boundary:** weights/biases/input/target come from the same deterministic
  `det_value` sequence in Blood and the Python oracle (no RNG draws in forward/backward); model
  params then input/target scales are documented above and implemented in
  `/tmp/attn_bench_torch.py`.
- **One-step fixture (B=2,H=2,DH=8,S=8, causal, unfused):** 1,344 gradient values (qkv.w,
  qkv.b, o.w, o.b, dX). Loss `0.087580435` (Blood) vs `0.08758041` (PyTorch); gradient
  max-abs and relative differences (limited by printed decimal precision):
  - pure vs CBLAS: max_abs `1.0e-9`, max_rel `2.4e-5`, L2-relative `3.9e-8`
  - pure vs PyTorch eager: max_abs `2.1e-9`, max_rel `2.3e-5`, L2-relative `9.2e-8`
  - CBLAS vs PyTorch eager: max_abs `2.1e-9`, max_rel `1.8e-5`, L2-relative `9.3e-8`
- **Full-shape loss drift:** pure and CBLAS produce identical losses; PyTorch eager/SDPA agree
  with each other and differ from Blood by `~2.4e-4` (S=64 train) to `~2.1e-3` (S=256/512)
  after 1 warm-up + 3 Adam steps due to f32 GEMM/softmax accumulation order. No RNG drift is
  involved. The Blood tests assert pure/CBLAS `<1e-4` gradients, the PyTorch golden loss/norms
  within `1e-4`, and online/unfused agreement within `1e-5`.

## Trust boundaries and artifacts

- **Pure path:** zero FFI calls; uses `vae.gemm_*` pure packed `f32x8`. **Accelerate path:**
  opt-in via `ATTN_BACKEND=cblas`, `pkg/blas/cblas` declares `allow_ffi: true` (trusted native
  Accelerate/OpenBLAS, not sandboxed). Both paths share the same attention/softmax/Adam code and
  workspace; no hidden fallback.
- **RSS accounting:** process-tree peak sampled every 50 ms plus `/usr/bin/time -l` parent max;
  short S=64 CBLAS run uses parent max because tree sampling missed the process. CPU from
  `time -l` user+sys; Accelerate's internal threads may not be fully reflected in macOS CPU
  accounting, matching the existing VAE caveat.
- **Raw logs:** `/tmp/attn-benchmark/` (`core/`, `stress/`, `online/`, `parity/`, per-run JSON and
  stdout/stderr). **Compact summaries:** `bench/attn/results/benchmark-summary.csv`,
  `benchmark-summary.json`, and `parity.json`. External oracle/harness scripts live under
  `/tmp/attn_bench.py` and `/tmp/attn_bench_torch.py`; only Blood source + docs/results live in
  the repository.

## Reproduce and verify

```sh
blood build --release --lto thin attn.main -o /tmp/attn-blood
ATTN_BACKEND=pure ATTN_B=32 ATTN_H=4 ATTN_DH=64 ATTN_S=256 ATTN_STEPS=3 ATTN_WARMUP=1 \
  ATTN_EVAL_STEPS=2 ATTN_EVAL_WARMUP=1 BLOOD_THREADS=4 /tmp/attn-blood
ATTN_BACKEND=cblas ATTN_B=32 ATTN_H=4 ATTN_DH=64 ATTN_S=256 ATTN_STEPS=3 ATTN_WARMUP=1 \
  ATTN_EVAL_STEPS=2 ATTN_EVAL_WARMUP=1 BLOOD_THREADS=4 VECLIB_MAXIMUM_THREADS=4 /tmp/attn-blood
# Parity fixture dump
ATTN_MODE=parity ATTN_BACKEND=pure ATTN_B=2 ATTN_H=2 ATTN_DH=8 ATTN_S=8 /tmp/attn-blood
```

Verification commands (all must pass):

```sh
blood check bench/attn/
blood lint bench/attn/
BLOOD_THREADS=1 blood test --engine native bench/attn/parity_tests.blood
BLOOD_THREADS=4 blood test --engine native bench/attn/parity_tests.blood
# Frozen bench/vae contract remains: 26/26 original + 7/7 primitive tests, 1 and 4 workers
BLOOD_THREADS=1 blood test --engine native bench/vae/behavior_tests.blood bench/vae/layers_tests.blood \
  bench/vae/model_tests.blood bench/vae/train_tests.blood bench/vae/fullcov_tests.blood
BLOOD_THREADS=4 blood test --engine native bench/vae/behavior_tests.blood bench/vae/layers_tests.blood \
  bench/vae/model_tests.blood bench/vae/train_tests.blood bench/vae/fullcov_tests.blood
BLOOD_THREADS=1 blood test --engine native bench/vae/primitives_tests.blood
BLOOD_THREADS=4 blood test --engine native bench/vae/primitives_tests.blood
```
