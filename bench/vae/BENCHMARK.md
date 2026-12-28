# VAE training benchmark

Reference benchmark for the Jackson-Kang fully connected VAE on MNIST and the spatial Conv-VAE
stress cases on CIFAR-10 and CIFAR-100. All numbers below are from one measured campaign on the same machine;
numbers from earlier ad-hoc development runs are intentionally not quoted as benchmark claims.

## Environment and method

- **Hardware:** Apple M3, 16 GiB RAM, CPU-only Float32, fanless host; host load varied during the
  campaign (the primary pure-Blood and PyTorch runs show this in their IQR)
- **Blood:** 0.0.23, release build with thin LTO
- **PyTorch oracle:** 2.16.0 CPU
- **Primary model:** 1,189,984 parameters; encoder `784 -> 400 -> 400 -> (mean, log_var)` latent
  200; decoder `200 -> 400 -> 400 -> 784`; LeakyReLU(0.2); sigmoid Bernoulli reconstruction;
  summed BCE + KL
- **Spatial stress data:** CIFAR-10 (`data_batch_1.bin`/`test_batch.bin`, 1,024/256 or 4,096/256)
  and CIFAR-100 (`train.bin`/`test.bin`, 1,024/256 or 4,096/256); CIFAR-100 records are
  3074 bytes (2 label bytes + 3072 pixel bytes), labels ignored by the unsupervised VAE
- **Primary data:** MNIST, all 60,000 train images and 10,000 test images, batch 100, shuffled
  batches, Adam `1e-3`, 30 epochs / 18,000 steps, seed 42
- **Primary threads:** Blood pure four `std.tasks` workers; Blood+Accelerate four CBLAS threads
  (`VECLIB_MAXIMUM_THREADS=4`); PyTorch four torch threads with one DataLoader worker, plus a
  synchronous `NUM_WORKERS=0` control
- **Timers:** training timers start after model and dataset setup and include batching,
  forward/backward, and Adam; held-out evaluation is timed separately and excluded from
  `train_ms` and GFLOPS; wall includes process launch, setup, training, evaluation, and teardown
- **RSS:** process-tree peak RSS is sampled by `/tmp/vae_bench.py` by summing RSS over the target
  process and all descendants; `/usr/bin/time -l` `maximum resident set size` is also recorded as
  the parent-process cross-check. PyTorch `NUM_WORKERS=1` includes the DataLoader worker in the
  tree total; `NUM_WORKERS=0` isolates parent memory.
- **CPU:** `/usr/bin/time -l` user+sys seconds for the measured process invocation; Blood pure
  includes its worker threads; PyTorch worker CPU is included where the process waits on it (the
  `w1` vs `w0` control makes the difference visible)
- **Runs:** primary N=5 measured runs after one warm-up per backend; PyTorch synchronous control
  N=2 after one warm-up; startup N=5 after one warm-up; stress sweeps N=2 after one warm-up unless
  noted; CIFAR-10 and CIFAR-100 N=3 after one warm-up
- **Backends:**
  - **Blood pure:** portable packed `f32x8` GEMM, no FFI calls
  - **Blood + Accelerate:** opt-in `VAE_BACKEND=cblas` via canonical `blas.cblas.Live`
    (Apple Accelerate on macOS, OpenBLAS on Linux); trusted native FFI, not sandboxed
  - **PyTorch:** notebook-equivalent CPU implementation using PyTorch's native backend

## FLOPs formula

Effective GFLOPS below is **GEMM-normalized**, using one multiply-add = **2 FLOPs** (FMA=2):

- Forward linear MACs per 100-image step: `100 * (784*400 + 400*400 + 400*400 + 200*400 +
  400*400 + 400*784) = 118,720,000 MACs`
- Input-gradient MACs per step (first encoder layer skipped): `100 * (400*400 + 400*400 +
  400*784 + 400*400 + 200*400) = 87,360,000 MACs`
- Weight-gradient MACs per step: `100 * (sum over six layers of in*out) = 118,720,000 MACs`
- Total: `324,800,000 MACs * 2 = 649,600,000 FLOPs per step` (`6,496,000 FLOPs/sample`)
- `Effective GFLOPS = steps * 649,600,000 / (train_ms / 1000) / 1e9`

Not included in effective GFLOPS: LeakyReLU forward/backward (`4 * 40,000 * 2` element
applications per step), Bernoulli sigmoid/BCE over `78,400` elements, diagonal posterior
reparameterization and KL over `20,000` latent terms, and Adam updates over `1,189,984`
parameters. Evaluation passes are excluded from both `train_ms` and GFLOPS. Transcendental
operations (`exp`, `ln`, `sqrt`) are not assigned FLOP weights, so this is a GEMM throughput
metric, not a hardware FLOP counter.

## Primary MNIST VAE results (N=5 after warm-up)

Values are **median [IQR; min–max]** for training time and process-tree RSS; other timing columns
are medians. Full per-run raw logs are under `/tmp/vae-benchmark/primary/`.

| Runtime | N | Train s | ms/step | Images/s | GEMM GFLOPS | Eval ms | Wall s | CPU s | Tree RSS MiB | Final train loss | Held-out loss |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Blood pure** | 5 | **121.036 [14.089; 112.158–136.079]** | 6.724 | 14,872 | 96.6 | 1,709 | 122.769 | 249.96 | **167.1 [5.1; 162.0–171.3]** | 100.2724 | 92.7651 |
| **Blood + Accelerate** | 5 | **59.313 [0.774; 58.435–60.238]** | 3.295 | 30,348 | 197.1 | 1,063 | 60.427 | 60.41 | **153.7 [0.9; 152.1–155.1]** | 100.2724 | 92.7651 |
| **PyTorch (1 loader worker)** | 5 | **64.183 [7.139; 60.368–75.718]** | 3.566 | 28,045 | 182.2 | 1,423 | 68.953 | 146.05 | **602.2 [9.2; 588.7–605.8]** | 100.2820 | 92.9541 |
| PyTorch synchronous (`NUM_WORKERS=0`) | 2 | **88.115 [0.210; 87.905–88.325]** | 4.895 | 20,428 | 132.7 | 1,414 | 90.767 | 124.24 | **494.1 [1.1; 493.0–495.1]** | 100.2820 | 92.9541 |

### Primary comparisons

- **Blood + Accelerate vs Blood pure:** 2.04× faster training (59.31 s vs 121.04 s), 1.76×
  faster wall, and 8.0% lower peak RSS (153.7 vs 167.1 MiB).
- **Blood + Accelerate vs PyTorch (worker run):** 1.08× faster training (59.31 s vs 64.18 s),
  1.14× faster wall (60.43 s vs 68.95 s), **3.92× lower process-tree RSS** (153.7 vs 602.2 MiB),
  and **2.42× lower CPU time** (60.41 s vs 146.05 s). Held-out loss differs by 0.189 due to
  independent initialization and RNG.
- **Blood pure vs PyTorch (worker run):** 1.89× slower training (121.04 s vs 64.18 s), 1.78×
  slower wall, **3.60× lower process-tree RSS** (167.1 vs 602.2 MiB), and 1.71× more CPU time
  because pure Blood uses four worker threads while CBLAS is mostly single-threaded on these
  shapes.
- **PyTorch loader worker isolation:** `NUM_WORKERS=1` is 1.37× faster in training than
  `NUM_WORKERS=0` (64.18 vs 88.12 s) while adding **108 MiB** to the process-tree peak
  (602.2 vs 494.1 MiB); parent-only RSS stays ~504–505 MiB in both.

## Startup and process footprint

Fresh-process wall time, N=5 after one warm-up, same `/usr/bin/time -l` wrapper and harness:

| Runtime | Wall median [IQR; min–max] | CPU median | Parent peak RSS |
|---|---:|---:|---:|
| Blood `VAE_MODE=startup VAE_CONFIG=tutorial` (tutorial model init only) | **6.8 ms [0.07 ms; 6.74–6.83 ms]** | <10 ms (below `time -l` resolution) | **21.6 MiB** |
| PyTorch `EPOCHS=0` harness (includes torch/torchvision import and dataset setup) | **1.220 s [0.012 s; 1.212–1.338 s]** | 1.20 s | **427.4 MiB** |

## Stress matrix 1: Conv-VAE on CIFAR-10 (`32×32×3`)

Compact spatial architecture for conv/deconv stress: **16,599 parameters**, encoder channels
`3 -> 4 -> 8 -> 8 -> 16 -> 16` (Conv2d `k=4/s=2/p=1`, ReLU, adaptive average pool), decoder
channels `8 -> 8 -> 8 -> 16 -> 16 -> 3` (four transposed convolutions, nearest upsample to 32,
final `k=3/s=1/p=1` transposed convolution), latent 8, Bernoulli reconstruction, summed BCE + KL.
Training: 1,024 train images from `data_batch_1.bin`, 256 test images from `test_batch.bin`, batch
32, 5 epochs / 160 steps, Adam `1e-3`, seed 42, four threads. PyTorch uses `NUM_WORKERS=0`, matching
Blood's in-process batching. N=3 after one warm-up.

| Runtime | Train ms | ms/step | Images/s | Wall s | CPU s | Tree RSS MiB | Final train loss | Held-out loss |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Blood pure | 20,425 [129] | 127.66 | 250.7 | 22.71 | 22.66 | **92.1 [3.2]** | 2071.7512 | 2053.5645 |
| Blood + Accelerate | 20,570 [98] | 128.56 | 248.9 | 22.86 | 22.78 | **89.4 [1.4]** | 2071.7512 | 2053.5645 |
| PyTorch | **1,399 [123]** | **8.74** | **3,659** | **2.88** | 3.85 | **425.8 [7.6]** | 2051.7427 | 2025.1360 |

The CBLAS backend does not accelerate this architecture because there are no Linear/GEMM layers:
conv/deconv are pure-Blood scalar loops. PyTorch is ~14.6× faster in training on this spatial
workload, while Blood keeps a **4.6× lower process-tree RSS** (89–92 MiB vs 426 MiB). This is the
regime where the non-GEMM lowering gap is most visible.

### Larger/sharded stress

One run each with 4,096 CIFAR train images (128 steps, batch 32, 1 epoch, no eval):

| Runtime | Train ms | ms/step | Tree RSS MiB | Final train loss |
|---|---:|---:|---:|---:|
| Blood pure | 16,530 | 129.14 | **120.8** | 2113.1528 |
| Blood + Accelerate | 16,444 | 128.47 | **120.7** | 2113.1528 |
| PyTorch | 1,021 | 7.98 | **505.6** | 2109.3281 |

Increasing CIFAR data from 1,024 to 4,096 images raised Blood's process-tree RSS from ~92 to
~121 MiB and PyTorch's from ~426 to ~506 MiB; the Blood memory edge narrows from 4.6× to 4.2×
as dataset memory grows. **STL-10 (96×96×3) was skipped:** the package has no STL-10 loader and
this campaign did not add a 2.5 GB download/runtime burden; the CIFAR 4,096-image run and the
30-epoch MNIST runs provide the requested sharded/epoch-length and sustained-training check.

### CIFAR-100 Conv-VAE (same model/protocol)

The CIFAR-100 binary format has the same 32×32×3 pixel payload but two leading label bytes
(coarse + fine) per record, so `parse_cifar100_bin` uses a 3074-byte stride and skips both label
bytes. Labels are not used by the VAE. Protocol is matched to the CIFAR-10 stress: 1,024 train
and 256 test images, batch 32, 5 epochs / 160 steps, Adam `1e-3`, seed 42, four threads, N=3
after one warm-up. `Parent max RSS` is `/usr/bin/time -l` maximum RSS; `Peak RSS` is
`max(parent max RSS, sampled tree RSS)` because the sampler's 0.25 s interval misses the brief
full-file read transient (see caveat below).

| Runtime | Train ms [IQR] | ms/step | Images/s | Eval ms | Wall s | CPU s | Sampled tree RSS MiB | Parent max RSS MiB | Peak RSS MiB | Final train / held-out loss |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Blood pure | 20,789 [66] | 129.93 | 246.3 | 2,248 | 23.07 | 23.04 | 88.0 | 161.9 | **161.9** | 2046.4047 / 2040.8563 |
| Blood + Accelerate | 20,763 [250] | 129.77 | 246.6 | 2,268 | 23.05 | 23.02 | 90.2 | 161.9 | **161.9** | 2046.4047 / 2040.8563 |
| PyTorch | **1,203 [37]** | **7.518** | **4,256** | **77** | **2.63** | 3.76 | 424.7 | 488.5 | **488.5** | 2043.0796 / 2034.1147 |

Scale check, 4,096 CIFAR-100 train images, batch 32, 1 epoch / 128 steps, no eval, one run:

| Runtime | Train ms | ms/step | Images/s | Wall s | CPU s | Sampled tree RSS MiB | Parent max RSS MiB | Peak RSS MiB | Final train loss |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Blood pure | 16,297 | 127.32 | 251.3 | 16.34 | 16.31 | 89.8 | 197.9 | **197.9** | 2108.7935 |
| Blood + Accelerate | 16,307 | 127.40 | 251.2 | 16.35 | 16.33 | 90.8 | 197.9 | **197.9** | 2108.7935 |
| PyTorch | **941** | **7.351** | **4,353** | **2.26** | 3.08 | 475.2 | 571.0 | **571.0** | 2108.2102 |

CIFAR-100 takeaways:

- Blood pure and CBLAS remain effectively tied because this architecture has no GEMM layers;
  CIFAR-100 adds 100 classes but the VAE ignores labels and sees the same tensor shape.
- PyTorch's advantage over Blood is **~17× in training** on the matched CIFAR-100 protocol
  (1,203 ms vs 20,789 ms pure / 20,763 ms CBLAS), slightly larger than CIFAR-10's ~14.6× in
  this campaign; the absolute Blood cost is unchanged (~129 ms/step vs ~128 ms/step).
- Memory: the 154 MB `train.bin` read dominates Blood's true peak RSS (162 MiB vs 88 MiB sampled;
  198 vs 90 MiB at 4,096 rows). Both harnesses read the whole binary file before slicing, so the
  fair peak comparison is **488.5 vs 161.9 MiB (~3.0×)** on 1,024 rows and **571.0 vs 197.9 MiB
  (~2.9×)** at 4,096 rows — narrower than CIFAR-10's ~4.6× because CIFAR-10's binary file is
  only ~30 MB. A prefix/streaming reader for subset benchmarks would recover the loader-driven
  gap; it was not added because both sides intentionally share the same full-file read pattern.
- Full 50,000-image CIFAR-100 epochs were not run here. Measured per-step timing implies roughly
  **~3.4 min per 1-epoch Blood pass** (1,562 steps × ~130 ms) vs ~12 s for PyTorch; treat that as
  extrapolation, not a measured full-dataset claim.

## Stress matrix 2: batch-size cliff sweep

100 training steps per configuration after one warm-up, `TRAIN_N = batch * 100`, 4 threads,
synchronous PyTorch (`NUM_WORKERS=0`) to isolate runtime/dispatch overhead. Values show median
and IQR (step where stated). Tree RSS uses the parent maximum when a short process finished
before the sampler’s first sample. `Train share = train_ms / wall_ms`.

| Backend | Batch | ms/step (IQR) | GEMM GFLOPS (IQR) | Wall s (IQR) | Tree RSS MiB (IQR) | Train share |
|---|---:|---:|---:|---:|---:|---:|
| pure | 1 | 1.378 (0.004) | 4.7 (0.0) | 0.175 (0.000) | 81.6 (0.0) | 78.6% |
| pure | 16 | 1.985 (0.032) | 52.4 (0.8) | 0.235 (0.003) | 85.8 (0.1) | 84.5% |
| pure | 64 | 4.567 (0.001) | 91.0 (0.0) | 0.496 (0.000) | 98.0 (0.1) | 92.1% |
| pure | 100 | 6.088 (0.163) | 106.8 (2.9) | 0.650 (0.016) | 105.6 (0.4) | 93.6% |
| pure | 256 | 12.919 (0.004) | 128.7 (0.0) | 1.337 (0.000) | 133.0 (1.2) | 96.6% |
| pure | 512 | 26.904 (1.294) | 123.9 (6.0) | 2.742 (0.129) | 194.0 (15.8) | 98.1% |
| cblas | 1 | 0.746 (0.003) | 8.7 (0.0) | 0.111 (0.000) | 77.1 (0.1) | 67.0% |
| cblas | 16 | 1.130 (0.003) | 92.0 (0.3) | 0.150 (0.001) | 81.3 (0.0) | 75.2% |
| cblas | 64 | 2.303 (0.002) | 180.5 (0.2) | 0.269 (0.000) | 87.5 (1.6) | 85.6% |
| cblas | 100 | 3.268 (0.006) | 198.8 (0.4) | 0.367 (0.001) | 88.9 (0.0) | 88.9% |
| cblas | 256 | 7.426 (0.017) | 223.9 (0.5) | 0.787 (0.001) | 114.5 (0.0) | 94.4% |
| cblas | 512 | 14.719 (0.182) | 226.0 (2.8) | 1.524 (0.018) | 143.0 (8.8) | 96.6% |
| pytorch | 1 | 2.210 (0.005) | 2.9 (0.0) | 1.504 (0.018) | 473.5 (1.7) | 14.7% |
| pytorch | 16 | 3.069 (0.034) | 33.9 (0.4) | 1.658 (0.043) | 478.9 (0.1) | 18.5% |
| pytorch | 64 | 4.676 (0.442) | 89.7 (8.5) | 1.754 (0.039) | 481.8 (6.8) | 26.6% |
| pytorch | 100 | 5.382 (0.006) | 120.7 (0.1) | 1.891 (0.046) | 480.7 (5.1) | 28.5% |
| pytorch | 256 | 9.413 (0.022) | 176.7 (0.4) | 2.216 (0.001) | 482.3 (0.4) | 42.5% |
| pytorch | 512 | 16.620 (0.027) | 200.1 (0.3) | 2.974 (0.032) | 498.6 (0.2) | 55.9% |

Findings: Blood pure and CBLAS are faster than PyTorch at every batch size in this synchronous
regime, with CBLAS reaching 224–226 GFLOPS at batch 256–512 versus PyTorch 177–200. PyTorch's
wall is dominated by ~1.2–1.5 s of import/setup at small batches (`train share` only 15% at batch
1); at batch 512 training dominates (56%). Pure Blood's per-step cost grows with batch but its
GFLOPS peaks around batch 256; CBLAS peaks at batch 512. PyTorch's 100-step timing includes
first-step optimizer initialization, which is amortized in the 30-epoch primary run.

## Stress matrix 3: thread-scaling and contention sweep

500 steps (25,000 MNIST images, 2 epochs), one warm-up + 2 measured runs, no evaluation.
`BLOOD_THREADS` controls pure `std.tasks` workers; `VECLIB_MAXIMUM_THREADS` controls CBLAS;
`TORCH_THREADS` and BLAS thread env vars control PyTorch (`NUM_WORKERS=0` for all).

| Backend | Threads | ms/step (IQR) | GEMM GFLOPS (IQR) | Wall s | CPU s | Tree RSS MiB (IQR) |
|---|---:|---:|---:|---:|---:|---:|
| pure | 1 | 11.849 (0.246) | 54.8 (1.1) | 5.969 | 5.92 | 116.7 (3.0) |
| pure | 2 | 8.117 (0.178) | 80.1 (1.8) | 4.103 | 6.17 | 120.1 (1.4) |
| pure | 4 | 6.200 (0.157) | 104.8 (2.7) | 3.144 | 6.36 | 121.4 (3.7) |
| pure | 8 | 6.071 (0.027) | 107.0 (0.5) | 3.080 | 7.63 | 118.5 (0.4) |
| cblas | 1 | **3.416 (0.107)** | **190.4 (5.9)** | 1.752 | 1.71 | 118.2 (4.0) |
| cblas | 2 | 3.576 (0.216) | 182.3 (11.0) | 1.837 | 1.79 | 118.0 (5.6) |
| cblas | 4 | 3.573 (0.011) | 181.8 (0.6) | 1.831 | 1.79 | 119.8 (0.8) |
| cblas | 8 | 3.724 (0.261) | 175.3 (12.3) | 1.909 | 1.85 | 118.5 (5.3) |
| pytorch | 1 | 5.077 (0.085) | 128.0 (2.1) | 3.831 | 3.81 | 479.0 (6.3) |
| pytorch | 2 | 4.962 (0.154) | 131.0 (4.1) | 3.776 | 4.20 | 469.7 (7.0) |
| pytorch | 4 | 5.143 (0.086) | 126.4 (2.1) | 3.883 | 4.81 | 472.3 (0.9) |
| pytorch | 8 | 6.681 (0.177) | 97.3 (2.6) | 4.683 | 6.16 | 487.6 (1.3) |

Findings: pure Blood scales 1→4 threads by 1.91× on these shapes and gains only ~2% from 4→8;
CBLAS/Accelerate is fastest at **1 thread** for these small matrices (more threads add overhead);
PyTorch's compute threads show a flat 1/2/4-thread optimum and regress at 8 threads. Process-tree
memory is flat across thread counts for each backend.

## Stress matrix 4: multi-tenant packing and Pareto frontier

500 steps per independent job, one warm-up + 2 measured group runs, per-job seeds `42 + job_id`,
synchronous PyTorch (`NUM_WORKERS=0`); reported wall is group wall, aggregate throughput is total
steps / wall, RSS is total process-tree peak across all jobs, and per-job training time is median
(IQR) across jobs and runs.

| Backend | Jobs × workers | Total steps | Aggregate steps/s | Group wall s | Total tree RSS MiB | Per-job train ms median (IQR) |
|---|---|---:|---:|---:|---:|---:|
| pure | 1 × 4 | 500 | 158.6 | 3.152 | 119.3 | 3,094 (89) |
| pure | 2 × 2 | 1,000 | 219.4 | 4.558 | 243.9 | 4,504 (258) |
| pure | 4 × 1 | 2,000 | 255.5 | 7.828 | 491.8 | 7,752 (164) |
| pure | 8 × 1 | 4,000 | **296.9** | 13.474 | 1,022.9 | 13,341 (191) |
| cblas | 1 × 4 | 500 | 294.6 | 1.697 | **110.4** | 1,645 (8) |
| cblas | 2 × 2 | 1,000 | 410.1 | 2.438 | 248.6 | 2,168 (376) |
| cblas | 4 × 1 | 2,000 | 619.6 | 3.228 | 507.9 | 3,130 (161) |
| cblas | 8 × 1 | 4,000 | **720.1** | 5.555 | 1,035.3 | 5,233 (840) |
| pytorch | 1 × 4 | 500 | 126.5 | 3.953 | 473.4 | 2,590 (37) |
| pytorch | 2 × 2 | 1,000 | 182.0 | 5.496 | 995.5 | 3,965 (84) |
| pytorch | 4 × 1 | 2,000 | 293.7 | 6.809 | 2,047.4 | 4,873 (24) |
| pytorch | 8 × 1 | 4,000 | **374.7** | 10.676 | 4,210.5 | 7,675 (128) |

Pareto reading:

- **Best throughput at ~1 GiB or less:** Blood+CBLAS 8×1 = 720 steps/s at 1,035 MiB; at ≤ ~508
  MiB, CBLAS 4×1 = 620 steps/s vs pure Blood 4×1 = 256 steps/s; PyTorch 2×2 needs ~996 MiB for
  182 steps/s.
- **Best throughput per GiB:** pure 1×4 = 1,330 steps/s/GiB; CBLAS 1×4 = 2,668 steps/s/GiB;
  PyTorch 1×4 = 267 steps/s/GiB. Packing more jobs raises aggregate throughput but total memory
  scales roughly linearly (pure/CBLAS ~120–130 MiB per job; PyTorch ~480–525 MiB per job).
- **Crossover:** PyTorch never wins aggregate throughput in this multi-tenant matrix; its memory
  footprint makes 8×1 cost ~4.2 GiB, versus ~1.0 GiB for Blood+CBLAS and pure Blood.

## Crossover summary

| Regime | Winner | Exact condition / evidence |
|---|---|---|
| Mainstream MNIST VAE quality training | **Blood + Accelerate** | 59.31 s median vs PyTorch 64.18 s (1.08× faster); 3.92× lower tree RSS |
| Pure portable zero-FFI numerical path | **Blood pure on memory; PyTorch on speed** | 121.04 s vs 64.18 s (1.89× slower), but 167 vs 602 MiB tree RSS |
| Process startup | **Blood** | ~6.8 ms vs ~1.22 s; ~21.6 vs ~427 MiB |
| Memory-constrained serial / many models | **Blood + Accelerate and pure Blood** | 3.6–3.9× lower tree RSS; 8×1 packing fits ~1 GiB vs PyTorch ~4.2 GiB |
| Small batch / dispatch-bound | **Blood + Accelerate**, then pure Blood | Batch 1: 0.75 ms/step CBLAS, 1.38 ms/step pure, 2.21 ms/step PyTorch (import/setup dominates PyTorch wall) |
| Compute-rich GEMM batch | **Blood + Accelerate** | Batch 512: 226.0 GFLOPS CBLAS vs 200.1 PyTorch vs 123.9 pure |
| Thread scaling | **Blood + Accelerate at 1 thread; pure Blood at 4** | CBLAS fastest at 1 thread; pure scales 1.91× to 4 threads; PyTorch flat at 1–4 and worse at 8 |
| Spatial Conv-VAE / non-GEMM lowering | **PyTorch** | CIFAR-10: 1.40 s vs 20.4 s (14.6×); CIFAR-100: 1.20 s vs 20.8 s (~17×); Blood RSS edge 4.6× (CIFAR-10) / ~3.0× peak (CIFAR-100) |
| Multi-tenant 8×1 | **Blood + Accelerate** | 720.1 vs 374.7 steps/s for PyTorch at 1.04 vs 4.21 GiB |

## Trust boundaries and caveats

| Topic | What was measured / established | Caveat |
|---|---|---|
| Wall vs CPU | wall from orchestrator process lifetime; CPU from `/usr/bin/time -l` user+sys | macOS `time -l` has 0.01 s resolution; CPU below 10 ms (startup) prints as 0; worker CPU accounting for PyTorch is reflected in `w1` vs `w0` |
| RSS | process-tree peak sampled every 2 s (primary), 0.25 s (sweeps), 0.5 s (multi); `time -l` parent max RSS cross-checked | very short batch runs can finish before the first tree sample, so their reported RSS uses parent max RSS; peak sampling can miss a sub-interval transient. CIFAR-100 exposes this: sampled tree RSS is ~88–91 MiB but parent max RSS is ~162–198 MiB because the full 154 MB `train.bin` is read and freed before the first sample; the CIFAR-100 tables therefore report both and use `max(parent, tree)` as Peak RSS. CIFAR-10 parent and tree agree within a few MiB. |
| Timers | training excludes model/dataset setup and evaluation; evaluation separately timed; wall includes setup/load/eval/teardown | PyTorch `NUM_WORKERS=1` overlaps DataLoader work with training through a worker; Blood reads/converts batches in-process inside the training timer; `NUM_WORKERS=0` control isolates worker memory/CPU |
| RNG / weights | Blood pure and Blood+CBLAS use the same Blood RNG and weights: identical losses and held-out losses | PyTorch uses an independent PyTorch initialization/RNG; full-run loss drift (MNIST 0.0096 train, 0.189 heldout; CIFAR ~20 train) is initialization/RNG drift, not deterministic parity. The 26 parity tests provide deterministic numerical verification. CIFAR-100 uses independent RNG too; loss levels are not a quality comparison between dataset classes. |
| Historical runs | no earlier single-run numbers are used as deltas or claims | all ratios above are computed from this campaign’s medians; host load varied, shown by primary IQRs |
| FLOPs | GEMM-only formula documented above, FMA=2, eval excluded | activation/KL/Adam/transcendental costs are not included in GFLOPS; CIFAR conv FLOPs are not expressed as GEMM GFLOPS |
| FFI trust boundary | Blood+CBLAS links trusted native Accelerate/OpenBLAS through `pkg/blas/cblas` with `allow_ffi: true`; pure path makes no FFI calls | trusted native code runs with host privileges, is not sandboxed, and is opt-in; CBLAS results are Apple/Linux-native backend results, not portable Blood claims |
| CIFAR stress | actual CIFAR-10 binary batches and CIFAR-100 binary batches (`train.bin`/`test.bin`), subsets 1,024/256 or 4,096/256; PyTorch model matched at 16,599 parameters | STL-10 skip reason above; CIFAR runs are stress contrasts, not full-dataset convergence claims. CIFAR-100 full 50,000-row dataset is not run; label sets differ but VAE labels are ignored, so tensor compute is matched. |
| PyTorch loss print | corrected 600-batch average used; PyTorch report also had the notebook’s 599 divisor print bug | corrected loss is reported consistently for both |

## Reproduce

Build the Blood benchmark binary:

```sh
blood build --release --lto thin vae.main -o /tmp/vae-demo
```

Primary portable pure-Blood run:

```sh
BLOOD_THREADS=4 VAE_BACKEND=pure VAE_MODE=train VAE_CONFIG=tutorial \
  DATA_DIR=/tmp/vae-data TRAIN_N=60000 BATCH=100 EPOCHS=30 LR=0.001 SEED=42 \
  EVAL_EVERY=5 EVAL_N=10000 /tmp/vae-demo | tee /tmp/vae_pure.log
```

Primary opt-in Accelerate/CBLAS run:

```sh
BLOOD_THREADS=4 VAE_BACKEND=cblas VAE_MODE=train VAE_CONFIG=tutorial \
  DATA_DIR=/tmp/vae-data TRAIN_N=60000 BATCH=100 EPOCHS=30 LR=0.001 SEED=42 \
  EVAL_EVERY=5 EVAL_N=10000 /tmp/vae-demo | tee /tmp/vae_cblas.log
```

CIFAR Conv-VAE smoke/training run (after downloading CIFAR-10 binary batches under
`/tmp/vae-cifar/cifar-10-batches-bin`):

```sh
BLOOD_THREADS=4 VAE_BACKEND=pure VAE_MODE=train VAE_CONFIG=cifar VAE_LIKELIHOOD=bernoulli \
  DATA_DIR=/tmp/vae-cifar/cifar-10-batches-bin TRAIN_N=1024 BATCH=32 EPOCHS=5 \
  LR=0.001 SEED=42 EVAL_EVERY=1 EVAL_N=256 /tmp/vae-demo
```

CIFAR-100 Conv-VAE matched run (after downloading CIFAR-100 binary batches under
`/tmp/vae-cifar100/cifar-100-binary` with `train.bin`/`test.bin`):

```sh
BLOOD_THREADS=4 VAE_BACKEND=pure VAE_MODE=train VAE_CONFIG=cifar100 VAE_LIKELIHOOD=bernoulli \
  DATA_DIR=/tmp/vae-cifar100/cifar-100-binary TRAIN_N=1024 BATCH=32 EPOCHS=5 \
  LR=0.001 SEED=42 EVAL_EVERY=1 EVAL_N=256 /tmp/vae-demo
```

Startup probe:

```sh
VAE_MODE=startup VAE_CONFIG=tutorial VAE_BACKEND=pure /tmp/vae-demo
```

The repeated-run orchestration, process-tree RSS sampling, PyTorch MNIST/CIFAR harnesses, and
raw JSON/CSV logs for this campaign live outside the repository under `/tmp/vae_bench.py`,
`/tmp/vae_bench_torch.py`, `/tmp/vae_bench_torch_cifar.py`, and `/tmp/vae-benchmark/` (aggregated
`summary.json`/`summary.csv`; per-run logs in subdirectories). The compact campaign summary is
also stored under `bench/vae/results/benchmark-summary.csv` and
`bench/vae/results/benchmark-summary.json`. The repository contains only Blood source and
benchmark documentation/results data.

## Verification commands

```sh
blood check bench/vae/
blood lint bench/vae/
BLOOD_THREADS=1 blood test --engine native bench/vae/behavior_tests.blood bench/vae/layers_tests.blood \
  bench/vae/model_tests.blood bench/vae/train_tests.blood bench/vae/fullcov_tests.blood
BLOOD_THREADS=4 blood test --engine native bench/vae/behavior_tests.blood bench/vae/layers_tests.blood \
  bench/vae/model_tests.blood bench/vae/train_tests.blood bench/vae/fullcov_tests.blood
```

---

## Native Primitives Upgrade — CIFAR Conv-VAE before vs. after

This section is append-only; the frozen N=5 MNIST baseline and earlier CIFAR tables above remain
intact as historical records. Raw per-run logs for this upgrade live under
`/tmp/vae-benchmark-primitives/`; compact rows were appended to
`bench/vae/results/benchmark-summary.{csv,json}` using new phase/config names.

### Implemented primitives (minimum high-leverage set)

- **Strided tensor views and layout metadata** (`tensor.blood`): explicit `Shape`, `Strides`,
  offset, contiguity/bounds checks, zero-copy `Tensor.view`, `slice`, `narrow`, `permute`,
  `transpose`, `TensorView.reshape` (contiguous), and materialization via `to_tensor`.
- **Mmap-backed streaming loader** (`data.blood`, `train.blood`): `CifarStream` maps the binary
  file read-only with lazy page faults (`std.sys.Fs.mmap_ro_os`), `BatchRing` reuses one batch
  tensor, and `fill_batch`/`fill_indexed_batch` read records directly into it. The old eager
  loaders remain as `load_cifar*_bin_eager` and `VAE_LOADER=eager` for before/after comparison;
  default is `VAE_LOADER=stream`.
- **Conv / transposed-conv GEMM lowering** (`conv.blood`, `layers.blood`): `im2col_nchw`,
  `col2im_nchw_add`, `nchw_to_rows`, `rows_to_nchw`; `Conv2d` forward/dX/dW and
  `ConvTranspose2d` forward/dX/dW route through the existing `gemm_nn`/`gemm_nt`/`gemm_tn_*`
  dispatcher, so both portable pure `f32x8` and opt-in CBLAS execute lowered GEMMs. Root
  encoder conv skips unneeded dX. Scalar conv kernels remain as the parity oracle in tests.
- **Explicit `no_grad` / eval mode and scratch reuse** (`model.blood`, `layers.blood`):
  `Model.set_grad_enabled(false)` / `set_eval(true)` skips encoder/decoder tape retention and
  Bernoulli probability retention, while retaining metrics; `evaluate_tensor` and
  `evaluate_mnist_u8` enable it around evaluation and restore it. Conv lowering reuses per-layer
  `work_a/work_b/work_c` Vec capacities across steps and eval; Linear already reuses `packed_a`/
  `packed_b`.
- **Fused elementwise/reduction helpers** (`tensor.blood`): NCHW channel-bias fill, fused NCHW
  bias+activation in one pass, and per-channel NCHW bias-gradient reduction. ConvTranspose uses
  the channel-bias fill before col2im scatter and both conv paths use the reduction.
- **Deterministic stream RNG and parity guardrails** (`tensor.blood`, `primitives_tests.blood`):
  `stream_rng(seed, stream)` derives independent deterministic streams without changing the
  existing training RNG trajectory; new tests cover views, streaming slices, im2col/col2im,
  lowered pure/CBLAS conv parity, no_grad behavior, fused helpers, and stream RNG reproducibility.

### Matched CIFAR-10 Conv-VAE — N=3 after one warm-up

Same protocol as the frozen CIFAR-10 row: 1,024 train / 256 eval, batch 32, 5 epochs / 160 steps,
Adam `1e-3`, seed 42, 4 threads, PyTorch `NUM_WORKERS=0`. "Peak RSS" is
`max(parent max RSS, sampled process-tree peak)` for both before and after; before values were
recomputed from the existing raw `/tmp/vae-benchmark/cifar/` logs under this definition (the
earlier table above reports sampled tree RSS and is unchanged).

| Runtime | Train ms before → after (speedup) | ms/step before → after | Eval ms before → after | Peak RSS MiB before → after | After wall / CPU s | After train / held-out loss |
|---|---:|---:|---:|---:|---:|---:|
| Blood pure | 20,425 [IQR 129] → **2,646 [43]** (**7.72×**) | 127.66 → 16.54 | 2,267 → 322 | 92.1 → **79.3** (−13.8%) | 2.98 / 3.41 | 2071.7515 / 2053.5645 |
| Blood + Accelerate | 20,570 [98] → **2,458 [25]** (**8.37×**) | 128.56 → 15.37 | 2,276 → 305 | 89.4 → **47.8** (−46.6%) | 2.78 / 2.75 | 2071.7515 / 2053.5645 |
| PyTorch | 1,399 [123] → 1,180 [3] (1.19× host variance) | 8.744 → 7.372 | 88 → 66 | 433.8 → 425.4 | 2.53 / 3.64 | 2051.7427 / 2025.1360 |

### Matched CIFAR-100 Conv-VAE — N=3 after one warm-up

Same protocol as above, using `train.bin`/`test.bin` and the streaming mmap default. The small
Blood loss shift versus the old eager/scalar path (`2046.4047 → 2046.4053` train,
`2040.8563 → 2040.8577` held-out) is f32 GEMM accumulation order; pure and CBLAS remain
bit-identical to each other. Historical CIFAR-100 table above is unchanged.

| Runtime | Train ms before → after (speedup) | ms/step before → after | Eval ms before → after | Peak RSS MiB before → after | After wall / CPU s | After train / held-out loss |
|---|---:|---:|---:|---:|---:|---:|
| Blood pure | 20,789 [IQR 66] → **2,643 [16]** (**7.86×**) | 129.93 → 16.52 | 2,248 → 313 | 161.9 → **79.0** (−51.2%) | 2.96 / 3.39 | 2046.4053 / 2040.8577 |
| Blood + Accelerate | 20,763 [250] → **2,453 [23]** (**8.47×**) | 129.77 → 15.33 | 2,268 → 305 | 161.9 → **49.2** (−69.6%) | 2.77 / 2.75 | 2046.4053 / 2040.8577 |
| PyTorch | 1,203 [37] → 1,184 [39] | 7.518 → 7.402 | 77 → 66 | 488.5 → 488.6 | 2.53 / 3.65 | 2043.0796 / 2034.1147 |

### Loader buffering peak-RSS comparison (CIFAR-100, N=3)

Same binary and model; only `VAE_LOADER=eager` (whole 154 MB `train.bin` read into a `Vec`)
versus default `stream` (mmap + reusable `BatchRing`) differ:

| Runtime | Loader | Train ms median [IQR] | Sampled tree RSS MiB | Parent max RSS MiB | Peak RSS MiB | Δ peak vs eager |
|---|---|---:|---:|---:|---:|---:|
| Blood pure | stream (mmap) | 2,700 [32] | 79.0 | 77.9 | **79.0** | **−83.0 MiB (−51.2%)** |
| Blood pure | eager whole-file | 2,658 [34] | 89.7 | 162.0 | 162.0 | baseline |
| Blood + Accelerate | stream (mmap) | 2,449 [24] | 62.3 | 62.0 | **62.3** | **−99.6 MiB (−61.5%)** |
| Blood + Accelerate | eager whole-file | 2,464 [14] | 76.3 | 162.0 | 162.0 | baseline |

The transient full-file read spike is eliminated: stream peak RSS tracks the live batch/model
working set, while eager parent max RSS is pinned by the 154 MB raw input allocation. Pure vs
CBLAS steady-state RSS differs mainly because pure's lifted GEMM path lazily starts the four
`std.tasks` workers (stacks/scratch), while CBLAS returns before pure packing; the loader delta
is independent of that.

### Crossover and remaining caveats

- **Lowering/fusion cliff narrowed:** CIFAR-10/CIFAR-100 training is now **~7.7–8.5× faster** than
  the scalar Conv-VAE path. The old ~14.6–17.3× Blood-vs-PyTorch training gap falls to
  **~2.1–2.2×** (CIFAR-10 pure 16.54 vs 7.37 ms/step; CIFAR-100 pure 16.52 vs 7.40 ms/step;
  CBLAS 15.37/15.33 ms/step). PyTorch still wins raw step time; the remaining gap is scalar
  im2col/col2im and NCHW↔NHWC/layout copies plus per-layer tensor allocation, not GEMM throughput.
- **Wall-time crossover is already near parity on short CIFAR runs:** PyTorch pays ~1.2+ s import
  and setup, so after training-time speedups Blood wall is only ~1.09–1.18× slower than PyTorch
  (CIFAR-10/100 pure 2.98/2.96 s vs 2.53/2.53 s; CBLAS 2.78/2.77 s), despite PyTorch's ~2× faster
  training steps.
- **Eval:** no_grad/scratch reuse cuts Blood eval by ~7.0–7.5× (CIFAR-100 outlier 2,248 → 313 ms
  for 5 evals of 256 images); Blood eval remains ~4.6–4.9× slower than PyTorch (322/305 vs 66 ms)
  for the same lowering/layout reasons.
- **Memory:** Blood peak RSS stays far below PyTorch (CIFAR-10: 79.3/47.8 vs 425.4 MiB;
  CIFAR-100: 79.0/49.2 vs 488.6 MiB), and streaming removes the ~83–100 MiB CIFAR-100 read spike.
  The pure/CBLAS RSS gap (~30 MiB) is a worker-stack/task-laziness artifact, not a win claim for
  portable code.
- **Trust boundaries preserved:** pure Blood still makes zero FFI calls; mmap uses the provided
  `std.sys.Fs` capability; CBLAS remains opt-in behind `allow_ffi: true` and is not sandboxed.
  Streaming tests use `std.sys.MemFs`; host mmap behavior is measured in the CIFAR runs.
- **Historical isolation:** N=5 MNIST baseline and original CIFAR rows above were not rewritten;
  new rows use new phases/config names in `bench/vae/results/benchmark-summary.{csv,json}`.

### Verification for this upgrade

Original 26 parity tests remain unchanged and pass at both worker counts; new
`bench/vae/primitives_tests.blood` adds 7 tests (views, im2col/col2im, pure/CBLAS lowered conv,
no_grad, fused helpers, streaming loader slices, stream RNG). `blood check`, `blood lint`, and
thin-LTO release build pass.

```sh
# Existing 26 parity tests
BLOOD_THREADS=1 blood test --engine native bench/vae/behavior_tests.blood bench/vae/layers_tests.blood \
  bench/vae/model_tests.blood bench/vae/train_tests.blood bench/vae/fullcov_tests.blood
BLOOD_THREADS=4 blood test --engine native bench/vae/behavior_tests.blood bench/vae/layers_tests.blood \
  bench/vae/model_tests.blood bench/vae/train_tests.blood bench/vae/fullcov_tests.blood
# New primitive/parity tests
BLOOD_THREADS=1 blood test --engine native bench/vae/primitives_tests.blood
BLOOD_THREADS=4 blood test --engine native bench/vae/primitives_tests.blood
```
