# `bench/vae` — pure-Blood VAE ports and training benchmarks

A from-scratch Blood port of [Sheev13/vae](https://github.com/Sheev13/vae), plus the exact fully
connected MNIST architecture and training semantics of
[Jackson-Kang/Pytorch-VAE-tutorial](https://github.com/Jackson-Kang/Pytorch-VAE-tutorial).
The Sheev13 port supports multi-channel 2D data with MLP or CNN encoders/decoders, diagonal or
full-covariance Gaussian variational posteriors, Gaussian (homoscedastic / imagewise / pixelwise
heteroscedastic) or Bernoulli likelihoods, β-NLL, Adam training, and sampling/traversal.

The core numerical path is pure Blood `f32` math with no FFI calls. For an apples-to-apples
Apple-hardware comparison, the benchmark package depends on the pure `tensorblood` library and the
opt-in `tensorblood.accelerate` sibling and supports `VAE_BACKEND=cblas` (Apple Accelerate on macOS,
OpenBLAS on Linux). The default `VAE_BACKEND=pure` path never invokes FFI; only CBLAS mode does.
See [BENCHMARK.md](BENCHMARK.md) for the single reference benchmark sheet (MNIST, CIFAR-10, CIFAR-100, batch/thread/multi-tenant sweeps) and reproduction commands.
The demo uses host `Fs`/`Env`/`Stdio` and `std.tasks`; the manifest limits capabilities to those
four services. The pure tutorial path uses packed `std.simd.f32x8` GEMM with deterministic
output-tile parallelism and vectorized packing.

## Mapping from the PyTorch original

| Original (`Sheev13/vae`) | Blood port |
|---|---|
| `vae.py::VAE` | `Model` in `src/vae.blood` (`Config`, `Model.new`, `encode`, `decode`, `elbo_forward_eps`, `elbo_forward`, `elbo_backward`, `generate`) |
| `networks.py::MLP` / `EncodingCNN` / `DecodingCNN` | Network builders + differentiable layers in `src/nn.blood` (`Linear`, `Conv2d`, `ConvTranspose2d`, `AdaptiveAvgPool2d(1,1)`, nearest `Upsample`, `ReLU`, `LeakyReLU`) |
| `posteriors.py::DiagonalGaussian` | `PosteriorKind.Diagonal` in `src/vae.blood` (var = `exp(logvar) + 1e-8`, scale = `sqrt(var)`) |
| `posteriors.py::FullCovarianceGaussian` | `PosteriorKind.FullCovariance` (`L = triu(L_prime)`, cov = `L Lᵀ + 1e-8`, Cholesky sampling/ELBO with analytic VJP) |
| `likelihoods.py::GaussianLikelihood` | `LikelihoodKind.Gaussian` with `NoiseKind.{Homoscedastic, PixelwiseHeteroscedastic, ImagewiseHeteroscedastic}` |
| `likelihoods.py::BernoulliLikelihood` | `LikelihoodKind.Bernoulli` (logits → `x·y − softplus(y)`, probs, variance) |
| `utils.py::train_model` | `src/optim.blood::train_model` + `TrainConfig`/`TrainReport`, `Optimizer`/`Adam` (`Model.adam_step`) |
| `utils.py::image_view` | `Tensor.reshape(Shape.of4(h, w, c))` / `Shape.of5` |
| `workspace.ipynb` MNIST setup | `Config.mnist_notebook()`, `src/data.blood` MNIST IDX/gzip loader, `bench/vae/main.blood` driver |

## API sketch

```blood
let config = Config.new(28u64, 28u64, 1u64, 8u64)
    .with_enc_arch(Arch.Mlp)
    .with_enc_mlp_hidden([32u64, 16u64])
    .with_dec_arch(Arch.Mlp)
    .with_dec_mlp_hidden([16u64, 32u64])
    .with_posterior(PosteriorKind.Diagonal)
    .with_likelihood(LikelihoodKind.Gaussian)
    .with_noise(NoiseKind.PixelwiseHeteroscedastic)
    .with_likelihood_activation(Activation.Sigmoid)
let mut model = Model.new_random(config, 42u64)

let tcfg = TrainConfig.defaults()
    .with_lr(0.001f32)
    .with_batch_size(10u64)
    .with_max_epochs(500u64)
let mut rng = std.rand.seeded(7u64)
provide { std.tasks.Tasks.Deterministic } {
    let report = train_model(mut model, images /* [N,28,28,1] */, tcfg, mut rng)

    let z = Tensor.filled(Shape.of3(1u64, 1u64, 8u64), 0.0f32)
    let generated = model.generate(z)   // .mean, .scale, .logits
}
```

`Model.elbo_forward_eps` takes explicit standard-normal reparameterization noise (used for exact
PyTorch parity); `Model.elbo_forward` draws `eps` from a `std.rand.Rng`. `generate(z)` accepts
rank-1 `[L]`, rank-2 `[S, L]`, or rank-3 `[B, S, L]` latents like `VAE.generate`.

## Running the demo

Build with `blood build --release --lto thin vae.main -o /tmp/vae-demo` from the repository root, then:

```sh
# Offline synthetic 8x8 training + reconstruction + prior sample
VAE_MODE=smoke STEPS=100 /tmp/vae-demo

# Real MNIST training (gzip or raw IDX files in DATA_DIR)
VAE_MODE=train DATA_DIR=/tmp/vae-data TRAIN_N=2000 BATCH=10 STEPS=2000 LR=0.001 /tmp/vae-demo
VAE_MODE=train VAE_CONFIG=cnn VAE_LIKELIHOOD=bernoulli STEPS=500 /tmp/vae-demo
VAE_MODE=train VAE_CONFIG=notebook STEPS=5 /tmp/vae-demo  # 925,187-param notebook config

# Jackson-Kang standard VAE: all 60,000 MNIST images, batch 100, 30 epochs
BLOOD_THREADS=4 VAE_MODE=train VAE_CONFIG=tutorial DATA_DIR=/tmp/vae-data \
  TRAIN_N=60000 BATCH=100 EPOCHS=30 LR=0.001 SEED=42 /tmp/vae-demo

# Opt-in Apple Accelerate / OpenBLAS CBLAS GEMM backend
BLOOD_THREADS=4 VAE_BACKEND=cblas VAE_MODE=train VAE_CONFIG=tutorial \
  DATA_DIR=/tmp/vae-data TRAIN_N=60000 BATCH=100 EPOCHS=30 LR=0.001 SEED=42 /tmp/vae-demo

# CIFAR-10 / CIFAR-100 spatial Conv-VAE stress (labels ignored; 16,599 params)
BLOOD_THREADS=4 VAE_MODE=train VAE_CONFIG=cifar VAE_LIKELIHOOD=bernoulli \
  DATA_DIR=/tmp/vae-cifar/cifar-10-batches-bin TRAIN_N=1024 BATCH=32 EPOCHS=5 \
  LR=0.001 SEED=42 EVAL_EVERY=1 EVAL_N=256 /tmp/vae-demo
BLOOD_THREADS=4 VAE_MODE=train VAE_CONFIG=cifar100 VAE_LIKELIHOOD=bernoulli \
  DATA_DIR=/tmp/vae-cifar100/cifar-100-binary TRAIN_N=1024 BATCH=32 EPOCHS=5 \
  LR=0.001 SEED=42 EVAL_EVERY=1 EVAL_N=256 /tmp/vae-demo
```

MNIST fixtures for the demo can be fetched under `/tmp` (not committed):

```sh
mkdir -p /tmp/vae-data
cd /tmp/vae-data
for f in train-images-idx3-ubyte.gz train-labels-idx1-ubyte.gz \
         t10k-images-idx3-ubyte.gz t10k-labels-idx1-ubyte.gz; do
  curl -sSLO "https://ossci-datasets.s3.amazonaws.com/mnist/$f"
done
```

Environment knobs: `VAE_MODE=smoke|train|startup`,
`VAE_CONFIG=mlp|cnn|notebook|tutorial|scaled|cifar|cifar100|res64`, `VAE_BACKEND=pure|cblas`,
`VAE_LIKELIHOOD=gaussian|bernoulli`, `VAE_LOADER=stream|eager` (CIFAR; default stream uses mmap +
reusable batch ring), `MLP_H` (for `scaled`), `SEED`, `DET=1` (deterministic weights), `TRAIN_N`,
`BATCH`, `STEPS`, `EPOCHS`, `LR`, `SYNTH_N`, `DATA_DIR`, `TRAIN=0|1`, `EVAL_EVERY`, `EVAL_N`.

The original port's demo prints ELBO/RMSE before and after training plus ASCII renderings of the
input, posterior-mean reconstruction, and a prior-decoded sample. The tutorial path prints
per-epoch loss/timing and a machine-readable summary.

Earlier scalar-kernel measurements on the development Apple M3 (native release build, one thread;
timings include data load for MNIST), retained as a pre-SIMD baseline:

| Run | Params | Time | ELBO (first → last) | RMSE (first → last) |
|---|---:|---:|---:|---:|
| smoke, 8×8 MLP, 64 images, 100 steps | 3,609 | 17 ms | −66.8 → 30.2 | 0.441 → 0.321 |
| MNIST MLP Gaussian, 2000 images, 2000 steps | 78,353 | 3.07 s | −817.0 → 2532.5 | 0.481 → 0.277 |
| MNIST MLP Bernoulli, 2000 images, 1000 steps | 52,480 | 1.07 s | −540.5 → −197.8 | 0.498 → 0.285 |
| MNIST CNN Gaussian, 2000 images, 500 steps | 6,043 | 4.18 s | −735.6 → 142.2 | 0.485 → 0.270 |
| notebook CNN full-cov, 5 images, 5 steps | 925,187 | 0.26 s | −932.2 → −885.9 | 0.490 → 0.483 |

## Jackson-Kang standard VAE benchmark

See [BENCHMARK.md](BENCHMARK.md) for the audited reference matrix, trust boundaries, FLOPs
formula, CIFAR Conv-VAE stress matrix, batch/thread sweeps, multi-tenant Pareto matrix, and
raw-log locations. Primary results below are N=5 measured runs after one warm-up per backend on
the Apple M3 (medians; full IQR/min–max in BENCHMARK.md):

| Runtime | Train s | Wall s | CPU s | Tree RSS MiB | Final train loss | Held-out loss |
|---|---:|---:|---:|---:|---:|---:|
| **Blood pure** | 121.036 | 122.769 | 249.96 | **167.1** | 100.2724 | 92.7651 |
| **Blood + Accelerate** | **59.313** | **60.427** | 60.41 | **153.7** | 100.2724 | 92.7651 |
| **PyTorch (1 loader worker)** | 64.183 | 68.953 | 146.05 | 602.2 | 100.2820 | 92.9541 |
| PyTorch synchronous (`NUM_WORKERS=0`) | 88.115 | 90.767 | 124.24 | 494.1 | 100.2820 | 92.9541 |

Primary flags: 60,000 MNIST images, batch 100, 30 epochs, seed 42, four threads, evaluation every
5 epochs on 10,000 test images, summed BCE + KL, Adam `1e-3`. Effective GEMM throughput is
649.6 MFLOPs per 100-image step (FMA=2, first encoder dX skipped, eval excluded); see
BENCHMARK.md for the complete formula and caveats. Blood+CBLAS uses the opt-in canonical
`backends/accelerate` (`tensorblood.accelerate`) provider (Apple Accelerate on macOS, OpenBLAS on Linux; trusted native FFI,
not sandboxed); the pure path makes no FFI calls. The earlier historical notes below are
directional development logs, not benchmark claims.

## Development history (directional single-run notes; not benchmark claims)

### Packed GEMM and thread-scaling experiment

`src/backend.blood` packs A and B once per Linear call into K-major panels and computes an 8×8 register
tile. Forward uses `X @ Wᵀ`, input backpropagation uses `dY @ W`, and weight backpropagation uses
`dYᵀ @ X`. The first encoder layer skips its unused input-gradient GEMM. `std.tasks` distributes
independent eight-row output tiles without changing per-output K-order accumulation.

The 100-step gate used 10,000 MNIST images, batch 100, one epoch, and seed 42:

| Blood workers | Time | ms/step | Images/s | Speedup vs 1 worker |
|---:|---:|---:|---:|---:|
| 1 | 1.917 s | 19.172 | 5,216 | 1.00× |
| 2 | 1.347 s | 13.471 | 7,423 | 1.42× |
| 4 | **1.096 s** | **10.959** | **9,125** | **1.75×** |

All three produced the same loss (`224.93962`). Four-worker packed GEMM was approximately
**4.11× faster** than the previous simple-SIMD path normalized to the same 100 steps. Profiling
the sequential packed version attributed 61.0% to weight-gradient GEMM, 11.8% to Adam, and 7.5%
to B packing; these are the remaining candidates only if another measured optimization round is
justified. Full optimized training used thin LTO; the final log also records deterministic
posterior-mean evaluation every five epochs.

### Second optimization round

The next changes retained identical training losses at the 1,000-step gate:

- Per-layer reusable A/B packing buffers and lazy overwrite of fresh Linear gradients.
- Fused hidden Linear/activation layers with no separate preactivation cache.
- Raw `u8` MNIST storage and one reusable normalized batch tensor.
- Bulk contiguous packing, exact micro-panel slices, and two-way K unrolling.
- SIMD Adam arithmetic with the original computed `1−β` constants preserved exactly.

| Configuration | 1 worker | 4 workers |
|---|---:|---:|
| Round baseline | 18.875 s | 11.245 s |
| Source optimizations | 13.857 s | 8.304 s |
| Source + thin LTO | — | 7.635 s |
| Source + thin LTO + PGO | — | **7.558 s** |

The four-worker source optimizations reduced time by **26.2%**; LTO+PGO brought the cumulative
reduction to **32.8%**. `BLOOD_CPU=native` and 16/32-row task coarsening were neutral, so they
were not adopted. PGO added only about 1% over thin LTO and is optional. The `u8` path reduced
the 1,000-step peak from roughly 246 MiB to 133 MiB; the full optimized 60,000-image run peaked
at 156.81 MiB.

### Accelerate/CBLAS comparison backend

`VAE_BACKEND=cblas` routes all three GEMM forms through the canonical `blas.Blas` service and
`tensorblood.accelerate.Live` (Apple Accelerate on macOS). The benchmark package explicitly opts into
trusted native FFI with `Dep { name: "tensorblood.accelerate", allow_ffi: true }`; this links trusted native code with host
process privileges, is not sandboxed, and is never used by the default `VAE_BACKEND=pure` path.
The pure path remains the portable implementation; the Accelerate result is an Apple-hardware
comparison, not a portable performance claim.

Shared post-GEMM improvements were applied to both paths: Bernoulli probabilities are cached
from forward for backward, and CBLAS bias addition is vectorized. On the 500-step gate, pure
Blood improved from 3.356 s to 3.162 s and CBLAS reached 1.757 s (28,453 images/s), with identical
losses. Full 30-epoch logs are `/tmp/vae_tutorial_blood_pure_final_full_t4.log`,
`/tmp/vae_tutorial_blood_cblas2_full_t4.log`, and `/tmp/vae_tutorial_torch_full_rerun.log`.

### Third optimization round: packing and scheduler experiments

A fresh profile showed roughly 62% of samples in pool waits, 24.7% in `gemm_row_tile`, 4.1% in
packing, 1.8% in Adam, and ~3% in transcendental math. Scheduler changes were tested first and
rejected: width-sized static chunks were 3–8% slower; skipping parallelism below 12M MACs was
7–8% slower; and a 4-row hybrid kernel lost ~7.7% single-thread arithmetic efficiency and was
slower at 4 workers. Dynamic work-stealing on the existing 8-row tiles remains best.

The accepted change targets serial packing: packed A/B buffers now keep reusable length, write
directly instead of clearing and pushing, and use contiguous vector copies or an 8×8 SIMD
transpose for the `A NoTrans` and `B Trans` cases. Interleaved 500-step A/B medians:

| Workers | Previous | Vector packing | Improvement |
|---:|---:|---:|---:|
| 1 | 7.109 s | **6.167 s** | **13.3% faster** |
| 4 | 3.960 s | **3.336 s** | **15.8% faster** |

The full 30-epoch run after packing plus shared Bernoulli-probability caching reached
**114.553 s**, **6.364 ms/step**, **15,713 images/s**, **163.72 MiB peak RSS**, and unchanged
**92.76513** held-out loss.

### Startup, memory, and independent-model advantages

Fresh-process startup (5 runs, high-resolution wall clock):

| Runtime | Median startup |
|---|---:|
| Blood `VAE_MODE=startup VAE_CONFIG=tutorial` | **~3.0 ms** |
| PyTorch `EPOCHS=0` harness (includes torch/torchvision import and dataset setup) | **~1.35 s** |

Full training peak RSS was **163.72 MiB pure**, **161.97 MiB Blood+Accelerate**, and
**498.83 MiB** for the matched PyTorch rerun (PyTorch RSS excludes its loader worker).

Independent-model throughput with the final pure-Blood binary, 500 steps per process, wall time
including process startup and data loading:

| Independent jobs × workers/job | Total steps | Wall time | Aggregate steps/s | Relative |
|---|---:|---:|---:|---:|
| 1 × 4 | 500 | 3.279 s | 152.5 | 1.00× |
| 2 × 2 | 1,000 | 4.446 s | 224.9 | **1.47×** |
| 4 × 1 | 2,000 | 7.719 s | 259.1 | **1.70×** |

Per-process peak RSS was roughly 117–123 MiB; four single-worker jobs together use about as much
memory as one PyTorch process. Smaller worker pools remain the better choice for hyperparameter
searches and independent models.

### Batch size and time-to-quality

A 12-epoch matrix compared batch sizes 100/256/512/1024 with several learning rates. Larger
batches increased raw throughput from 13,095 to at most 16,840 images/s but did not improve
held-out time-to-quality. For example, first reaching posterior-mean test loss <= 100 took:

| Best tested configuration | Epoch | Training time to target |
|---|---:|---:|
| Batch 100, LR 0.001 | 6 | **27.527 s** |
| Batch 256, LR 0.002 | 7 | 26.422 s |
| Batch 512, LR 0.003 | 9 | 32.602 s |
| Batch 1024, LR 0.003 | not reached by 12 | >42.350 s |

Batch 256 was marginally faster at that one target but slower at stricter losses and ended at
96.428 versus batch 100's 95.379 after 12 epochs. The benchmark therefore retains batch 100.
Evaluation is deterministic, uses zero reparameterization noise, and is timed separately.

### Rejected: per-tile `dW`/Adam fusion

The first encoder layer was tested with an opt-in path that applied Adam to each layer
immediately after its weight-gradient GEMM, skipping that layer in the later optimizer pass.
It preserved the exact training-loss trajectory. Interleaved 1,000-step runs at 4 workers gave a
median of 7.883 s for the separate path and 7.854 s for the fused path (0.37% faster); at 1 worker
the fused path was about 0.5% slower. The change was removed rather than retained as an
unprofitable knob. The result shifts the next experiment toward scheduling and whole-model
specialization rather than Adam cache locality.

## Parity tests

Golden values were generated with the original PyTorch code (`torch 2.8.0`, CPU) under `/tmp` and
embedded as Blood constants; no Python or other non-Blood file is added to the repository.
`blood test tests/vae_parity_tests.blood` runs the original 26 consolidated VAE parity tests;
`tests/primitives_tests.blood` adds 7 primitive tests for strided views, mmap streaming slices, im2col/col2im,
lowered pure/CBLAS conv parity, no_grad, fused helpers, and per-stream RNG. Original tests:

- **Layer parity slice in `tests/vae_parity_tests.blood` (9):** `Linear`, `Conv2d`, `ConvTranspose2d`, `AdaptiveAvgPool2d`,
  nearest `Upsample`, `ReLU`, `LeakyReLU`, SIMD-with-tail versus scalar Linear, and the CBLAS
  backend versus pure across forward, input/weight gradients, overwrite, and accumulation — forward
  output, input gradient, weight gradient, and bias gradient against `torch.nn` or the scalar
  reference.
- **Model parity slice in `tests/vae_parity_tests.blood` (7):** full forward ELBO metrics (`elbo`, `ll`, `kl`, `rmse`, `noise`),
  per-sample ELBO, deterministic latent sample `z`, parameter gradient sums/first elements, noise
  gradient, generated `mean`/`scale`, and the Jackson-Kang summed-loss/gradient fixture for:
  MLP diagonal Gaussian pixelwise; MLP diagonal homoscedastic Gaussian with β-NLL + trained noise +
  non-unit prior + identity activation; MLP diagonal Bernoulli β-NLL; CNN diagonal imagewise
  Gaussian; CNN diagonal Bernoulli; CNN full-covariance imagewise Gaussian.
- **Full-covariance parity slice in `tests/vae_parity_tests.blood` (1):** elementwise parity of all 195 full-covariance parameter gradients
  and all weights after one Adam step (MLP full-covariance posterior with deterministic weights,
  input, and eps).
- **Train/Adam parity slice in `tests/vae_parity_tests.blood` (3):** two Adam steps on homoscedastic Gaussian (including trained noise),
  two Adam steps on CNN imagewise Gaussian, and one Adam step on Bernoulli, comparing every
  parameter summary against `torch.optim.Adam`.
- **Behavior parity slice in `tests/vae_parity_tests.blood` (6):** upstream layer layout/parameter counts (default 61,571 and
  notebook 925,187), default CNN forward/backward smoke, IDX parser headers/normalization/take
  limit, deterministic synthetic images, training-loop convergence, early stopping, and
  generation/latent interpolation including rank-1/rank-2 latents.
- **`tests/primitives_tests.blood` (7):** strided views and contiguity, im2col/col2im scalar-reference
  parity, lowered Conv2d/ConvTranspose2d pure vs CBLAS parity, explicit no_grad tape/cache
  suppression and eval equivalence, fused bias/activation/reduction helpers, mmap streaming
  loader slices with reusable BatchRing, and deterministic per-stream RNGs.

Tolerances are `2e-3`–`0.02` on forward/gradient quantities (larger `0.02` on image sums to absorb
f32 accumulation order), `5e-3` on single gradient elements, and `2e-3` elementwise on the full
full-covariance gradient test.

## Fidelity notes, preserved quirks, and deliberate deviations

1. **Encoder image dimensions are configured (CIFAR-10/CIFAR-100 stress extension).** The Sheev13 port's
   `EncodingCNN` originally hard-coded the 28×28 automatic stride/limit/kernel path; this port
   now uses `config.image_h`/`config.image_w` so the same code supports both 28×28 MNIST and
   32×32×3 CIFAR Conv-VAE. Default 28×28 behavior is unchanged.
2. **Full-covariance stability fallback (necessary deviation).** Upstream adds `1e-8` to *every*
   entry of `L Lᵀ`, not just the diagonal. On f32 that produces non-positive-definite matrices for
   many random initializations (~45% of tested inputs), raising PyTorch's PositiveDefinite error.
   The port keeps the exact formula when it factorizes (and parity tests cover that path with
   `jitter == 0`); when Cholesky fails it retries with diagonal jitter `1e-6, 1e-5, …` and includes
   the constant jitter in the KL trace, so the notebook config is trainable.
3. **Training batch order (upstream quirk preserved).** `utils.py` builds a shuffled `DataLoader`
   but iterates the `dataset` directly, so batches cycle sequentially; `train_model` mirrors that
   sequential cycling and drops the final incomplete batch (`N // batch_size` batches).
4. **Early stopping + β-NLL naming.** Upstream stores the weighted ELBO under
   `beta_nll_elbo` but early stopping reads `tracker["elbo"]`, which would be missing when β-NLL
   is enabled. The port always records the weighted ELBO in `TrainReport.elbo` and uses it for
   early stopping (the intended behavior), while exposing `beta_nll` on the report.
5. **Bernoulli support validation.** PyTorch's `Bernoulli.log_prob` rejects values outside
   `{0, 1}` when validation is enabled; Blood's likelihood computes `x·y − softplus(y)` for any
   `x`. The original-port demo binarizes inputs when `VAE_LIKELIHOOD=bernoulli`; the Jackson-Kang
  tutorial path preserves continuous `[0,1]` pixels like its `BCELoss`.
6. **Supported choices.** Inter-layer nonlinearity is ReLU or LeakyReLU (as in the repository
defaults/results and tutorial respectively);
   likelihood mean activation supports `Sigmoid` and `Identity`; `prior_std` is a scalar; channel
   and MLP hidden lists use fixed-capacity arrays (up to 8 entries). Arbitrary `nn.Module`
   nonlinearities/activations and CelebA JPEG loading are not ported (the MNIST IDX loader and
   synthetic generator cover the runnable demos).

## Gate

```sh
blood check bench/vae/
blood lint bench/vae/                           # 0 findings
BLOOD_THREADS=1 blood test --engine native tests/vae_parity_tests.blood tests/primitives_tests.blood
BLOOD_THREADS=4 blood test --engine native tests/vae_parity_tests.blood tests/primitives_tests.blood
blood build --release --lto thin vae.main -o /tmp/vae-demo
```
