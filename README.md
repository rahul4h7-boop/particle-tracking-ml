# Reading molecular motion from single-particle trajectories

**Question.** A microscope follows a single molecule inside a cell and returns a short, noisy list of
positions. From that alone, can we say *how* the molecule moves — freely, trapped, corralled, or
carried — and put a number on it? And where does machine learning actually beat the method the
field has used for fifty years?

The standard method is the **mean-squared displacement (MSD)**: plot how far the particle has
travelled against the time lag, fit a straight line on log-log axes, and read off the slope α.
α = 1 is ordinary diffusion, α < 1 is subdiffusion (crowding, trapping), α > 1 is directed
transport. The method is simple and interpretable, and it has two well-known weaknesses: it needs
long trajectories, and localization noise biases the slope downward.

This project rebuilds that baseline honestly, then measures exactly how much is gained by learning
from the increments directly — including the regime where the classical method is not merely
imprecise but *structurally wrong*.

---

## The physics

Four motion models are simulated, each with a known ground truth:

| Model | Physical picture | Parameter |
|---|---|---|
| **fBM** (fractional Brownian motion) | viscoelastic cytoplasm, crowding — correlated steps | α ∈ (0.2, 1.8) |
| **CTRW** (continuous-time random walk) | transient binding: the particle waits, then jumps | α ∈ (0.2, 1.0) |
| **Confined** | a receptor bouncing inside a membrane corral | radius R |
| **Directed** | motor-driven transport along a filament | drift speed v |

All trajectories are sampled at unit frame interval with unit diffusive step, then corrupted with
Gaussian localization noise σ — so the models differ in their *dynamics*, never in their overall
speed, and a classifier cannot cheat by reading off a scale.

**Why CTRW matters.** fBM is *ergodic*: averaging one long track over time gives the same answer as
averaging many tracks at one instant. CTRW is **not**. Its time-averaged MSD grows linearly in the
lag even when the ensemble MSD grows as t^α — the phenomenon known as *weak ergodicity breaking*
(Bouchaud 1992; He et al. 2008). A single-trajectory log-log fit therefore reports α ≈ 1 for a
trapped particle no matter how strong the trapping is. This is not a precision problem that more
frames would fix; it is the estimator answering a different question. `fig2` shows it directly, and
it is the clearest case for a learned estimator.

The simulators are verified against their own scaling laws in `tests/` — including a test that
asserts this failure mode exists, so the comparison cannot quietly become unfair to the baseline.

## Methods compared

1. **MSD log-log fit** — straight-line fit over the first four lags. What most papers do.
2. **MSD + noise fit** — fits MSD(τ) = Aτ^α + c, where the offset c absorbs localization noise
   (c = 4σ² in 2-D), by a grid over α with non-negative least squares for (A, c). A fair,
   noise-aware classical baseline, not a straw man.
3. **Gradient boosting** on 24 interpretable features: MSD slopes at several lag ranges,
   velocity autocorrelations, step-length kurtosis and the fraction of near-zero steps (the
   signature of CTRW waiting times), turning-angle statistics, straightness, and gyration-tensor
   shape. All computed after rescaling each track by its own step RMS.
4. **1-D CNN** on raw increments — five dilated residual blocks (receptive field 63 frames),
   global average + max pooling so one network handles every trajectory length, two heads
   (motion type, α) trained jointly. The α loss is applied only where α is defined.
5. **Ensemble** — the mean of 3 and 4.

## Evaluation

Trajectories of 25, 50, 100 and 200 frames, trained and tested on disjoint simulations. Two tests:

* **held-out test set** drawn from the training distribution (noise σ ∈ [0, 1]);
* **a harder test than anything seen in training** — σ ∈ [1, 2], i.e. localization error larger
  than the diffusive step itself. This is the honest question for a method meant for real
  microscopy, where the noise level is rarely known in advance.

Reported: mean absolute error in α, 4-way classification accuracy and macro-F1, a confusion matrix,
and permutation importance over the physical features.

## Results

48,000 training and 16,000 test trajectories across the four lengths.

**Estimating α** (mean absolute error; fBM and CTRW only, where α is defined):

| Method | all | fBM | CTRW | noise beyond training |
|---|---|---|---|---|
| MSD log-log fit | 0.317 | 0.247 | 0.387 | 0.602 |
| MSD + noise fit | 0.454 | 0.272 | 0.636 | 0.646 |
| Gradient boosting | 0.154 | 0.139 | 0.168 | 0.263 |
| 1-D CNN | 0.161 | 0.152 | 0.170 | 0.261 |
| **Ensemble** | **0.153** | **0.140** | **0.166** | **0.258** |

**Classifying the motion type** (4 classes, chance = 0.25):

| Method | accuracy | macro-F1 | 25 frames | 200 frames | noise beyond training |
|---|---|---|---|---|---|
| MSD features only (logistic) | 0.585 | 0.576 | 0.434 | 0.703 | 0.471 |
| Gradient boosting | 0.791 | 0.788 | 0.625 | 0.931 | 0.569 |
| 1-D CNN | 0.753 | 0.751 | 0.602 | 0.840 | 0.573 |
| **Ensemble** | **0.796** | **0.793** | **0.632** | **0.928** | **0.586** |

The learned estimators roughly **halve the error in α** (0.153 vs 0.317) and the gain is largest
exactly where the classical method is weakest: short tracks and trapping. Hand-engineered features
and the CNN land within 0.01 of each other, and the ensemble barely improves on either — they are
reading the same physics by two routes, which is reassuring rather than disappointing.

### The noise-aware baseline is *worse* — and that is the most useful result here

I added the three-parameter fit MSD(τ) = Aτ^α + c expecting it to be the strong baseline, since it
is the principled way to handle localization noise. It came out **worse overall than the naive
log-log slope** (0.454 vs 0.317). The per-length breakdown says why, and the two models fail for
different reasons:

* **fBM:** the noise fit is much worse on short tracks (0.427 at 25 frames vs 0.277) and
  **better on long ones** (0.177 at 200 frames vs 0.227). Three free parameters estimated from a
  handful of noisy lag points simply overfit; given enough frames, the extra parameter pays off and
  it crosses over at roughly 100 frames.
* **CTRW:** the noise fit is far worse at *every* length (0.506–0.808). No amount of data helps,
  because the estimator is fitting a power law to a time-averaged MSD that is **linear by
  construction** — the non-ergodicity described above. It is a well-specified model of the wrong
  process.

So the honest summary is not "machine learning beats MSD." It is: **more sophisticated classical
fitting only helps when the trajectory is long and the process is ergodic, and silently hurts
otherwise** — and a practitioner cannot tell which regime they are in from the data alone, which is
precisely the argument for a learned estimator that was trained across regimes.

### Robustness and failure modes

Pushed to localization noise **larger than anything in training** (σ up to twice the diffusive
step), every method degrades, but not equally: the ensemble's α error rises from 0.15 to 0.29 while
the classical fit goes from 0.20 to 0.65. Classification falls to 0.586 — well above the 0.471 of
the MSD-feature baseline, but far from the 0.796 in-distribution. **A model trained on simulations
should not be trusted at noise levels it never saw**, and this experiment puts a number on that
rather than leaving it as a caveat.

The confusion matrix (`fig6`) shows where the remaining error is, and it is physically sensible:
**fBM is the hard class** (59% recall), confused with *confined* when α is small and with *directed*
when α is large — because a strongly subdiffusive walk really does look corralled over a short
window, and a superdiffusive one really does look driven. CTRW, by contrast, is recovered 92% of the
time: its waiting-time signature is unmistakable once a method is allowed to look at the step
distribution instead of only the MSD.

Permutation importance ranks **drift signal-to-noise** first (0.192), then the **short-lag MSD
slope** (0.098) and **maximum excursion** (0.093) — i.e. the classifier leans on directedness,
anomalous scaling and spatial extent, in that order. Those are the three quantities a physicist
would reach for, which is a good sign that it is not exploiting a simulation artifact.

## Running it

```bash
pip install -r requirements.txt
python run_experiments.py          # full run, ~50 min on a laptop CPU
```

```bash
python run_experiments.py --quick  # small smoke test, ~1 min
```

```bash
python -m pytest tests             # physics checks on the simulators
```

No data download: everything is simulated, seeded and reproducible.

## Layout

```
spt/simulate.py   four motion models (fBM via Davies-Harte circulant embedding)
spt/msd.py        classical MSD estimators, including the noise-aware fit
spt/features.py   24 interpretable trajectory features
spt/cnn.py        multi-task dilated CNN on raw increments
run_experiments.py  the whole experiment; writes outputs/results.json and figures
tests/            physics sanity checks (scaling laws, ergodicity breaking, confinement)
```
