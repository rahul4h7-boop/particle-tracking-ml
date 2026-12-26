"""End-to-end experiment: simulate -> features -> models -> evaluation -> figures.

Usage:  python run_experiments.py            (full run, ~5-10 min on a laptop CPU)
        python run_experiments.py --quick    (small smoke test)
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from spt import cnn
from spt.features import features
from spt.msd import default_max_lag, ensemble_msd, fit_loglog, fit_noise, ta_msd
from spt.simulate import MODELS, generate, sim_ctrw, sim_fbm

LENGTHS = [25, 50, 100, 200]
OUT = Path("outputs"); FIG = OUT / "figures"
# reference categorical palette, fixed order (validated: scripts/validate_palette.js)
C = {"blue": "#257de0", "orange": "#f47230", "aqua": "#00b894", "yellow": "#f2a600", "magenta": "#ee7fac"}
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
METHOD_STYLE = {  # colour + marker, so identity is never colour alone
    "MSD log-log fit": (C["blue"], "o"),
    "MSD + noise fit": (C["orange"], "s"),
    "Gradient boosting": (C["aqua"], "^"),
    "1-D CNN": (C["yellow"], "D"),
    "Ensemble (GB+CNN)": (C["magenta"], "v"),
}
MODEL_LABEL = {"fbm": "fBM", "ctrw": "CTRW", "confined": "Confined", "directed": "Directed"}

plt.rcParams.update({
    "font.size": 10, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2,
    "ytick.color": INK2, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
    "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
    "figure.dpi": 130, "savefig.bbox": "tight", "lines.linewidth": 2,
})


def build(n_per_model, rng, noise_range=(0.0, 1.0)):
    """One TrajectorySet per length -> dict with stacked features/labels and per-length tensors."""
    sets = {L: generate(n_per_model, L, rng, noise_range) for L in LENGTHS}
    feats, names = {}, None
    for L, s in sets.items():
        feats[L], names = features(s.xy)
    return sets, feats, names


def stack(sets, feats, key):
    return np.concatenate([getattr(sets[L], key) for L in LENGTHS])


def main(quick: bool):
    t0 = time.time()
    OUT.mkdir(exist_ok=True); FIG.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(42)
    n_train, n_test, n_ood = (300, 100, 50) if quick else (3000, 1000, 500)
    epochs = 3 if quick else 14
    torch.set_num_threads(8)

    print("Simulating trajectories ...")
    tr_sets, tr_f, names = build(n_train, rng)
    te_sets, te_f, _ = build(n_test, rng)
    ood_sets, ood_f, _ = build(n_ood, rng, noise_range=(1.0, 2.0))  # noisier than anything in training
    Xtr = np.concatenate([tr_f[L] for L in LENGTHS]); ytr = stack(tr_sets, tr_f, "model"); atr = stack(tr_sets, tr_f, "alpha")
    Xte = np.concatenate([te_f[L] for L in LENGTHS]); yte = stack(te_sets, te_f, "model"); ate = stack(te_sets, te_f, "alpha")
    Lte = np.concatenate([np.full(len(te_sets[L].model), L) for L in LENGTHS])
    nte = stack(te_sets, te_f, "noise")
    Xood = np.concatenate([ood_f[L] for L in LENGTHS]); yood = stack(ood_sets, ood_f, "model"); aood = stack(ood_sets, ood_f, "alpha")
    Lood = np.concatenate([np.full(len(ood_sets[L].model), L) for L in LENGTHS])
    print(f"  train {len(ytr):,}  test {len(yte):,}  OOD-noise test {len(yood):,}  ({time.time() - t0:.0f}s)")

    # ------------------------------------------------------------------ classical baselines
    def msd_baselines(sets):
        a1, a2 = [], []
        for L in LENGTHS:
            m = ta_msd(sets[L].xy, default_max_lag(L))
            a1.append(fit_loglog(m, 4)); a2.append(fit_noise(m))
        return np.concatenate(a1), np.concatenate(a2)

    te_loglog, te_noisefit = msd_baselines(te_sets)
    ood_loglog, ood_noisefit = msd_baselines(ood_sets)

    # ------------------------------------------------------------------ gradient boosting
    print("Training gradient boosting ...")
    gb_cls = HistGradientBoostingClassifier(max_iter=400, learning_rate=0.08, early_stopping=True,
                                            validation_fraction=0.1, random_state=0).fit(Xtr, ytr)
    lab = ~np.isnan(atr)
    gb_reg = HistGradientBoostingRegressor(max_iter=600, learning_rate=0.08, loss="absolute_error",
                                           early_stopping=True, validation_fraction=0.1,
                                           random_state=0).fit(Xtr[lab], atr[lab])
    # MSD-only classifier: what you can do with the three classical MSD descriptors alone
    msd_cols = [names.index(k) for k in ("msd_slope_1_4", "msd_slope_late", "msd_ratio_end")]
    msd_cls = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000)).fit(Xtr[:, msd_cols], ytr)

    # ------------------------------------------------------------------ CNN
    print("Training 1-D CNN ...")
    buckets = [(cnn.to_input(tr_sets[L].xy), tr_sets[L].model, tr_sets[L].alpha) for L in LENGTHS]
    net = cnn.train(buckets, epochs=epochs)

    def cnn_predict(sets):
        ps, als = zip(*(cnn.predict(net, cnn.to_input(sets[L].xy)) for L in LENGTHS))
        return np.concatenate(ps), np.concatenate(als)

    te_cnn_p, te_cnn_a = cnn_predict(te_sets)
    ood_cnn_p, ood_cnn_a = cnn_predict(ood_sets)

    # ------------------------------------------------------------------ evaluation
    preds_alpha = {
        "MSD log-log fit": te_loglog, "MSD + noise fit": te_noisefit,
        "Gradient boosting": gb_reg.predict(Xte), "1-D CNN": te_cnn_a,
    }
    preds_alpha["Ensemble (GB+CNN)"] = 0.5 * (preds_alpha["Gradient boosting"] + preds_alpha["1-D CNN"])
    ood_alpha = {
        "MSD log-log fit": ood_loglog, "MSD + noise fit": ood_noisefit,
        "Gradient boosting": gb_reg.predict(Xood), "1-D CNN": ood_cnn_a,
    }
    ood_alpha["Ensemble (GB+CNN)"] = 0.5 * (ood_alpha["Gradient boosting"] + ood_alpha["1-D CNN"])

    probs = {
        "MSD features only (logistic)": msd_cls.predict_proba(Xte[:, msd_cols]),
        "Gradient boosting": gb_cls.predict_proba(Xte),
        "1-D CNN": te_cnn_p,
    }
    probs["Ensemble (GB+CNN)"] = 0.5 * (probs["Gradient boosting"] + probs["1-D CNN"])
    ood_probs = {
        "MSD features only (logistic)": msd_cls.predict_proba(Xood[:, msd_cols]),
        "Gradient boosting": gb_cls.predict_proba(Xood), "1-D CNN": ood_cnn_p,
    }
    ood_probs["Ensemble (GB+CNN)"] = 0.5 * (ood_probs["Gradient boosting"] + ood_probs["1-D CNN"])

    def mae(p, a, m):
        return float(np.mean(np.abs(p[m] - a[m])))

    res = {"n_train": int(len(ytr)), "n_test": int(len(yte)), "n_ood": int(len(yood)),
           "alpha_mae": {}, "alpha_mae_by_length": {}, "alpha_mae_ood_noise": {},
           "classification": {}, "classification_by_length": {}, "classification_ood_noise": {}}
    has_a = ~np.isnan(ate); has_a_ood = ~np.isnan(aood)
    for meth, p in preds_alpha.items():
        res["alpha_mae"][meth] = {
            "all": mae(p, ate, has_a),
            "fBM": mae(p, ate, yte == 0), "CTRW": mae(p, ate, yte == 1),
        }
        res["alpha_mae_by_length"][meth] = {
            str(L): {"fBM": mae(p, ate, (yte == 0) & (Lte == L)), "CTRW": mae(p, ate, (yte == 1) & (Lte == L))}
            for L in LENGTHS}
        res["alpha_mae_ood_noise"][meth] = mae(ood_alpha[meth], aood, has_a_ood)
    for meth, p in probs.items():
        yh = p.argmax(1)
        res["classification"][meth] = {"accuracy": float(accuracy_score(yte, yh)),
                                       "macro_f1": float(f1_score(yte, yh, average="macro"))}
        res["classification_by_length"][meth] = {str(L): float(accuracy_score(yte[Lte == L], yh[Lte == L])) for L in LENGTHS}
        yo = ood_probs[meth].argmax(1)
        res["classification_ood_noise"][meth] = float(accuracy_score(yood, yo))

    # noise-level breakdown for alpha (in-distribution 0-1 plus OOD 1-2)
    bins = np.array([0, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0])
    all_noise = np.concatenate([nte[has_a], stack(ood_sets, ood_f, "noise")[has_a_ood]])
    res["alpha_mae_by_noise"] = {}
    for meth in preds_alpha:
        err = np.abs(np.concatenate([preds_alpha[meth][has_a] - ate[has_a], ood_alpha[meth][has_a_ood] - aood[has_a_ood]]))
        idx = np.digitize(all_noise, bins) - 1
        res["alpha_mae_by_noise"][meth] = [float(err[idx == i].mean()) for i in range(len(bins) - 1)]
    res["noise_bins"] = bins.tolist()

    print("Permutation importance ...")
    sub = np.random.default_rng(0).choice(len(yte), size=min(4000, len(yte)), replace=False)
    pi = permutation_importance(gb_cls, Xte[sub], yte[sub], n_repeats=5, random_state=0, scoring="accuracy")
    order = np.argsort(pi.importances_mean)[::-1]
    res["feature_importance"] = {names[i]: float(pi.importances_mean[i]) for i in order}
    yh_ens = probs["Ensemble (GB+CNN)"].argmax(1)
    res["confusion_ensemble"] = confusion_matrix(yte, yh_ens).tolist()
    res["runtime_seconds"] = round(time.time() - t0, 1)
    (OUT / "results.json").write_text(json.dumps(res, indent=2))

    # ------------------------------------------------------------------ figures
    print("Drawing figures ...")
    fig_examples(te_sets)
    fig_ergodicity(rng)
    fig_alpha_by_length(res)
    fig_alpha_scatter(preds_alpha, ate, yte)
    fig_noise(res)
    fig_classification(res, yte, yh_ens)
    fig_importance(res)
    print_summary(res)
    print(f"Done in {time.time() - t0:.0f}s. Results -> outputs/results.json, figures -> outputs/figures/")


# ---------------------------------------------------------------------- figure helpers

def fig_examples(sets):
    s = sets[200]
    fig, axes = plt.subplots(2, 4, figsize=(11, 5.4))
    for mi, name in enumerate(MODELS):
        idx = np.where(s.model == mi)[0][:2]
        for r, i in enumerate(idx):
            ax = axes[r, mi]
            xy = s.xy[i] - s.xy[i].mean(0)
            ax.plot(xy[:, 0], xy[:, 1], color=C["blue"], lw=1.0)
            ax.plot(*xy[0], "o", color=INK, ms=4); ax.set_aspect("equal"); ax.grid(False)
            ax.set_xticks([]); ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_visible(False)
            extra = (f"α = {s.alpha[i]:.2f}" if mi < 2 else
                     f"R = {s.param[i]:.1f}" if name == "confined" else f"v = {s.param[i]:.2f}")
            ax.set_title(f"{MODEL_LABEL[name]}  ({extra})", fontsize=9, color=INK)
    fig.suptitle("Example simulated trajectories (200 frames, with localization noise; dot = start)", color=INK)
    fig.savefig(FIG / "fig1_example_trajectories.png"); plt.close(fig)


def fig_ergodicity(rng):
    n, lag = 1000, 300
    a = 0.5
    ctrw = sim_ctrw(np.full(400, a), n, rng)
    fbm = sim_fbm(np.full(400, a), n, rng)
    t = np.arange(1, lag + 1)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharey=True)
    for ax, xy, title in [(axes[0], fbm, "fBM, α = 0.5 (ergodic)"), (axes[1], ctrw, "CTRW, α = 0.5 (non-ergodic)")]:
        ta = ta_msd(xy[:25], lag)
        for k, row in enumerate(ta):
            if row[0] > 0:
                ax.loglog(t, row, color="#b6d5f8", lw=0.8, label="single-track time-averaged MSD" if k == 0 else None)
        ax.loglog(t, ensemble_msd(xy, lag), color=C["orange"], lw=2.2, label="ensemble MSD")
        ref = t ** a * ensemble_msd(xy, lag)[9] / 10 ** a
        ax.loglog(t, ref, "--", color=INK, lw=1.2, label="∝ t^0.5")
        ax.loglog(t, t * ta[ta[:, 0] > 0][:, 9].mean() / 10, ":", color=INK2, lw=1.2, label="∝ t (linear)")
        ax.set_title(title, color=INK); ax.set_xlabel("lag time (frames)")
    axes[0].set_ylabel("MSD (step² units)")
    axes[1].legend(loc="upper left", fontsize=8)
    fig.suptitle("Why the classical MSD fit fails for trapping: weak ergodicity breaking in CTRW", color=INK, y=1.02)
    fig.tight_layout()
    fig.savefig(FIG / "fig2_ergodicity_breaking.png"); plt.close(fig)


def fig_alpha_by_length(res):
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharey=True)
    # one y-limit covering every method in both panels, so no line is silently off-scale
    top = max(res["alpha_mae_by_length"][m][str(L)][mod]
              for m in METHOD_STYLE for L in LENGTHS for mod in ("fBM", "CTRW"))
    for ax, mod in zip(axes, ["fBM", "CTRW"]):
        for meth, (col, mk) in METHOD_STYLE.items():
            y = [res["alpha_mae_by_length"][meth][str(L)][mod] for L in LENGTHS]
            ax.plot(LENGTHS, y, color=col, marker=mk, ms=7, label=meth)
        ax.set_xscale("log"); ax.set_xticks(LENGTHS); ax.set_xticklabels(LENGTHS); ax.minorticks_off()
        ax.set_title(f"{mod} trajectories", color=INK); ax.set_xlabel("trajectory length (frames)")
        ax.set_ylim(0, top * 1.08)
    axes[0].set_ylabel("mean absolute error in α")
    axes[1].legend(fontsize=8, loc="upper right")
    fig.suptitle("Error in the anomalous exponent α vs trajectory length (lower is better)", color=INK)
    fig.savefig(FIG / "fig3_alpha_error_by_length.png"); plt.close(fig)


def fig_alpha_scatter(preds, a, y):
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.6), sharey=True)
    rng = np.random.default_rng(1)
    for ax, meth in zip(axes, ["MSD + noise fit", "Ensemble (GB+CNN)"]):
        for mi, (col, mk) in zip([0, 1], [(C["blue"], "o"), (C["orange"], "s")]):
            idx = np.where(y == mi)[0]; idx = rng.choice(idx, size=min(1200, len(idx)), replace=False)
            ax.scatter(a[idx], preds[meth][idx], s=9, color=col, marker=mk, alpha=0.45, linewidths=0,
                       label=MODEL_LABEL[MODELS[mi]])
        ax.plot([0, 2], [0, 2], color=INK, lw=1)
        ax.set_xlim(0, 2); ax.set_ylim(-0.1, 2.1); ax.set_xlabel("true α"); ax.set_title(meth, color=INK)
    axes[0].set_ylabel("estimated α"); axes[0].legend(loc="upper left", markerscale=2)
    fig.suptitle("Estimated vs true α on held-out trajectories (all lengths; diagonal = perfect)", color=INK)
    fig.savefig(FIG / "fig4_alpha_true_vs_predicted.png"); plt.close(fig)


def fig_noise(res):
    b = res["noise_bins"]; mid = [(b[i] + b[i + 1]) / 2 for i in range(len(b) - 1)]
    fig, ax = plt.subplots(figsize=(7.5, 4))
    ax.axvspan(1.0, 2.0, color="#f2f2f2", zorder=0)
    ax.text(1.5, 0.02, "noisier than any\ntraining data", ha="center", va="bottom", color=INK2, fontsize=8,
            transform=ax.get_xaxis_transform())
    for meth, (col, mk) in METHOD_STYLE.items():
        ax.plot(mid, res["alpha_mae_by_noise"][meth], color=col, marker=mk, ms=7, label=meth)
    ax.set_xlabel("localization noise σ (in units of the diffusive step)"); ax.set_ylabel("mean absolute error in α")
    ax.set_ylim(bottom=0); ax.legend(fontsize=8, loc="upper left")
    ax.set_title("Robustness to localization noise (fBM + CTRW, all lengths)", color=INK)
    fig.savefig(FIG / "fig5_alpha_error_vs_noise.png"); plt.close(fig)


def fig_classification(res, y, yh):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), gridspec_kw={"width_ratios": [1.2, 1]})
    ax = axes[0]
    styles = {"MSD features only (logistic)": (C["blue"], "o"), "Gradient boosting": (C["aqua"], "^"),
              "1-D CNN": (C["yellow"], "D"), "Ensemble (GB+CNN)": (C["magenta"], "v")}
    for meth, (col, mk) in styles.items():
        ax.plot(LENGTHS, [res["classification_by_length"][meth][str(L)] for L in LENGTHS], color=col, marker=mk, ms=7, label=meth)
    ax.axhline(0.25, color=INK2, lw=1, ls=":"); ax.text(LENGTHS[0], 0.26, "chance", color=INK2, fontsize=8)
    ax.set_xscale("log"); ax.set_xticks(LENGTHS); ax.set_xticklabels(LENGTHS); ax.minorticks_off()
    ax.set_ylim(0.2, 1.0); ax.set_xlabel("trajectory length (frames)"); ax.set_ylabel("accuracy (4 classes)")
    ax.set_title("Motion-type classification accuracy", color=INK); ax.legend(fontsize=8, loc="lower right")
    ax = axes[1]
    cm = confusion_matrix(y, yh, normalize="true")
    ax.imshow(cm, cmap=matplotlib.colors.LinearSegmentedColormap.from_list("blue", ["#ffffff", "#cce3fd", "#519ced", "#1757ac", "#0e3d7e"]), vmin=0, vmax=1)
    labels = [MODEL_LABEL[m] for m in MODELS]
    ax.set_xticks(range(4)); ax.set_xticklabels(labels); ax.set_yticks(range(4)); ax.set_yticklabels(labels)
    ax.grid(False)
    for i in range(4):
        for j in range(4):
            ax.text(j, i, f"{cm[i, j]:.2f}", ha="center", va="center", color="#ffffff" if cm[i, j] > 0.5 else INK, fontsize=9)
    ax.set_xlabel("predicted"); ax.set_ylabel("true"); ax.set_title("Ensemble confusion matrix (row-normalized)", color=INK)
    fig.savefig(FIG / "fig6_classification.png"); plt.close(fig)


def fig_importance(res):
    items = list(res["feature_importance"].items())[:12][::-1]
    fig, ax = plt.subplots(figsize=(7, 4.4))
    ax.barh([k for k, _ in items], [v for _, v in items], color=C["blue"], height=0.6)
    ax.set_xlabel("drop in accuracy when the feature is shuffled"); ax.grid(axis="y", visible=False)
    ax.set_title("Which physical features the classifier relies on (top 12)", color=INK)
    fig.savefig(FIG / "fig7_feature_importance.png"); plt.close(fig)


def print_summary(res):
    print("\nα mean absolute error (held-out fBM + CTRW):")
    for m, v in res["alpha_mae"].items():
        print(f"  {m:22s} all {v['all']:.3f}   fBM {v['fBM']:.3f}   CTRW {v['CTRW']:.3f}   noisier-than-training {res['alpha_mae_ood_noise'][m]:.3f}")
    print("\nClassification (4 motion types):")
    for m, v in res["classification"].items():
        print(f"  {m:30s} acc {v['accuracy']:.3f}  macro-F1 {v['macro_f1']:.3f}  noisier-than-training acc {res['classification_ood_noise'][m]:.3f}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    main(ap.parse_args().quick)
