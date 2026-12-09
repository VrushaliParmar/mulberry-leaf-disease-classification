"""
analyze_reliability.py -- computes every number the paper's placeholders ask for.

Input : run_seed*.npz files written by train_runs.py. Each holds
        val_probs (n_val,3), val_y (n_val,), test_probs (n_test,3), test_y (n_test,)
Output: results_summary.csv, per_run_metrics.csv, fig4_reliability_riskcoverage.png
Rule  : temperature and threshold are fitted on VALIDATION data only; the test set is never tuned on.

Usage : python analyze_reliability.py --runs runs/ --target_risk 0.05
"""
import argparse, glob, os
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.optimize import minimize_scalar
from sklearn.metrics import f1_score, recall_score, cohen_kappa_score

EPS = 1e-12
CLASSES = ["Healthy", "Leaf rust", "Leaf spot"]      # order must match training labels 0,1,2
SPOT = 2

def softmax_T(probs, T):
    z = np.log(np.clip(probs, EPS, 1.0)) / T          # log-probs act as logits up to a constant
    z -= z.max(1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(1, keepdims=True)

def nll(probs, y):   return float(-np.mean(np.log(np.clip(probs[np.arange(len(y)), y], EPS, 1))))
def brier(probs, y): return float(np.mean(np.sum((probs - np.eye(probs.shape[1])[y]) ** 2, axis=1)))

def ece(probs, y, bins=15):
    conf, pred = probs.max(1), probs.argmax(1)
    correct = (pred == y).astype(float)
    edges = np.linspace(0, 1, bins + 1)
    total, n = 0.0, len(y)
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            total += m.sum() / n * abs(correct[m].mean() - conf[m].mean())
    return float(total)

def fit_temperature(val_probs, val_y):
    res = minimize_scalar(lambda lt: nll(softmax_T(val_probs, np.exp(lt)), val_y),
                          bounds=(np.log(0.05), np.log(10)), method="bounded")
    return float(np.exp(res.x))

def risk_coverage_curve(conf, correct):
    order = np.argsort(-conf)
    err = 1 - correct[order]
    k = np.arange(1, len(conf) + 1)
    return k / len(conf), np.cumsum(err) / k           # coverage, risk

def aurc(conf, correct):
    return float(risk_coverage_curve(conf, correct)[1].mean())

def pick_threshold(val_conf, val_correct, target_risk):
    """smallest tau whose validation risk <= target (maximises coverage); None if unreachable"""
    for tau in np.sort(np.unique(val_conf)):
        acc = val_conf >= tau
        if acc.sum() and (1 - val_correct[acc]).mean() <= target_risk:
            return float(tau)
    return None

def analyse_run(d, target_risk):
    vp, vy, tp, ty = d["val_probs"], d["val_y"], d["test_probs"], d["test_y"]
    T = fit_temperature(vp, vy)
    tp_ts = softmax_T(tp, T)
    pred = tp.argmax(1)
    r = dict(
        acc=100 * (pred == ty).mean(), macro_f1=f1_score(ty, pred, average="macro"),
        kappa=cohen_kappa_score(ty, pred), spot_recall=100 * recall_score(ty, pred, labels=[SPOT], average=None)[0],
        T=T, ece_raw=ece(tp, ty), ece_ts=ece(tp_ts, ty), nll_raw=nll(tp, ty), nll_ts=nll(tp_ts, ty),
        brier_raw=brier(tp, ty), brier_ts=brier(tp_ts, ty),
        aurc=aurc(tp.max(1), (pred == ty).astype(float)),
    )
    vcorrect = (vp.argmax(1) == vy).astype(float)
    tau = pick_threshold(vp.max(1), vcorrect, target_risk)
    r["tau"] = tau if tau is not None else np.nan
    if tau is not None:
        acc_mask = tp.max(1) >= tau
        r["test_coverage"] = 100 * acc_mask.mean()
        r["test_risk"] = 100 * (1 - (pred[acc_mask] == ty[acc_mask]).mean()) if acc_mask.any() else np.nan
        diseased_as_healthy = (ty != 0) & (pred == 0)
        r["dis_as_healthy_total"] = int(diseased_as_healthy.sum())
        r["dis_as_healthy_still_accepted"] = int((diseased_as_healthy & acc_mask).sum())
        spot = ty == SPOT
        r["spot_referred_pct"] = 100 * (spot & ~acc_mask).sum() / max(spot.sum(), 1)
    return r

def reliability_panel(ax, probs, y, label, bins=15):
    conf, correct = probs.max(1), (probs.argmax(1) == y).astype(float)
    edges = np.linspace(0, 1, bins + 1); xs, ys = [], []
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.sum() >= 3: xs.append(conf[m].mean()); ys.append(correct[m].mean())
    ax.plot(xs, ys, marker="o", ms=3, lw=1, label=label)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="runs"); ap.add_argument("--target_risk", type=float, default=0.05)
    ap.add_argument("--out", default="."); a = ap.parse_args()
    files = sorted(glob.glob(os.path.join(a.runs, "run_seed*.npz")))
    assert files, "no run_seed*.npz found"
    data = [np.load(f) for f in files]
    rows = [analyse_run(d, a.target_risk) for d in data]
    df = pd.DataFrame(rows, index=[os.path.basename(f) for f in files])
    df.to_csv(os.path.join(a.out, "per_run_metrics.csv"))
    summ = pd.DataFrame({"mean": df.mean(numeric_only=True), "sd": df.std(numeric_only=True, ddof=1),
                         "min": df.min(numeric_only=True), "max": df.max(numeric_only=True)}).round(4)
    summ.to_csv(os.path.join(a.out, "results_summary.csv")); print(summ.to_string())

    plt.rcParams.update({"font.family": "serif", "font.size": 8})
    fig, ax = plt.subplots(1, 2, figsize=(7, 2.8))
    d0 = data[0]; T0 = fit_temperature(d0["val_probs"], d0["val_y"])
    ax[0].plot([0, 1], [0, 1], "k--", lw=0.6, label="perfect")
    reliability_panel(ax[0], d0["test_probs"], d0["test_y"], "raw")
    reliability_panel(ax[0], softmax_T(d0["test_probs"], T0), d0["test_y"], f"T-scaled (T={T0:.2f})")
    ax[0].set(xlabel="confidence", ylabel="accuracy", xlim=(0, 1), ylim=(0, 1.02), title="Reliability (first split)"); ax[0].legend(fontsize=6)
    for d in data:
        c, rk = risk_coverage_curve(d["test_probs"].max(1), (d["test_probs"].argmax(1) == d["test_y"]).astype(float))
        ax[1].plot(c, 100 * rk, lw=0.7, color="0.6")
    c, rk = risk_coverage_curve(d0["test_probs"].max(1), (d0["test_probs"].argmax(1) == d0["test_y"]).astype(float))
    ax[1].plot(c, 100 * rk, lw=1.4, color="k", label="first split")
    ax[1].set(xlabel="coverage", ylabel="selective risk (%)", title="Risk-coverage (grey: all splits)"); ax[1].legend(fontsize=6)
    fig.tight_layout(); fig.savefig(os.path.join(a.out, "fig4_reliability_riskcoverage.png"), dpi=300)

if __name__ == "__main__":
    main()
