"""Phase 3-5 of the report: build the labelled outcome dataset, then compare
(i) always-use-one-method baselines, (ii) v1 rule router, (iii) v2 learned router,
(iv) run-everything-and-pick-best-A, (v) oracle - plus calibration (reliability diagram, ECE).

ALL numbers produced here are on SYNTHETIC pairs with a SIMULATED crater detector. They test the
machinery; they are not claims about real Chandrayaan-2 data."""
import os, time, json
import numpy as np
import pandas as pd
from .pipeline import LunarMatch
from .config import Config
from .router import RuleRouter
from .synth import make_pair, grid_error, SimulatedCraterDetector
from .predictor import LearnedRouter, feature_vector, FEATURE_NAMES

STRATS = ["classical", "invariant", "structural"]      # 'learned' needs torch+kornia (see README)
SUCCESS_PX = 3.0


def sample_params(rng):
    el_a = rng.uniform(3, 65)
    az_a = rng.uniform(0, 360)
    return dict(
        crater_density=float(np.exp(rng.uniform(np.log(0.05), np.log(2.0)))),
        sun_a=(float(el_a), float(az_a)),
        sun_b=(float(np.clip(el_a + rng.uniform(-35, 35), 2, 70)), float((az_a + rng.uniform(-170, 170)) % 360)),
        scale_ratio=float(rng.choice([1, 1, 2, 3, 4])),
        rot_deg=2.0, shift_px=25.0)


def generate_outcomes(n, seed, out_csv, cfg: Config = None, verbose=True):
    """Runs every strategy on n synthetic pairs. Resumable (appends to out_csv)."""
    cfg = cfg or Config()
    lm = LunarMatch(cfg)
    done = len(pd.read_csv(out_csv)) if os.path.exists(out_csv) else 0
    rows = []
    t_start = time.time()
    for i in range(done, n):
        rng = np.random.default_rng(seed * 100003 + i)
        kw = sample_params(rng)
        p = make_pair(rng, **kw)
        row = dict(pair=i, **{k: (v if not isinstance(v, tuple) else None) for k, v in kw.items()})
        row.update(sun_el_a=kw["sun_a"][0], sun_az_a=kw["sun_a"][1], sun_el_b=kw["sun_b"][0], sun_az_b=kw["sun_b"][1])
        for s in STRATS:
            det = SimulatedCraterDetector(p["craters_a"], p["craters_b"], seed=i)
            r = lm.run(p["img_a"], p["img_b"], p["meta_a"], p["meta_b"], p["dem_a"],
                       force_strategy=s, crater_detector=det)
            err = grid_error(r.H, p["H_gt"], p["img_a"].shape) if r.H is not None else np.inf
            row[f"acc_{s}"] = int(r.status == "ACCEPT")
            row[f"err_{s}"] = err if np.isfinite(err) else 1e6
            row[f"succ_{s}"] = int(err < SUCCESS_PX)
            row[f"A_{s}"] = r.achieved_reliability if r.achieved_reliability is not None else 0.0
            row[f"t_{s}"] = r.runtime_s
            f, d, D, R = r.features, r.subscores, r.difficulty, r.expected_reliability
        # pair-level (strategy independent) quantities
        for name, v in zip(FEATURE_NAMES, feature_vector(f, d, D)):
            row[f"x_{name}"] = float(v)
        row["R_v1"] = R
        name, _, trace = RuleRouter().decide(f, d, D, R, cfg, set(STRATS))
        row["v1_choice"] = name
        rows.append(row)
        if verbose and (i + 1) % 10 == 0:
            print(f"  pair {i+1}/{n}  ({time.time()-t_start:.0f}s)", flush=True)
        if time.time() - t_start > 230:         # stay inside sandbox call limits; re-run to resume
            break
    if rows:
        df = pd.DataFrame(rows)
        df.to_csv(out_csv, mode="a", header=not os.path.exists(out_csv), index=False)
    return len(pd.read_csv(out_csv))


# ----------------------------------------------------------------------------------------------
def ece(prob, outcome, bins=8):
    prob, outcome = np.asarray(prob, float), np.asarray(outcome, float)
    edges = np.linspace(0, 1, bins + 1)
    idx = np.clip(np.digitize(prob, edges) - 1, 0, bins - 1)
    tot, curve = 0.0, []
    for b in range(bins):
        m = idx == b
        if m.any():
            tot += m.mean() * abs(prob[m].mean() - outcome[m].mean())
            curve.append((prob[m].mean(), outcome[m].mean(), int(m.sum())))
    return float(tot), curve


def crossval_probs(df, folds=5, seed=0):
    from sklearn.model_selection import KFold
    X = df[[f"x_{n}" for n in FEATURE_NAMES]].values
    P = {s: np.zeros(len(df)) for s in STRATS}
    for tr, te in KFold(folds, shuffle=True, random_state=seed).split(X):
        lr = LearnedRouter().fit(X[tr], {s: df[f"succ_{s}"].values[tr] for s in STRATS})
        pr = lr.proba(X[te])
        for s in STRATS:
            P[s][te] = pr[s]
    return P


def recompute_accept(df, cfg=None):
    """acc_ = verified AND A >= per-strategy tau_acc (A>0 means verification passed)."""
    cfg = cfg or Config()
    for s in STRATS:
        df[f"acc_{s}"] = ((df[f"A_{s}"] > 0) & (df[f"A_{s}"] >= cfg.tau_acc[s])).astype(int)
    return df


def evaluate(csv, out_dir, tau_v2=0.5, train_csv=None):
    """If train_csv is given, the v2 router is trained on it and tested on `csv` (held-out);
    otherwise out-of-fold 5-fold CV on `csv`."""
    os.makedirs(out_dir, exist_ok=True)
    df = recompute_accept(pd.read_csv(csv))
    n = len(df)
    summ = {}

    def summarise(name, choice, cost):
        """choice: array of strategy names or 'abstain' (per pair)."""
        acc = np.array([c != "abstain" and df[f"acc_{c}"].iat[i] == 1 for i, c in enumerate(choice)])
        ok = np.array([c != "abstain" and df[f"succ_{c}"].iat[i] == 1 for i, c in enumerate(choice)])
        correct_acc = acc & ok
        summ[name] = {
            "correct_accepted_%": 100 * correct_acc.mean(),
            "silent_failure_%": 100 * (acc & ~ok).mean(),
            "abstain/reject_%": 100 * (~acc).mean(),
            "selective_acc_%": 100 * correct_acc.sum() / max(acc.sum(), 1),
            "mean_runtime_s": float(np.mean(cost)),
        }

    for s in STRATS:                                               # (i) always-X
        summarise(f"always {s}", [s] * n, df[f"t_{s}"].values)
    v1 = df["v1_choice"].values                                    # (ii) v1 rules
    summarise("router v1 (rules)", v1, [df[f"t_{c}"].iat[i] if c != "abstain" else 0.0 for i, c in enumerate(v1)])
    if train_csv:                                                  # (iii) v2 learned, held-out set
        tr = pd.read_csv(train_csv)
        lr = LearnedRouter().fit(tr[[f"x_{n}" for n in FEATURE_NAMES]].values,
                                 {s: tr[f"succ_{s}"].values for s in STRATS})
        P = lr.proba(df[[f"x_{n}" for n in FEATURE_NAMES]].values)
    else:
        P = crossval_probs(df)
    v2, v2p = [], []
    for i in range(n):
        c, pr = LearnedRouter.choose({s: P[s][i] for s in STRATS}, tau_v2, 0.05)
        v2.append(c); v2p.append(pr)
    summarise("router v2 (learned)", v2, [df[f"t_{c}"].iat[i] if c != "abstain" else 0.0 for i, c in enumerate(v2)])
    # (iv) run all, keep the accepted result with highest achieved reliability A
    best = []
    for i in range(n):
        cand = [s for s in STRATS if df[f"acc_{s}"].iat[i] == 1]
        best.append(max(cand, key=lambda s: df[f"A_{s}"].iat[i]) if cand else "abstain")
    summarise("run-all, keep best-A (costly)", best, df[[f"t_{s}" for s in STRATS]].sum(1).values)
    orc = [next((s for s in STRATS if df[f"succ_{s}"].iat[i] and df[f"acc_{s}"].iat[i]), "abstain") for i in range(n)]
    summarise("oracle (upper bound)", orc, [0.0] * n)

    table = pd.DataFrame(summ).T.round(1)
    # calibration of the *pre-match* reliability of the routed strategy
    out = {"n_pairs": n, "success_threshold_px": SUCCESS_PX}
    m1 = np.array([c != "abstain" for c in v1])
    s1 = np.array([df[f"succ_{c}"].iat[i] if c != "abstain" else 0 for i, c in enumerate(v1)])[m1]
    e1, c1 = ece(df["R_v1"].values[m1], s1)
    m2 = np.array([c != "abstain" for c in v2])
    s2 = np.array([df[f"succ_{c}"].iat[i] if c != "abstain" else 0 for i, c in enumerate(v2)])[m2]
    e2, c2 = ece(np.array(v2p)[m2], s2)
    out.update({"ECE_v1_R=1-D": e1, "ECE_v2_predicted_P": e2})
    # plot
    try:
        import matplotlib; matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(1, 2, figsize=(10, 4.2))
        ax[0].plot([0, 1], [0, 1], "k--", lw=1)
        for curve, lab, col in [(c1, f"v1 rules  (ECE={e1:.2f})", "tab:orange"), (c2, f"v2 learned (ECE={e2:.2f})", "tab:blue")]:
            if curve:
                a = np.array(curve); ax[0].plot(a[:, 0], a[:, 1], "o-", label=lab, color=col)
        ax[0].set_xlabel("predicted reliability (before matching)"); ax[0].set_ylabel("observed success rate")
        ax[0].set_title("Reliability diagram (routed strategy)"); ax[0].legend(); ax[0].set_xlim(0, 1); ax[0].set_ylim(0, 1)
        names = list(summ)
        ax[1].barh(names, [summ[k]["correct_accepted_%"] for k in names], color="tab:green", label="correct & accepted")
        ax[1].barh(names, [summ[k]["silent_failure_%"] for k in names],
                   left=[summ[k]["correct_accepted_%"] for k in names], color="tab:red", label="silent failure")
        ax[1].set_xlabel("% of pairs"); ax[1].legend(loc="center right"); ax[1].invert_yaxis()
        ax[1].set_title("Outcome by method (synthetic pairs)")
        plt.tight_layout(); plt.savefig(os.path.join(out_dir, "benchmark.png"), dpi=130)
    except Exception as e:                                         # plotting is optional
        print("plot skipped:", e)
    table.to_csv(os.path.join(out_dir, "results_table.csv"))
    json.dump(out, open(os.path.join(out_dir, "calibration.json"), "w"), indent=2)
    return table, out
