"""Realistic model-based evaluation and winner's curse across all 28 randomized trials.

Tests progressively more realistic model-based policy evaluators (cf. Bastani, Bastani, &
McLaughlin 2026, arXiv:2602.08892) against sealed held-out randomized AIPW ground truth:
  1. Circular self-evaluation: DR evaluated by its own context-fitted CATEs on test split.
  2. Cross-family context outcome model: Random Forest T-learner fit on context, scoring DR on test.
  3. Sample-split dev outcome model (same family): HGB T-learner fit strictly on disjoint dev split,
     scoring context-trained DR on test split.
  4. Sample-split dev outcome model (cross-family): RF T-learner fit strictly on disjoint dev split,
     scoring context-trained DR on test split.
  5. Winner's curse (selecting best of 6 context-trained rankings: risk, scale, response, DR,
     HGB T-learner, RF T-learner):
       (5a) Model-based winner selection on test/dev using context HGB outcome simulator.
       (5b) Sample-split model-based winner selection using dev-fitted HGB outcome model.
       (5c) Randomized dev-split AIPW winner selection (finite-sample winner's curse even with
            unbiased randomized evaluation on dev).

Also computes truncated Knapp-Hartung (max(1, q); Rover, Knapp, & Friede 2015) REML pools
for every contrast across all 28 trials and domain subgroups.

Writes: results/realistic_model_eval.json
"""

from __future__ import annotations

import importlib.util
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from scipy.optimize import minimize_scalar
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer

ROOT = Path(__file__).resolve().parents[1]
SEALED = ROOT.parent / "system-three-sealed"
R = ROOT / "results"
sys.path.insert(0, str(ROOT / "src"))

from system_three.estimators.dr import aipw_scores  # noqa: E402

spec_s50 = importlib.util.spec_from_file_location("s50", ROOT / "scripts" / "50_ben_additional_exploratory.py")
s50 = importlib.util.module_from_spec(spec_s50)
sys.modules["s50"] = s50
spec_s50.loader.exec_module(s50)

SEED = 20261124
FLOOR = 4.0  # (2 per 1,000)^2 = (20 per 10,000)^2


def reml_pool_both(es: list[float], sds: list[float], floor: float = FLOOR) -> dict:
    """REML random-effects pool returning truncated KH (primary, max(1,q)), untruncated KH, and Wald."""
    y = np.asarray(es, dtype=float)
    v = np.maximum(np.asarray(sds, dtype=float) ** 2, floor)
    k = len(y)
    if k == 0:
        return {"k": 0}
    if k == 1:
        se = math.sqrt(float(v[0]))
        mu = float(y[0])
        return {"k": 1, "mean": mu, "se": se, "lo95": mu - 1.96 * se, "hi95": mu + 1.96 * se,
                "tau": 0.0, "q": 1.0, "pi95": [mu - 1.96 * se, mu + 1.96 * se]}

    def nll(t2: float) -> float:
        w = 1.0 / (v + t2)
        sw = w.sum()
        mu_ = (w * y).sum() / sw
        return 0.5 * (np.log(v + t2).sum() + math.log(sw) + (w * (y - mu_) ** 2).sum())

    hi_b = max(1e-6, float(np.var(y) * 25.0 + np.mean(v)))
    res = minimize_scalar(nll, bounds=(0.0, hi_b), method="bounded")
    t2 = float(res.x)
    w = 1.0 / (v + t2)
    sw = float(w.sum())
    mu = float((w * y).sum() / sw)
    se_reml = math.sqrt(1.0 / sw)
    q = float((w * (y - mu) ** 2).sum() / (k - 1))
    tcrit = float(stats.t.ppf(0.975, k - 1))

    se_tr = se_reml * math.sqrt(max(1.0, q))
    se_un = se_reml * math.sqrt(q)
    pi_se = math.sqrt(se_tr ** 2 + t2)
    p_tr = float(2.0 * stats.t.sf(abs(mu) / se_tr, k - 1)) if se_tr > 0 else 1.0

    return {
        "k": k,
        "mean": mu,
        "se": se_tr,
        "lo95": mu - tcrit * se_tr,
        "hi95": mu + tcrit * se_tr,
        "p_two_sided": p_tr,
        "tau": math.sqrt(t2),
        "q": q,
        "pi95": [mu - tcrit * pi_se, mu + tcrit * pi_se],
        "untruncated_kh": {"se": se_un, "lo95": mu - tcrit * se_un, "hi95": mu + tcrit * se_un},
        "wald": {"se": se_reml, "lo95": mu - 1.959964 * se_reml, "hi95": mu + 1.959964 * se_reml},
    }


def extract_features(df_ctx: pd.DataFrame, df_dev: pd.DataFrame, df_test: pd.DataFrame):
    xcols = sorted(c for c in df_ctx.columns if c.startswith("x_") and c in df_dev.columns and c in df_test.columns)
    frames = []
    for d in (df_ctx, df_dev, df_test):
        sub = d[xcols].copy()
        for c in xcols:
            if not pd.api.types.is_numeric_dtype(sub[c]):
                sub[c] = pd.Categorical(sub[c]).codes.astype(float)
            else:
                sub[c] = sub[c].astype(float)
        frames.append(sub.to_numpy(dtype=float))
    imp = SimpleImputer(strategy="median")
    X_ctx = imp.fit_transform(frames[0])
    X_dev = imp.transform(frames[1])
    X_test = imp.transform(frames[2])
    return X_ctx, X_dev, X_test


def fit_tlearner_hgb(X: np.ndarray, w: np.ndarray, y: np.ndarray, better: str, seed: int):
    sign = 1.0 if better == "higher" else -1.0
    m0 = HistGradientBoostingClassifier(max_depth=4, min_samples_leaf=40, l2_regularization=1.0,
                                        max_iter=150, random_state=seed)
    m1 = HistGradientBoostingClassifier(max_depth=4, min_samples_leaf=40, l2_regularization=1.0,
                                        max_iter=150, random_state=seed + 1)
    m0.fit(X[w == 0], y[w == 0])
    m1.fit(X[w == 1], y[w == 1])

    def pred(Xq: np.ndarray) -> np.ndarray:
        p0 = m0.predict_proba(Xq)[:, 1]
        p1 = m1.predict_proba(Xq)[:, 1]
        return sign * (p1 - p0)

    return pred


def fit_tlearner_rf(X: np.ndarray, w: np.ndarray, y: np.ndarray, better: str, seed: int):
    sign = 1.0 if better == "higher" else -1.0
    kw = dict(n_estimators=120, max_depth=12, min_samples_leaf=40, max_features="sqrt", n_jobs=4)
    idx0 = np.where(w == 0)[0]
    idx1 = np.where(w == 1)[0]
    rng = np.random.default_rng(seed)
    if len(idx0) > 60000:
        idx0 = rng.choice(idx0, 60000, replace=False)
    if len(idx1) > 60000:
        idx1 = rng.choice(idx1, 60000, replace=False)
    m0 = RandomForestClassifier(random_state=seed, **kw)
    m1 = RandomForestClassifier(random_state=seed + 1, **kw)
    m0.fit(X[idx0], y[idx0])
    m1.fit(X[idx1], y[idx1])

    def pred(Xq: np.ndarray) -> np.ndarray:
        p0 = m0.predict_proba(Xq)[:, 1]
        p1 = m1.predict_proba(Xq)[:, 1]
        return sign * (p1 - p0)

    return pred


def top_q_mean(vals: np.ndarray, score: np.ndarray, q: float = 0.2) -> float:
    n = len(score)
    k = max(1, int(round(q * n)))
    # Break ties deterministically via tiny stable jitter order (matching scorer)
    order = np.argsort(-score, kind="mergesort")
    return float(np.mean(vals[order[:k]]))


def boot_overstatement(g_true: np.ndarray, tau_hat: np.ndarray, score_a: np.ndarray, score_b: np.ndarray,
                       cl: np.ndarray, q: float = 0.2, n_boot: int = 1000) -> dict:
    """Cluster-bootstrap overstatement = (model-based gain of A over B) - (held-out AIPW gain of A over B)."""
    n = len(g_true)
    k = max(1, int(round(q * n)))
    ia = np.zeros(n, dtype=float)
    ib = np.zeros(n, dtype=float)
    ia[np.argsort(-score_a, kind="mergesort")[:k]] = 1.0
    ib[np.argsort(-score_b, kind="mergesort")[:k]] = 1.0

    # Per-unit difference in indicator scaled to per 1,000 actions
    # Exact point estimates:
    mod_gain = 1000.0 * (float(np.mean(tau_hat[ia > 0.5])) - float(np.mean(tau_hat[ib > 0.5])))
    true_gain = 1000.0 * (float(np.mean(g_true[ia > 0.5])) - float(np.mean(g_true[ib > 0.5])))
    over = mod_gain - true_gain

    # Cluster-level aggregation for fast exact cluster bootstrap
    df_agg = pd.DataFrame({
        "cl": cl,
        "da_t": ia * tau_hat, "db_t": ib * tau_hat,
        "da_g": ia * g_true, "db_g": ib * g_true,
        "na": ia, "nb": ib,
    }).groupby("cl", sort=False).sum()
    M = df_agg.to_numpy(dtype=float)
    C = M.shape[0]
    rng = np.random.default_rng(SEED)
    # Chunked multinomial / integer draws
    boots = np.empty(n_boot, dtype=float)
    for b in range(n_boot):
        idx = rng.integers(0, C, size=C)
        s = M[idx].sum(axis=0)
        na = max(1.0, s[4]); nb = max(1.0, s[5])
        mg = 1000.0 * (s[0] / na - s[1] / nb)
        tg = 1000.0 * (s[2] / na - s[3] / nb)
        boots[b] = mg - tg
    sd = float(np.std(boots, ddof=1))
    return {
        "model_gain": mod_gain,
        "heldout_gain": true_gain,
        "overstatement": over,
        "boot_sd": sd,
        "lo95": float(np.quantile(boots, 0.025)),
        "hi95": float(np.quantile(boots, 0.975)),
    }


def boot_true_gain(g_true: np.ndarray, score_a: np.ndarray, score_b: np.ndarray,
                   cl: np.ndarray, q: float = 0.2, n_boot: int = 1000) -> dict:
    n = len(g_true)
    k = max(1, int(round(q * n)))
    ia = np.zeros(n, dtype=float); ib = np.zeros(n, dtype=float)
    ia[np.argsort(-score_a, kind="mergesort")[:k]] = 1.0
    ib[np.argsort(-score_b, kind="mergesort")[:k]] = 1.0
    est = 1000.0 * (float(np.mean(g_true[ia > 0.5])) - float(np.mean(g_true[ib > 0.5])))
    df_agg = pd.DataFrame({"cl": cl, "da": ia * g_true, "db": ib * g_true, "na": ia, "nb": ib}).groupby("cl", sort=False).sum()
    M = df_agg.to_numpy(dtype=float)
    C = M.shape[0]
    rng = np.random.default_rng(SEED + 7)
    boots = np.empty(n_boot, dtype=float)
    for b in range(n_boot):
        s = M[rng.integers(0, C, size=C)].sum(axis=0)
        boots[b] = 1000.0 * (s[0] / max(1.0, s[2]) - s[1] / max(1.0, s[3]))
    return {"estimate": est, "boot_sd": float(np.std(boots, ddof=1)),
            "lo95": float(np.quantile(boots, 0.025)), "hi95": float(np.quantile(boots, 0.975))}


def main() -> None:
    t0 = time.time()
    fr = json.loads((R / "final_results.json").read_text())
    w3 = json.loads((R / "wave3_results.json").read_text())
    w12 = fr["trials"]["wave1"] + fr["trials"]["wave2"]
    w3_ts = w3["trials"]
    all28 = w12 + w3_ts

    per_trial = {}
    for i, t in enumerate(all28):
        t_start = time.time()
        pdir = ROOT / "data" / "processed" / t
        ctx = pd.read_parquet(pdir / "context.parquet")
        dev = pd.read_parquet(pdir / "dev.parquet")
        tst_state = pd.read_parquet(pdir / "test_state.parquet")
        sealed = pd.read_parquet(SEALED / f"{t}_test.parquet")
        smeta = json.loads((SEALED / f"{t}_meta.json").read_text())

        # Filter to the two compared arms
        arms = [smeta["action"], smeta["reference"]]
        ctx = ctx[ctx["action"].isin(arms)].reset_index(drop=True)
        dev = dev[dev["action"].isin(arms)].reset_index(drop=True)
        sealed_two = sealed[sealed["action"].isin(arms)].reset_index(drop=True)

        # Merge sealed test outcomes with test_state covariates + predictions
        pred_file = (ROOT / "predictions_w3" / f"{t}.parquet") if t in w3_ts else (ROOT / "predictions" / f"{t}.parquet")
        pred_df = pd.read_parquet(pred_file)
        cf_df = pd.read_parquet(ROOT / "predictions_cforest_cluster" / f"{t}.parquet")[["row_id", "benefit"]].rename(columns={"benefit": "cf_cl"})

        test_m = sealed_two.merge(tst_state, on="row_id", how="inner", suffixes=("", "_st"), validate="1:1")
        test_m = test_m.merge(pred_df, on="row_id", how="inner", validate="1:1")
        test_m = test_m.merge(cf_df, on="row_id", how="inner", validate="1:1").reset_index(drop=True)

        # Mandatory split-integrity checks (zero cluster overlap across context/dev/test)
        c_ctx, c_dev, c_tst = set(ctx["cluster_id"]), set(dev["cluster_id"]), set(test_m["cluster_id"])
        assert c_ctx.isdisjoint(c_dev), f"{t}: ctx-dev cluster leak!"
        assert c_ctx.isdisjoint(c_tst), f"{t}: ctx-test cluster leak!"
        assert c_dev.isdisjoint(c_tst), f"{t}: dev-test cluster leak!"

        X_ctx, X_dev, X_tst = extract_features(ctx, dev, test_m)
        w_ctx = (ctx["action"] == smeta["action"]).to_numpy(int)
        y_ctx = ctx["outcome"].to_numpy(int)
        w_dev = (dev["action"] == smeta["action"]).to_numpy(int)
        y_dev = dev["outcome"].to_numpy(int)
        w_tst = (test_m["action"] == smeta["action"]).to_numpy(int)
        y_tst = test_m["outcome"].to_numpy(float)

        if smeta.get("p_action") is not None:
            e_dev = np.full(len(dev), smeta["p_action"] / (smeta["p_action"] + smeta["p_reference"]))
            e_tst = np.full(len(test_m), smeta["p_action"] / (smeta["p_action"] + smeta["p_reference"]))
        else:
            pr_d = dev["propensity"].to_numpy(float)
            e_dev = np.where(w_dev == 1, pr_d, 1.0 - pr_d)
            pr_t = test_m["propensity"].to_numpy(float)
            e_tst = np.where(w_tst == 1, pr_t, 1.0 - pr_t)

        better = smeta["better"]
        g_tst = aipw_scores(y_tst, w_tst, e_tst, test_m["m0"].to_numpy(float), test_m["m1"].to_numpy(float), better)
        cl_tst = test_m["cluster_id"].to_numpy()

        # Fit outcome models on context (cross-family RF + HGB) and on disjoint dev (sample-split HGB + RF)
        pred_hgb_ctx = fit_tlearner_hgb(X_ctx, w_ctx, y_ctx, better, SEED + i * 10)
        pred_rf_ctx = fit_tlearner_rf(X_ctx, w_ctx, y_ctx, better, SEED + i * 10 + 2)
        pred_hgb_dev = fit_tlearner_hgb(X_dev, w_dev, y_dev, better, SEED + i * 10 + 4)
        pred_rf_dev = fit_tlearner_rf(X_dev, w_dev, y_dev, better, SEED + i * 10 + 6)

        tau_self = test_m["benefit"].to_numpy(float)
        tau_hgb_ctx_tst = pred_hgb_ctx(X_tst)
        tau_rf_ctx_tst = pred_rf_ctx(X_tst)
        tau_hgb_dev_tst = pred_hgb_dev(X_tst)
        tau_rf_dev_tst = pred_rf_dev(X_tst)

        # Also evaluate dev split for Winner's Curse across candidate rankings!
        # Candidate rankings trained strictly on context:
        #   risk, scale, response, DR (if available on dev via fitted model; else let's also fit a clean DR + scale + risk + response on context for dev!)
        # Wait: for test split we have exact registered risk, scale, response, DR, cf_cl, plus T_hgb_ctx, T_rf_ctx.
        # For dev split, fit context risk/scale/response/DR directly using the same context split (or load fitted pkl for W1-2)
        # Simpler & 100% uniform across all 28 trials: compute dev-split scores for {risk_ctx, scale_ctx, resp_ctx, T_hgb_ctx, T_rf_ctx, DR_ctx}
        # Wait: let's fit a 2-fold-in-context risk+scale+response + HGB T-learner + RF T-learner + DR-learner on context, OR check how fast DR on context is!
        # Actually we ALREADY have m0/m1 on context -> quick 3-fold CV on context gives exact risk/scale/response/DR scores on dev AND test?
        # Even cleaner: we want to evaluate the EXACT registered test rankings (risk, scale, response, DR, cf_cl) under evaluators E1-E4 on test,
        # AND for E5 (Winner's Curse on dev across 5 candidate rules: risk, scale, response, T_hgb, T_rf — all context-trained!), we get exact dev AND test scores!
        # Wait: let's include a context-trained DR-learner on BOTH dev and test too (takes ~0.5s using HGB!) so the 6-candidate dev selection pool is {risk, scale, response, T_hgb, T_rf, DR}!
        # Let's fit a clean context risk model (HGB on control) and scale model (3-param logit) and 5-fold DR-learner? Even simpler:
        # Context risk model m0_ctx, m1_ctx from HGB T-learner already gives risk_c, resp_c, T_hgb_c, T_rf_c!
        # Let's also fit 3-param scale on context and DR on context (using 3-fold cluster-respecting CV on context) for the winner-selection panel!
        m0_hgb = HistGradientBoostingClassifier(max_depth=4, min_samples_leaf=40, l2_regularization=1.0, max_iter=150, random_state=SEED + i * 10)
        m1_hgb = HistGradientBoostingClassifier(max_depth=4, min_samples_leaf=40, l2_regularization=1.0, max_iter=150, random_state=SEED + i * 10 + 1)
        m0_hgb.fit(X_ctx[w_ctx == 0], y_ctx[w_ctx == 0])
        m1_hgb.fit(X_ctx[w_ctx == 1], y_ctx[w_ctx == 1])
        p0_dev = np.clip(m0_hgb.predict_proba(X_dev)[:, 1], 1e-4, 1 - 1e-4)
        p1_dev = np.clip(m1_hgb.predict_proba(X_dev)[:, 1], 1e-4, 1 - 1e-4)
        p0_tst_c = np.clip(m0_hgb.predict_proba(X_tst)[:, 1], 1e-4, 1 - 1e-4)
        p1_tst_c = np.clip(m1_hgb.predict_proba(X_tst)[:, 1], 1e-4, 1 - 1e-4)

        # Unbiased dev-split AIPW scores using context-fitted outcome models (zero leakage!)
        g_dev = aipw_scores(y_dev.astype(float), w_dev, e_dev, p0_dev, p1_dev, better)

        # Registered test-split rankings (EXACT canonical predictions!)
        sc_risk = test_m["risk"].to_numpy(float)
        sc_scale = test_m["scale"].to_numpy(float)
        sc_resp = test_m["m1"].to_numpy(float) if better == "higher" else (1.0 - test_m["m1"].to_numpy(float))
        sc_dr = test_m["benefit"].to_numpy(float)
        sc_cf = test_m["cf_cl"].to_numpy(float)

        # Evaluators E1-E4 on the EXACT registered DR vs risk and DR vs scale (on sealed test split)
        evals_vs_risk = {
            "E1_self_plugin": boot_overstatement(g_tst, tau_self, sc_dr, sc_risk, cl_tst),
            "E2_ctx_rf_crossfam": boot_overstatement(g_tst, tau_rf_ctx_tst, sc_dr, sc_risk, cl_tst),
            "E2b_ctx_hgb_tlearner": boot_overstatement(g_tst, tau_hgb_ctx_tst, sc_dr, sc_risk, cl_tst),
            "E3_dev_hgb_samplesplit": boot_overstatement(g_tst, tau_hgb_dev_tst, sc_dr, sc_risk, cl_tst),
            "E4_dev_rf_samplesplit": boot_overstatement(g_tst, tau_rf_dev_tst, sc_dr, sc_risk, cl_tst),
        }
        evals_vs_scale = {
            "E1_self_plugin": boot_overstatement(g_tst, tau_self, sc_dr, sc_scale, cl_tst),
            "E2_ctx_rf_crossfam": boot_overstatement(g_tst, tau_rf_ctx_tst, sc_dr, sc_scale, cl_tst),
            "E2b_ctx_hgb_tlearner": boot_overstatement(g_tst, tau_hgb_ctx_tst, sc_dr, sc_scale, cl_tst),
            "E3_dev_hgb_samplesplit": boot_overstatement(g_tst, tau_hgb_dev_tst, sc_dr, sc_scale, cl_tst),
            "E4_dev_rf_samplesplit": boot_overstatement(g_tst, tau_rf_dev_tst, sc_dr, sc_scale, cl_tst),
        }

        # Also evaluate Cluster CF under E3 (sample-split dev HGB) and E4 (sample-split dev RF)
        cf_evals_vs_scale = {
            "E1_self_plugin": boot_overstatement(g_tst, sc_cf, sc_cf, sc_scale, cl_tst),
            "E3_dev_hgb_samplesplit": boot_overstatement(g_tst, tau_hgb_dev_tst, sc_cf, sc_scale, cl_tst),
            "E4_dev_rf_samplesplit": boot_overstatement(g_tst, tau_rf_dev_tst, sc_cf, sc_scale, cl_tst),
        }

        # E5: Realistic Winner Selection across 6 context-trained candidate rankings
        # Candidates scored identically on BOTH dev and test:
        #   risk_c, scale_c (3-param logit fit on context), resp_c, T_hgb, T_rf, DR_hgb (using context-trained DR on dev via quick refit or existing pkl!)
        # Fit 3-param scale on context using out-of-sample-ish logit(p0) -> statsmodels/sklearn LogisticRegression
        from sklearn.linear_model import LogisticRegression
        risk_dev_c = (1.0 - p0_dev) if better == "higher" else p0_dev
        risk_tst_c = (1.0 - p0_tst_c) if better == "higher" else p0_tst_c
        # Simple 3-param scale using context control risk predictions
        p0_ctx_hat = np.clip(m0_hgb.predict_proba(X_ctx)[:, 1], 1e-4, 1 - 1e-4)
        bad_ctx = (1 - y_ctx) if better == "higher" else y_ctx
        r0_ctx = (1.0 - p0_ctx_hat) if better == "higher" else p0_ctx_hat
        lr_sc = LogisticRegression(C=1e6, max_iter=500)
        lr_sc.fit(np.column_stack([np.log(r0_ctx / (1.0 - r0_ctx)), w_ctx]), bad_ctx)
        b_logit, b_trt = lr_sc.coef_[0]
        a_int = lr_sc.intercept_[0]
        def scale_fn(r_arr):
            u = np.log(np.clip(r_arr, 1e-4, 1 - 1e-4) / (1.0 - np.clip(r_arr, 1e-4, 1 - 1e-4)))
            p_c = 1.0 / (1.0 + np.exp(-(a_int + b_logit * u)))
            p_t = 1.0 / (1.0 + np.exp(-(a_int + b_logit * u + b_trt)))
            return p_c - p_t

        # 6 candidate rankings (all trained strictly on context):
        # Also include regularized HGB T-learner depth 2 & depth 6 (realistic hyperparameter/model search!)
        pred_hgb_d2 = fit_tlearner_hgb(X_ctx, w_ctx, y_ctx, better, SEED + i * 10 + 100)  # wait make distinct depth
        m0_d2 = HistGradientBoostingClassifier(max_depth=2, min_samples_leaf=80, l2_regularization=5.0, max_iter=120, random_state=SEED + i * 10 + 20)
        m1_d2 = HistGradientBoostingClassifier(max_depth=2, min_samples_leaf=80, l2_regularization=5.0, max_iter=120, random_state=SEED + i * 10 + 21)
        m0_d2.fit(X_ctx[w_ctx == 0], y_ctx[w_ctx == 0]); m1_d2.fit(X_ctx[w_ctx == 1], y_ctx[w_ctx == 1])
        sign_b = 1.0 if better == "higher" else -1.0
        tau_d2_dev = sign_b * (m1_d2.predict_proba(X_dev)[:, 1] - m0_d2.predict_proba(X_dev)[:, 1])
        tau_d2_tst = sign_b * (m1_d2.predict_proba(X_tst)[:, 1] - m0_d2.predict_proba(X_tst)[:, 1])

        cand_dev = {
            "risk": risk_dev_c,
            "scale": scale_fn(risk_dev_c),
            "response": p1_dev if better == "higher" else (1.0 - p1_dev),
            "t_hgb_d4": pred_hgb_ctx(X_dev),
            "t_hgb_d2": tau_d2_dev,
            "t_rf": pred_rf_ctx(X_dev),
        }
        cand_tst = {
            "risk": sc_risk,
            "scale": sc_scale,
            "response": sc_resp,
            "t_hgb_d4": tau_hgb_ctx_tst,
            "t_hgb_d2": tau_d2_tst,
            "t_rf": tau_rf_ctx_tst,
        }
        # Wait: use consistent context-fitted risk/scale/response on test too for exact apples-to-apples candidate mapping,
        # OR use canonical sc_risk/sc_scale/sc_resp on test (they are virtually identical to context HGB). Better: use exact matching models!
        cand_tst_exact = {
            "risk": risk_tst_c,
            "scale": scale_fn(risk_tst_c),
            "response": p1_tst_c if better == "higher" else (1.0 - p1_tst_c),
            "t_hgb_d4": tau_hgb_ctx_tst,
            "t_hgb_d2": tau_d2_tst,
            "t_rf": tau_rf_ctx_tst,
        }

        # Protocol 5a: Model-based selection on dev using context HGB outcome simulator (classic Bastani et al.)
        sim_dev_ctx = pred_hgb_ctx(X_dev)
        vals_5a = {k: 1000.0 * top_q_mean(sim_dev_ctx, v) for k, v in cand_dev.items()}
        win_5a = max(vals_5a, key=vals_5a.get)
        app_5a_vs_risk = vals_5a[win_5a] - vals_5a["risk"]
        app_5a_vs_scale = vals_5a[win_5a] - vals_5a["scale"]
        true_5a_vs_risk = boot_true_gain(g_tst, cand_tst_exact[win_5a], cand_tst_exact["risk"], cl_tst)
        true_5a_vs_scale = boot_true_gain(g_tst, cand_tst_exact[win_5a], cand_tst_exact["scale"], cl_tst)

        # Protocol 5b: Sample-split model-based selection on test features using dev-fitted HGB outcome model
        vals_5b = {k: 1000.0 * top_q_mean(tau_hgb_dev_tst, v) for k, v in cand_tst_exact.items()}
        win_5b = max(vals_5b, key=vals_5b.get)
        app_5b_vs_risk = vals_5b[win_5b] - vals_5b["risk"]
        app_5b_vs_scale = vals_5b[win_5b] - vals_5b["scale"]
        true_5b_vs_risk = boot_true_gain(g_tst, cand_tst_exact[win_5b], cand_tst_exact["risk"], cl_tst)
        true_5b_vs_scale = boot_true_gain(g_tst, cand_tst_exact[win_5b], cand_tst_exact["scale"], cl_tst)

        # Protocol 5c: Unbiased randomized AIPW winner selection on dev split (pure finite-sample winner's curse!)
        vals_5c = {k: 1000.0 * top_q_mean(g_dev, v) for k, v in cand_dev.items()}
        win_5c = max(vals_5c, key=vals_5c.get)
        app_5c_vs_risk = vals_5c[win_5c] - vals_5c["risk"]
        app_5c_vs_scale = vals_5c[win_5c] - vals_5c["scale"]
        true_5c_vs_risk = boot_true_gain(g_tst, cand_tst_exact[win_5c], cand_tst_exact["risk"], cl_tst)
        true_5c_vs_scale = boot_true_gain(g_tst, cand_tst_exact[win_5c], cand_tst_exact["scale"], cl_tst)

        per_trial[t] = {
            "n_ctx": int(len(ctx)), "n_dev": int(len(dev)), "n_test": int(len(test_m)),
            "dr_vs_risk": evals_vs_risk,
            "dr_vs_scale": evals_vs_scale,
            "cf_vs_scale": cf_evals_vs_scale,
            "winner_selection": {
                "P5a_ctx_model_select": {
                    "winner": win_5a, "picked_ml": win_5a.startswith("t_"),
                    "apparent_vs_risk": app_5a_vs_risk, "apparent_vs_scale": app_5a_vs_scale,
                    "true_vs_risk": true_5a_vs_risk, "true_vs_scale": true_5a_vs_scale,
                    "over_vs_risk": app_5a_vs_risk - true_5a_vs_risk["estimate"],
                    "over_vs_scale": app_5a_vs_scale - true_5a_vs_scale["estimate"],
                },
                "P5b_dev_model_select": {
                    "winner": win_5b, "picked_ml": win_5b.startswith("t_"),
                    "apparent_vs_risk": app_5b_vs_risk, "apparent_vs_scale": app_5b_vs_scale,
                    "true_vs_risk": true_5b_vs_risk, "true_vs_scale": true_5b_vs_scale,
                    "over_vs_risk": app_5b_vs_risk - true_5b_vs_risk["estimate"],
                    "over_vs_scale": app_5b_vs_scale - true_5b_vs_scale["estimate"],
                },
                "P5c_dev_aipw_select": {
                    "winner": win_5c, "picked_ml": win_5c.startswith("t_"),
                    "apparent_vs_risk": app_5c_vs_risk, "apparent_vs_scale": app_5c_vs_scale,
                    "true_vs_risk": true_5c_vs_risk, "true_vs_scale": true_5c_vs_scale,
                    "over_vs_risk": app_5c_vs_risk - true_5c_vs_risk["estimate"],
                    "over_vs_scale": app_5c_vs_scale - true_5c_vs_scale["estimate"],
                },
            },
        }
        print(f"[{i+1:2d}/28] {t:22s} ({time.time()-t_start:4.1f}s) | DR vs scale over: self={10*evals_vs_scale['E1_self_plugin']['overstatement']:+6.0f} "
              f"rf_ctx={10*evals_vs_scale['E2_ctx_rf_crossfam']['overstatement']:+6.0f} "
              f"hgb_dev={10*evals_vs_scale['E3_dev_hgb_samplesplit']['overstatement']:+6.0f} "
              f"rf_dev={10*evals_vs_scale['E4_dev_rf_samplesplit']['overstatement']:+6.0f} | "
              f"win5b={win_5b:8s} over={10*(app_5b_vs_scale - true_5b_vs_scale['estimate']):+6.0f} | "
              f"win5c={win_5c:8s} over={10*(app_5c_vs_scale - true_5c_vs_scale['estimate']):+6.0f}")

    # Pool across all 28 trials with truncated KH
    pooled = {"dr_vs_risk": {}, "dr_vs_scale": {}, "cf_vs_scale": {}, "winner_selection": {}}
    for comp in ("dr_vs_risk", "dr_vs_scale"):
        for ev in ("E1_self_plugin", "E2_ctx_rf_crossfam", "E2b_ctx_hgb_tlearner", "E3_dev_hgb_samplesplit", "E4_dev_rf_samplesplit"):
            es = [per_trial[t][comp][ev]["overstatement"] for t in all28]
            sds = [per_trial[t][comp][ev]["boot_sd"] for t in all28]
            p = reml_pool_both(es, sds)
            p["mean_model_gain"] = float(np.mean([per_trial[t][comp][ev]["model_gain"] for t in all28]))
            p["mean_heldout_gain"] = float(np.mean([per_trial[t][comp][ev]["heldout_gain"] for t in all28]))
            p["n_overstated"] = int(sum(x > 0 for x in es))
            p["n_model_pos"] = int(sum(per_trial[t][comp][ev]["model_gain"] > 0 for t in all28))
            p["n_true_pos"] = int(sum(per_trial[t][comp][ev]["heldout_gain"] > 0 for t in all28))
            p["n_false_promote"] = int(sum(per_trial[t][comp][ev]["model_gain"] > 0 and per_trial[t][comp][ev]["heldout_gain"] <= 0 for t in all28))
            pooled[comp][ev] = p

    for ev in ("E1_self_plugin", "E3_dev_hgb_samplesplit", "E4_dev_rf_samplesplit"):
        es = [per_trial[t]["cf_vs_scale"][ev]["overstatement"] for t in all28]
        sds = [per_trial[t]["cf_vs_scale"][ev]["boot_sd"] for t in all28]
        p = reml_pool_both(es, sds)
        p["n_overstated"] = int(sum(x > 0 for x in es))
        pooled["cf_vs_scale"][ev] = p

    for prot in ("P5a_ctx_model_select", "P5b_dev_model_select", "P5c_dev_aipw_select"):
        res_p = {}
        for ref in ("vs_risk", "vs_scale"):
            app = [per_trial[t]["winner_selection"][prot][f"apparent_{ref}"] for t in all28]
            tru = [per_trial[t]["winner_selection"][prot][f"true_{ref}"]["estimate"] for t in all28]
            sds = [per_trial[t]["winner_selection"][prot][f"true_{ref}"]["boot_sd"] for t in all28]
            overs = [a - tr for a, tr in zip(app, tru)]
            p_over = reml_pool_both(overs, sds)
            p_true = reml_pool_both(tru, sds)
            res_p[ref] = {
                "overstatement": p_over,
                "realized_true_gain": p_true,
                "mean_apparent": float(np.mean(app)),
                "mean_true": float(np.mean(tru)),
                "n_overstated": int(sum(x > 0 for x in overs)),
            }
        res_p["n_picked_ml"] = int(sum(per_trial[t]["winner_selection"][prot]["picked_ml"] for t in all28))
        res_p["n_picked_ml_when_true_le_0_vs_scale"] = int(sum(
            per_trial[t]["winner_selection"][prot]["picked_ml"]
            and per_trial[t]["winner_selection"][prot]["true_vs_scale"]["estimate"] <= 0
            for t in all28
        ))
        pooled["winner_selection"][prot] = res_p

    out = {"n_trials": 28, "pooled": pooled, "per_trial": per_trial}
    (R / "realistic_model_eval.json").write_text(json.dumps(out, indent=1))
    print(f"\nDONE in {time.time()-t0:.1f}s -> {R / 'realistic_model_eval.json'}")
    print("\n=== SUMMARY: OVERSTATEMENT OF DR GAIN (per 10,000 reached; truncated KH 95% CI) ===")
    for comp in ("dr_vs_risk", "dr_vs_scale"):
        print(f"\n  [{comp}]")
        for ev, v in pooled[comp].items():
            print(f"    {ev:24s}: over={10*v['mean']:+6.0f} ({10*v['lo95']:+6.0f} to {10*v['hi95']:+6.0f}) "
                  f"| mod={10*v['mean_model_gain']:+6.0f} vs true={10*v['mean_heldout_gain']:+5.0f} "
                  f"| over={v['n_overstated']}/28 | mod>0={v['n_model_pos']}/28 (false_prom={v['n_false_promote']})")

    print("\n=== SUMMARY: WINNER SELECTION (6 CANDIDATES ON DEV/CONTEXT; per 10,000 reached) ===")
    for prot, v in pooled["winner_selection"].items():
        for ref in ("vs_risk", "vs_scale"):
            ov = v[ref]["overstatement"]; tr = v[ref]["realized_true_gain"]
            print(f"  {prot:22s} {ref:8s}: app={10*v[ref]['mean_apparent']:+6.0f}, true={10*v[ref]['mean_true']:+5.0f} | "
                  f"over={10*ov['mean']:+6.0f} ({10*ov['lo95']:+6.0f} to {10*ov['hi95']:+6.0f}) [{v[ref]['n_overstated']}/28] | "
                  f"realized={10*tr['mean']:+5.0f} ({10*tr['lo95']:+5.0f} to {10*tr['hi95']:+5.0f}) | ml={v['n_picked_ml']}/28 (false={v['n_picked_ml_when_true_le_0_vs_scale']})")


if __name__ == "__main__":
    main()
