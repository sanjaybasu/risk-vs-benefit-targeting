"""Unified canonical 28-trial pooled summary using truncated Knapp-Hartung (max(1, q)).

Addresses small-k variance collapse when q < 1 (Rover, Knapp, & Friede 2015, BMC Med Res Methodol 15:99)
while preserving exact pre-registered Wave 1-2 meta-regression outputs for transparent reporting.
Also compiles the Wave 3 pre-registered hypothesis ledger (W3-H1 through W3-H5) and all domain,
budget, estimator, and sample-size/ATE summary series for the 4 streamlined display items.

Writes: results/unified_28trial_truncated_kh.json
"""

from __future__ import annotations

import glob
import json
import math
from pathlib import Path

import numpy as np
from scipy import stats
from scipy.optimize import minimize_scalar

ROOT = Path(__file__).resolve().parents[1]
R = ROOT / "results"
FLOOR = 4.0  # (2 per 1,000)^2 = (20 per 10,000)^2


def reml_pool(es: list[float], sds: list[float], floor: float = FLOOR) -> dict:
    """REML random-effects pool with truncated Knapp-Hartung (max(1, q)) as primary."""
    y = np.asarray(es, dtype=float)
    v = np.maximum(np.asarray(sds, dtype=float) ** 2, floor)
    k = len(y)
    if k == 0:
        return {"k": 0}
    if k == 1:
        se = math.sqrt(float(v[0]))
        mu = float(y[0])
        return {"k": 1, "mean": mu, "se": se, "lo95": mu - 1.96 * se, "hi95": mu + 1.96 * se,
                "p_two_sided": float(2 * stats.norm.sf(abs(mu) / se)) if se > 0 else 1.0,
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
        "n_pos": int(sum(x > 0 for x in es)),
    }


def main() -> None:
    fr = json.loads((R / "final_results.json").read_text())
    b1 = json.loads((R / "ben_exploratory_analyses.json").read_text())
    b2 = json.loads((R / "ben_additional_exploratory.json").read_text())
    w3 = json.loads((R / "wave3_results.json").read_text())
    cc = json.loads((R / "continuous_count_results.json").read_text())
    c28 = json.loads((R / "cluster_cf_and_28trial_summary.json").read_text())
    dt = json.loads((R / "dataset_table.json").read_text())

    w1 = fr["trials"]["wave1"]
    w2 = fr["trials"]["wave2"]
    w12 = w1 + w2
    w3_ts = w3["trials"]
    all28 = w12 + w3_ts

    vot = {"voter", "sf_email", "sixcity", "newhaven", "w2_robocall2008", "w2_sanmateo_email", "w2_wisconsin_recall"}
    clin6 = ["gusto", "ist", "synbiotic", "elaia2", "w3_ist3", "w3_kat_aki"]
    hu4 = ["w3_campos_vaccine", "w3_mtics_crc_fit", "w3_mtics_crc_remind", "w3_alsan_covid"]
    other11 = [t for t in all28 if t not in vot and t not in clin6 and t not in hu4]
    cfp = c28["cluster_cf_per_trial"]

    def get_pair(t: str, kind: str) -> tuple[float, float]:
        if kind == "cf_opt":
            r = cfp[t]["optimism"]["cf_cl"]
            return float(r["overstatement"]), float(r["boot_sd"])
        if kind.startswith("cf_"):
            mk = {"cf_over_risk": "cf_cl_minus_risk", "cf_over_scale": "cf_cl_minus_scale",
                  "cf_over_response": "cf_cl_minus_response"}[kind]
            r = cfp[t]["pairs"][mk]
            return float(r["estimate"]), float(r["boot_sd"])
        if t in w12:
            if kind == "dr_over_risk":
                return float(fr["Q3"]["dr"]["per_trial"][t]["estimate"]), float(b2["per_trial"][t]["optimism"]["dr"]["boot_sd"])
            if kind in ("scale_over_risk", "dr_over_scale"):
                rk = "scale-minus-risk" if kind == "scale_over_risk" else "benefit-minus-scale"
                ps = sorted(glob.glob(str(ROOT / "scoring" / "*" / f"predictions__{t}.json")))
                tt = next(iter(json.loads(Path(ps[-1]).read_text())["trials"].values()))
                c = next(x for x in tt["table"] if x["ranking"] == rk and x["budget"] == 0.2)
                return float(c["estimate"]), float(c["boot_sd"])
            if kind == "response_over_risk":
                r = fr["Q3"]["response_over_risk_paired"]["per_trial"][t]
                return float(r["estimate"]), float((r["hi95"] - r["lo95"]) / 3.919928)
            if kind == "dr_strong_over_scale":
                r = b2["per_trial"][t]["pairs"]["dr_strong_minus_scale"]
                return float(r["estimate"]), float(r["boot_sd"])
            if kind == "dr_strong_over_scale70":
                r = b2["per_trial"][t]["pairs"]["dr_strong_minus_scale_70"]
                return float(r["estimate"]), float(r["boot_sd"])
            if kind == "dr_opt":
                r = b2["per_trial"][t]["optimism"]["dr"]
                return float(r["overstatement"]), float(r["boot_sd"])
            if kind == "scale_opt":
                r = b2["per_trial"][t]["optimism"]["scale"]
                return float(r["overstatement"]), float(r["boot_sd"])
            if kind == "rose_opt":
                r = b2["per_trial"][t]["optimism"]["rose"]
                return float(r["overstatement"]), float(r["boot_sd"])
            if kind == "rose_over_risk":
                r = fr["Q3"]["rose"]["per_trial"][t]
                return float(r["estimate"]), float((r["hi95"] - r["lo95"]) / 3.919928)
        else:
            sc = w3["per_trial"][t]["scored"]
            mp = {
                "dr_over_risk": ("pairs", "benefit_minus_risk"),
                "scale_over_risk": ("pairs", "scale_minus_risk"),
                "response_over_risk": ("pairs", "response_minus_risk"),
                "dr_over_scale": ("pairs", "benefit_minus_scale"),
                "dr_strong_over_scale": ("pairs", "dr_strong_minus_scale"),
                "dr_strong_over_scale70": ("pairs", "dr_strong_minus_scale_70"),
                "rose_over_risk": ("pairs", "rose_minus_risk"),
                "dr_opt": ("optimism", "benefit"),
                "scale_opt": ("optimism", "scale"),
                "rose_opt": ("optimism", "rose"),
            }[kind]
            r = sc[mp[0]][mp[1]]
            val = r["overstatement"] if mp[0] == "optimism" else r["estimate"]
            return float(val), float(r["boot_sd"])
        raise KeyError(f"{t} {kind}")

    # Check if dr_strong_minus_scale_70 exists in b2["per_trial"]
    sample_b2_pairs = list(b2["per_trial"][w1[0]]["pairs"].keys())
    has_sc70 = "dr_strong_minus_scale_70" in sample_b2_pairs

    def pool_group(ts: list[str], kind: str) -> dict:
        skip_zero = kind in ("scale_over_risk", "scale_opt")
        es, sds = [], []
        for t in ts:
            e_, s_ = get_pair(t, kind)
            if skip_zero and abs(e_) < 1e-9 and s_ < 1e-9:
                continue
            es.append(e_); sds.append(s_)
        return reml_pool(es, sds)

    groups = {
        "all28": all28,
        "wave1_13": w1,
        "wave2_9": w2,
        "wave12_22": w12,
        "wave3_6": w3_ts,
        "voting_7": [t for t in all28 if t in vot],
        "nonvoting_nonclin_11": other11,
        "health_uptake_4": hu4,
        "clinical_6": clin6,
        "wave3_clinical_2": ["w3_ist3", "w3_kat_aki"],
    }
    kinds = [
        "scale_over_risk", "response_over_risk", "dr_over_risk", "cf_over_risk", "rose_over_risk",
        "dr_over_scale", "cf_over_scale", "cf_over_response", "dr_strong_over_scale",
        "dr_opt", "cf_opt", "rose_opt", "scale_opt",
    ]
    if has_sc70:
        kinds.append("dr_strong_over_scale70")

    pools = {g: {k: pool_group(ts, k) for k in kinds} for g, ts in groups.items()}

    # Explicit Wave 3 truncated-KH pool for dr_strong_minus_scale_70
    w3_sc70 = reml_pool([w3["per_trial"][t]["scored"]["pairs"]["dr_strong_minus_scale_70"]["estimate"] for t in w3_ts],
                        [w3["per_trial"][t]["scored"]["pairs"]["dr_strong_minus_scale_70"]["boot_sd"] for t in w3_ts])
    pools["wave3_6"]["dr_strong_over_scale70"] = w3_sc70

    # Downturn pools (including all 11 spanning trials = 10 W1-2 + IST-3)
    dt_w12 = b1["individual_mechanism"]["downturn_per_trial"]
    v3_ist = w3["pooled"]["w3_h1_downturn_per_trial"]["w3_ist3"]
    downturn = {
        "voting_6": reml_pool([v["obs_high_minus_peak"] for v in dt_w12.values() if v["domain"] == "voting"],
                              [v["se_diff"] for v in dt_w12.values() if v["domain"] == "voting"]),
        "nonvoting_w12_4": reml_pool([v["obs_high_minus_peak"] for v in dt_w12.values() if v["domain"] != "voting"],
                                     [v["se_diff"] for v in dt_w12.values() if v["domain"] != "voting"]),
        "nonvoting_all_5": reml_pool([v["obs_high_minus_peak"] for v in dt_w12.values() if v["domain"] != "voting"] + [v3_ist["obs_high_minus_peak"]],
                                     [v["se_diff"] for v in dt_w12.values() if v["domain"] != "voting"] + [v3_ist["se_diff"]]),
        "all_w12_10": reml_pool([v["obs_high_minus_peak"] for v in dt_w12.values()],
                                [v["se_diff"] for v in dt_w12.values()]),
        "all_spanning_11": reml_pool([v["obs_high_minus_peak"] for v in dt_w12.values()] + [v3_ist["obs_high_minus_peak"]],
                                     [v["se_diff"] for v in dt_w12.values()] + [v3_ist["se_diff"]]),
    }

    # Per-trial summary table for scatter plots (DR-minus-scale vs N_context and vs |ATE|)
    per_trial_meta = {}
    for t in all28:
        dr_sc_e, dr_sc_se = get_pair(t, "dr_over_scale")
        dr_rk_e, dr_rk_se = get_pair(t, "dr_over_risk")
        sc_rk_e, sc_rk_se = get_pair(t, "scale_over_risk")
        if t in w12:
            n_tot = int(dt[t]["rows"])
            n_ctx = int(round(0.5 * n_tot))
            ate = float(b2["ate_summary"]["per_trial"][t])
            dom = "voting" if t in vot else ("clinical" if t in clin6 else "other")
            wave = 1 if t in w1 else 2
        else:
            mt = w3["per_trial"][t]["meta"]
            n_tot = int(mt["n_total"])
            n_ctx = int(mt["n_context"])
            ate = float(w3["per_trial"][t]["scored"]["ate"]["estimate"])
            dom = "clinical" if t in clin6 else "health_uptake"
            wave = 3
        per_trial_meta[t] = {
            "wave": wave, "domain": dom, "n_total": n_tot, "n_context": n_ctx, "ate": ate,
            "dr_minus_scale": dr_sc_e, "dr_minus_scale_se": dr_sc_se,
            "dr_minus_risk": dr_rk_e, "dr_minus_risk_se": dr_rk_se,
            "scale_minus_risk": sc_rk_e, "scale_minus_risk_se": sc_rk_se,
        }

    # Continuous/count outcomes under truncated KH
    cc_all7 = list(cc["per_trial"].keys())
    cc_ben5 = [t for t in cc_all7 if t not in ("oregon_ed_visits", "illinois_spend")]
    cc_common4 = ["stepup_visits", "jtpa_earnings", "ffh_amount", "illinois_spend"]
    cc_pools = {}
    for nm, ts in [("all7", cc_all7), ("beneficial5", cc_ben5), ("posthoc_common4", cc_common4)]:
        cc_pools[nm] = {
            "base_minus_bin": reml_pool([cc["per_trial"][t]["milli_sd"]["pairs"]["base_mean_minus_bin_scale"]["estimate"] for t in ts],
                                        [cc["per_trial"][t]["milli_sd"]["pairs"]["base_mean_minus_bin_scale"]["boot_sd"] for t in ts], floor=1e-6),
            "cont_dr_minus_base": reml_pool([cc["per_trial"][t]["milli_sd"]["pairs"]["cont_dr_minus_base_mean"]["estimate"] for t in ts],
                                            [cc["per_trial"][t]["milli_sd"]["pairs"]["cont_dr_minus_base_mean"]["boot_sd"] for t in ts], floor=1e-6),
            "optimism_cont_dr": reml_pool([cc["per_trial"][t]["milli_sd"]["optimism"]["cont_dr"]["overstatement"] for t in ts],
                                          [cc["per_trial"][t]["milli_sd"]["optimism"]["cont_dr"]["boot_sd"] for t in ts], floor=1e-6),
        }

    # Wave 3 pre-registered hypothesis ledger (W3-H1 through W3-H5)
    w3_ledger = [
        {
            "id": "W3-H1",
            "hypothesis": "Individual-level downturn above constant-OR peak (r - r* > 0.25 vs peak zone) in Wave 3 spanning health trials",
            "outcome": "Inconclusive",
            "detail": "Only IST-3 spanned both zones (937 test patients; high-minus-peak +571 per 10,000, 95% CI −666 to 1,807; highest bin > +0.38 gained 937, 118 to 1,756). Three beneficial uptake trials had baseline uptake 72%–80%, leaving too few units above r*.",
        },
        {
            "id": "W3-H2",
            "hypothesis": "Simple rules (scale/response) outperform risk ranking in Wave 3 health-care uptake and clinical trials",
            "outcome": "Null / inconclusive",
            "detail": "Closed-form check identified both zero-gap uptake trials (5/5 across 23 beneficial trials). Across Wave 3 (truncated KH), scale vs risk was −752 (−2,556 to 1,052; k=3 differing), response −357 (−1,494 to 780; k=6), and DR −9 (−423 to 404; k=6); across all 6 clinical trials in Waves 1–3, DR vs risk was −13 (−319 to 292).",
        },
        {
            "id": "W3-H3",
            "hypothesis": "Circular plug-in evaluation overstates DR gains over risk ranking across Wave 3 trials",
            "outcome": "Confirmed",
            "detail": "Overstated in 6 of 6 Wave 3 trials (+2,094 per 10,000; truncated KH 95% CI, 949 to 3,240); 28 of 28 binary trials overall (+1,039; 729 to 1,348) vs +17 (−100 to 135) for 3-parameter scale.",
        },
        {
            "id": "W3-H4",
            "hypothesis": "Tuned risk-augmented 70%-trained DR learner and cluster-respecting causal forest outperform simple rules in Wave 3",
            "outcome": "Null",
            "detail": "Tuned 70% DR vs 70% scale in Wave 3 was +130 (−315 to 575; truncated KH), vs risk −2 (−646 to 643); cluster-respecting causal forest across all 28 trials was +37 over scale (−20 to 94) and −2 over response (−98 to 95).",
        },
        {
            "id": "W3-H5",
            "hypothesis": "On continuous/count outcomes across 7 trials, baseline-count ranking outperforms binarized constant-OR scale ranking, while continuous DR does not beat baseline-count and shows circular optimism",
            "outcome": "Mixed (pooled base vs bin null; DR null & optimism confirmed)",
            "detail": "Pooled 7-trial baseline-count minus binarized scale was −3.7 mSD (−61.3 to 54.0; null); exploratory post hoc split showed positive point estimates (+66 to +470 mSD, pooled +90.3, −75.5 to 256.0) in the 4 trials with common positive values vs −26.5 and −5.4 in 2 >98%-zero trials. Continuous DR did not beat baseline-count (−6.1 mSD; −124.8 to 112.6) and showed +305.0 mSD circular optimism (181.8 to 428.2; 7 of 7 trials).",
        },
    ]

    # Realistic model-based evaluation summary (from realistic_model_eval.json)
    rm = json.loads((R / "realistic_model_eval.json").read_text())
    rm_pt = rm["per_trial"]
    ws_unw = {}
    for prot in ("P5a_ctx_model_select", "P5b_dev_model_select", "P5c_dev_aipw_select"):
        ws_unw[prot] = {}
        for ref in ("vs_risk", "vs_scale"):
            ov = np.array([rm_pt[t]["winner_selection"][prot][f"over_{ref}"] for t in all28], float)
            app = np.array([rm_pt[t]["winner_selection"][prot][f"apparent_{ref}"] for t in all28], float)
            tru = np.array([rm_pt[t]["winner_selection"][prot][f"true_{ref}"]["estimate"] for t in all28], float)
            se_ov = float(np.std(ov, ddof=1) / math.sqrt(len(ov)))
            tc = float(stats.t.ppf(0.975, len(ov) - 1))
            se_tr = float(np.std(tru, ddof=1) / math.sqrt(len(tru)))
            ml_ts = [t for t in all28 if rm_pt[t]["winner_selection"][prot]["picked_ml"]]
            ov_ml = np.array([rm_pt[t]["winner_selection"][prot][f"over_{ref}"] for t in ml_ts], float)
            se_ml = float(np.std(ov_ml, ddof=1) / math.sqrt(len(ov_ml)))
            tc_ml = float(stats.t.ppf(0.975, len(ov_ml) - 1))
            ws_unw[prot][ref] = {
                "mean_apparent": float(np.mean(app)),
                "mean_true": float(np.mean(tru)),
                "true_lo95_unw": float(np.mean(tru) - tc * se_tr),
                "true_hi95_unw": float(np.mean(tru) + tc * se_tr),
                "over_mean": float(np.mean(ov)),
                "over_lo95": float(np.mean(ov) - tc * se_ov),
                "over_hi95": float(np.mean(ov) + tc * se_ov),
                "n_overstated": int(np.sum(ov > 0)),
                "n_picked_ml": len(ml_ts),
                "ml_over_mean": float(np.mean(ov_ml)),
                "ml_over_lo95": float(np.mean(ov_ml) - tc_ml * se_ml),
                "ml_over_hi95": float(np.mean(ov_ml) + tc_ml * se_ml),
                "n_ml_overstated": int(np.sum(ov_ml > 0)),
            }

    out = {
        "method": "REML random-effects with truncated Knapp-Hartung adjustment max(1, q) (Rover, Knapp, & Friede 2015)",
        "pools": pools,
        "downturn": downturn,
        "continuous_count_pools": cc_pools,
        "realistic_model_eval_pooled": rm["pooled"],
        "realistic_winner_unweighted": ws_unw,
        "per_trial_meta": per_trial_meta,
        "wave3_hypothesis_ledger": w3_ledger,
    }
    (R / "unified_28trial_truncated_kh.json").write_text(json.dumps(out, indent=1))
    print("WROTE", R / "unified_28trial_truncated_kh.json")
    for g in ("all28", "voting_7", "nonvoting_nonclin_11", "health_uptake_4", "clinical_6", "wave3_6"):
        print(f"\n[{g}]")
        for k in ("scale_over_risk", "response_over_risk", "dr_over_risk", "cf_over_risk", "dr_over_scale", "cf_over_scale"):
            v = pools[g][k]
            if v.get("k", 0) == 0:
                continue
            print(f"  {k:20s} (k={v['k']:2d}, q={v['q']:.2f}): {10*v['mean']:+6.0f} ({10*v['lo95']:+6.0f} to {10*v['hi95']:+6.0f}) [PI {10*v['pi95'][0]:+6.0f} to {10*v['pi95'][1]:+6.0f}]")


if __name__ == "__main__":
    main()
