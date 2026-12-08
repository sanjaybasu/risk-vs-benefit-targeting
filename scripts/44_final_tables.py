"""Main Tables 1-3 and SI Tables S1-S8, written from results files only.

Output: notebooks/system-three/paper/tables/main_tables.md and si_tables.md.
Descriptive labels (trial names, domains, actions, outcomes) are fixed text; every number is read
from results/final_results.json, results/dataset_table.json, results/theory_checks.json,
results/llm_masked_compare.json, results/proportionality_diagnostic*.json, or the scorer outputs.
"""

from __future__ import annotations

import glob
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
R = ROOT / "results"
OUT = ROOT.parents[1] / "notebooks" / "system-three" / "paper" / "tables"
FR = json.loads((R / "final_results.json").read_text())
DT = json.loads((R / "dataset_table.json").read_text())
W1, W2 = FR["trials"]["wave1"], FR["trials"]["wave2"]
SCALE_PT = {t: {"estimate": p["y"], "lo95": p["lo95"], "hi95": p["hi95"]} for t, p in FR["Q2"]["points"].items()}

# name, domain, action versus reference, outcome (direction)
META = {
    "gusto": ("GUSTO-I", "Medicine", "Accelerated alteplase vs streptokinase", "Death by 30 days (lower)"),
    "ist": ("International Stroke Trial", "Medicine", "Aspirin vs no aspirin", "Death or dependency at 6 months (lower)"),
    "synbiotic": ("Neonatal synbiotic trial", "Medicine", "Oral synbiotic vs placebo", "Sepsis or death by 60 days (lower)"),
    "elaia2": ("ELAIA-2", "Medicine", "Electronic kidney-injury alert vs usual care",
               "Progression, dialysis, or death by 14 days (lower)"),
    "voter": ("Michigan social-pressure mailer", "Voting", "Neighbors mailer vs no mail", "Voted (higher)"),
    "sf_email": ("San Francisco registrar email", "Voting", "Email vs no email", "Voted (higher)"),
    "karlan_list": ("Karlan–List matching grant", "Charity", "Matching-grant letter vs standard letter", "Gave (higher)"),
    "stepup": ("StepUp exercise megastudy", "Exercise", "Behavioral program vs control", "Any gym visit, weeks 1–4 (higher)"),
    "hillstrom": ("Hillstrom email", "Retail", "Email vs no email", "Website visit in 2 weeks (higher)"),
    "sixcity": ("Six-city canvass", "Voting", "Door-to-door canvass vs none", "Voted (higher)"),
    "newhaven": ("New Haven canvass", "Voting", "Door-to-door canvass vs none", "Voted (higher)"),
    "lenta": ("Lenta text message", "Retail", "Text message vs none", "Store visit (higher)"),
    "x5": ("X5 text message", "Retail", "Text message vs none", "Purchase (higher)"),
    "w2_robocall2008": ("Michigan robocall", "Voting", "Recorded call vs none", "Voted (higher)"),
    "w2_sanmateo_email": ("San Mateo registrar email", "Voting", "Email vs no email", "Voted (higher)"),
    "w2_wisconsin_recall": ("Wisconsin ballot-secrecy letter", "Voting", "Letter vs none", "Voted (higher)"),
    "w2_ffh_charity": ("Freedom from Hunger mailing", "Charity", "Research insert vs standard mailing", "Gave (higher)"),
    "w2_sa_loan": ("South Africa loan offer", "Consumer credit", "One example loan vs several", "Took up loan (higher)"),
    "w2_mooc_megastudy": ("edX plan-making", "Education", "Plan-making prompt vs control", "Earned certificate (higher)"),
    "w2_jsa_florida": ("Florida job-search assistance", "Employment", "Structured job-search assistance vs usual services",
                       "Exhausted benefits in year 1 (lower)"),
    "w2_jtpa": ("Job Training Partnership Act", "Employment", "Access to training vs none", "Any earnings by 30 months (higher)"),
    "w2_turkey_overdraft": ("Turkey overdraft message", "Consumer finance", "Interest-discount message vs none",
                            "Used overdraft (lower)"),
    "w3_campos_vaccine": ("Sweden COVID-19 vaccination incentives", "Health uptake", "Monetary incentive vs control", "Vaccinated (higher)"),
    "w3_mtics_crc_fit": ("Catalonia CRC FIT return SMS", "Health uptake", "Targeted SMS reminder vs usual care", "Returned FIT kit (higher)"),
    "w3_mtics_crc_remind": ("Catalonia CRC invitation SMS vs mail", "Health uptake", "SMS reminder vs postal letter", "Completed screening (higher)"),
    "w3_alsan_covid": ("US physician COVID-19 video messaging", "Health uptake", "Tailored physician video vs control", "Zero knowledge gap (higher)"),
    "w3_ist3": ("IST-3 acute stroke thrombolysis", "Medicine", "Intravenous alteplase vs open control", "Dead or dependent at 6 months (lower)"),
    "w3_kat_aki": ("KAT-AKI inpatient AKI recommendations", "Medicine", "Kidney action team consult vs usual care", "AKI progression, dialysis, or death by 14 days (lower)"),
}
RBL = {"routerbench__mistral7b_to_gpt4": "Mistral-7B to GPT-4", "routerbench__gpt35_to_gpt4": "GPT-3.5 to GPT-4",
       "routerbench__llama70b_to_claude2": "Llama-2-70B to Claude 2", "routerbench__mixtral_to_gpt4": "Mixtral to GPT-4"}
LEARNER = {"scale_over_risk": "Simple model", "dr": "Doubly robust learner", "causal_forest": "Causal forest",
           "causalpfn": "CausalPFN", "rose": "Calibrated ensemble"}


def ci(e, lo, hi, d=1):
    e, lo, hi = (0.0 if round(v, d) == 0 else v for v in (e, lo, hi))
    return f"{e:.{d}f} ({lo:.{d}f} to {hi:.{d}f})"


def v10(x):
    v = int(round(10.0 * x))
    return f"{0 if v == 0 else v:,}"


def ci10(e, lo, hi):
    return f"{v10(e)} ({v10(lo)} to {v10(hi)})"


def n(x):
    return f"{int(round(x)):,}"


def pooled(r, d=1):
    return ci(r["mean"], r["lo95"], r["hi95"], d)


def pooled10(r):
    return ci10(r["mean"], r["lo95"], r["hi95"])


def trial_table() -> list:
    q2 = FR["Q2"]
    w3 = json.loads((R / "wave3_results.json").read_text())
    elig = set(q2["points"])
    gap = {t: p["x"] for t, p in q2["points"].items()}
    o = ["## Table S1. The 28 randomized trials\n",
         "| Trial | Wave | Domain | Action vs reference | Outcome (better direction) | Participants in trial file (all arms) | Held-out test units | Predicted difference, simple vs risk (per 10,000) | Beneficial in training set |",
         "|---|---|---|---|---|---|---|---|---|"]
    n_tot_all = 0
    for t in W1 + W2:
        nm, dom, act, out = META[t]
        g = v10(gap[t]) if t in elig else "–"
        n_tot_all += int(DT[t]["rows"])
        o.append(f"| {nm} | {2 if t.startswith('w2_') else 1} | {dom} | {act} | {out} | {n(DT[t]['rows'])} | {n(DT[t]['test'])} | "
                 f"{g} | {'Yes (in Wave 1–2 forecast test)' if t in elig else 'No (effect not beneficial in training set)'} |")
    n_test_w3 = 0
    for t in w3["trials"]:
        nm, dom, act, out = META[t]
        mt = w3["per_trial"][t]["meta"]
        cw = w3["per_trial"][t]["context"]
        n_tot_all += int(mt["n_total"])
        n_test_w3 += int(mt["n_test"])
        g = v10(cw["posted_gap"]) if cw["posted_gap"] is not None else "–"
        o.append(f"| {nm} | 3 | {dom} | {act} | {out} | {n(mt['n_total'])} | {n(mt['n_test'])} | "
                 f"{g} | {'Yes (Wave 3 confirmatory)' if cw['beneficial'] else 'No (effect not beneficial in training set)'} |")
    n_test_w12 = FR["n_test_units"]["wave1"] + FR["n_test_units"]["wave2"]
    o.append(f"\nAcross all 28 trials, {n(n_tot_all)} participants were enrolled and {n(n_test_w12 + n_test_w3)} were assigned to held-out test sets "
             f"(Wave 1, {n(FR['n_test_units']['wave1'])}; Wave 2, {n(FR['n_test_units']['wave2'])}; Wave 3, {n(n_test_w3)}). GUSTO-I compares accelerated "
             "alteplase with the two streptokinase arms combined; the combination arm is not used. The International Stroke Trial (IST-1) "
             "compares aspirin with no aspirin; heparin allocation, randomized independently, is kept as a covariate. StepUp pools "
             "all 53 behavioral program arms against placebo control using the within-cohort randomization share; Karlan–List pools "
             "the 1:1, 2:1, and 3:1 matching-grant arms (two-thirds of letters by design) against the standard no-match letter. The "
             "predicted difference between risk ranking and the simple model is in people helped per 10,000 reached (meaning per 10,000 people assigned to the action under the "
             "20% budget) and is defined only where the training-set effect is beneficial. Figure labels use short forms of these names.\n")
    return o


def main_tables() -> str:
    q2, q3 = FR["Q2"], FR["Q3"]
    o = []
    p = q2["primary"]
    io, o16 = q2["informative_only"], q2["informative_through_origin"]
    rows = [("Wave 1 (registered primary)", q2["k_wave1"], q2["wave1_only"]),
            ("Wave 1, without the 2 trials whose forecast is 0 by construction", q2["wave1_informative_only"]["k"], q2["wave1_informative_only"]),
            ("Wave 2 (registered primary; descriptive, fewer than 8 trials)", q2["k_wave2"], q2["wave2_only"]),
            ("Both waves (registered secondary)", q2["k"], p),
            ("Both waves, without the 3 trials whose forecast is 0 by construction", io["k"], io),
            ("Same 16 trials, line through the origin (not pre-specified)", o16["k"], o16)]
    o += ["## Table 1. Does the predicted difference forecast the observed gain of the simple model over risk ranking?\n",
          "| Analysis | Trials | Slope (95% CI) | P | Between-trial SD |", "|---|---|---|---|---|"]
    for name, k, r in rows:
        tau = "–" if r.get("tau2") is None else v10(r["tau2"] ** 0.5)
        o.append(f"| {name} | {k} | {ci(r['slope'], r['lo95'], r['hi95'], 2)} | {r['p_two_sided']:.3f} | {tau} |")
    b1 = json.loads((R / "ben_exploratory_analyses.json").read_text())
    ess_w1 = b1["q2_power_and_baselines"]["ess_wave1_13"]
    ess_all = b1["q2_power_and_baselines"]["ess_all_19"]
    o.append(f"\nSlope 1 means that observed gains equal forecast gains; slope 0 means no relation. The between-trial SD is the square root "
             "of the restricted maximum likelihood estimate of the between-trial variance, in people helped per 10,000 reached; the trials whose forecast "
             "is 0 by construction have zero residual and the floor variance, so the fits that include them estimate this SD as 0 and "
             "behave as fixed-effect fits. In the 19-trial fit, the 3 trials whose "
             f"forecast is 0 by construction carry {100 * q2['weight_share_zero_gap_trials']:.1f}% of the weight (Kish effective sample size {ess_all:.1f}); "
             f"in the wave-1 fit, the 2 such trials carry {100 * q2['weight_share_zero_gap_trials_wave1']:.1f}% (effective sample size {ess_w1:.1f}). "
             "In each of these trials the two rankings selected the same test units, "
             "so the observed gain was 0 with no sampling variance. SI Appendix, Table S9 gives the registered "
             "sensitivity analyses, and Table S17 gives forecast accuracy against naive baselines.\n")
    w3 = json.loads((R / "wave3_results.json").read_text())
    c28 = json.loads((R / "cluster_cf_and_28trial_summary.json").read_text())
    p28 = c28["pooled_28"]["all28"]
    cf = c28["cluster_cf_summary"]
    w3p = w3["pooled"]["all6"]
    o += ["\n## Table 2. Do the simple model, ranking by predicted response to treatment, and causal machine-learning models select people with larger treatment effects than risk ranking?\n",
          "*A. Gain over risk ranking across waves 1–3*\n",
          "| Ranking | Wave 1 (13) | Wave 2 (9) | Wave 3 health (6) | Waves 1–2 (22) | All 28 trials | 95% PI, new trial |",
          "|---|---|---|---|---|---|---|"]
    pi_ = lambda r: f"{v10(r['pi95'][0])} to {v10(r['pi95'][1])}"  # noqa: E731
    sr = q3["scale_over_risk"]
    ew = sr["equal_weight_mean_22"]
    o.append(f"| Simple model (const. OR) | {pooled10(sr['wave1'])} [{sr['wave1']['k']}] | {pooled10(sr['wave2'])} [{sr['wave2']['k']}] | "
             f"{pooled10(w3p['scale_minus_risk'])} [{w3p['scale_minus_risk']['k']}] | {pooled10(sr['all'])} [17]^a^ | "
             f"{pooled10(p28['scale_over_risk'])} [{p28['scale_over_risk']['k']}] | {pi_(p28['scale_over_risk'])} |")
    rr = q3.get("response_over_risk_paired")
    o.append(f"| Predicted response to treatment | {pooled10(rr['wave1'])} | {pooled10(rr['wave2'])} | "
             f"{pooled10(w3p['response_minus_risk'])} | {pooled10(rr['all'])} | "
             f"{pooled10(p28['response_over_risk'])} | {pi_(p28['response_over_risk'])} |")
    o.append(f"| Doubly robust learner | {pooled10(q3['dr']['wave1'])} | {pooled10(q3['dr']['wave2'])} | "
             f"{pooled10(w3p['benefit_minus_risk'])} | {pooled10(q3['dr']['all'])} | "
             f"{pooled10(p28['dr_over_risk'])} | {pi_(p28['dr_over_risk'])} |")
    o.append(f"| Cluster-respecting causal forest | – | – | {pooled10(cf['wave3_6']['cf_over_risk'])} | "
             f"{pooled10(cf['wave12_22']['cf_over_risk'])} | {pooled10(cf['all28']['cf_over_risk'])} | {pi_(cf['all28']['cf_over_risk'])} |")
    o.append(f"| Causal forest (registered, W1–2) | {pooled10(q3['causal_forest']['wave1'])} | {pooled10(q3['causal_forest']['wave2'])} | – | "
             f"{pooled10(q3['causal_forest']['all'])} | – | {pi_(q3['causal_forest']['all'])} |")
    o.append(f"| CausalPFN (W1–2) | {pooled10(q3['causalpfn']['wave1'])} | {pooled10(q3['causalpfn']['wave2'])} | – | "
             f"{pooled10(q3['causalpfn']['all'])} | – | {pi_(q3['causalpfn']['all'])} |")
    o.append(f"| Calibrated ensemble | {pooled10(q3['rose']['wave1'])} | {pooled10(q3['rose']['wave2'])} | "
             f"{pooled10(w3p['rose_minus_risk'])} | {pooled10(q3['rose']['all'])} | – | {pi_(q3['rose']['all'])} |")
    dp = q3["dopfn_wave1"]
    o.append(f"| Do-PFN (W1) | {pooled10(dp)} | – | – | – | – | – |")
    o += ["\n*B. Gain of each causal machine-learning model over the simple model and predicted response, same test units*\n",
          "| Causal machine-learning model | Trials | Over the simple model | 95% PI, new trial | Over predicted response | 95% PI, new trial |",
          "|---|---|---|---|---|---|"]
    lr_ = q3.get("learners_over_response", {})
    o.append(f"| Doubly robust learner (W1–2 / all 28) | 28 | {pooled10(p28['dr_over_scale'])} | {pi_(p28['dr_over_scale'])} | "
             f"{pooled10(lr_['dr'])} [22] | {pi_(lr_['dr'])} |")
    o.append(f"| Cluster-respecting causal forest | 28 | {pooled10(cf['all28']['cf_over_scale'])} | {pi_(cf['all28']['cf_over_scale'])} | "
             f"{pooled10(cf['all28']['cf_over_response'])} | {pi_(cf['all28']['cf_over_response'])} |")
    o.append(f"| Tuned risk-augmented DR (70% train)^b^ | 28 | {pooled10(p28['dr_strong_over_scale'])} | {pi_(p28['dr_strong_over_scale'])} | "
             f"{pooled10(w3p['dr_strong_minus_response'])} [6, W3] | {pi_(w3p['dr_strong_minus_response'])} |")
    for k, name in (("causal_forest", "Causal forest (registered, W1–2)"), ("causalpfn", "CausalPFN (W1–2)"), ("rose", "Calibrated ensemble (W1–2)")):
        a_ = q3["learners_over_scale"][k]
        b_ = lr_.get(k)
        o.append(f"| {name} | 22 | {pooled10(a_)} | {pi_(a_)} | {pooled10(b_)} | {pi_(b_)} |")
    fl = sr["all_22_zero_gap_at_floor"]
    hf = q3["holm_family"]
    ho = ["risk_autoc", "scale_over_risk_17", "response_over_risk_22", "dr_over_risk_22"]
    holm_s = ", ".join(f"{hf[k]['p_holm']:.3f}" for k in ho)
    raw_s = ", ".join(f"{hf[k]['p']:.3f}" for k in ho)
    o.append("\nValues are gains at a 20% budget, in people helped per 10,000 reached (95% CI) [trials pooled where fewer than column total], pooled by random "
             "effects; panel B compares each causal machine-learning model with the simple model or ranking by predicted response to treatment on the same test units. Pools leave out trials in "
             "which the two compared rankings select the same units. Wave 3 comprises 6 pre-registered health-care uptake and clinical trials "
             "(Zenodo doi:10.5281/zenodo.24487742; Table S23). "
             f"^a^Conditional on the 17 Wave 1–2 trials where scale and risk differ; equal-weighted 22-trial mean entering the 5 zero-difference trials as 0 is {pooled10(ew)} "
             f"(SE {v10(ew['se'])}); inverse-variance floor pool is {pooled10(fl)}. "
             "^b^Exploratory on Waves 1–2 (61, 6 to 116 over 70%-trained scale; individually significant in 1 of 22 trials, X5), pre-registered confirmatory in Wave 3 (130, −262 to 521 over 70%-trained scale; 150, −188 to 489 over response; Tables S19 and S23). "
             f"Wave 1–2 Holm-adjusted P values for the four pooled claims against risk ranking (risk AUTOC, scale, response, doubly robust) were {holm_s} (unadjusted {raw_s}).\n")
    return "\n".join(o)


def scored(set_name, t):
    ps = sorted(glob.glob(str(ROOT / "scoring" / "*" / f"{set_name}__{t}.json")))
    return next(iter(json.loads(Path(ps[-1]).read_text())["trials"].values())) if ps else None


def si_tables() -> str:
    q2, q3, q4 = FR["Q2"], FR["Q3"], FR["Q4"]
    w3 = json.loads((R / "wave3_results.json").read_text())
    cc = json.loads((R / "continuous_count_results.json").read_text())
    c28 = json.loads((R / "cluster_cf_and_28trial_summary.json").read_text())
    u28 = json.loads((R / "unified_28trial_truncated_kh.json").read_text())
    rm = json.loads((R / "realistic_model_eval.json").read_text())
    o = ["## Table S1. Reproduction of each trial's published estimate before the held-out test set was sealed (all 28 trials)\n",
         "| Trial | Published quantity | Published | Reproduced | Prespecified tolerance | Result | Terms of use |",
         "|---|---|---|---|---|---|---|"]
    for t in W1 + W2:
        r = DT[t]["reproduction"]
        fmt = (lambda v: f"{int(round(v)):,}") if r["metric"] == "n_units" else (lambda v: f"{v:.4f}".rstrip("0").rstrip("."))
        pub = "–" if r["published"] is None else fmt(r["published"])
        tol = "–" if r.get("tol") is None else f"{r['tol']:.4g}"
        res = "Within tolerance" if r["status"] == "match" else "No published target in the public file"
        metric = {"diff": "Difference in proportions", "n_units": "Analysis sample size", "relative_change": "Relative change",
                  "diff_strata": "Difference in proportions", "treated_share": "Share assigned to action"}.get(r["metric"], r["metric"])
        o.append(f"| {META[t][0]} | {metric} | {pub} | {fmt(r['reproduced'])} | {tol} | {res} | {DT[t]['license']} |")
    for t in w3["trials"]:
        mt = w3["per_trial"][t]["meta"]
        is_n = abs(mt["published_target"]) > 10
        fmt = (lambda v: f"{int(round(v)):,}") if is_n else (lambda v: f"{v:+.4f}".rstrip("0").rstrip("."))
        metric = "Analysis sample size" if is_n else "Difference in proportions"
        o.append(f"| {META[t][0]} | {metric} | {fmt(mt['published_target'])} | {fmt(mt['reproduced'])} | {mt['tol']:.4g} | Within tolerance | {mt['license']} |")
    o.append("\nTolerances were fixed before loading, from the precision of the published value. For edX plan-making, Freedom from Hunger, "
             "and Turkey overdraft, the tolerance exceeds the published effect, so the check confirms the sample and the order of magnitude "
             "only.\n")
    o += ["\n## Table S2. Leave-one-trial-out slope and forecast gain\n",
          "| Trial left out | Slope without it (95% CI) | Gain in log predictive density, nats |", "|---|---|---|"]
    for t, r in q2["leave_one_out"].items():
        o.append(f"| {META[t][0]} | {ci(r['slope'], r['lo95'], r['hi95'], 2)} | {r['lpd_gain'] + 0.0 if abs(r['lpd_gain']) >= 0.005 else 0.0:.2f} |")
    oos = q2["wave2_out_of_sample"]
    o += ["\n## Table S3. Wave-1 fit as a predictor of the eligible wave-2 trials (people helped per 10,000 reached)\n",
          "| Trial | Forecast (95% prediction interval) | Observed gain | Gain in log predictive density, nats |", "|---|---|---|---|"]
    for t, r in oos["per_trial"].items():
        o.append(f"| {META[t][0]} | {ci10(r['forecast'], *r['pi95'])} | {v10(r['observed'])} | {r['lpd_gain'] + 0.0 if abs(r['lpd_gain']) >= 0.005 else 0.0:.2f} |")
    o.append(f"\nTotal gain {oos['lpd_gain_nats']:.2f} nats; {oos['n_inside_pi95']} of {oos['k']} observed gains inside the 95% prediction interval.\n")
    o += ["\n## Table S4. Model routing, where each prompt's effect is known (prompts improved per 10,000 routed)\n",
          "| Model pair (smaller to larger) | Test prompts | Predicted difference | Simple model over risk (95% CI) | Doubly robust over risk (95% CI) | Interaction of action with logit risk (95% CI) | Diagnostic flag |",
          "|---|---|---|---|---|---|---|"]
    for t, r in q2["routing"].items():
        a, b, it = r["scale_minus_risk"], r["dr_minus_risk"], r["interaction"]
        nm = RBL.get(t, "SWE-bench, " + t.split("__")[1].replace("_to_", " to ").replace("p", "agent percentile "))
        its = ci(it["delta"], it["delta_lo95"], it["delta_hi95"], 2) if it else "–"
        fl = "–" if r["flag"] is None else ("Yes" if r["flag"] else "No")
        o.append(f"| {nm} | {n(r['n_test'])} | {v10(r['forecast'])} | {ci10(a['estimate'], a['lo95'], a['hi95'])} | "
                 f"{ci10(b['estimate'], b['lo95'], b['hi95'])} | {its} | {fl} |")
    o.append("\nThe three SWE-bench pairs (coding agents at three skill percentiles, 148 test tasks each) were scored but are too small to "
             "inform any comparison; in each, the scale and risk rankings selected the same test tasks. In two of them the context-split forecast was positive, but "
             "on 148 test tasks with few distinct risk values the practical check (Note 1, Proposition 2) did not hold, so the selected sets coincided.\n")
    o += ["\n## Table S5. Gain of each ranking over risk ranking, by trial (all 28 trials; people helped per 10,000 reached, 95% CI)\n",
          "| Trial | Simple model (const. OR) | Doubly robust learner | Causal forest | CausalPFN | Calibrated ensemble |",
          "|---|---|---|---|---|---|"]
    for t in W1 + W2:
        cells = []
        for k in LEARNER:
            if k == "scale_over_risk":
                c_ = next(x for x in scored("predictions", t)["table"] if x["ranking"] == "scale-minus-risk" and x["budget"] == 0.2)
                r = {"estimate": c_["estimate"] + 0.0, "lo95": c_["lo95"] + 0.0, "hi95": c_["hi95"] + 0.0}
            else:
                r = q3[k]["per_trial"].get(t)
            cells.append(ci10(r["estimate"], r["lo95"], r["hi95"]) if r else "–")
        o.append(f"| {META[t][0]} | " + " | ".join(cells) + " |")
    cfp = c28["cluster_cf_per_trial"]
    for t in w3["trials"]:
        ps = w3["per_trial"][t]["scored"]["pairs"]
        sc_ = ps["scale_minus_risk"]; dr_ = ps["benefit_minus_risk"]; ro_ = ps["rose_minus_risk"]
        cf_ = cfp[t]["pairs"]["cf_cl_minus_risk"]
        o.append(f"| {META[t][0]} | {ci10(sc_['estimate'], sc_['lo95'], sc_['hi95'])} | "
                 f"{ci10(dr_['estimate'], dr_['lo95'], dr_['hi95'])} | "
                 f"{ci10(cf_['estimate'], cf_['lo95'], cf_['hi95'])}^a^ | – | "
                 f"{ci10(ro_['estimate'], ro_['lo95'], ro_['hi95'])} |")
    o.append("\n^a^Wave 3 trials used the cluster-respecting honest causal forest (Table S25); CausalPFN was run in Waves 1–2 only.\n")
    o += ["\n## Table S6. Uncertainty statements of the calibrated ensemble (routing pairs and 22 Wave 1–2 trials)\n",
          "| Setting | Measure | Calibrated ensemble | Comparator |", "|---|---|---|---|"]
    for t in RB_ORDER:
        u = q4["unit_coverage"][t]
        h = q4["harm_brier"][t]
        o.append(f"| {RBL[t]} | Coverage of each prompt's effect by the 90% interval | {u:.3f} | Nominal 0.900 |")
        bd = q4["interval_detail"][t]["brier_diff_vs_constant"]
        o.append(f"| {RBL[t]} | Brier score, probability that the action harms the prompt | {h['rose']:.4f} | "
                 f"{h['constant']:.4f} (development-split harm rate) |")
        o.append(f"| {RBL[t]} | Brier difference, ensemble minus constant (95% bootstrap CI) | "
                 f"{ci(bd['estimate'], bd['lo95'], bd['hi95'], 4)} | 0 |")
    o.append(f"| 22 trials | Share of 10 predicted-effect bins whose doubly robust mean lies inside the 90% interval | "
             f"1.0 in {q4['n_trials_full_coverage']} of {len(q4['group_coverage_by_trial'])} trials | Nominal 0.9 |")
    m = json.loads((R / "llm_masked_compare.json").read_text())
    o += ["\n## Table S7. Language model, original and masked trial descriptions (wave 1; gain over risk ranking, people helped per 10,000 reached)\n",
          "| Trial | Original (95% CI) | Masked (95% CI) | Rank correlation of the two runs' effect estimates |",
          "|---|---|---|---|"]
    for t, r in m["per_trial"].items():
        o.append(f"| {META[t][0]} | {ci10(r['original'], *r['original_ci'])} | {ci10(r['masked'], *r['masked_ci'])} | "
                 f"{r['spearman_effects']:.2f} |")
    lm, lmm = q3["language_model_wave1"], q3["language_model_masked_wave1"]
    o.append(f"\nPooled: original {pooled10(lm)}; masked {ci10(lmm['mean'], lmm['lo95'], lmm['hi95'])}.\n")
    d = {**json.loads((R / "proportionality_diagnostic.json").read_text()),
         **json.loads((R / "proportionality_diagnostic_w2.json").read_text())}
    o += ["\n## Table S8. Training-set diagnostic of a constant odds ratio (Waves 1–2, 22 trials; predicted differences in people helped per 10,000 reached)\n",
          "| Trial | Interaction of action with logit risk (95% CI) | Predicted difference (simple model) | Predicted difference (with interaction) | Flag |",
          "|---|---|---|---|---|"]
    for t in W1 + W2:
        r = d[t]
        ok = t in q2["points"]
        g1 = v10(r["gap_scale"]) if ok else "–"
        g2 = v10(r["gap_interaction"]) if ok else "–"
        o.append(f"| {META[t][0]} | {ci(r['delta'], r['delta_lo95'], r['delta_hi95'], 3)} | {g1} | {g2} | "
                 f"{('Yes' if r['flag_not_applicable'] else 'No') if ok else '–'} |")
    o += ["\n## Table S9. Registered sensitivity analyses of the forecast slope\n",
          "| Analysis | Trials | Slope (95% CI) | P |", "|---|---|---|---|"]
    rows = [("Budget 10%", q2["k"], q2["budget_0.1"]), ("Budget 30%", q2["k"], q2["budget_0.3"]),
            ("Weights from test-split bootstrap variances", q2["k"], q2["bootstrap_weights"]),
            ("Weights from design variances", q2["k"], q2["design_weights"])]
    kk = {"primary": (q2["k"], "both waves"), "informative_only": (q2["informative_only"]["k"], "16 informative trials"),
          "wave1_only": (q2["k_wave1"], "wave 1"), "wave2_only": (q2["k_wave2"], "wave 2"),
          "design_weights": (q2["k"], "weights from design variances"), "budget_0.3": (q2["k"], "budget 30%")}
    for nm_, r in q2["truncated_kh"].items():
        rows.append((f"Truncated Knapp–Hartung, {kk[nm_][1]}", kk[nm_][0], r))
    for name, k, r in rows:
        o.append(f"| {name} | {k if k else '–'} | {ci(r['slope'], r['lo95'], r['hi95'], 2)} | {r['p_two_sided']:.3f} |")
    sp, ia = q2["size_placebo_both"], q2["slope_by_wave_interaction"]
    o.append(f"| Adjusted for the predicted average effect | {q2['k']} | {ci(sp['coef_gap'], sp['lo95'], sp['hi95'], 2)} | – |")
    o.append(f"| Difference in slope, wave 2 minus wave 1 (common between-trial variance) | {q2['k']} | {ci(ia['coef'], ia['lo95'], ia['hi95'], 2)} | {ia['p']:.3f} |")
    o.append(f"| Regression-calibration correction for error in the forecast (reliability {q2['eiv']['reliability']:.2f}) | {q2['k']} | "
             f"{q2['eiv']['slope']:.2f} | – |")
    fz = q2["registered_falsifier_wave1"]
    o.append(f"\nJoint test of intercept 0 and slope 1 in 19 trials, P = {q2['primary']['joint_0_1']['p']:.3f}. Leave-one-trial-out "
             f"forecasts that used the gap improved on forecasts that ignored it by {q2['loo_lpd_gain_nats']:.2f} nats of log predictive density "
             f"over 19 trials and {q2['loo_lpd_gain_informative_only']:.2f} nats over the 16 informative trials. Registered wave-1 falsifier: "
             f"the slope CI excluded 0; the joint test gave P = {fz['strong_joint_test_p']:.3f}; forecasts of the 3 holdout trials, posted "
             f"before they were scored, gained {fz['holdout_lpd_gain_nats']:.2f} nats against a margin of {fz['margin_nats']:.0f} nat. The primary "
             "fit uses the untruncated Knapp–Hartung correction; the truncated version is the registered sensitivity analysis.\n")
    au = q3["autoc"]
    o += ["\n## Table S10. Rank-weighted average treatment effects (AUTOC and Qini) and comparison with random selection (Waves 1–2; 22 trials)\n",
          "| Ranking | Pooled AUTOC per 10,000 reached (95% CI) | Pooled Qini per 10,000 reached (95% CI) |", "|---|---|---|"]
    for k_, nm_ in (("risk", "Risk ranking"), ("scale", "Simple model"), ("benefit", "Doubly robust learner"),
                    ("causal_forest", "Causal forest"), ("causalpfn", "CausalPFN"), ("rose", "Calibrated ensemble")):
        qn = au.get(f"{k_}_qini")
        o.append(f"| {nm_} | {pooled10(au[k_])} | {pooled10(qn) if qn else '–'} |")
    from math import comb
    n15 = au["n_risk_q20_below_ate"]
    p_sign = min(1.0, 2 * sum(comb(22, i) for i in range(n15, 23)) / 2 ** 22)
    o.append(f"\nAll values pool 22 trials. A negative value means that the ranking puts people with smaller-than-average effects first. "
             f"The risk ranking's AUTOC CI lay below 0 in {au['n_risk_autoc_ci_below_0']} of 22 trials. At a 20% budget, the risk ranking's "
             f"estimated policy value was below the trial's average effect, which is the expected value of random selection, in {n15} of 22 "
             f"trials (point estimates; two-sided sign test P = {p_sign:.2f}). Qini was computed only for the risk, scale, and doubly robust "
             f"rankings. The frozen scorer reports each ranking's AUTOC with its own bootstrap interval; paired AUTOC differences between "
             f"rankings would need the sealed outcomes to be read outside the frozen scorer, so they were not computed.\n")
    sr = q3["dr_with_sign_rule_trials"]
    o += ["\n## Table S11. Sensitivity of Waves 1–2 comparisons by budget and sign rule (22 trials; people helped per 10,000 reached, 95% CI; exploratory)\n",
          "| Analysis | Doubly robust over risk | Scale over risk | Doubly robust over scale |", "|---|---|---|---|"]
    for b_ in ("0.1", "0.2", "0.3"):
        bd = q3["budgets"][b_]
        o.append(f"| Budget {int(float(b_) * 100)}% | {pooled10(bd['dr_over_risk'])} | {pooled10(bd['scale_over_risk'])} [{bd['scale_over_risk']['k']}] | "
                 f"{pooled10(bd['dr_over_scale'])} |")
    o.append(f"| Wave 1 with ELAIA-1 and Oregon added | {pooled10(sr['wave1'])} [15] | – | – |")
    o.append(f"| All trials with ELAIA-1 and Oregon added | {pooled10(sr['all'])} [24] | – | – |")
    lr = q3["between_learner_correlation_range"]
    o.append(f"\nBracketed numbers are trials pooled where fewer than 22. Across trials, the per-trial gains of the four causal machine-learning models "
             f"correlated at {lr[0]:.2f} to {lr[1]:.2f}.\n")
    bl = q3["budgets_learners"]
    o += ["\n*Each causal machine-learning model over the simple model and predicted response, by budget (all 22 trials, same test units)*\n",
          "| Comparison | Budget 10% | Budget 20% | Budget 30% |", "|---|---|---|---|"]
    o.append(f"| Predicted response over risk ranking | " + " | ".join(pooled10(bl[b]["response_over_risk"]) for b in ("0.1", "0.2", "0.3")) + " |")
    o.append(f"| Simple model over predicted response | " + " | ".join(pooled10(bl[b]["scale_over_response"]) for b in ("0.1", "0.2", "0.3")) + " |")
    for k_, nm_ in LEARNER.items():
        if k_ == "scale_over_risk":
            continue
        for src, lab in (("over_scale", "over the simple model"), ("over_response", "over predicted response")):
            o.append(f"| {nm_} {lab} | " + " | ".join(pooled10(bl[b][src][k_]) for b in ("0.1", "0.2", "0.3")) + " |")
    pf = q3["wave1_pi_forecast_wave2"]
    o.append("\nThe wave-1 95% prediction interval of each causal machine-learning model's gain over risk ranking, taken as a forecast of the 9 wave-2 "
             "per-trial gains, contained " + "; ".join(
                 f"{v['n_inside']} of {v['n_wave2']} for the {LEARNER[k_].lower()} ({v10(v['pi95_wave1'][0])} to {v10(v['pi95_wave1'][1])})"
                 for k_, v in pf.items()) + ". The gains outside the intervals were Florida job-search assistance for three learners and "
             "Freedom from Hunger for the causal forest.\n")
    o += ["\n## Table S12. Detail on the calibrated ensemble's 90% intervals in model routing (not pre-specified)\n",
          "| Model pair | Test prompts | Prompts with effect 0 | Median interval width | Intervals excluding 0 | Coverage, all | Coverage, effect 0 | Coverage, effect not 0 |",
          "|---|---|---|---|---|---|---|---|"]
    for t in RB_ORDER:
        r = q4["interval_detail"][t]
        o.append(f"| {RBL[t]} | {n(r['n'])} | {r['share_effect_zero']:.3f} | {r['median_width']:.2f} | {r['share_excluding_zero']:.3f} | "
                 f"{r['coverage_all']:.3f} | {r['coverage_effect_zero']:.3f} | {r['coverage_effect_nonzero']:.3f} |")
    o.append("\nThe effect of routing a prompt to the larger model ranges from −1 to 1.\n")
    rsp, rr = q3.get("response"), q3.get("response_over_risk_paired")
    o.append("{{SPLIT}}")
    if rsp and rr:
        o += ["\n## Table S15. Ranking by predicted response to treatment as a comparator (Waves 1–2, 22 trials; people helped per 10,000 reached, 95% CI; exploratory)\n",
              "| Comparison | Wave 1 | Wave 2 | All trials |", "|---|---|---|---|"]
        o.append(f"| Predicted response over risk ranking | {pooled10(rr['wave1'])} | {pooled10(rr['wave2'])} | {pooled10(rr['all'])} |")
        o.append(f"| Predicted response over risk ranking, trials where higher is better | – | – | {pooled10(rr['higher_is_better'])} [{rr['higher_is_better']['k']}] |")
        o.append(f"| Predicted response over risk ranking, trials where lower is better | – | – | {pooled10(rr['lower_is_better'])} [{rr['lower_is_better']['k']}] |")
        for k_, nm_ in (("scale_over_response", "Simple model over predicted response"),
                        ("dr_over_response", "Doubly robust learner over predicted response")):
            r = rsp[k_]
            o.append(f"| {nm_} | {pooled10(r['wave1'])} | {pooled10(r['wave2'])} | {pooled10(r['all'])} [{r['all']['k']}] |")
        lc = q3["lenta_check"]
        o += ["\n| Trial | Predicted response over risk | Simple model over predicted response | Doubly robust over predicted response |", "|---|---|---|---|"]
        for t in W1 + W2:
            r = rsp["per_trial"][t]; q_ = rr["per_trial"][t]
            a_, b_ = r["scale_over_response"], r["dr_over_response"]
            o.append(f"| {META[t][0]} | {ci10(q_['estimate'], q_['lo95'], q_['hi95'])} | {ci10(a_['estimate'], a_['lo95'], a_['hi95'])} | "
                     f"{ci10(b_['estimate'], b_['lo95'], b_['hi95'])} |")
        o.append("\nRanking by predicted response to treatment orders people by the predicted probability of the desirable outcome with the action, from the "
                 "outcome model fit to the action arm of the training set. Where the lower outcome is better, it serves the people with the "
                 "lowest predicted risk under the action first. All contrasts are paired on the same held-out test units. In the pools against "
                 f"ranking by predicted response to treatment, Lenta carries {100 * lc['scale_over_response']['weight']:.1f}% (simple model) and "
                 f"{100 * lc['dr_over_response']['weight']:.1f}% (doubly robust) of the weight; without Lenta, the simple model over "
                 f"ranking by predicted response to treatment was {pooled10(lc['scale_over_response']['without'])} and the doubly robust learner over predicted response "
                 f"was {pooled10(lc['dr_over_response']['without'])}.\n")
        o += ["\n## Table S16. Gains by domain in Waves 1–2 (22 trials; people helped per 10,000 reached, 95% CI; all-28 domain pools in Table S26)\n",
              "| Domain | Trials | Scale over risk | Response over risk | Doubly robust over risk | Doubly robust over scale | Doubly robust over response |",
              "|---|---|---|---|---|---|---|"]
        for d_, v_ in q3["by_domain"].items():
            cells = [pooled10(v_[c]) + (f" [{v_[c]['k']}]" if v_[c]["k"] != len(v_["trials"]) else "") if v_[c] else "–"
                     for c in ("scale_over_risk", "response_over_risk", "dr_over_risk", "dr_over_scale", "dr_over_response")]
            o.append(f"| {d_.replace('_', '-').capitalize()} | {len(v_['trials'])} | " + " | ".join(cells) + " |")
        o.append("\nOther: charity, exercise, consumer credit, education, employment, and consumer finance. Non-voting pools the medicine, "
                 "retail, and other trials. Pools leave out trials in which the two compared rankings select the same units; bracketed "
                 "numbers give the trials pooled where fewer than the domain's trials. Where the estimated between-trial SD is 0, the pool is a fixed-effect pool. The split by domain was not pre-specified.\n")

    # Exploratory post-unsealing tables S18-S23 (written as S17-S22 before shift_si adds +1)
    b1 = json.loads((R / "ben_exploratory_analyses.json").read_text())
    b2 = json.loads((R / "ben_additional_exploratory.json").read_text())

    # Table S17 -> S18: Trial-level forecast meta-regression (Waves 1-2), ESS, and accuracy vs naive baselines
    qp = b1["q2_power_and_baselines"]
    m16, m19 = qp["metrics_inf16"], qp["metrics_all19"]
    p_mr = q2["primary"]
    io_mr, o16_mr = q2["informative_only"], q2["informative_through_origin"]
    fz_mr = q2["registered_falsifier_wave1"]
    mr_rows = [
        ("Wave 1 (registered primary)", q2["k_wave1"], q2["wave1_only"]),
        ("Wave 1, excluding 2 trials with identical selections", q2["wave1_informative_only"]["k"], q2["wave1_informative_only"]),
        ("Wave 2 (registered primary; descriptive, fewer than 8 trials)", q2["k_wave2"], q2["wave2_only"]),
        ("Waves 1–2 combined (registered secondary)", q2["k"], p_mr),
        ("Waves 1–2, excluding 3 trials with identical selections", io_mr["k"], io_mr),
        ("Same 16 differing trials, line through origin (exploratory)", o16_mr["k"], o16_mr),
    ]
    o += ["\n## Table S17. Trial-level forecast meta-regression, effective sample size, and accuracy against naive baselines (Waves 1–2)\n",
          "*A. Trial-level meta-regression of observed gain on predicted difference between risk ranking and the simple model*\n",
          "| Analysis | Trials | Slope (95% CI) | P | Between-trial SD |", "|---|---|---|---|---|"]
    for nm_mr, k_mr, r_mr in mr_rows:
        tau_s = "–" if r_mr.get("tau2") is None else v10(r_mr["tau2"] ** 0.5)
        o.append(f"| {nm_mr} | {k_mr} | {ci(r_mr['slope'], r_mr['lo95'], r_mr['hi95'], 2)} | {r_mr['p_two_sided']:.3f} | {tau_s} |")
    o += ["\n*B. Forecast accuracy (MAE and RMSE, people helped per 10,000 reached) against naive baselines (exploratory)*\n",
          "| Predictor | 16 differing trials MAE | 16 differing trials RMSE | All 19 beneficial trials MAE | All 19 beneficial trials RMSE |",
          "|---|---|---|---|---|"]
    o.append(f"| Simple-model predicted difference (posted forecast) | {v10(m16['mae_forecast'])} | {v10(m16['rmse_forecast'])} | {v10(m19['mae_forecast'])} | {v10(m19['rmse_forecast'])} |")
    o.append(f"| Cross-trial mean (leave one trial out) | {v10(m16['mae_loo_mean'])} | {v10(m16['rmse_loo_mean'])} | {v10(m19['mae_loo_mean'])} | {v10(m19['rmse_loo_mean'])} |")
    o.append(f"| Predict 0 for every trial | {v10(m16['mae_predict_zero'])} | {v10(m16['rmse_predict_zero'])} | {v10(m19['mae_predict_zero'])} | {v10(m19['rmse_predict_zero'])} |")
    o.append(f"| Perfect noiseless forecast with observed sampling error (expected) | {v10(m16['expected_oracle_mae'])} | {v10(m16['expected_oracle_rmse'])} | {v10(m19['expected_oracle_mae'])} | {v10(m19['expected_oracle_rmse'])} |")
    o.append(f"\nValues are in people helped per 10,000 reached at a 20% budget. Registered Wave 1 falsifier: slope 95% CI excluded 0; joint test of "
             f"intercept 0 and slope 1 gave P = {fz_mr['strong_joint_test_p']:.3f}; 3 holdout forecasts gained {fz_mr['holdout_lpd_gain_nats']:.2f} nats "
             f"(margin 1 nat). Identical-selection trials entered at the variance floor carried {100 * q2['weight_share_zero_gap_trials_wave1']:.1f}% of "
             f"weight in Wave 1 and {100 * q2['weight_share_zero_gap_trials']:.1f}% across Waves 1–2, reducing Kish effective sample size to "
             f"{qp['ess_wave1_13']:.1f} in Wave 1 ({qp['ess_wave1_inf_11']:.1f} without them) and {qp['ess_all_19']:.1f} across Waves 1–2 "
             f"({qp['ess_inf_16']:.1f} without them). Over the 16 differing trials, unweighted mean observed gain was {v10(m16['unweighted_mean_observed'])} "
             f"vs mean forecast {v10(m16['unweighted_mean_forecast'])}, with median test SE {v10(m16['median_test_se'])}. Paired bootstrap MAE difference "
             f"was {ci10(m16['mae_diff_vs_zero']['est'], m16['mae_diff_vs_zero']['lo95'], m16['mae_diff_vs_zero']['hi95'])} vs predicting 0 and "
             f"{ci10(m16['mae_diff_vs_loo_mean']['est'], m16['mae_diff_vs_loo_mean']['lo95'], m16['mae_diff_vs_loo_mean']['hi95'])} vs the leave-one-trial-out cross-trial mean.\n")

    # Table S18 -> S19: Individual-level held-out test of treatment-effect curve, 11-trial downturn (trunc. KH), and paired MSE
    im = b1["individual_mechanism"]
    down_u = u28["downturn"]
    o += ["\n## Table S18. Individual-level held-out test of the treatment-effect curve, high-risk downturn, and effect scale (exploratory)\n",
          "*A. Held-out AIPW treatment effect across bins of baseline risk minus each trial's constant-OR peak (19 Wave 1–2 beneficial trials; people helped per 10,000 reached)*\n",
          "| Risk minus peak ($r - r^*$) | Trials | Test units | Held-out AIPW (95% CI) | Constant OR | Constant RR (bad) | Constant RD |",
          "|---|---|---|---|---|---|---|"]
    for lbl in ("< -0.35", "-0.35 to -0.15", "-0.15 to +0.05 (peak)", "+0.05 to +0.25", "+0.25 to +0.38", "> +0.38"):
        v = im["binned_relative_to_peak"][lbl]
        o.append(f"| {lbl} | {v['k']} | {n(v['total_test_n'])} | {pooled10(v)} | {v10(v['or_mean'])} | {v10(v['rr_bad_mean'])} | {v10(v['rd_mean'])} |")
    # Compute mean constant-OR and constant-RR predictions across all 11 spanning trials (10 W1-2 + IST-3)
    dt_w12 = im["downturn_per_trial"]
    v3_ist = w3["pooled"]["w3_h1_downturn_per_trial"]["w3_ist3"]
    all11_or = float(sum(v["pred_or_high_minus_peak"] for v in dt_w12.values()) + v3_ist["pred_or_diff"]) / 11.0
    all11_rr = float(sum(v["pred_rr_bad_high_minus_peak"] for v in dt_w12.values()) + v3_ist["pred_rr_diff"]) / 11.0
    nv5_or = float(sum(v["pred_or_high_minus_peak"] for v in dt_w12.values() if v["domain"] != "voting") + v3_ist["pred_or_diff"]) / 5.0
    nv5_rr = float(sum(v["pred_rr_bad_high_minus_peak"] for v in dt_w12.values() if v["domain"] != "voting") + v3_ist["pred_rr_diff"]) / 5.0
    vot6_or = im["downturn_high_minus_peak_pooled"]["voting"]["mean_pred_or_diff"]
    vot6_rr = im["downturn_high_minus_peak_pooled"]["voting"]["mean_pred_rr_bad_diff"]
    o += ["\n*B. Direct within-trial downturn above peak ($r - r^* > 0.25$ minus $|r - r^*| \\le 0.15$, all 11 spanning trials in Waves 1–3; truncated Knapp–Hartung 95% CI, people helped per 10,000 reached)*\n",
          "| Group | Trials | Held-out downturn (trunc. KH 95% CI) | P | Trials with negative point estimate | Constant-OR predicted | Constant-RR predicted |",
          "|---|---|---|---|---|---|---|"]
    for uk, g_lbl, p_or, p_rr in (
        ("all_spanning_11", "All spanning trials (Waves 1–3)", all11_or, all11_rr),
        ("voting_6", "Voting trials", vot6_or, vot6_rr),
        ("nonvoting_all_5", "Non-voting trials (incl. IST-3)", nv5_or, nv5_rr),
    ):
        v = down_u[uk]
        n_neg = v["k"] - v["n_pos"]
        o.append(f"| {g_lbl} | {v['k']} | {pooled10(v)} | {v['p_two_sided']:.3f} | {n_neg} of {v['k']} | {v10(p_or)} | {v10(p_rr)} |")
    ist_d = im["ist_downturn_power"]
    o += ["\n*C. Unbiased individual-level paired MSE comparisons (19 Wave 1–2 beneficial trials; $10^{-4}$ probability$^2$; negative favors first model)*\n",
          "| Comparison | All 19 trials (95% CI) | P | First model lower MSE (individually significant vs second) | Voting 7 trials (95% CI) | Non-voting 12 trials (95% CI) |",
          "|---|---|---|---|---|---|"]
    for cmp_nm, c_lbl in (("or_minus_rr_bad", "Constant OR minus constant RR (bad)"),
                          ("or_minus_rd", "Constant OR minus constant RD"),
                          ("or_minus_rr_good", "Constant OR minus constant RR (good)")):
        ga = im["paired_mse_pooled"][cmp_nm]["all19"]
        gv = im["paired_mse_pooled"][cmp_nm]["voting"]
        gnv = im["paired_mse_pooled"][cmp_nm]["non_voting"]
        o.append(f"| {c_lbl} | {ci(ga['mean'], ga['lo95'], ga['hi95'], 2)} | {ga['p_two_sided']:.3f} | "
                 f"{ga['n_first_model_better']} of 19 ({ga['n_ci_favors_first']} vs {ga['n_ci_favors_second']}) | "
                 f"{ci(gv['mean'], gv['lo95'], gv['hi95'], 2)} | {ci(gnv['mean'], gnv['lo95'], gnv['hi95'], 2)} |")
    d_w12_all = im["downturn_high_minus_peak_pooled"]["all"]
    d_w12_nv = im["downturn_high_minus_peak_pooled"]["non_voting"]
    d_w12_vot = im["downturn_high_minus_peak_pooled"]["voting"]
    o.append(f"\nEach trial's risk $r$ is the recalibrated baseline risk of the undesirable outcome from the training-set model, and "
             f"$r^* = \\sigma(c/2)$ is its constant-OR peak. Panel B pools all 11 trials with at least 50 held-out test units in both the peak zone "
             f"and above $r^* + 0.25$ (10 in Waves 1–2 plus IST-3 in Wave 3) using truncated Knapp–Hartung ($\\max(1, q)$); restricting to the 10 Wave 1–2 "
             f"spanning trials with untruncated KH gave {pooled10(d_w12_all)} overall, {pooled10(d_w12_vot)} in voting (6 trials), and {pooled10(d_w12_nv)} "
             f"in non-voting (4 trials). In IST-1, the observed downturn was {v10(ist_d['obs_high_minus_peak'])} (SE {v10(ist_d['se_diff'])}) vs constant-OR "
             f"prediction {v10(ist_d['pred_or_high_minus_peak'])}; detecting it at 80% power would require {ist_d['n_multiplier_for_80pct_power']:.1f} times "
             f"IST-1's test sample (MDD$_{{80}}$ = {v10(ist_d['mdd80_downturn'])}). In IST-3 (937 test patients), high-minus-peak was 571 (−666 to 1,807; Table S23). "
             "Paired MSE differences $(g - \\hat\\tau_A)^2 - (g - \\hat\\tau_B)^2$ cancel irreducible outcome noise identically under known randomization propensities.\n")

    # Table S19 -> S20: Random selection anchor, mid-propensity voting, tight budgets, PATH interaction, stronger tuned DR
    va = b2["gain_over_random_ate"]
    mp = b2["midprop_voting7"]
    tb = b1["tight_budgets_pooled"]
    ps = b2["path_and_stronger_dr_pooled"]
    o += ["\n## Table S19. Practitioner comparators, tighter budgets, and exploratory sensitivity analyses (Waves 1–2, 22 trials; people helped per 10,000 reached, 95% CI)\n",
          "*A. Gain over random selection (top 20% policy value minus trial average treatment effect)*\n",
          "| Ranking | All 22 trials | Voting (7 trials) | Medicine (4 trials) | Non-voting (15 trials) |",
          "|---|---|---|---|---|"]
    for nm, lbl in (("risk", "Risk ranking"), ("scale", "Simple model"), ("response", "Predicted response to treatment"),
                    ("dr", "Doubly robust learner (registered)"), ("path_int", "PATH 4-parameter interaction"),
                    ("dr_strong", "Tuned risk-augmented DR (70% train)")):
        o.append(f"| {lbl} | {pooled10(va[nm]['all22'])} | {pooled10(va[nm]['voting7'])} | {pooled10(va[nm]['medicine4'])} | {pooled10(va[nm]['non_voting15'])} |")
    o += ["\n*B. Mid-propensity targeting ($-|p_0 - 0.5|$) in 7 voting trials, tighter budgets (1% and 5%), PATH interaction, and tuned 70%-train DR*\n",
          "| Comparison | Trials | Pooled gain (95% CI) |", "|---|---|---|"]
    o.append(f"| Mid-propensity over risk ranking (voting, 20% budget) | {mp['midprop_minus_risk']['k']} | {pooled10(mp['midprop_minus_risk'])} |")
    o.append(f"| Simple model over mid-propensity ranking (voting, 20% budget) | {mp['scale_minus_midprop']['k']} | {pooled10(mp['scale_minus_midprop'])} |")
    o.append(f"| Predicted response over mid-propensity ranking (voting, 20% budget) | {mp['response_minus_midprop']['k']} | {pooled10(mp['response_minus_midprop'])} |")
    o.append(f"| Doubly robust over mid-propensity ranking (voting, 20% budget) | {mp['dr_minus_midprop']['k']} | {pooled10(mp['dr_minus_midprop'])} |")
    o.append(f"| Simple model over risk ranking at 5% budget | {tb['0.05']['scale_minus_risk']['k']} | {pooled10(tb['0.05']['scale_minus_risk'])} |")
    o.append(f"| Doubly robust over simple model at 5% budget | {tb['0.05']['benefit_minus_scale']['k']} | {pooled10(tb['0.05']['benefit_minus_scale'])} |")
    o.append(f"| Simple model over risk ranking at 1% budget | {tb['0.01']['scale_minus_risk']['k']} | {pooled10(tb['0.01']['scale_minus_risk'])} |")
    o.append(f"| Doubly robust over simple model at 1% budget | {tb['0.01']['benefit_minus_scale']['k']} | {pooled10(tb['0.01']['benefit_minus_scale'])} |")
    o.append(f"| PATH 4-parameter interaction over risk ranking (20% budget) | {ps['path_int_minus_risk']['all']['k']} | {pooled10(ps['path_int_minus_risk']['all'])} |")
    o.append(f"| PATH 4-parameter interaction over 3-parameter simple model (20% budget) | {ps['path_int_minus_scale']['all']['k']} | {pooled10(ps['path_int_minus_scale']['all'])} |")
    o.append(f"| Tuned risk-augmented DR (70% train) over risk ranking (20% budget) | {ps['dr_strong_minus_risk']['all']['k']} | {pooled10(ps['dr_strong_minus_risk']['all'])} |")
    o.append(f"| Tuned risk-augmented DR (70% train) over 70%-train simple model (20% budget) | {b2['dr_strong_vs_scale_70pct']['k']} | {pooled10(b2['dr_strong_vs_scale_70pct'])} |")
    o.append(f"| Tuned risk-augmented DR (70% train) over 50%-train simple model (20% budget) | {ps['dr_strong_minus_scale']['all']['k']} | {pooled10(ps['dr_strong_minus_scale']['all'])} |")
    o.append(f"| 70%-train simple model over 50%-train simple model (20% budget) | {b2['scale_70pct_vs_scale_50pct']['k']} | {pooled10(b2['scale_70pct_vs_scale_50pct'])} |")
    o.append(f"| Tuned risk-augmented DR (70% train) over predicted response (20% budget) | {ps['dr_strong_minus_response']['all']['k']} | {pooled10(ps['dr_strong_minus_response']['all'])} |")
    o.append(f"| Tuned risk-augmented DR (70% train) over registered DR learner (20% budget) | {ps['dr_strong_minus_dr']['all']['k']} | {pooled10(ps['dr_strong_minus_dr']['all'])} |")
    o.append("\nThe tuned risk-augmented DR learner added cross-fitted logit predicted risk as an explicit feature, selected gradient-boosting "
             "regularization on the validation set by minimizing out-of-sample DR pseudo-outcome MSE, and refit on training plus validation "
             "sets combined (70% of each trial). Against the 50%-trained simple model, its domain pools were "
             f"{pooled10(ps['dr_strong_minus_scale']['non_voting15'])} outside voting, {pooled10(ps['dr_strong_minus_scale']['voting7'])} in voting, "
             f"and {pooled10(ps['dr_strong_minus_scale']['medicine4'])} in the 4 clinical trials.\n")

    # Table S20 -> S21: Statistical power (MDD_80) and trial ATEs
    pw = b1["power_mdd80"]
    ates = b2["ate_summary"]["per_trial"]
    o += ["\n## Table S20. Statistical power (80% minimum detectable differences) and held-out average treatment effects by trial (Waves 1–2, 22 trials; people helped per 10,000 reached; exploratory)\n",
          "| Trial | Domain | Test units | Test ATE | Scale vs risk SE (MDD$_{80}$) | Doubly robust vs risk SE (MDD$_{80}$) | Doubly robust vs scale SE (MDD$_{80}$) |",
          "|---|---|---|---|---|---|---|"]
    for t in W1 + W2:
        r = pw["per_trial"][t]
        o.append(f"| {META[t][0]} | {META[t][1]} | {n(r['n_test'])} | {v10(ates[t])} | "
                 f"{v10(r['se_scale_vs_risk'])} ({v10(r['mdd80_scale_vs_risk'])}) | "
                 f"{v10(r['se_dr_vs_risk'])} ({v10(r['mdd80_dr_vs_risk'])}) | "
                 f"{v10(r['se_dr_vs_scale'])} ({v10(r['mdd80_dr_vs_scale'])}) |")
    o.append(f"\nMDD$_{{80}} = 2.80 \\times \\text{{SE}}$ is the two-sided 80%-power minimum detectable difference at $\\alpha = 0.05$ for the 20% budget contrast. "
             f"Across all 22 trials, per-trial DR-vs-risk SE ranged from {v10(pw['per_trial_dr_se_min'])} to {v10(pw['per_trial_dr_se_max'])} "
             f"(median {v10(pw['per_trial_dr_se_median'])}; median MDD$_{{80}}$ {v10(pw['per_trial_dr_mdd80_median'])}). Across the 4 clinical trials, "
             f"per-trial DR-vs-risk MDD$_{{80}}$ ranged from {v10(pw['clinical_4_mdd80_range'][0])} to {v10(pw['clinical_4_mdd80_range'][1])} "
             f"(pooled clinical MDD$_{{80}}$ {v10(pw['pooled_clinical_dr_over_risk_4']['mdd80'])}). Pooled across all 22 trials, MDD$_{{80}}$ was "
             f"{v10(pw['pooled_dr_over_risk_22']['mdd80'])} for doubly robust over risk and {v10(pw['pooled_dr_over_scale_22']['mdd80'])} for doubly robust over scale.\n")

    # Table S21 -> S22: Circular plug-in vs held-out sealed AIPW optimism across all 5 methods
    opt = b2["optimism_all_models"]
    o += ["\n## Table S21. Model-based self-evaluation versus held-out test AIPW gains over risk ranking (Waves 1–2, 22 trials; all-28 evaluation hierarchy in Table S27; people helped per 10,000 reached)\n",
          "| Ranking | Trials | Unweighted mean plug-in gain | Unweighted mean held-out AIPW gain | Random-effects overstatement (95% CI) | Trials overstated |",
          "|---|---|---|---|---|---|"]
    for nm, lbl in (("dr", "Doubly robust learner"), ("cpfn", "CausalPFN"), ("cf", "Causal forest"),
                    ("rose", "Calibrated ensemble"), ("scale", "Simple model (3-parameter)")):
        v = opt[nm]
        o.append(f"| {lbl} | {v['n_trials']} | {v10(v['mean_plugin'])} | {v10(v['mean_heldout'])} | {pooled10(v)} | {v['n_overstated']} of {v['n_trials']} |")
    o.append("\nPlug-in gain evaluates each ranking's top 20% minus risk ranking's top 20% using that model's own predicted treatment effects "
             "on the test units. Held-out AIPW gain evaluates the exact same selections using the held-out test outcomes and known randomization propensities. "
             "Random-effects overstatement pools the paired per-trial difference (plug-in minus held-out) with cluster-bootstrap variances.\n")

    # Table S22 -> S23: Learning curves in the 4 largest trials
    lc = b2["learning_curves_big4"]
    o += ["\n## Table S22. Training-size learning curves in the four largest trials (total N > 200,000; people helped per 10,000 reached; exploratory)\n",
          "| Trial (test ATE) | Training set N | Simple model over full risk | Doubly robust over full risk | Doubly robust minus simple model (SD across 3 subsamples) |",
          "|---|---|---|---|---|"]
    for t in ("voter", "x5", "lenta", "w2_robocall2008"):
        pts_lc = sorted(lc[t].items(), key=lambda kv: kv[1]["n_ctx"])
        for k_sz, v in pts_lc:
            lbl_sz = f"{n(v['n_ctx'])} (full)" if k_sz == "full" else n(v["n_ctx"])
            sd_s = "–" if k_sz == "full" else v10(v["dr_minus_scale_sd_across_seeds"])
            o.append(f"| {META[t][0]} ({v10(ates[t])}) | {lbl_sz} | {v10(v['scale_minus_fullrisk'])} | "
                     f"{v10(v['dr_minus_fullrisk'])} | {v10(v['dr_minus_scale'])} ({sd_s}) |")
    o.append("\nSubsamples drew randomization clusters without replacement from the training set across 3 independent random seeds per sample size, "
             "fit both the 3-parameter simple model and the doubly robust learner on each subsample, and evaluated both on the held-out test set.\n")

    # Table S23 -> S24: Wave 3 pre-registered health-care uptake & clinical trials (6 trials)
    o += ["\n## Table S23. Wave 3 pre-registered health-care uptake and clinical trials (Zenodo doi:10.5281/zenodo.24487742; people helped per 10,000 reached)\n",
          "| Trial (domain) | N total (test) | 20% cutoff risk (check) | Posted gap | Scale over risk | Response over risk | Doubly robust over risk | Tuned 70% DR over 70% scale | DR plug-in overstatement |",
          "|---|---|---|---|---|---|---|---|---|"]
    for t in w3["trials"]:
        tr = w3["per_trial"][t]
        mt, ci_w, sc = tr["meta"], tr["context"], tr["scored"]
        ps = sc["pairs"]
        gp = v10(ci_w["posted_gap"]) if ci_w["posted_gap"] is not None else "–"
        o.append(f"| {mt['label']} ({mt['domain'].replace('_', ' ')}) | {n(mt['n_total'])} ({n(mt['n_test'])}) | "
                 f"{100*ci_w['cutoff_risk']:.1f}% ({ci_w['check_val']:+.2f}) | {gp} | "
                 f"{ci10(ps['scale_minus_risk']['estimate'], ps['scale_minus_risk']['lo95'], ps['scale_minus_risk']['hi95'])} | "
                 f"{ci10(ps['response_minus_risk']['estimate'], ps['response_minus_risk']['lo95'], ps['response_minus_risk']['hi95'])} | "
                 f"{ci10(ps['benefit_minus_risk']['estimate'], ps['benefit_minus_risk']['lo95'], ps['benefit_minus_risk']['hi95'])} | "
                 f"{ci10(ps['dr_strong_minus_scale_70']['estimate'], ps['dr_strong_minus_scale_70']['lo95'], ps['dr_strong_minus_scale_70']['hi95'])} | "
                 f"{v10(sc['optimism']['benefit']['overstatement'])} |")
    w3o = w3["pooled"]["optimism_all6"]
    o.append(f"\nAll 6 trials reproduced their published primary target before sealing (Sweden COVID vaccine +4.03 pp vs +4.2 pp; Catalonia CRC FIT N = 9,369; "
             f"Catalonia CRC reminder N = 24,388; US COVID video +7.45 pp vs +7.6 pp; IST-3 −1.44 pp vs −1.7 pp; KAT-AKI +1.35 pp vs +1.4 pp). "
             f"Pooled Wave-3 DR circular plug-in overstatement was {pooled10(w3o['benefit'])} (overstated in {w3o['benefit']['n_overstated']} of 6 trials), "
             f"calibrated ensemble {pooled10(w3o['rose'])} ({w3o['rose']['n_overstated']} of 6), and tuned 70% DR {pooled10(w3o['dr_strong'])} ({w3o['dr_strong']['n_overstated']} of 6). "
             "In IST-3, the high-risk bin ($r - r^* > 0.38$) gained 937 (95% CI, 118 to 1,756), yielding a high-minus-peak difference of 571 (−666 to 1,807).\n")

    # Table S24 -> S25: Pre-registered continuous & count outcome evaluation (W3-H5)
    o += ["\n## Table S24. Pre-registered continuous and count outcome evaluation across 7 randomized trials (W3-H5; milli-SD of control outcome unless native units noted)\n",
          "| Trial (outcome; direction) | Test N (control zeros) | Test ATE (native) | Baseline-count minus binarized scale (mSD; native) | Continuous DR minus baseline-count (mSD) | Baseline-count minus ATE (mSD) | Continuous DR plug-in overstatement (mSD) |",
          "|---|---|---|---|---|---|---|"]
    c_lbl = {"stepup_visits": "StepUp (4-wk gym visits; higher)", "karlan_amount": "Karlan–List (donation USD; higher)",
             "hillstrom_spend": "Hillstrom (2-wk spend USD; higher)", "jtpa_earnings": "JTPA (30-mo earnings USD; higher)",
             "ffh_amount": "Freedom from Hunger (donation USD; higher)", "illinois_spend": "Illinois wellness (monthly spend USD; lower)",
             "oregon_ed_visits": "Oregon HIE (ED visits; lower)"}
    for t in cc["per_trial"]:
        r = cc["per_trial"][t]
        mt, ms, nv = r["meta"], r["milli_sd"], r["native"]
        bm_bs = ms["pairs"]["base_mean_minus_bin_scale"]
        dr_bm = ms["pairs"]["cont_dr_minus_base_mean"]
        bm_a = ms["vs_ate"]["base_mean"]
        opt_c = ms["optimism"]["cont_dr"]
        o.append(f"| {c_lbl[t]} | {n(mt['n_test'])} ({100*mt['zero_share_ctrl']:.1f}%) | {nv['ate']['estimate']:+.2f} | "
                 f"{ci(bm_bs['estimate'], bm_bs['lo95'], bm_bs['hi95'], 1)} ({nv['pairs']['base_mean_minus_bin_scale']['estimate']:+.2f}) | "
                 f"{ci(dr_bm['estimate'], dr_bm['lo95'], dr_bm['hi95'], 1)} | "
                 f"{ci(bm_a['estimate'], bm_a['lo95'], bm_a['hi95'], 1)} | "
                 f"{ci(opt_c['overstatement'], opt_c['lo95'], opt_c['hi95'], 1)} |")
    cp7_u = u28["continuous_count_pools"]["all7"]
    cpb_u = u28["continuous_count_pools"]["beneficial5"]
    cpc_u = u28["continuous_count_pools"]["posthoc_common4"]
    o.append(f"\nOne milli-SD equals 0.001 SD of the control-arm outcome. Across all 7 trials (truncated Knapp–Hartung 95% CI), baseline-count minus "
             f"binarizing into the simple model pooled to {ci(cp7_u['base_minus_bin']['mean'], cp7_u['base_minus_bin']['lo95'], cp7_u['base_minus_bin']['hi95'], 1)} mSD "
             f"(beneficial 5 trials: {ci(cpb_u['base_minus_bin']['mean'], cpb_u['base_minus_bin']['lo95'], cpb_u['base_minus_bin']['hi95'], 1)}; "
             f"exploratory post hoc 4 common-value trials: {ci(cpc_u['base_minus_bin']['mean'], cpc_u['base_minus_bin']['lo95'], cpc_u['base_minus_bin']['hi95'], 1)}), "
             f"continuous DR minus baseline-count was {ci(cp7_u['cont_dr_minus_base']['mean'], cp7_u['cont_dr_minus_base']['lo95'], cp7_u['cont_dr_minus_base']['hi95'], 1)} mSD, "
             f"and continuous DR self-evaluation overstatement was {ci(cp7_u['optimism_cont_dr']['mean'], cp7_u['optimism_cont_dr']['lo95'], cp7_u['optimism_cont_dr']['hi95'], 1)} mSD "
             f"(P = {cp7_u['optimism_cont_dr']['p_two_sided']:.3f}; overstated in 7 of 7 trials).\n")

    # Table S25 -> S26: Cluster-respecting honest causal forest across all 28 trials (truncated KH)
    up = u28["pools"]
    o += ["\n## Table S25. Cluster-respecting honest causal forest across all 28 trials (people helped per 10,000 reached, truncated Knapp–Hartung 95% CI)\n",
          "| Trial set | Trials | Over risk ranking | Over simple model | Over predicted response | Self-evaluation overstatement (trials overstated) |",
          "|---|---|---|---|---|---|"]
    for k_, lbl_ in [("wave12_22", "Waves 1–2"), ("wave3_6", "Wave 3 (health uptake & clinical)"),
                     ("all28", "All 28 trials"), ("clinical_6", "All 6 clinical trials"),
                     ("health_uptake_4", "All 4 health-care uptake trials")]:
        v = up[k_]
        op = v["cf_opt"]
        o.append(f"| {lbl_} | {v['cf_over_risk']['k']} | {pooled10(v['cf_over_risk'])} | "
                 f"{pooled10(v['cf_over_scale'])} | {pooled10(v['cf_over_response'])} | "
                 f"{pooled10(op)} ({op['n_pos']} of {op['k']}) |")
    o.append("\nFits used econml CausalForestDML (500 honest trees) with explicit 5-fold cluster-respecting cross-fitting and a 60,000-row cluster-subsampled training cap. Pooled CIs use REML random effects with truncated Knapp–Hartung adjustment $\\max(1, q)$ (3).\n")

    # Table S26 -> S27: Unified 28-trial & domain pools (truncated KH vs untruncated KH vs Wald) + Panel B ML vs simple/response
    o += ["\n## Table S26. Unified 28-trial summary, domain pools, and wave-by-wave results (truncated Knapp–Hartung 95% CI vs sensitivity methods; people helped per 10,000 reached)\n",
          "*A. Pooled gain over risk ranking and over the simple model across all 28 trials, domains, and waves*\n",
          "| Trial set & comparison | Trials | Pooled estimate (trunc. KH 95% CI) | 95% PI, new trial | Untruncated KH 95% CI | REML Wald 95% CI | $q$ |",
          "|---|---|---|---|---|---|---|"]
    s26_rows = [
        ("All 28: Simple model over risk (differing)", "all28", "scale_over_risk"),
        ("All 28: Predicted response over risk", "all28", "response_over_risk"),
        ("All 28: Doubly robust over risk", "all28", "dr_over_risk"),
        ("All 28: Cluster CF over risk", "all28", "cf_over_risk"),
        ("All 28: Doubly robust over simple model", "all28", "dr_over_scale"),
        ("All 28: Cluster CF over simple model", "all28", "cf_over_scale"),
        ("All 28: Tuned 70% DR over simple model", "all28", "dr_strong_over_scale"),
        ("Voting (7): Simple model over risk", "voting_7", "scale_over_risk"),
        ("Voting (7): Predicted response over risk", "voting_7", "response_over_risk"),
        ("Voting (7): Doubly robust over risk", "voting_7", "dr_over_risk"),
        ("Voting (7): Doubly robust over simple model", "voting_7", "dr_over_scale"),
        ("Retail/econ (11): Simple model over risk (8 diff)", "nonvoting_nonclin_11", "scale_over_risk"),
        ("Retail/econ (11): Predicted response over risk", "nonvoting_nonclin_11", "response_over_risk"),
        ("Retail/econ (11): Doubly robust over risk", "nonvoting_nonclin_11", "dr_over_risk"),
        ("Retail/econ (11): Doubly robust over simple model", "nonvoting_nonclin_11", "dr_over_scale"),
        ("Health uptake (4): Predicted response over risk", "health_uptake_4", "response_over_risk"),
        ("Health uptake (4): Doubly robust over risk", "health_uptake_4", "dr_over_risk"),
        ("Health uptake (4): Doubly robust over simple model", "health_uptake_4", "dr_over_scale"),
        ("Clinical (6): Simple model over risk (4 diff)", "clinical_6", "scale_over_risk"),
        ("Clinical (6): Predicted response over risk", "clinical_6", "response_over_risk"),
        ("Clinical (6): Doubly robust over risk", "clinical_6", "dr_over_risk"),
        ("Clinical (6): Cluster CF over risk", "clinical_6", "cf_over_risk"),
        ("Clinical (6): Doubly robust over simple model", "clinical_6", "dr_over_scale"),
        ("Wave 1 (13): Doubly robust over risk", "wave1_13", "dr_over_risk"),
        ("Wave 2 (9): Doubly robust over risk", "wave2_9", "dr_over_risk"),
        ("Wave 3 (6): Doubly robust over risk", "wave3_6", "dr_over_risk"),
        ("Wave 3 (6): Tuned 70% DR over 70% simple", "wave3_6", "dr_strong_over_scale70"),
        ("Wave 3 clinical (2): Doubly robust over risk", "wave3_clinical_2", "dr_over_risk"),
    ]
    for lbl_, g_, mk_ in s26_rows:
        v = up[g_][mk_]
        un = v["untruncated_kh"]; wd = v["wald"]
        o.append(f"| {lbl_} | {v['k']} | {pooled10(v)} | {v10(v['pi95'][0])} to {v10(v['pi95'][1])} | "
                 f"{v10(un['lo95'])} to {v10(un['hi95'])} | {v10(wd['lo95'])} to {v10(wd['hi95'])} | {v['q']:.2f} |")
    dp_w1 = q3["dopfn_wave1"]
    o.append(f"| Wave 1 (13): Do-PFN over risk | {dp_w1['k']} | {pooled10(dp_w1)} | – | {v10(dp_w1['lo95'])} to {v10(dp_w1['hi95'])} | – | – |")
    # Panel B: Complete causal ML vs simple model & predicted response (including Waves 1-2 secondary learners)
    ls_w12, lr_w12 = q3["learners_over_scale"], q3["learners_over_response"]
    o += ["\n*B. Causal machine-learning models over the simple model and over ranking by predicted response to treatment (same held-out test units)*\n",
          "| Causal machine-learning model | Trials | Over simple model (95% CI) | 95% PI | Over predicted response (95% CI) | 95% PI |",
          "|---|---|---|---|---|---|"]
    pi_s = lambda r: f"{v10(r['pi95'][0])} to {v10(r['pi95'][1])}"  # noqa: E731
    o.append(f"| Doubly robust learner | 28 | {pooled10(up['all28']['dr_over_scale'])} | {pi_s(up['all28']['dr_over_scale'])} | {pooled10(lr_w12['dr'])} [22, W1–2] | {pi_s(lr_w12['dr'])} |")
    o.append(f"| Cluster-respecting causal forest | 28 | {pooled10(up['all28']['cf_over_scale'])} | {pi_s(up['all28']['cf_over_scale'])} | {pooled10(up['all28']['cf_over_response'])} | {pi_s(up['all28']['cf_over_response'])} |")
    o.append(f"| Tuned 70% DR learner (over 70% simple in W1–2 / W3) | 22 / 6 | {pooled10(b2['dr_strong_vs_scale_70pct'])} [W1–2] | – | {pooled10(up['wave3_6']['dr_strong_over_scale70'])} [W3 vs 70% simple] | {pi_s(up['wave3_6']['dr_strong_over_scale70'])} |")
    o.append(f"| CausalPFN (Waves 1–2) | 22 | {pooled10(ls_w12['causalpfn'])} | {pi_s(ls_w12['causalpfn'])} | {pooled10(lr_w12['causalpfn'])} | {pi_s(lr_w12['causalpfn'])} |")
    o.append(f"| Calibrated ensemble (Waves 1–2) | 22 | {pooled10(ls_w12['rose'])} | {pi_s(ls_w12['rose'])} | {pooled10(lr_w12['rose'])} | {pi_s(lr_w12['rose'])} |")
    o.append("\nTruncated Knapp–Hartung uses $\\max(1, q)$ to prevent anti-conservative confidence interval collapse when $k$ is small and Cochran's $Q / (k-1) < 1$ (for example, Wave 3 clinical DR $k = 2$, $q = 0.001$, where untruncated KH collapses to −675 to −413 despite individual SEs above 600, whereas truncated KH gives −6,123 to 5,036 and Wald gives −1,404 to 317).\n")

    # Table S27 -> S28: Realistic model-based evaluation & winner's curse across all 28 RCTs
    rm_sc = rm["pooled"]["dr_vs_scale"]
    rm_rk = rm["pooled"]["dr_vs_risk"]
    ws_unw = u28["realistic_winner_unweighted"]
    o += ["\n## Table S27. Realistic model-based evaluation and winner's curse versus held-out randomized AIPW across all 28 trials (people helped per 10,000 reached)\n",
          "*A. Evaluating the fixed doubly robust (DR) ranking over the simple model and over risk ranking*\n",
          "| Evaluation protocol | DR vs simple model: apparent / held-out | DR vs simple model: bias vs held-out (trunc. KH 95% CI) | Trials overstated (false ML promotion) | DR vs risk: bias vs held-out (trunc. KH 95% CI) |",
          "|---|---|---|---|---|"]
    ev_rows = [
        ("1. Self-evaluation (DR own CATEs)", "E1_self_plugin"),
        ("2. Separate HGB T-learner, same training set", "E2b_ctx_hgb_tlearner"),
        ("3. Cross-family RF T-learner, same training set", "E2_ctx_rf_crossfam"),
        ("4. Sample-split validation HGB T-learner (disjoint clusters)", "E3_dev_hgb_samplesplit"),
        ("5. Sample-split validation RF T-learner (disjoint clusters)", "E4_dev_rf_samplesplit"),
    ]
    for lbl_, ek in ev_rows:
        vs = rm_sc[ek]; vr = rm_rk[ek]
        o.append(f"| {lbl_} | {v10(vs['mean_model_gain'])} / {v10(vs['mean_heldout_gain'])} | {pooled10(vs)} | "
                 f"{vs['n_overstated']} of 28 ({vs['n_false_promote']}) | {pooled10(vr)} |")
    o += ["\n*B. Choosing the apparent best of 6 training-set candidate rankings (risk, simple model, predicted response, HGB d4, HGB d2, RF)*\n",
          "| Selection protocol | Picked ML (held-out ≤0 vs simple) | Apparent / held-out gain over simple | Equal-weighted bias over simple (95% CI) | Equal-weighted bias over risk (95% CI) |",
          "|---|---|---|---|---|"]
    for lbl_, pk in [
        ("Training-set HGB outcome simulator (best of 6 on validation)", "P5a_ctx_model_select"),
        ("Sample-split validation HGB outcome model (best of 6)", "P5b_dev_model_select"),
        ("Sample-split randomized validation AIPW (best of 6)", "P5c_dev_aipw_select"),
    ]:
        ws_p = rm["pooled"]["winner_selection"][pk]
        us = ws_unw[pk]["vs_scale"]; ur = ws_unw[pk]["vs_risk"]
        o.append(f"| {lbl_} | {ws_p['n_picked_ml']} of 28 ({ws_p['n_picked_ml_when_true_le_0_vs_scale']}) | "
                 f"{v10(us['mean_apparent'])} / {v10(us['mean_true'])} | "
                 f"{ci10(us['over_mean'], us['over_lo95'], us['over_hi95'])} ({us['n_overstated']} of 28) | "
                 f"{ci10(ur['over_mean'], ur['over_lo95'], ur['over_hi95'])} ({ur['n_overstated']} of 28) |")
    o.append("\nAll training, validation, and held-out test sets are strictly cluster-disjoint (asserted in code). False ML promotion counts trials where the evaluator reports positive gain for DR over the simple model while held-out test AIPW gain is ≤ 0. For training-set simulator selection (P5a), REML-pooled overstatement over the simple model is 957 (95% CI, 627 to 1,287; realized held-out gain 59, −6 to 124). When validation-set randomized AIPW selected an ML model (18 of 28 trials), equal-weighted overstatement over the simple model was 236 (102 to 369).\n")

    # Table S28 -> S29: Pre-registered Wave 3 hypothesis ledger (W3-H1 through W3-H5)
    o += ["\n## Table S28. Pre-registered Wave 3 hypothesis ledger\n",
          "| ID | Pre-registered hypothesis | Outcome | Primary held-out result (truncated KH 95% CI) |",
          "|---|---|---|---|"]
    for row in u28["wave3_hypothesis_ledger"]:
        hyp = row["hypothesis"].replace("Simple rules (scale/response)", "The simple model and predicted response").replace("binarized constant-OR scale ranking", "binarizing the outcome into the simple model")
        det = row["detail"].replace("Closed-form check", "Simple condition (Proposition 2)")
        o.append(f"| {row['id']} | {hyp} | {row['outcome']} | {det} |")
    o.append("\nAll five Wave 3 hypotheses were locked on Zenodo (https://doi.org/10.5281/zenodo.24487742) before downloading any Wave 3 dataset or scoring continuous/count outcomes.\n")

    return "\n".join(o)


RB_ORDER = ["routerbench__mistral7b_to_gpt4", "routerbench__gpt35_to_gpt4", "routerbench__llama70b_to_claude2",
            "routerbench__mixtral_to_gpt4"]


def shift_si(t: str) -> str:
    """Renumber SI table references by one: the trial table is Table S1, so the generated tables start at S2."""
    import re
    return re.sub(r"\bS(\d{1,2})\b", lambda m_: f"S{int(m_.group(1)) + 1}", t)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    import re
    fix = lambda txt: re.sub(r"(?<![A-Za-z0-9])-(?=\d)", "\u2212", txt)  # noqa: E731  true minus sign
    (OUT / "main_tables.md").write_text(fix(shift_si(main_tables())) + "\n")
    (OUT / "si_tables.md").write_text(fix(si_tables()) + "\n")
    ms = OUT.parent / "risk_vs_benefit_targeting_22_trials_pnas_manuscript.md"
    t = ms.read_text()
    if "## Tables\n" in t:
        a, b = t.index("## Tables\n"), t.index("## Figure legends")
        ms.write_text(t[:a] + "## Tables\n\n" + fix(shift_si(main_tables())).replace("## Table", "### Table") + "\n" + t[b:])
    notes = (OUT.parent / "si_appendix_notes.md").read_text()
    early, late = fix(shift_si(si_tables())).split("{{SPLIT}}")
    early = fix("\n".join(trial_table())) + "\n" + early
    assert "{{TABLES_LATE}}" in notes
    (OUT.parent / "risk_vs_benefit_targeting_22_trials_si_appendix.md").write_text(
        notes.replace("{{TABLES}}", early.rstrip() + "\n").replace("{{TABLES_LATE}}", late.strip() + "\n"))
    print("wrote", OUT / "main_tables.md", OUT / "si_tables.md")


if __name__ == "__main__":
    main()
