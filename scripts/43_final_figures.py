"""Build the four streamlined manuscript figures (one multi-panel figure per core contribution).

Reads canonical JSON results only:
  - results/final_results.json
  - results/theory_checks.json
  - results/ben_exploratory_analyses.json
  - results/ben_additional_exploratory.json
  - results/wave3_results.json
  - results/continuous_count_results.json
  - results/unified_28trial_truncated_kh.json
  - results/realistic_model_eval.json
  - results/scored_tierA_merged.json

Writes:
  - notebooks/system-three/paper/figures/figure1.png (.pdf)
  - notebooks/system-three/paper/figures/figure2.png (.pdf)
  - notebooks/system-three/paper/figures/figure3.png (.pdf)
  - notebooks/system-three/paper/figures/figure4.png (.pdf)

All binary-trial gains are in people helped per 10,000 reached (prompts improved per 10,000
routed for model routing); continuous/count outcomes are in milli-SDs of the control outcome.
Pooled CIs use REML random effects with truncated Knapp-Hartung adjustment max(1, q).
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
R = ROOT / "results"
OUT = ROOT.parents[1] / "notebooks" / "system-three" / "paper" / "figures"
OUT.mkdir(parents=True, exist_ok=True)

mpl.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans", "Helvetica", "Arial"],
    "axes.linewidth": 0.65,
    "xtick.major.width": 0.6,
    "ytick.major.width": 0.6,
    "xtick.labelsize": 6.4,
    "ytick.labelsize": 6.4,
    "axes.labelsize": 7.0,
    "axes.titlesize": 7.5,
    "legend.fontsize": 6.0,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "figure.dpi": 300,
    "savefig.dpi": 300,
})

# Colorblind-safe Okabe-Ito inspired editorial palette
INK = "#1B1E23"
MUTED = "#6B7280"
GRID = "#E5E7EB"
BG = "#FFFFFF"
BLUE = "#2563EB"
ORANGE = "#D95F02"
TEAL = "#0F766E"
PURPLE = "#6D28D9"
ROSE = "#BE123C"
SLATE = "#475569"

LABEL = {
    "gusto": "GUSTO-I", "ist": "IST-1", "synbiotic": "Synbiotic", "elaia2": "ELAIA-2",
    "voter": "Michigan mailer", "sf_email": "SF email", "karlan_list": "Karlan–List",
    "stepup": "StepUp", "hillstrom": "Hillstrom", "sixcity": "Six-city",
    "newhaven": "New Haven", "lenta": "Lenta", "x5": "X5",
    "w2_robocall2008": "Michigan robocall", "w2_sanmateo_email": "San Mateo email",
    "w2_wisconsin_recall": "Wisconsin letter", "w2_ffh_charity": "Freedom from Hunger",
    "w2_sa_loan": "SA loan offer", "w2_mooc_megastudy": "edX plan-making",
    "w2_jsa_florida": "JSA Florida", "w2_jtpa": "JTPA",
    "w2_turkey_overdraft": "Turkey overdraft",
    "w3_campos_vaccine": "Sweden vaccine", "w3_mtics_crc_fit": "Catalonia CRC FIT",
    "w3_mtics_crc_remind": "Catalonia CRC SMS", "w3_alsan_covid": "US COVID video",
    "w3_ist3": "IST-3", "w3_kat_aki": "KAT-AKI",
}


def style(ax, grid_axis="both"):
    ax.set_facecolor(BG)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color(MUTED)
    ax.spines["bottom"].set_color(MUTED)
    ax.tick_params(colors=INK, length=2.8, pad=2.5)
    if grid_axis:
        ax.grid(True, axis=grid_axis, color=GRID, linewidth=0.45, zorder=0)
        ax.set_axisbelow(True)


def save(fig, name: str):
    for ext in ("png", "pdf"):
        p = OUT / f"{name}.{ext}"
        fig.savefig(p, bbox_inches="tight", facecolor=BG, pad_inches=0.06)
    plt.close(fig)
    print(f"wrote {OUT / (name + '.png')}")


def fig1(fr, th, b1, w3):
    """Fig 1: Core Contribution 1 — When risk ranking misses benefit (3 horizontal panels)."""
    fig, (a, b, c) = plt.subplots(1, 3, figsize=(7.0, 2.75), gridspec_kw={"width_ratios": [1.0, 1.06, 1.06], "wspace": 0.50})
    fig.patch.set_facecolor(BG)

    # Panel A: Theoretical effect scales vs baseline risk
    r = np.linspace(0.01, 0.99, 400)
    u = np.log(r / (1.0 - r))
    sig = lambda z: 1.0 / (1.0 + np.exp(-z))  # noqa: E731
    for or_val, col, ls in ((0.80, BLUE, "-"), (0.60, TEAL, "-"), (0.40, PURPLE, "-")):
        cc = -np.log(or_val)
        eff = 10000.0 * (r - sig(u - cc))
        r_star = sig(cc / 2.0)
        e_star = 10000.0 * (r_star - sig(-cc / 2.0))
        a.plot(100 * r, eff, color=col, linewidth=1.35, linestyle=ls, label=f"OR = {or_val:.1f}")
        a.scatter([100 * r_star], [e_star], s=18, color=col, zorder=5)
    a.plot(100 * r, 10000.0 * 0.2 * r, color=ORANGE, linewidth=1.25, linestyle="--", label="RR = 0.8")
    a.plot(100 * r, np.full_like(r, 1000.0), color=SLATE, linewidth=1.05, linestyle=":", label="RD = 1,000")
    a.axvline(50.0, color=MUTED, linewidth=0.65, linestyle=(0, (3, 3)))
    a.set_xlim(0, 100); a.set_ylim(0, 3150)
    a.set_xlabel("Baseline risk of bad outcome (%)")
    a.set_ylabel("Absolute treatment effect\n(people helped per 10,000)")
    a.set_title("A. Effect scale shapes targeting", loc="left", color=INK)
    a.legend(frameon=False, fontsize=6.0, loc="upper left", ncol=2, columnspacing=0.6, handlelength=1.1, handletextpad=0.3, labelspacing=0.20)
    style(a)

    # Panel B: Simple condition (Proposition 2) across all 23 beneficial trials
    q2_pts = fr["Q2"]["points"]
    pts_b = []
    for t, tr in th["trials"].items():
        if t in q2_pts:
            chk = tr["umax_plus_uq"] - tr["c"]
            gap = 10.0 * q2_pts[t]["x"]
            dom = "clin" if t in ("gusto", "ist", "synbiotic", "elaia2") else ("vot" if t in ("voter", "sf_email", "sixcity", "newhaven", "w2_robocall2008", "w2_sanmateo_email", "w2_wisconsin_recall") else "other")
            pts_b.append((t, chk, gap, dom))
    for t in w3["beneficial_trials"]:
        ci = w3["per_trial"][t]["context"]
        dom = "clin" if t == "w3_ist3" else "health"
        pts_b.append((t, ci["check_val"], 10.0 * (ci["posted_gap"] or 0.0), dom))

    # Compute exact domain counts dynamically so legend always sums to 23
    from collections import Counter
    dom_cnt = Counter(dom for _, _, _, dom in pts_b)
    assert sum(dom_cnt.values()) == 23, f"Expected 23 beneficial trials, got {sum(dom_cnt.values())}"
    dom_style = {
        "vot": (BLUE, "o", f"Voting ({dom_cnt['vot']})"),
        "other": (SLATE, "s", f"Retail/ec. ({dom_cnt['other']})"),
        "health": (TEAL, "^", f"Uptake ({dom_cnt['health']})"),
        "clin": (ORANGE, "D", f"Clinical ({dom_cnt['clin']})"),
    }
    b.axvline(0.0, color=INK, linewidth=0.75, linestyle="--", zorder=2)
    b.axvspan(-5.8, 0.0, color="#F3F4F6", alpha=0.8, zorder=0)
    seen = set()
    for t, chk, gap, dom in pts_b:
        col, mk, lbl = dom_style[dom]
        b.scatter([chk], [gap], s=21, color=col, marker=mk, zorder=4, label=lbl if dom not in seen else None)
        seen.add(dom)
    b.text(-2.9, 685, "Same\n(5/5)", ha="center", va="top", fontsize=6.0, color=INK)
    b.text(8.8, 685, "Different\n(18/18)", ha="center", va="top", fontsize=6.0, color=INK)
    b.annotate("GUSTO-I", (-0.41, 0.0), xytext=(-3.1, 135), textcoords="data", ha="center", fontsize=6.0, color=INK,
               arrowprops=dict(arrowstyle="-", color=MUTED, lw=0.55))
    b.annotate("Hillstrom", (5.80, 563.5), xytext=(1.6, 515), textcoords="data", ha="center", fontsize=6.0, color=INK,
               arrowprops=dict(arrowstyle="-", color=MUTED, lw=0.55))
    b.annotate("IST-3", (6.36, 255.4), xytext=(9.6, 260), textcoords="data", ha="center", fontsize=6.0, color=INK,
               arrowprops=dict(arrowstyle="-", color=MUTED, lw=0.55))
    b.annotate("IST-1", (6.66, 140.6), xytext=(2.8, 225), textcoords="data", ha="center", fontsize=6.0, color=INK,
               arrowprops=dict(arrowstyle="-", color=MUTED, lw=0.55))
    b.set_xlim(-5.8, 12.2); b.set_ylim(-40, 920)
    b.set_xlabel(r"Simple condition ($u_{\max} + u_q - c$)")
    b.set_ylabel("Predicted difference, simple vs risk\n(people helped per 10,000)")
    b.set_title("B. Simple condition (23 trials)", loc="left", color=INK)
    b.legend(frameon=True, facecolor=BG, framealpha=0.97, edgecolor="none", fontsize=6.0, loc="upper center", ncol=2, columnspacing=0.45, handlelength=0.7, handletextpad=0.22, labelspacing=0.18)
    style(b)

    # Panel C: Held-out individual-level AIPW curve across r - r*
    bins = b1["individual_mechanism"]["binned_relative_to_peak"]
    order = ["< -0.35", "-0.35 to -0.15", "-0.15 to +0.05 (peak)", "+0.05 to +0.25", "+0.25 to +0.38", "> +0.38"]
    xs = np.array([bins[k]["mean_delta"] for k in order])
    obs = np.array([10.0 * bins[k]["mean"] for k in order])
    lo = np.array([10.0 * bins[k]["lo95"] for k in order])
    hi = np.array([10.0 * bins[k]["hi95"] for k in order])
    c.axvline(0.0, color=MUTED, linewidth=0.75, linestyle=(0, (4, 3)))
    c.axhline(0.0, color=MUTED, linewidth=0.6)
    c.plot(xs, [10.0 * bins[k]["or_mean"] for k in order], color=BLUE, linewidth=1.4, marker="o", markersize=3.0, label="Const. OR")
    c.plot(xs, [10.0 * bins[k]["rr_bad_mean"] for k in order], color=ORANGE, linewidth=1.25, linestyle="--", marker="^", markersize=3.0, label="Const. RR")
    c.plot(xs, [10.0 * bins[k]["rd_mean"] for k in order], color=TEAL, linewidth=1.05, linestyle=":", marker="s", markersize=2.6, label="Const. RD")
    c.errorbar(xs, obs, yerr=[obs - lo, hi - obs], fmt="o", color=INK, ecolor=INK, elinewidth=1.15, capsize=2.2, markersize=4.0, zorder=5, label="Held-out AIPW")
    c.set_xlim(-0.52, 0.54); c.set_ylim(-60, 1060)
    c.set_xlabel(r"Baseline risk minus peak ($r - r^*$)")
    c.set_ylabel("Held-out treatment effect\n(people helped per 10,000)")
    c.set_title("C. Observed treatment-effect curve", loc="left", color=INK)
    c.legend(frameon=False, fontsize=6.0, loc="upper right", handlelength=1.15, handletextpad=0.30, labelspacing=0.18)
    style(c)

    save(fig, "figure1")


def fig2(fr, b1, w3, u28):
    """Fig 2: Core Contribution 2 — Downturn above peak, scale MSE, forecast, and routing (2x2)."""
    fig = plt.figure(figsize=(7.0, 5.45))
    fig.patch.set_facecolor(BG)
    gs_outer = fig.add_gridspec(2, 1, height_ratios=[1.1, 1.0], hspace=0.40)
    gs_top = gs_outer[0].subgridspec(1, 2, width_ratios=[1.08, 1.0], wspace=0.68)
    gs_bot = gs_outer[1].subgridspec(1, 2, width_ratios=[1.0, 1.0], wspace=0.38)
    a = fig.add_subplot(gs_top[0]); b = fig.add_subplot(gs_top[1])
    c = fig.add_subplot(gs_bot[0]); d = fig.add_subplot(gs_bot[1])

    # Panel A: Within-trial downturn above peak (11 spanning trials + truncated-KH pools)
    dt = b1["individual_mechanism"]["downturn_per_trial"]
    w3_dt = w3["pooled"]["w3_h1_downturn_per_trial"]["w3_ist3"]
    dp = u28["downturn"]
    vot_t = sorted([t for t, v in dt.items() if v["domain"] == "voting"], key=lambda t: dt[t]["obs_high_minus_peak"])
    nv_t = sorted([t for t, v in dt.items() if v["domain"] != "voting"], key=lambda t: dt[t]["obs_high_minus_peak"])
    y_pos, yticks, ylabels = 0.0, [], []
    for grp_ts, col in ((vot_t, BLUE), (nv_t, ORANGE)):
        for t in grp_ts:
            v = dt[t]
            est, se = 10.0 * v["obs_high_minus_peak"], 10.0 * v["se_diff"]
            a.plot([est - 1.96 * se, est + 1.96 * se], [y_pos, y_pos], color=col, linewidth=1.0)
            a.scatter([est], [y_pos], s=16, color=col, zorder=3)
            a.scatter([10.0 * v["pred_or_high_minus_peak"]], [y_pos], s=13, facecolors="none", edgecolors=SLATE, marker="D", linewidth=0.8, zorder=4)
            yticks.append(y_pos); ylabels.append(LABEL[t]); y_pos -= 1.0
        y_pos -= 0.3
    est3, se3 = 10.0 * w3_dt["obs_high_minus_peak"], 10.0 * w3_dt["se_diff"]
    a.plot([est3 - 1.96 * se3, est3 + 1.96 * se3], [y_pos, y_pos], color=TEAL, linewidth=1.1)
    a.scatter([est3], [y_pos], s=22, color=TEAL, marker="^", zorder=3)
    a.scatter([10.0 * w3_dt["pred_or_diff"]], [y_pos], s=13, facecolors="none", edgecolors=SLATE, marker="D", linewidth=0.8, zorder=4)
    yticks.append(y_pos); ylabels.append("IST-3 (clinical)"); y_pos -= 1.3
    for key, lbl_p, col in (("voting_6", "Pooled voting (k=6)", BLUE),
                            ("nonvoting_all_5", "Pooled non-voting (k=5)", ORANGE),
                            ("all_spanning_11", "All spanning (k=11)", INK)):
        vp = dp[key]
        a.plot([10.0 * vp["lo95"], 10.0 * vp["hi95"]], [y_pos, y_pos], color=col, linewidth=1.6)
        a.scatter([10.0 * vp["mean"]], [y_pos], s=24, color=col, marker="D", zorder=4)
        yticks.append(y_pos); ylabels.append(lbl_p); y_pos -= 1.0
    a.axvline(0.0, color=MUTED, linewidth=0.75)
    a.set_yticks(yticks); a.set_yticklabels(ylabels, fontsize=6.0, color=INK)
    a.tick_params(axis="y", length=0)
    a.set_xlim(-1280, 1900)
    a.set_xlabel("High-risk minus peak-zone effect\n(people helped per 10,000, 95% CI)")
    a.set_title("A. Within-trial downturn above peak", loc="left", color=INK)
    h_a = [plt.Line2D([], [], marker="o", linestyle="", markersize=3.6, color=BLUE, label="Voting"),
           plt.Line2D([], [], marker="o", linestyle="", markersize=3.6, color=ORANGE, label="Non-voting"),
           plt.Line2D([], [], marker="^", linestyle="", markersize=4.0, color=TEAL, label="IST-3"),
           plt.Line2D([], [], marker="D", linestyle="", markersize=3.4, markerfacecolor="none", markeredgecolor=SLATE, color=SLATE, label="Const.-OR")]
    a.legend(handles=h_a, frameon=True, facecolor=BG, framealpha=0.92, edgecolor="none", fontsize=6.0, loc="upper right", labelspacing=0.20)
    style(a, grid_axis="x"); a.spines["left"].set_visible(False)

    # Panel B: Unbiased individual-level paired MSE comparisons (Table S19C as clean forest plot)
    msep = b1["individual_mechanism"]["paired_mse_pooled"]
    mse_rows = [
        ("OR vs RR (bad): all 19", "or_minus_rr_bad", "all19", BLUE),
        ("OR vs RR (bad): voting (7)", "or_minus_rr_bad", "voting", BLUE),
        ("OR vs RR (bad): non-voting (12)", "or_minus_rr_bad", "non_voting", SLATE),
        ("OR vs RD: all 19", "or_minus_rd", "all19", TEAL),
        ("OR vs RD: voting (7)", "or_minus_rd", "voting", TEAL),
        ("OR vs RD: non-voting (12)", "or_minus_rd", "non_voting", SLATE),
        ("OR vs RR (good): all 19", "or_minus_rr_good", "all19", PURPLE),
    ]
    yp_b = np.arange(len(mse_rows))[::-1].astype(float)
    b.axvline(0.0, color=MUTED, linewidth=0.75)
    for y_, (lbl_, mk, sk, col) in zip(yp_b, mse_rows):
        v = msep[mk][sk]
        b.plot([v["lo95"], v["hi95"]], [y_, y_], color=col, linewidth=1.4)
        b.scatter([v["mean"]], [y_], s=26, color=col, marker="D", zorder=4)
        tag = f"{v['n_first_model_better']}/{v['k']}"
        b.text(0.75, y_, tag, va="center", ha="left", fontsize=6.0, color=INK)
    b.text(0.75, len(mse_rows) - 0.35, "OR <\nMSE", va="bottom", ha="left", fontsize=6.0, color=MUTED)
    b.set_yticks(yp_b); b.set_yticklabels([r[0] for r in mse_rows], fontsize=6.0, color=INK)
    b.tick_params(axis="y", length=0)
    b.set_xlim(-2.35, 1.65); b.set_ylim(-0.6, len(mse_rows) + 0.35)
    b.set_xlabel(r"Paired MSE difference ($\times 10^{-4}$ prob.$^2$; $<0$ favors OR)")
    b.set_title("B. Effect-scale accuracy (individual MSE)", loc="left", color=INK)
    style(b, grid_axis="x"); b.spines["left"].set_visible(False)

    # Panel C: Registered trial-level forecast across 23 beneficial trials
    q2 = fr["Q2"]
    pts = q2["points"]
    x_arr = 10.0 * np.array([p["x"] for p in pts.values()])
    beta = np.array(q2["primary_fit"]["beta"], dtype=float).copy()
    vcov = np.array(q2["primary_fit"]["vcov"], dtype=float).copy()
    beta[0] *= 10.0; vcov[0, 0] *= 100.0; vcov[0, 1] *= 10.0; vcov[1, 0] *= 10.0
    grid = np.linspace(-35, x_arr.max() + 45, 100)
    G = np.column_stack([np.ones_like(grid), grid])
    se = np.sqrt(np.einsum("ij,jk,ik->i", G, vcov, G))
    crit = stats.t.ppf(0.975, q2["primary_fit"]["df"])
    c.fill_between(grid, G @ beta - crit * se, G @ beta + crit * se, color=MUTED, alpha=0.14, linewidth=0)
    c.plot(grid, G @ beta, color=INK, linewidth=1.35, label="W1–2 fit: 0.54 (0.12 to 0.95)")
    o_ = q2["informative_through_origin"]
    c.plot(grid, o_["slope"] * grid, color=INK, linewidth=1.0, linestyle=":", label=f"16 differing, origin: {o_['slope']:.2f}")
    c.plot(grid, grid, color=MUTED, linewidth=0.85, linestyle="--", label="Observed = predicted")
    for t, p in pts.items():
        col = ORANGE if t.startswith("w2_") else BLUE
        px, py, plo, phi = 10.0 * p["x"], 10.0 * p["y"], 10.0 * p["lo95"], 10.0 * p["hi95"]
        c.plot([px, px], [plo, phi], color=col, linewidth=0.8, alpha=0.78)
        c.scatter([px], [py], s=18, color=col, marker="s" if t.startswith("w2_") else "o", zorder=3)
        if t in ("voter", "sixcity", "hillstrom", "newhaven"):
            off = {"voter": (-28, -20), "sixcity": (-32, -13), "hillstrom": (-18, 9), "newhaven": (-54, 4)}[t]
            c.annotate(LABEL[t], (px, py), xytext=off, textcoords="offset points", fontsize=6.0, color=INK)
    for t in w3["beneficial_trials"]:
        ci = w3["per_trial"][t]["context"]
        sr = w3["per_trial"][t]["scored"]["pairs"]["scale_minus_risk"]
        px, py, plo, phi = 10.0 * (ci["posted_gap"] or 0.0), 10.0 * sr["estimate"], 10.0 * sr["lo95"], 10.0 * sr["hi95"]
        c.plot([px, px], [plo, phi], color=TEAL, linewidth=0.95, alpha=0.9)
        c.scatter([px], [py], s=24, color=TEAL, marker="^", zorder=4)
        if t == "w3_ist3":
            c.annotate("IST-3", (px, py), xytext=(-28, -2), textcoords="offset points", fontsize=6.0, color=TEAL)
    c.set_ylim(-2650, 1500)
    c.set_xlabel("Predicted difference, simple vs risk (per 10,000)")
    c.set_ylabel("Observed gain, simple model over risk\n(people helped per 10,000, 95% CI)")
    c.set_title("C. Trial-level forecast (23 trials)", loc="left", color=INK)
    c.legend(frameon=True, facecolor=BG, framealpha=0.93, edgecolor="none", fontsize=6.0, loc="lower right", handlelength=1.2, labelspacing=0.18)
    style(c)

    # Panel D: Model routing where constant OR does not hold
    rt = q2["routing"]
    r_lbl = {
        "routerbench__gpt35_to_gpt4": ("GPT-3.5 → GPT-4", (550, 1210)),
        "routerbench__mixtral_to_gpt4": ("Mixtral → GPT-4", (680, 620)),
        "routerbench__mistral7b_to_gpt4": ("Mistral-7B → GPT-4", (740, -900)),
        "routerbench__llama70b_to_claude2": ("Llama-70B → Claude 2", (660, -1650)),
    }
    d.axhline(0.0, color=MUTED, linewidth=0.65)
    d.plot([0, 1180], [0, 1180], color=MUTED, linewidth=0.85, linestyle="--")
    for k, (nm, pos) in r_lbl.items():
        v = rt[k]
        px = 10.0 * v["forecast"]
        sr = v["scale_minus_risk"]
        py, plo, phi = 10.0 * sr["estimate"], 10.0 * sr["lo95"], 10.0 * sr["hi95"]
        fl = v["flag"]
        d.plot([px, px], [plo, phi], color=INK, linewidth=1.15)
        d.scatter([px], [py], s=38, facecolors=INK if fl else BG, edgecolors=INK, linewidth=1.2, zorder=4)
        d.annotate(nm, (px, py), xytext=pos, textcoords="data", fontsize=6.0, color=INK,
                   ha="center", arrowprops=dict(arrowstyle="-", color=MUTED, lw=0.6))
    h_d = [plt.Line2D([], [], marker="o", linestyle="", markersize=4.5, markerfacecolor=INK, markeredgecolor=INK, label="Flagged"),
           plt.Line2D([], [], marker="o", linestyle="", markersize=4.5, markerfacecolor=BG, markeredgecolor=INK, label="Not flagged")]
    d.legend(handles=h_d, frameon=True, facecolor=BG, framealpha=0.92, edgecolor="none", fontsize=6.0, loc="lower left")
    d.set_xlim(-50, 1520); d.set_ylim(-3050, 1450)
    d.set_xlabel("Predicted difference, simple vs risk (per 10,000)")
    d.set_ylabel("Observed gain, simple model over risk\n(prompts per 10,000 routed, 95% CI)")
    d.set_title("D. Model routing (known unit effects)", loc="left", color=INK)
    style(d)

    save(fig, "figure2")


def fig3(fr, b1, b2, u28, ta):
    """Fig 3: Core Contribution 3 — Simple rules vs causal ML across 28 trials & conditions (2x2)."""
    fig = plt.figure(figsize=(7.0, 5.55))
    fig.patch.set_facecolor(BG)
    gs_outer = fig.add_gridspec(2, 1, height_ratios=[1.16, 1.0], hspace=0.40)
    gs_top = gs_outer[0].subgridspec(1, 2, width_ratios=[1.0, 1.05], wspace=0.80)
    gs_bot = gs_outer[1].subgridspec(1, 2, width_ratios=[1.0, 1.0], wspace=0.38)
    a = fig.add_subplot(gs_top[0]); b = fig.add_subplot(gs_top[1])
    c = fig.add_subplot(gs_bot[0]); d = fig.add_subplot(gs_bot[1])
    P = u28["pools"]

    # Panel A: Pooled gain over risk ranking across all 28 trials & by domain (truncated KH)
    rows_a = [
        ("All 28: Simple model (k=20)", P["all28"]["scale_over_risk"], BLUE, "D"),
        ("All 28: Predicted response", P["all28"]["response_over_risk"], TEAL, "D"),
        ("All 28: Doubly robust", P["all28"]["dr_over_risk"], ORANGE, "D"),
        ("All 28: Cluster CF", P["all28"]["cf_over_risk"], PURPLE, "D"),
        (None, None, None, None),
        ("Voting (7): Simple model", P["voting_7"]["scale_over_risk"], BLUE, "o"),
        ("Voting (7): DR", P["voting_7"]["dr_over_risk"], ORANGE, "o"),
        ("Retail/econ (11): Simple model", P["nonvoting_nonclin_11"]["scale_over_risk"], BLUE, "s"),
        ("Retail/econ (11): DR", P["nonvoting_nonclin_11"]["dr_over_risk"], ORANGE, "s"),
        ("Health uptake (4): DR", P["health_uptake_4"]["dr_over_risk"], TEAL, "^"),
        ("Clinical (6): Simple (k=4)", P["clinical_6"]["scale_over_risk"], BLUE, "v"),
        ("Clinical (6): DR", P["clinical_6"]["dr_over_risk"], ORANGE, "v"),
    ]
    a.axvline(0.0, color=MUTED, linewidth=0.75)
    y_pos, yticks, ylabels = 0.0, [], []
    for lbl_, v, col, mk in rows_a:
        if lbl_ is None:
            y_pos -= 0.45
            continue
        est, lo, hi = 10.0 * v["mean"], 10.0 * v["lo95"], 10.0 * v["hi95"]
        a.plot([max(-950, lo), min(950, hi)], [y_pos, y_pos], color=col, linewidth=1.35)
        a.scatter([est], [y_pos], s=24 if mk == "D" else 20, color=col, marker=mk, zorder=4)
        yticks.append(y_pos); ylabels.append(lbl_); y_pos -= 1.0
    a.set_yticks(yticks); a.set_yticklabels(ylabels, fontsize=6.0, color=INK)
    a.tick_params(axis="y", length=0)
    a.set_xlim(-980, 980)
    a.set_xlabel("Pooled gain over risk ranking\n(people helped per 10,000, trunc. KH 95% CI)")
    a.set_title("A. Gain over risk (all 28 & domains)", loc="left", color=INK)
    style(a, grid_axis="x"); a.spines["left"].set_visible(False)

    # Panel B: Causal ML minus simple model across estimators, budgets, domains, and LLM routing
    tb = b1["tight_budgets_pooled"]
    ls = fr["Q3"]["learners_over_scale"]
    rows_b = [
        ("DR over simple (all 28)", 10*P["all28"]["dr_over_scale"]["mean"], 10*P["all28"]["dr_over_scale"]["lo95"], 10*P["all28"]["dr_over_scale"]["hi95"], INK),
        ("Cluster CF over simple (28)", 10*P["all28"]["cf_over_scale"]["mean"], 10*P["all28"]["cf_over_scale"]["lo95"], 10*P["all28"]["cf_over_scale"]["hi95"], PURPLE),
        ("Tuned 70% DR (28)", 10*P["all28"]["dr_strong_over_scale"]["mean"], 10*P["all28"]["dr_strong_over_scale"]["lo95"], 10*P["all28"]["dr_strong_over_scale"]["hi95"], ORANGE),
        ("CausalPFN (22)", 10*ls["causalpfn"]["mean"], 10*ls["causalpfn"]["lo95"], 10*ls["causalpfn"]["hi95"], SLATE),
        ("Calibrated ens. (22)", 10*ls["rose"]["mean"], 10*ls["rose"]["lo95"], 10*ls["rose"]["hi95"], SLATE),
        (None, 0, 0, 0, None),
        ("DR − simple, 5% (22)", 10*tb["0.05"]["benefit_minus_scale"]["mean"], 10*tb["0.05"]["benefit_minus_scale"]["lo95"], 10*tb["0.05"]["benefit_minus_scale"]["hi95"], BLUE),
        ("DR − simple, 10% (22)", 10*fr["Q3"]["budgets"]["0.1"]["dr_over_scale"]["mean"], 10*fr["Q3"]["budgets"]["0.1"]["dr_over_scale"]["lo95"], 10*fr["Q3"]["budgets"]["0.1"]["dr_over_scale"]["hi95"], BLUE),
        ("DR − simple, 30% (22)", 10*fr["Q3"]["budgets"]["0.3"]["dr_over_scale"]["mean"], 10*fr["Q3"]["budgets"]["0.3"]["dr_over_scale"]["lo95"], 10*fr["Q3"]["budgets"]["0.3"]["dr_over_scale"]["hi95"], BLUE),
        (None, 0, 0, 0, None),
        ("DR − simple, clinical (6)", 10*P["clinical_6"]["dr_over_scale"]["mean"], 10*P["clinical_6"]["dr_over_scale"]["lo95"], 10*P["clinical_6"]["dr_over_scale"]["hi95"], TEAL),
        ("DR − simple, voting (7)", 10*P["voting_7"]["dr_over_scale"]["mean"], 10*P["voting_7"]["dr_over_scale"]["lo95"], 10*P["voting_7"]["dr_over_scale"]["hi95"], TEAL),
        (None, 0, 0, 0, None),
    ]
    rb_pairs = [
        ("Routing: GPT-3.5 → GPT-4", "routerbench__gpt35_to_gpt4"),
        ("Routing: Mistral → GPT-4", "routerbench__mistral7b_to_gpt4"),
        ("Routing: Llama → Claude 2*", "routerbench__llama70b_to_claude2"),
    ]
    for lbl_, rk in rb_pairs:
        c_ = next(x for x in ta["trials"][rk]["table"] if x["ranking"] == "benefit-minus-scale" and x["budget"] == 0.2)
        rows_b.append((lbl_, 10*c_["estimate"], 10*c_["lo95"], 10*c_["hi95"], ROSE))

    b.axvline(0.0, color=MUTED, linewidth=0.75)
    y_pos, yticks, ylabels = 0.0, [], []
    for lbl_, est, lo, hi, col in rows_b:
        if lbl_ is None:
            y_pos -= 0.4
            continue
        if est > 1800:
            b.annotate(f"+{int(round(est)):,}", (1660, y_pos), ha="right", va="center", fontsize=6.0, color=ROSE, fontweight="bold")
            b.scatter([1740], [y_pos], s=22, color=ROSE, marker=">", zorder=4)
        else:
            b.plot([max(-550, lo), min(1760, hi)], [y_pos, y_pos], color=col, linewidth=1.35)
            b.scatter([est], [y_pos], s=22, color=col, marker="D", zorder=4)
        yticks.append(y_pos); ylabels.append(lbl_); y_pos -= 1.0
    b.set_yticks(yticks); b.set_yticklabels(ylabels, fontsize=6.0, color=INK)
    b.tick_params(axis="y", length=0)
    b.set_xlim(-580, 1820)
    b.set_xlabel("Causal ML minus simple model\n(per 10,000 reached/routed, 95% CI)")
    b.set_title("B. ML vs simple model across conditions", loc="left", color=INK)
    style(b, grid_axis="x"); b.spines["left"].set_visible(False)

    # Panel C: Per-trial DR minus simple model vs training set sample size, with exact pointer arrows
    pm = u28["per_trial_meta"]
    c.axhline(0.0, color=MUTED, linewidth=0.75)
    for t, v in pm.items():
        nx = v["n_context"]
        yy = 10.0 * v["dr_minus_scale"]
        se_ = 10.0 * v["dr_minus_scale_se"]
        ate_abs = abs(10.0 * v["ate"])
        col = ROSE if ate_abs >= 200 else (BLUE if ate_abs >= 70 else SLATE)
        c.plot([nx, nx], [yy - 1.96 * se_, yy + 1.96 * se_], color=col, linewidth=0.75, alpha=0.55)
        c.scatter([nx], [yy], s=22, color=col, zorder=4)
    ann_c = {
        "x5": (45000, 960),
        "voter": (220000, 960),
        "lenta": (250000, -480),
        "w2_robocall2008": (85000, -1220),
    }
    for t, pos in ann_c.items():
        v = pm[t]
        c.annotate(LABEL[t], (v["n_context"], 10.0 * v["dr_minus_scale"]), xytext=pos, textcoords="data",
                   ha="center", fontsize=6.0, color=INK, arrowprops=dict(arrowstyle="-", color=MUTED, lw=0.6))
    c.set_xscale("log")
    c.set_xlim(900, 560000); c.set_ylim(-1480, 1480)
    c.set_xlabel("Training set sample size (log scale)")
    c.set_ylabel("DR minus simple model\n(people helped per 10,000, 95% CI)")
    c.set_title("C. ML gain vs sample size & ATE (28 trials)", loc="left", color=INK)
    h_c = [plt.Line2D([], [], marker="o", linestyle="", markersize=3.8, color=ROSE, label="|ATE| ≥ 200"),
           plt.Line2D([], [], marker="o", linestyle="", markersize=3.8, color=BLUE, label="70–199"),
           plt.Line2D([], [], marker="o", linestyle="", markersize=3.8, color=SLATE, label="< 70")]
    c.legend(handles=h_c, frameon=True, facecolor=BG, framealpha=0.92, edgecolor="none", fontsize=6.0, loc="lower left", title="Trial |ATE|/10k", title_fontsize=6.0)
    style(c)

    # Panel D: Training-size learning curves in the 4 trials with N > 200,000
    lc = b2["learning_curves_big4"]
    d.axhline(0.0, color=MUTED, linewidth=0.75)
    lc_specs = [
        ("voter", "Michigan mailer (769)", BLUE, "o", "-"),
        ("x5", "X5 retail (222)", TEAL, "s", "-"),
        ("lenta", "Lenta retail (48)", SLATE, "^", "--"),
        ("w2_robocall2008", "MI robocall (73)", ORANGE, "v", "-"),
    ]
    for t, lbl_, col, mk, ls in lc_specs:
        pts_lc = sorted([(v["n_ctx"], 10.0 * v["dr_minus_scale"]) for v in lc[t].values()], key=lambda kv: kv[0])
        d.plot([p[0] for p in pts_lc], [p[1] for p in pts_lc], color=col, marker=mk, linestyle=ls, linewidth=1.35, markersize=3.8, label=lbl_)
    d.set_xscale("log")
    d.set_xticks([5000, 15000, 50000, 100000, 350000])
    d.set_xticklabels(["5k", "15k", "50k", "100k", "350k"])
    d.set_xlabel("Training set sample size (log scale)")
    d.set_ylabel("DR minus simple model\n(people helped per 10,000)")
    d.set_title("D. Learning curves in 4 largest trials", loc="left", color=INK)
    d.legend(frameon=True, facecolor=BG, framealpha=0.93, edgecolor="none", fontsize=6.0, loc="lower left", handlelength=1.2, labelspacing=0.18, title="Trial (ATE/10k)", title_fontsize=6.0)
    style(d)

    save(fig, "figure3")


def fig4(rm, cc, u28):
    """Fig 4: Core Contribution 4 — Realistic model-based evaluation, winner's curse, & continuous outcomes."""
    fig = plt.figure(figsize=(7.0, 5.25))
    fig.patch.set_facecolor(BG)
    gs_outer = fig.add_gridspec(2, 1, height_ratios=[1.15, 1.0], hspace=0.45)
    a = fig.add_subplot(gs_outer[0])
    gs_bot = gs_outer[1].subgridspec(1, 2, width_ratios=[1.02, 1.0], wspace=0.76)
    b = fig.add_subplot(gs_bot[0])
    c = fig.add_subplot(gs_bot[1])

    # Panel A (full-width top): 5-level model-based evaluation hierarchy across all 28 RCTs (DR or winner over scale)
    rm_sc = rm["pooled"]["dr_vs_scale"]
    ws_unw = u28["realistic_winner_unweighted"]
    sc_opt = u28["pools"]["all28"]["scale_opt"]
    rows_a = [
        ("1. Scoring DR with own predictions (28/28)", 10*rm_sc["E1_self_plugin"]["mean_model_gain"], 10*rm_sc["E1_self_plugin"]["mean_heldout_gain"], 10*rm_sc["E1_self_plugin"]["mean"], 10*rm_sc["E1_self_plugin"]["lo95"], 10*rm_sc["E1_self_plugin"]["hi95"]),
        ("2. Training-set simulator, best of 6 (27/28)", 10*ws_unw["P5a_ctx_model_select"]["vs_scale"]["mean_apparent"], 10*ws_unw["P5a_ctx_model_select"]["vs_scale"]["mean_true"], 10*rm["pooled"]["winner_selection"]["P5a_ctx_model_select"]["vs_scale"]["overstatement"]["mean"], 10*rm["pooled"]["winner_selection"]["P5a_ctx_model_select"]["vs_scale"]["overstatement"]["lo95"], 10*rm["pooled"]["winner_selection"]["P5a_ctx_model_select"]["vs_scale"]["overstatement"]["hi95"]),
        ("3. Separate HGB model on training set (27/28)", 10*rm_sc["E2b_ctx_hgb_tlearner"]["mean_model_gain"], 10*rm_sc["E2b_ctx_hgb_tlearner"]["mean_heldout_gain"], 10*rm_sc["E2b_ctx_hgb_tlearner"]["mean"], 10*rm_sc["E2b_ctx_hgb_tlearner"]["lo95"], 10*rm_sc["E2b_ctx_hgb_tlearner"]["hi95"]),
        ("4. Cross-family RF on training set (19/28)", 10*rm_sc["E2_ctx_rf_crossfam"]["mean_model_gain"], 10*rm_sc["E2_ctx_rf_crossfam"]["mean_heldout_gain"], 10*rm_sc["E2_ctx_rf_crossfam"]["mean"], 10*rm_sc["E2_ctx_rf_crossfam"]["lo95"], 10*rm_sc["E2_ctx_rf_crossfam"]["hi95"]),
        ("5. Validation AIPW, best of 6 (16/28)", 10*ws_unw["P5c_dev_aipw_select"]["vs_scale"]["mean_apparent"], 10*ws_unw["P5c_dev_aipw_select"]["vs_scale"]["mean_true"], 10*ws_unw["P5c_dev_aipw_select"]["vs_scale"]["over_mean"], 10*ws_unw["P5c_dev_aipw_select"]["vs_scale"]["over_lo95"], 10*ws_unw["P5c_dev_aipw_select"]["vs_scale"]["over_hi95"]),
        ("6. Validation HGB model, fixed DR (11/28)", 10*rm_sc["E3_dev_hgb_samplesplit"]["mean_model_gain"], 10*rm_sc["E3_dev_hgb_samplesplit"]["mean_heldout_gain"], 10*rm_sc["E3_dev_hgb_samplesplit"]["mean"], 10*rm_sc["E3_dev_hgb_samplesplit"]["lo95"], 10*rm_sc["E3_dev_hgb_samplesplit"]["hi95"]),
        ("7. Validation RF model, fixed DR (9/28)", 10*rm_sc["E4_dev_rf_samplesplit"]["mean_model_gain"], 10*rm_sc["E4_dev_rf_samplesplit"]["mean_heldout_gain"], 10*rm_sc["E4_dev_rf_samplesplit"]["mean"], 10*rm_sc["E4_dev_rf_samplesplit"]["lo95"], 10*rm_sc["E4_dev_rf_samplesplit"]["hi95"]),
    ]
    yp_a = np.arange(len(rows_a))[::-1].astype(float)
    a.axvline(0.0, color=MUTED, linewidth=0.75)
    for y_, (lbl_, mod_, tru_, ov_, lo_, hi_) in zip(yp_a, rows_a):
        a.plot([tru_, mod_], [y_, y_], color=INK, linewidth=1.25, zorder=2)
        a.scatter([tru_], [y_], s=30, color=BLUE, marker="o", zorder=4, label="Held-out test AIPW" if y_ == yp_a[0] else None)
        a.scatter([mod_], [y_], s=32, color=ORANGE, marker="s", zorder=4, label="Apparent model / val. gain" if y_ == yp_a[0] else None)
        sign_s = "+" if ov_ >= 0 else "−"
        a.text(1620, y_, f"{sign_s}{abs(int(round(ov_))):,} ({int(round(lo_)):+,} to {int(round(hi_)):+,})", va="center", ha="left", fontsize=6.0, color=INK)
    a.text(1620, len(rows_a) - 0.30, "Bias vs held-out (95% CI)", va="bottom", ha="left", fontsize=6.0, color=MUTED, fontweight="bold")
    a.set_yticks(yp_a); a.set_yticklabels([r[0] for r in rows_a], fontsize=6.0, color=INK)
    a.tick_params(axis="y", length=0)
    a.set_xlim(-140, 2980); a.set_ylim(-0.6, len(rows_a) + 0.25)
    a.set_xlabel("Mean gain over simple model across 28 RCTs (people helped per 10,000 reached)")
    a.set_title("A. Model-based evaluation & validation selection vs held-out test AIPW (28 RCTs)", loc="left", color=INK)
    a.legend(frameon=True, facecolor=BG, framealpha=0.96, edgecolor="none", fontsize=6.0, loc="center left", bbox_to_anchor=(0.15, 0.28), ncol=1)
    style(a, grid_axis="x"); a.spines["left"].set_visible(False)

    # Panel B: Decision-level impact under validation-set model selection (6 candidate rules)
    prots = [
        ("Training-set\nsimulator", "P5a_ctx_model_select"),
        ("Validation\nHGB model", "P5b_dev_model_select"),
        ("Validation\nrand. AIPW", "P5c_dev_aipw_select"),
    ]
    x_b = np.arange(len(prots))
    w_bar = 0.34
    app_vals = [10.0 * ws_unw[p]["vs_scale"]["mean_apparent"] for _, p in prots]
    tru_vals = [10.0 * ws_unw[p]["vs_scale"]["mean_true"] for _, p in prots]
    ml_cnts = [rm["pooled"]["winner_selection"][p]["n_picked_ml"] for _, p in prots]
    false_cnts = [rm["pooled"]["winner_selection"][p]["n_picked_ml_when_true_le_0_vs_scale"] for _, p in prots]
    b.bar(x_b - w_bar / 2, app_vals, width=w_bar, color=ORANGE, alpha=0.88, label="Apparent gain over simple")
    b.bar(x_b + w_bar / 2, tru_vals, width=w_bar, color=BLUE, alpha=0.88, label="Held-out AIPW gain")
    for xi, av, tv, mc, fc in zip(x_b, app_vals, tru_vals, ml_cnts, false_cnts):
        b.text(xi - w_bar / 2, av + 32, f"+{int(round(av)):,}", ha="center", va="bottom", fontsize=6.0, color=ORANGE)
        b.text(xi + w_bar / 2, tv + 32, f"+{int(round(tv)):,}", ha="center", va="bottom", fontsize=6.0, color=BLUE)
        b.text(xi, -135, f"ML: {mc}/28\n(≤0: {fc})", ha="center", va="top", fontsize=6.0, color=SLATE)
    b.axhline(0.0, color=MUTED, linewidth=0.65)
    b.set_xticks(x_b); b.set_xticklabels([l for l, _ in prots], fontsize=6.0)
    b.set_ylim(-390, 1480)
    b.set_ylabel("Mean gain over simple model\n(people helped per 10,000)")
    b.set_title("B. Choosing best of 6 rules on validation", loc="left", color=INK)
    b.legend(frameon=True, facecolor=BG, framealpha=0.92, edgecolor="none", fontsize=6.0, loc="upper right")
    style(b, grid_axis="y")

    # Panel C: Pre-registered continuous & count outcomes across 7 trials (W3-H5)
    c_order = [
        ("ffh_amount", "FFH donations (85% zeros)"),
        ("illinois_spend", "Illinois med. spend (9%)"),
        ("stepup_visits", "StepUp gym visits (23%)"),
        ("jtpa_earnings", "JTPA earnings (12%)"),
        ("hillstrom_spend", "Hillstrom spend (99%)"),
        ("karlan_amount", "Karlan–List giving (98%)"),
        ("oregon_ed_visits", "Oregon ED visits (64%)"),
    ]
    yp_c = np.arange(len(c_order) + 1)[::-1].astype(float)
    c.axvline(0.0, color=MUTED, linewidth=0.75)
    for y_, (tk, lbl_) in zip(yp_c[:-1], c_order):
        r_ = cc["per_trial"][tk]["milli_sd"]["pairs"]["base_mean_minus_bin_scale"]
        zs = cc["per_trial"][tk]["meta"]["zero_share_ctrl"]
        col = TEAL if (zs < 0.90 and tk != "oregon_ed_visits") else SLATE
        c.plot([r_["lo95"], r_["hi95"]], [y_, y_], color=col, linewidth=1.15)
        c.scatter([r_["estimate"]], [y_], s=22, color=col, zorder=4)
    cp7 = u28["continuous_count_pools"]["all7"]["base_minus_bin"]
    c.plot([cp7["lo95"], cp7["hi95"]], [yp_c[-1], yp_c[-1]], color=INK, linewidth=1.6)
    c.scatter([cp7["mean"]], [yp_c[-1]], s=28, color=INK, marker="D", zorder=4)
    c.set_yticks(yp_c)
    c.set_yticklabels([l for _, l in c_order] + ["Pooled all 7 (null)"], fontsize=6.0, color=INK)
    c.tick_params(axis="y", length=0)
    c.set_xlim(-350, 1720)
    c.set_xlabel("Baseline-count minus binarized simple model\n(milli-SD of control outcome, 95% CI)")
    c.set_title("C. Continuous & count outcomes (7 trials)", loc="left", color=INK)
    style(c, grid_axis="x"); c.spines["left"].set_visible(False)

    save(fig, "figure4")


def main():
    fr = json.loads((R / "final_results.json").read_text())
    th = json.loads((R / "theory_checks.json").read_text())
    b1 = json.loads((R / "ben_exploratory_analyses.json").read_text())
    b2 = json.loads((R / "ben_additional_exploratory.json").read_text())
    w3 = json.loads((R / "wave3_results.json").read_text())
    cc = json.loads((R / "continuous_count_results.json").read_text())
    u28 = json.loads((R / "unified_28trial_truncated_kh.json").read_text())
    rm = json.loads((R / "realistic_model_eval.json").read_text())
    ta = json.loads((R / "scored_tierA_merged.json").read_text())

    fig1(fr, th, b1, w3)
    fig2(fr, b1, w3, u28)
    fig3(fr, b1, b2, u28, ta)
    fig4(rm, cc, u28)


if __name__ == "__main__":
    main()
