"""Figures for the paper, from results/ (reproduce.py and extend.py write it).

    python experiments/make_figures.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from reserve import make_case, solve  # noqa: E402

RES, FIG = ROOT / "results", ROOT / "figures"
INK, INK2, GRID = "#1f2328", "#59636e", "#e3e6ea"
COL = {"fixed": "#0072B2", "adaptive": "#009E73", "separate": "#E69F00", "gain": "#CC79A7", "cp": "#D55E00"}
NAME = {"fixed": "Choose now (best fixed plan)", "adaptive": "Choose after reconciliation",
        "separate": "Each check separately"}


def style():
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.edgecolor": "#9aa1a9",
                         "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
                         "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
                         "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True,
                         "axes.titleweight": "bold", "axes.titlesize": 10.5, "axes.titlelocation": "left",
                         "legend.frameon": False, "savefig.dpi": 160})


def save(fig, name):
    FIG.mkdir(exist_ok=True)
    fig.savefig(FIG / name, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def fig1_example():
    case = make_case(12)
    sol = solve(case)
    order = np.lexsort((np.arange(len(sol.plans)), -sol.covered))
    keep = order[sol.covered[order] > 0]
    J = sol.joint[keep].astype(float)
    A = sol.joint.any(axis=0)
    S = sol.ok.any(axis=0).all(axis=1)
    n = len(keep)
    fig, (ax, bx) = plt.subplots(2, 1, figsize=(10, 6.8), sharex=True,
                                 gridspec_kw={"height_ratios": [n, 9], "hspace": 0.06})
    cmap = matplotlib.colors.ListedColormap(["#f1f3f5", COL["fixed"], COL["adaptive"], COL["separate"]])
    ax.imshow(J, aspect="auto", cmap=cmap, vmin=-0.5, vmax=3.5, interpolation="nearest")
    summary = np.vstack([A * 2.0, S * 3.0])
    bx.imshow(summary, aspect="auto", cmap=cmap, vmin=-0.5, vmax=3.5, interpolation="nearest")
    for a in (ax, bx):
        a.grid(False)
    ax.set_yticks([0, n - 1])
    ax.set_yticklabels([f"best fixed plan: {sol.covered[keep[0]]} of 32", f"{n}th plan"], fontsize=9)
    ax.tick_params(axis="x", length=0)
    bx.set_yticks([0, 1])
    bx.set_yticklabels([f"choose after reconciliation: {sol.adaptive} of 32",
                        f"each check separately: {sol.separate} of 32"], fontsize=9, fontweight="bold")
    bx.set_xticks(range(32))
    bx.set_xticklabels(case.ids, rotation=90, fontsize=7.5, family="DejaVu Sans Mono")
    for x, lab in enumerate(bx.get_xticklabels()):
        if S[x] and not A[x]:
            lab.set_fontweight("bold")
            lab.set_color(INK)
            bx.add_patch(plt.Rectangle((x - 0.5, -0.5), 1, 2, fill=False, ec=INK, lw=1.2))
    bx.set_xlabel("possible channel history (one digit per bay, A to E; 1 = channels swapped)")
    fig.suptitle(f"The example at an 8% ceiling: {n} of 243 plans pass all three checks in at least one history",
                 x=0.125, ha="left", fontsize=11, fontweight="bold", y=0.995)
    fig.text(0.125, 0.952, f"Rows: those {n} plans, best first ({len(sol.plans) - n} plans pass in no history). "
             "Coloured: all three checks pass. Outlined: history 01000, where each check can pass\n"
             "but no single plan passes all three.", fontsize=8.5, color=INK2, va="top")
    fig.subplots_adjust(top=0.9)
    save(fig, "fig1_example.png")


def fig4_ceilings(ext):
    df = pd.read_csv(RES / "e4_ceilings.csv")
    m = df.groupby("ceiling_pct").mean(numeric_only=True)
    se = df.groupby("ceiling_pct")[["gain", "relax"]].std() / np.sqrt(df.seed.nunique())
    g = ext["e2_generator"]
    fig, (a, b) = plt.subplots(1, 2, figsize=(11, 4.2))
    for ax in (a, b):
        ax.axvspan(100 * g["pooled_rate_q25"], 100 * g["pooled_rate_q75"], color="#eef1f4", zorder=0)
        ax.axvline(100 * g["pooled_rate_median"], color=INK2, lw=1, ls=":")
        ax.axvline(8, color=INK, lw=0.9, ls="--")
    for k in ("fixed", "adaptive", "separate"):
        a.plot(m.index, m[k], color=COL[k], lw=2, label=NAME[k])
    a.set_ylim(0, 33)
    a.set_xlabel("miss-rate ceiling (%)")
    a.set_ylabel("histories covered, mean of 100 cases (of 32)")
    a.set_title("Coverage rises with the ceiling")
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    hand, labs = a.get_legend_handles_labels()
    hand += [Patch(color="#eef1f4"), Line2D([], [], color=INK2, lw=1, ls=":"), Line2D([], [], color=INK, lw=0.9, ls="--")]
    labs += ["middle half of the generator's pooled miss rates", "their median", "lab default, 8%"]
    fig.legend(hand, labs, loc="lower center", ncol=3, fontsize=8.5, bbox_to_anchor=(0.5, -0.08))
    for k, c, lab in (("gain", COL["gain"], "gain from waiting (after − now)"),
                      ("relax", COL["separate"], "overstatement by separate checks")):
        b.plot(m.index, m[k], color=c, lw=2, label=lab)
        b.fill_between(m.index, m[k] - 1.96 * se[k], m[k] + 1.96 * se[k], color=c, alpha=0.18, lw=0)
    b.set_xlabel("miss-rate ceiling (%)")
    b.set_ylabel("histories (of 32), mean with 95% band")
    b.set_title("Waiting is worth most near the data's own miss rate")
    b.legend(loc="upper right", fontsize=8.5)
    b.annotate(f"peak {ext['e4']['peak_gain']:.1f} at {ext['e4']['peak_ceiling']:g}%",
               (ext["e4"]["peak_ceiling"], ext["e4"]["peak_gain"]), xytext=(11.3, 13.5), fontsize=8.5,
               arrowprops=dict(arrowstyle="-", color=INK2, lw=0.8))
    fig.tight_layout()
    save(fig, "fig4_ceilings.png")


def fig2_weights(ext):
    df = pd.read_csv(RES / "e1_example_q.csv")
    fig, (a, b) = plt.subplots(1, 2, figsize=(11, 4.2), gridspec_kw={"width_ratios": [1.25, 1]})
    a.fill_between(df.q, df.best_fixed, df.adaptive, color=COL["gain"], alpha=0.16, lw=0,
                   label="value of waiting (EVPI)")
    a.plot(df.q, df.adaptive, color=COL["adaptive"], lw=2, label="choose after reconciliation")
    a.plot(df.q, df.best_fixed, color=COL["fixed"], lw=2, label="best fixed plan for this q")
    a.plot(df.q, df.count_plan, color=COL["fixed"], lw=1.6, ls="--", label="plan that covers most histories")
    sw = ext["e1_example"]["segments"][0]["q_to"]
    a.axvline(0.5, color=INK2, lw=0.8, ls=":")
    a.text(0.505, 0.02, "q = 0.5", fontsize=7.8, color=INK2)
    a.axvline(sw + 0.005, color=INK, lw=0.8)
    a.text(sw + 0.015, 0.93, "best plan\nchanges", fontsize=7.8, color=INK, va="top")
    a.set_xlim(0, 1)
    a.set_ylim(0, 1.02)
    a.set_xlabel("probability that each bay's channels were swapped (q)")
    a.set_ylabel("probability that all three checks pass")
    a.set_title("Counting gives each history equal weight")
    a.legend(loc="lower left", fontsize=8)
    st = pd.read_csv(RES / "e1_study_bayq.csv")
    st = st[st.fixed > 0]
    b.hist(100 * st.share_count_plan_optimal, bins=np.arange(0, 101, 5), color=COL["fixed"], alpha=0.85,
           edgecolor="white")
    e = ext["e1_example_bayq"]
    b.axvline(100 * e["share_count_plan_optimal"], color=INK, lw=1, ls="--")
    b.text(100 * e["share_count_plan_optimal"] + 1.5, b.get_ylim()[1] * 0.92, "example", fontsize=8, color=INK)
    b.set_xlabel("share of 2,000 bay-specific priors for which the\nmost-histories plan is optimal (%)")
    b.set_ylabel("study cases")
    b.set_title("Which plans remain optimal under new weights?")
    fig.tight_layout()
    save(fig, "fig2_weights.png")


def fig3_rule(ext):
    oc = pd.read_csv(RES / "e2_oc.csv")
    o = oc[oc.N == 105]
    fig, (a, b) = plt.subplots(1, 2, figsize=(11, 4.2))
    a.plot(100 * o.pi, o.point, color=COL["fixed"], lw=2, label="lab rule: observed rate ≤ 8%")
    a.plot(100 * o.pi, o.cp, color=COL["cp"], lw=2, label="95% upper confidence bound ≤ 8%")
    a.axvline(8, color=INK, lw=0.9, ls="--")
    r = ext["e2_oc"]["105"]
    a.annotate(f"a process at the limit\npasses {100 * r['pass_at_limit_point']:.0f}% of the time",
               (8, r["pass_at_limit_point"]), xytext=(10.6, 0.68), fontsize=8.5,
               arrowprops=dict(arrowstyle="-", color=INK2, lw=0.8))
    a.annotate(f"a 4% process passes\n{100 * r['pass_at_4_cp']:.0f}% of the time",
               (4, r["pass_at_4_cp"]), xytext=(0.6, 0.12), fontsize=8.5,
               arrowprops=dict(arrowstyle="-", color=INK2, lw=0.8))
    a.set_xlim(0, 20)
    a.set_ylim(0, 1.02)
    a.set_xlabel("true miss rate of the archived process (%)")
    a.set_ylabel("probability the check passes")
    a.set_title("One check with 105 pooled readings")
    a.legend(loc="upper right", fontsize=8.5)
    d = pd.read_csv(RES / "e2_study_rules.csv")
    m = d.groupby(["rule", "ceiling_pct"])[["fixed", "adaptive"]].mean()
    xs = sorted(d.ceiling_pct.unique())
    for rule, ls in (("point", "-"), ("cp", "--")):
        for k in ("fixed", "adaptive"):
            b.plot(xs, [m.loc[(rule, c), k] for c in xs], color=COL[k], ls=ls, lw=2, marker="o", ms=4,
                   label=f"{'choose now' if k == 'fixed' else 'choose later'}, "
                         f"{'observed rate' if rule == 'point' else 'confidence bound'}")
    b.set_xticks(xs)
    b.set_xlabel("miss-rate ceiling (%)")
    b.set_ylabel("histories covered, mean of 100 cases (of 32)")
    b.set_title("A rule with error control covers almost nothing at 8%")
    b.legend(loc="lower right", fontsize=8)
    b.set_ylim(-1, 33)
    fig.tight_layout()
    save(fig, "fig3_rule.png")


def fig5_design(ext):
    e3 = pd.read_csv(RES / "e3_similarity.csv")
    m = e3.groupby("share").mean(numeric_only=True)
    se = e3.groupby("share")["gain"].std() / 10
    e5 = pd.read_csv(RES / "e5_bays.csv")
    m5 = e5.groupby("G").mean(numeric_only=True)
    se5 = e5.groupby("G")["gain_share"].std() / 10
    fig, (a, b) = plt.subplots(1, 2, figsize=(11, 4.2))
    for k in ("fixed", "adaptive", "separate"):
        a.plot(100 * m.index, m[k], color=COL[k], lw=2, label=NAME[k])
    a.plot(100 * m.index, m.gain, color=COL["gain"], lw=2, label="gain from waiting")
    a.fill_between(100 * m.index, m.gain - 1.96 * se, m.gain + 1.96 * se, color=COL["gain"], alpha=0.18, lw=0)
    a.set_xlabel("probability a log depends on channel order (%)")
    a.set_ylabel("histories (of 32), mean of 100 cases")
    a.set_title("Waiting is worth little when a swap changes few logs")
    a.text(98, 7.2, "lab design", ha="right", fontsize=8, color=INK2)
    a.legend(loc="lower left", fontsize=8.2, bbox_to_anchor=(0, 0.17))
    a.set_ylim(0, 33)
    for k in ("fixed_share", "adaptive_share", "separate_share"):
        b.plot(m5.index, 100 * m5[k], color=COL[k.split("_")[0]], lw=2, marker="o", ms=4,
               label=NAME[k.split("_")[0]])
    b.plot(m5.index, 100 * m5.gain_share, color=COL["gain"], lw=2, marker="o", ms=4, label="gain from waiting")
    b.fill_between(m5.index, 100 * (m5.gain_share - 1.96 * se5), 100 * (m5.gain_share + 1.96 * se5),
                   color=COL["gain"], alpha=0.18, lw=0)
    b.set_xlabel("bays (3 shifts each; minimum readings 18 per bay)")
    b.set_ylabel("share of histories covered (%)")
    b.set_title("More bays: waiting matters more")
    b.set_ylim(0, 103)
    b.legend(loc="lower right", fontsize=8.2)
    fig.tight_layout()
    save(fig, "fig5_design.png")


def main():
    style()
    ext = json.loads((RES / "extensions.json").read_text(encoding="utf-8"))
    fig1_example()
    fig2_weights(ext)
    fig3_rule(ext)
    fig4_ceilings(ext)
    fig5_design(ext)
    print("figures written to", FIG)


if __name__ == "__main__":
    main()
