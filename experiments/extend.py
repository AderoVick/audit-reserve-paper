"""Extensions of the Audit Reserve study, all exact enumeration over plans and histories.

    python experiments/extend.py

E1  Weights on histories. Counting histories equals a uniform weighting. Swap probabilities q per bay
    change which plan is best and how much waiting is worth (the expected value of perfect information).
E2  The audit rule as a statistical test: its operating characteristic, a one-sided 95% Clopper-Pearson
    rule, what that rule does to coverage, and the readings a rule with stated error rates would need.
E3  How different the two channel orders are: a share s of logs whose counts change with the order.
E4  A fine grid of ceilings, set against the miss rate the generator produces.
E5  More or fewer bays.
E6  Criteria under ignorance: maximin and minimax regret on the example.
Writes results/extensions.json and the CSV files the figures read.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import beta, binom

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from reserve import Case, all_plans, channels, histories, history_weights, make_case, pooled, solve  # noqa: E402

RES = ROOT / "results"
SEEDS = [104729 * i for i in range(1, 101)]
LIMIT = 0.08
CONF = 0.95
T0 = time.time()


def log(msg: str) -> None:
    print(f"[{time.time() - T0:6.1f}s] {msg}", flush=True)


def ok_from(case: Case, tot: np.ndarray, rule: str = "point", bps: int = 800) -> np.ndarray:
    m, n = tot[..., 0], tot[..., 1]
    enough = n >= case.min_checks
    if rule == "point":
        return enough & (m * 10000 <= n * bps)
    mmax = cp_mmax(bps / 10000)
    return enough & (m <= mmax[n])


_CP = {}


def cp_mmax(limit: float, nmax: int = 400) -> np.ndarray:
    """Largest miss count whose one-sided 95% Clopper-Pearson upper bound is at most the limit (-1 if none)."""
    if limit not in _CP:
        out = np.full(nmax + 1, -1, dtype=np.int64)
        for n in range(1, nmax + 1):
            m = np.arange(0, n)
            ub = beta.ppf(CONF, m + 1, n - m)
            okm = m[ub <= limit]
            out[n] = okm.max() if okm.size else -1
        _CP[limit] = out
    return _CP[limit]


def summarise(sol) -> dict:
    return {"fixed": sol.fixed, "adaptive": sol.adaptive, "separate": sol.separate, "universal": sol.universal}


# ------------------------------------------------------------------------------------------------ E1 weights
def e1(out: dict) -> None:
    log("E1 weights on histories")
    case = make_case(12)
    sol = solve(case)
    J = sol.joint.astype(float)                                   # (P, H)
    A = sol.joint.any(axis=0).astype(float)                       # (H,)
    qs = np.round(np.linspace(0.01, 0.99, 99), 2)
    W = np.stack([history_weights(case.ids, q) for q in qs], axis=1)      # (H, Q)
    pp = J @ W                                                    # (P, Q)
    best_idx = pp.argmax(axis=0)
    count_best = int(np.flatnonzero((sol.plans == sol.best).all(axis=1))[0])
    rows = []
    for k, q in enumerate(qs):
        rows.append({"q": q, "best_fixed": pp[best_idx[k], k], "count_plan": pp[count_best, k],
                     "adaptive": A @ W[:, k], "separate": sol.ok.any(axis=0).all(axis=1).astype(float) @ W[:, k],
                     "best_plan": "".join(map(str, sol.plans[best_idx[k]]))})
    df = pd.DataFrame(rows)
    df["evpi"] = df["adaptive"] - df["best_fixed"]
    df.to_csv(RES / "e1_example_q.csv", index=False, lineterminator="\n", float_format="%.6g")
    # segments of q over which one plan is optimal
    seg, start = [], 0
    for k in range(1, len(qs) + 1):
        if k == len(qs) or df.best_plan[k] != df.best_plan[start]:
            seg.append({"plan": df.best_plan[start], "q_from": float(qs[start]), "q_to": float(qs[k - 1])})
            start = k
    half = df[df.q == 0.5].iloc[0]
    out["e1_example"] = {
        "segments": seg, "n_optimal_plans": len({s["plan"] for s in seg}),
        "at_half": {"best_fixed": half.best_fixed, "adaptive": half.adaptive, "evpi": half.evpi},
        "evpi_max": float(df.evpi.max()), "evpi_max_q": float(df.q[df.evpi.idxmax()]),
        "evpi_min": float(df.evpi.min()), "evpi_min_q": float(df.q[df.evpi.idxmin()]),
        "count_plan_loss_max": float((df.best_fixed - df.count_plan).max()),
        "count_plan_loss_max_q": float(df.q[(df.best_fixed - df.count_plan).idxmax()]),
    }
    opt = df.q[np.isclose(df.best_fixed, df.count_plan, atol=1e-12)]
    out["e1_example"]["count_plan_optimal_q"] = [float(opt.min()), float(opt.max())] if len(opt) else None

    # bay-specific swap probabilities, example and the 100 study cases
    rng = np.random.default_rng(20261226)
    Qv = rng.uniform(0.05, 0.95, size=(2000, 5))
    def robust(case_: Case, sol_) -> dict:
        Jc = sol_.joint.astype(float)
        Wv = np.stack([history_weights(case_.ids, q) for q in Qv], axis=1)     # (H, 2000)
        pv = Jc @ Wv
        cb = int(np.flatnonzero((sol_.plans == sol_.best).all(axis=1))[0])
        best = pv.max(axis=0)
        loss = best - pv[cb]
        evpi = sol_.joint.any(axis=0).astype(float) @ Wv - best
        return {"share_count_plan_optimal": float(np.mean(loss < 1e-12)), "mean_loss": float(loss.mean()),
                "p95_loss": float(np.quantile(loss, 0.95)), "max_loss": float(loss.max()),
                "mean_evpi": float(evpi.mean()), "min_evpi": float(evpi.min()), "max_evpi": float(evpi.max()),
                "n_plans_ever_optimal": int(len(np.unique(pv.argmax(axis=0))))}
    out["e1_example_bayq"] = robust(case, sol)
    rows = []
    for seed in SEEDS:
        c = make_case(seed)
        s = solve(c)
        r = robust(c, s)
        r.update({"seed": seed, "fixed": s.fixed, "adaptive": s.adaptive, "ties": s.ties})
        rows.append(r)
    st = pd.DataFrame(rows)
    st.to_csv(RES / "e1_study_bayq.csv", index=False, lineterminator="\n", float_format="%.6g")
    ok = st[st.fixed > 0]
    out["e1_study_bayq"] = {
        "cases": int(len(st)), "cases_with_fixed_gt0": int(len(ok)),
        "median_share_count_plan_optimal": float(ok.share_count_plan_optimal.median()),
        "cases_count_plan_always_optimal": int((ok.share_count_plan_optimal == 1).sum()),
        "mean_of_mean_loss": float(ok.mean_loss.mean()), "max_loss": float(ok.max_loss.max()),
        "mean_of_mean_evpi": float(st.mean_evpi.mean()),
        "cases_with_ties": int((st.ties > 1).sum()),
    }


# ------------------------------------------------------------------------------------------------ E2 the rule as a test
def e2(out: dict) -> None:
    log("E2 the audit rule as a statistical test")
    pis = np.round(np.arange(0, 0.2001, 0.0025), 4)
    oc = []
    for N in (90, 105, 130):
        k_point = N * 800 // 10000
        k_cp = int(cp_mmax(LIMIT)[N])
        for p in pis:
            oc.append({"N": N, "pi": p, "point": binom.cdf(k_point, N, p), "cp": binom.cdf(k_cp, N, p) if k_cp >= 0 else 0.0})
    oc = pd.DataFrame(oc)
    oc.to_csv(RES / "e2_oc.csv", index=False, lineterminator="\n", float_format="%.6g")
    g = lambda N, p, col: float(oc[(oc.N == N) & np.isclose(oc.pi, p)][col].iloc[0])
    mm = cp_mmax(LIMIT)
    out["e2_oc"] = {N: {"k_point": N * 800 // 10000, "k_cp": int(mm[N]),
                        "pass_at_limit_point": g(N, 0.08, "point"), "pass_at_10_point": g(N, 0.10, "point"),
                        "pass_at_12_point": g(N, 0.12, "point"), "pass_at_4_point": g(N, 0.04, "point"),
                        "pass_at_limit_cp": g(N, 0.08, "cp"), "pass_at_4_cp": g(N, 0.04, "cp"),
                        "pass_at_2_cp": g(N, 0.02, "cp")} for N in (90, 105, 130)}
    # readings needed so that a process at the limit passes at most 5% of the time and a better one passes often
    need = {}
    for p1 in (0.02, 0.04, 0.06):
        for power in (0.8, 0.95):
            for N in range(10, 5001):
                k = np.arange(0, N + 1)
                fine = k[binom.cdf(k, N, LIMIT) <= 0.05]
                if fine.size and binom.cdf(fine.max(), N, p1) >= power:
                    need[f"p{int(p1 * 100)}_power{int(power * 100)}"] = N
                    break
    out["e2_sample_size"] = need
    # coverage under the confidence-bound rule: example and study, ceilings 5-12%
    case = make_case(12)
    plans = all_plans(5, 3)
    tot = pooled(case, plans)
    out["e2_example_cp"] = {c: summarise(solve(case, ok_from(case, tot, "cp", c * 100))) for c in range(5, 13)}
    rows = []
    for seed in SEEDS:
        c = make_case(seed)
        t = pooled(c, plans)
        for ce in (8, 10, 12, 15, 20):
            for rule in ("point", "cp"):
                s = solve(c, ok_from(c, t, rule, ce * 100))
                rows.append({"seed": seed, "ceiling_pct": ce, "rule": rule, **summarise(s)})
    df = pd.DataFrame(rows)
    df.to_csv(RES / "e2_study_rules.csv", index=False, lineterminator="\n")
    m = df.groupby(["rule", "ceiling_pct"])[["fixed", "adaptive", "separate"]].mean()
    out["e2_study_rules"] = {f"{r}_{c}": m.loc[(r, c)].round(4).to_dict() for r, c in m.index}
    # pooled rates the generator produces: every plan, history and check of the 100 cases
    rates = []
    for seed in SEEDS[:100]:
        t = pooled(make_case(seed), plans)
        rates.append((t[..., 0] / t[..., 1]).ravel())
    rates = np.concatenate(rates)
    n_all = np.concatenate([pooled(make_case(s), plans)[..., 1].ravel() for s in SEEDS])
    out["e2_generator"] = {"pooled_rate_mean": float(rates.mean()), "pooled_rate_q25": float(np.quantile(rates, .25)),
                           "pooled_rate_median": float(np.median(rates)), "pooled_rate_q75": float(np.quantile(rates, .75)),
                           "pooled_rate_sd": float(rates.std()), "pooled_n_mean": float(n_all.mean()),
                           "pooled_n_min": int(n_all.min()), "pooled_n_max": int(n_all.max()),
                           "share_n_below_90": float(np.mean(n_all < 90))}


# ------------------------------------------------------------------------------------------------ E3 similarity
def e3(out: dict) -> None:
    log("E3 how different the two channel orders are")
    shares = np.round(np.arange(0, 1.0001, 0.1), 1)
    plans = all_plans(5, 3)
    rows = []
    for i, seed in enumerate(SEEDS):
        ch0 = channels(seed)
        u = np.random.default_rng(1000 + i).uniform(size=(5, 3))            # one uniform per log: nested sets
        for s in shares:
            ch = ch0.copy()
            same = u >= s                                                   # these logs do not depend on the order
            ch[:, 1][same] = ch[:, 0][same]
            ids, counts = histories(ch)
            c = make_case(seed)
            c = Case(c.groups, c.choices, c.scopes, c.limit_bps, c.min_checks, ids, counts)
            sol = solve(c, ok_from(c, pooled(c, plans)))
            rows.append({"seed": seed, "share": s, **summarise(sol)})
    df = pd.DataFrame(rows)
    df["gain"] = df.adaptive - df.fixed
    df.to_csv(RES / "e3_similarity.csv", index=False, lineterminator="\n")
    m = df.groupby("share")[["fixed", "adaptive", "separate", "gain"]].agg(["mean", "std"])
    out["e3"] = {f"{s:.1f}": {k: float(m.loc[s, (k, "mean")]) for k in ("fixed", "adaptive", "separate", "gain")}
                 | {"gain_se": float(m.loc[s, ("gain", "std")] / 10)} for s in shares}


# ------------------------------------------------------------------------------------------------ E4 fine ceilings
def e4(out: dict) -> None:
    log("E4 a fine grid of ceilings")
    bps = list(range(300, 1501, 25))
    plans = all_plans(5, 3)
    rows = []
    for seed in SEEDS:
        c = make_case(seed)
        t = pooled(c, plans)
        for b in bps:
            s = solve(c, ok_from(c, t, "point", b))
            rows.append({"seed": seed, "ceiling_pct": b / 100, **summarise(s)})
    df = pd.DataFrame(rows)
    df["gain"] = df.adaptive - df.fixed
    df["relax"] = df.separate - df.adaptive
    df.to_csv(RES / "e4_ceilings.csv", index=False, lineterminator="\n")
    m = df.groupby("ceiling_pct")[["fixed", "adaptive", "separate", "gain", "relax"]].mean()
    se = df.groupby("ceiling_pct")["gain"].std() / 10
    peak = float(m.gain.idxmax())
    out["e4"] = {"peak_ceiling": peak, "peak_gain": float(m.gain.max()), "peak_gain_se": float(se[peak]),
                 "relax_peak_ceiling": float(m.relax.idxmax()), "relax_peak": float(m.relax.max()),
                 "half_adaptive_ceiling": float(m.index[np.argmax(m.adaptive.values >= 16)]),
                 "half_fixed_ceiling": float(m.index[np.argmax(m.fixed.values >= 16)])}


# ------------------------------------------------------------------------------------------------ E5 bays
def e5(out: dict) -> None:
    log("E5 more or fewer bays")
    rows = []
    for G in (3, 4, 5, 6, 7, 8):
        plans = all_plans(G, 3)
        t0 = time.time()
        for i, seed in enumerate(SEEDS):
            ch = channels(seed, n_groups=G)
            ids, counts = histories(ch)
            c = make_case(seed)
            c = Case([f"Bay {g}" for g in range(G)], [["Dawn", "Noon", "Dusk"]] * G, c.scopes, c.limit_bps,
                     np.full(3, 18 * G, dtype=np.int64), ids, counts)
            sol = solve(c, ok_from(c, pooled(c, plans)))
            rows.append({"G": G, "seed": seed, "H": c.H, "P": len(plans), **summarise(sol)})
        log(f"   G={G}: {len(plans)} plans x {2 ** G} histories, {time.time() - t0:.1f}s for 100 cases")
    df = pd.DataFrame(rows)
    for k in ("fixed", "adaptive", "separate"):
        df[k + "_share"] = df[k] / df.H
    df["gain_share"] = df.adaptive_share - df.fixed_share
    df.to_csv(RES / "e5_bays.csv", index=False, lineterminator="\n")
    m = df.groupby("G")[["fixed_share", "adaptive_share", "separate_share", "gain_share"]].mean()
    se = df.groupby("G")["gain_share"].std() / 10
    out["e5"] = {int(G): {**{k: float(v) for k, v in m.loc[G].items()}, "gain_share_se": float(se[G])} for G in m.index}


# ------------------------------------------------------------------------------------------------ E6 ignorance criteria
def e6(out: dict) -> None:
    log("E6 criteria under ignorance")
    case = make_case(12)
    sol = solve(case)
    A = sol.joint.any(axis=0)
    regret = A[None, :].astype(int) - sol.joint.astype(int)              # (P, H): 1 where waiting would have passed
    out["e6"] = {"maximin_best": int(sol.joint.min(axis=1).max()),        # 0: every plan fails some history
                 "plans_with_max_regret_below_1": int((regret.max(axis=1) < 1).sum()),
                 "histories_no_plan": int((~A).sum()),
                 "plans_covering_zero": int((sol.covered == 0).sum()),
                 "coverage_distribution": {int(k): int(v) for k, v in
                                           zip(*np.unique(sol.covered, return_counts=True))}}


def main() -> None:
    """Run every extension, or only those named on the command line (e.g. ``e2 e4``), keeping the others' results."""
    RES.mkdir(exist_ok=True)
    parts = {f.__name__: f for f in (e1, e2, e3, e4, e5, e6)}
    chosen = sys.argv[1:] or list(parts)
    path = RES / "extensions.json"
    out = json.loads(path.read_text(encoding="utf-8")) if sys.argv[1:] and path.exists() else {}
    for name in chosen:
        parts[name](out)
    if not sys.argv[1:]:
        out["seconds"] = round(time.time() - T0, 1)
    (RES / "extensions.json").write_text(json.dumps(out, indent=2, default=float) + "\n", encoding="utf-8",
                                         newline="\n")
    log("done")


if __name__ == "__main__":
    main()
