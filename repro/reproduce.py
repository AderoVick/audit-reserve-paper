"""Reproduce every published number of the Audit Reserve lab with the independent Python implementation.

    python repro/reproduce.py

Checks, against fingerprints taken from the live lab and the repository on 26 December 2026:
  * the example case (seed 12) draw for draw (SHA-256 of its scenarios, serialised as JavaScript does);
  * the headline result at an 8% ceiling: 9 / 23 / 24 histories, the unique best plan, the 01000 conflict;
  * the README's counterexample table;
  * results/replicates.csv byte for byte (800 runs) and results/sensitivity.csv byte for byte.
Writes results/reproduction.json and results/replicates.csv, results/sensitivity.csv (identical copies).
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from reserve import all_plans, make_case, pooled, scope_pass, solve  # noqa: E402

PUBLISHED = {
    "scenarios_sha256": "cd36deef32b44d734f7e5dc090c33b4a62a5f998f7d0c488bb8b50f2e5d4d521",
    "replicates_sha256": "6e04a5078fb4c76dd76b2e3ada39327d349d150a4be778fe4f12796d45d9b672",
    "sensitivity_sha256": "00fd1b2e0738f1013239c5a183b7aacc54e8f233e067e8be66bdee8514553209",
    "fixed": 9, "adaptive": 23, "separate": 24, "best": [0, 1, 2, 2, 0], "ties": 1,
    "classes": {"pass": 9, "alternate": 14, "conflict": 1, "unreachable": 8},
}
# README table for history 01000: plan (shifts in bay order) -> misses/readings for each check
COUNTEREXAMPLE = {(0, 0, 0, 0, 0): ["7/108", "17/87", "12/111"],
                  (0, 1, 2, 1, 0): ["7/100", "7/92", "9/110"],
                  (0, 0, 2, 1, 0): ["6/99", "11/90", "9/114"]}
STUDY_SEEDS = [104729 * i for i in range(1, 101)]
CEILINGS = list(range(5, 13))


def sha(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def js_number(x: float) -> str:
    """Format a number the way JavaScript's String(x) does for the values in these tables."""
    if float(x).is_integer():
        return str(int(x))
    return repr(float(x))


def classify(sol, plan_index: int) -> dict:
    joint = sol.joint[plan_index]
    any_plan = sol.joint.any(axis=0)
    per_scope = sol.ok.any(axis=0).all(axis=1)
    cls = np.where(joint, "pass", np.where(any_plan, "alternate", np.where(per_scope, "conflict", "unreachable")))
    return {k: int((cls == k).sum()) for k in ("pass", "alternate", "conflict", "unreachable")}


def main() -> None:
    out = {}
    case = make_case(12)
    scen = [{"id": i, "counts": case.counts[k].tolist()} for k, i in enumerate(case.ids)]
    out["scenarios_sha256"] = sha(json.dumps(scen, separators=(",", ":")))
    sol = solve(case)
    out.update({"fixed": sol.fixed, "adaptive": sol.adaptive, "separate": sol.separate,
                "universal": sol.universal, "best": sol.best.tolist(), "ties": sol.ties,
                "plans": int(len(sol.plans)), "histories": case.H})
    best_index = int(np.flatnonzero((sol.plans == sol.best).all(axis=1))[0])
    out["classes"] = classify(sol, best_index)
    h = case.ids.index("01000")
    tot = pooled(case, sol.plans)
    ce = {}
    for plan, cells in COUNTEREXAMPLE.items():
        p = int(np.flatnonzero((sol.plans == np.array(plan)).all(axis=1))[0])
        ce["".join(map(str, plan))] = [f"{tot[p, h, s, 0]}/{tot[p, h, s, 1]}" for s in range(3)]
    out["counterexample"] = ce
    out["conflict_01000"] = bool(sol.ok[:, h].any(axis=0).all() and not sol.joint[:, h].any())

    # the 100-case study, byte for byte
    rows = []
    for seed in STUDY_SEEDS:
        base = make_case(seed)
        plans = all_plans(5, 3)
        tot = pooled(base, plans)
        for c in CEILINGS:
            s = solve(base.with_limit(c * 100), scope_pass(base.with_limit(c * 100), plans, tot))
            rows.append([seed, c, s.fixed, s.adaptive, s.separate, s.universal, s.adaptive - s.fixed,
                         s.separate - s.adaptive])
    head = "seed,ceiling_pct,fixed,adaptive,separate,universal,adaptive_minus_fixed,separate_minus_adaptive"
    rep_text = "\n".join([head] + [",".join(map(str, r)) for r in rows] + [""])
    out["replicates_sha256"] = sha(rep_text)
    R = np.array(rows)
    summ = []
    for c in CEILINGS:
        x = R[R[:, 1] == c]
        gaps = np.sort(x[:, 6])
        means = [x[:, j].sum() / 100 for j in (2, 3, 4, 5, 6, 7)]
        summ.append([c, 100, *means, (gaps[49] + gaps[50]) / 2, int((gaps > 0).sum()), int((x[:, 7] > 0).sum())])
    head2 = ("ceiling_pct,seeds,mean_fixed,mean_adaptive,mean_separate,mean_universal,mean_adaptive_minus_fixed,"
             "mean_separate_minus_adaptive,median_adaptive_minus_fixed,seeds_adaptive_gt_fixed,"
             "seeds_separate_gt_adaptive")
    sens_text = "\n".join([head2] + [",".join(js_number(v) for v in r) for r in summ] + [""])
    out["sensitivity_sha256"] = sha(sens_text)

    checks = {
        "example case, draw for draw": out["scenarios_sha256"] == PUBLISHED["scenarios_sha256"],
        "9 / 23 / 24 histories at 8%": (out["fixed"], out["adaptive"], out["separate"]) == (9, 23, 24),
        "unique best plan Dawn, Noon, Dusk, Dusk, Dawn": out["best"] == PUBLISHED["best"] and out["ties"] == 1,
        "tile classes 9 / 14 / 1 / 8": out["classes"] == PUBLISHED["classes"],
        "history 01000 is a conflict": out["conflict_01000"],
        "README counterexample table": all(out["counterexample"]["".join(map(str, k))] == v
                                           for k, v in COUNTEREXAMPLE.items()),
        "replicates.csv, 800 runs, byte for byte": out["replicates_sha256"] == PUBLISHED["replicates_sha256"],
        "sensitivity.csv byte for byte": out["sensitivity_sha256"] == PUBLISHED["sensitivity_sha256"],
    }
    out["checks"] = checks
    res = ROOT / "results"
    res.mkdir(exist_ok=True)
    (res / "replicates.csv").write_text(rep_text, encoding="utf-8", newline="\n")
    (res / "sensitivity.csv").write_text(sens_text, encoding="utf-8", newline="\n")
    (res / "reproduction.json").write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8", newline="\n")
    for k, v in checks.items():
        print(("PASS  " if v else "FAIL  ") + k)
    if not all(checks.values()):
        print(json.dumps({k: out[k] for k in ("scenarios_sha256", "fixed", "adaptive", "separate", "best", "ties",
                                                "classes", "counterexample", "replicates_sha256",
                                                "sensitivity_sha256")}, indent=1))
        sys.exit(1)


if __name__ == "__main__":
    main()
