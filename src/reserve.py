"""An independent Python reimplementation of the Audit Reserve case generator and exact solver.

The original lab (https://github.com/AderoVick/audit-retention-lab) is written in JavaScript. This module
reproduces its generator draw for draw and its solver decision for decision, with numpy instead of loops,
so that every published number can be checked by a second implementation and then extended.

Notation used throughout:
    counts[h, g, c, s] = (misses, readings) for history h, group (bay) g, choice (shift) c and scope (check) s.
    A plan picks one choice per group. A scope passes when readings >= min_checks and
    10000 * misses <= limit_bps * readings, with misses and readings pooled over the plan's choices.
"""
from __future__ import annotations

import itertools
import math
from dataclasses import dataclass

import numpy as np

MODULUS, MULTIPLIER = 2147483647, 48271           # Park-Miller "minimal standard" Lehmer generator


class Lehmer:
    """The lab's generator. JavaScript evaluates the same expressions in IEEE doubles, exactly as Python does."""

    def __init__(self, seed: int):
        self.state = seed

    def draw(self, a: int, b: int) -> int:
        self.state = self.state * MULTIPLIER % MODULUS
        return a + math.floor(self.state / MODULUS * (b - a + 1))


@dataclass
class Case:
    groups: list[str]
    choices: list[list[str]]
    scopes: list[str]
    limit_bps: np.ndarray        # (S,)
    min_checks: np.ndarray       # (S,)
    ids: list[str]               # history ids, one bit per group
    counts: np.ndarray           # (H, G, C, S, 2): misses, readings

    @property
    def H(self) -> int:
        return self.counts.shape[0]

    def with_limit(self, bps: int | np.ndarray) -> "Case":
        lim = np.broadcast_to(np.asarray(bps, dtype=np.int64), self.limit_bps.shape).copy()
        return Case(self.groups, self.choices, self.scopes, lim, self.min_checks, self.ids, self.counts)


def channels(seed: int, n_groups: int = 5, n_choices: int = 3, n_scopes: int = 3,
             reads=(16, 26), misses=(0, 4)) -> np.ndarray:
    """(G, 2, C, S, 2) counts for both channel orders of every group, in the lab's draw order."""
    rng = Lehmer(seed)
    out = np.zeros((n_groups, 2, n_choices, n_scopes, 2), dtype=np.int64)
    for g in range(n_groups):
        for order in range(2):
            for c in range(n_choices):
                for s in range(n_scopes):
                    n = rng.draw(*reads)
                    out[g, order, c, s] = (rng.draw(*misses), n)
    return out


def histories(ch: np.ndarray) -> tuple[list[str], np.ndarray]:
    """Every combination of channel orders, ids as bit strings with the first group first."""
    G = ch.shape[0]
    ids = [format(i, f"0{G}b") for i in range(2 ** G)]
    bits = np.array([[int(b) for b in i] for i in ids], dtype=np.int64)          # (H, G)
    counts = ch[np.arange(G)[None, :], bits]                                     # (H, G, C, S, 2)
    return ids, counts


def make_case(seed: int = 12, limit_bps: int = 800, min_checks: int = 90, **kw) -> Case:
    ch = channels(seed, **kw)
    G, _, C, S, _ = ch.shape
    ids, counts = histories(ch)
    return Case([f"Bay {chr(65 + g)}" for g in range(G)], [["Dawn", "Noon", "Dusk"][:C] if C <= 3
                else [f"Shift {c + 1}" for c in range(C)] for _ in range(G)],
                ["Pressure", "Temperature", "Vibration"][:S] if S <= 3 else [f"Check {s + 1}" for s in range(S)],
                np.full(S, limit_bps, dtype=np.int64), np.full(S, min_checks, dtype=np.int64), ids, counts)


def all_plans(n_groups: int, n_choices: int) -> np.ndarray:
    """Plans in the lab's order: a mixed-radix counter whose last group changes fastest."""
    return np.array(list(itertools.product(range(n_choices), repeat=n_groups)), dtype=np.int64)


def pooled(case: Case, plans: np.ndarray) -> np.ndarray:
    """(P, H, S, 2) misses and readings pooled over each plan's choices."""
    G = len(case.groups)
    tot = np.zeros((plans.shape[0], case.H, case.counts.shape[3], 2), dtype=np.int64)
    for g in range(G):
        tot += np.moveaxis(case.counts[:, g, plans[:, g]], 1, 0)                 # (P, H, S, 2)
    return tot


def scope_pass(case: Case, plans: np.ndarray, tot: np.ndarray | None = None) -> np.ndarray:
    """(P, H, S) booleans: the lab's rule, in exact integer arithmetic."""
    tot = pooled(case, plans) if tot is None else tot
    m, n = tot[..., 0], tot[..., 1]
    return (n >= case.min_checks) & (m * 10000 <= n * case.limit_bps)


@dataclass
class Solution:
    plans: np.ndarray            # (P, G)
    ok: np.ndarray               # (P, H, S)
    joint: np.ndarray            # (P, H)
    covered: np.ndarray          # (P,) histories in which a plan passes every scope
    fixed: int                   # best fixed plan
    best: np.ndarray             # first plan, in input order, with the best coverage
    ties: int
    adaptive: int                # histories where some plan passes every scope
    separate: int                # histories where every scope is passed by some plan, not necessarily the same
    universal: int               # histories where every plan passes


def solve(case: Case, ok: np.ndarray | None = None) -> Solution:
    G, C = len(case.groups), case.counts.shape[2]
    plans = all_plans(G, C)
    ok = scope_pass(case, plans) if ok is None else ok
    joint = ok.all(axis=2)
    covered = joint.sum(axis=1)
    fixed = int(covered.max())
    first = int(np.argmax(covered == fixed))
    return Solution(plans, ok, joint, covered, fixed, plans[first], int((covered == fixed).sum()),
                    int(joint.any(axis=0).sum()), int(ok.any(axis=0).all(axis=1).sum()),
                    int(joint.all(axis=0).sum()))


def history_weights(ids: list[str], q: float | np.ndarray) -> np.ndarray:
    """Probability of each history when every group's channel order is swapped independently with probability q
    (a scalar, or one value per group)."""
    bits = np.array([[int(b) for b in i] for i in ids], dtype=float)
    q = np.broadcast_to(np.asarray(q, dtype=float), (bits.shape[1],))
    return np.prod(np.where(bits == 1, q, 1 - q), axis=1)
