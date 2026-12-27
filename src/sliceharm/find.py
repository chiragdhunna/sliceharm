"""Search for harmed groups on one half of the data and confirm them on the other.

A search through thousands of groups always turns up some that look bad by luck. So the
first half only makes suggestions. The second half, which the search never saw, tests a
short list, with a correction for the length of that list.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, field

import numpy as np

from sliceharm.slices import Condition, conditions


@dataclass(frozen=True)
class Slice:
    conditions: tuple[Condition, ...]
    size: int  # in the confirmation half
    harm: float  # average loss there
    at_least: float  # lower limit for the harm, before the list correction
    p_value: float  # corrected for the number of groups tested

    def __str__(self) -> str:
        return " and ".join(map(str, self.conditions))


@dataclass
class Report:
    examples: int
    average_harm: float
    searched: int
    tested: int
    harmed: list[Slice] = field(default_factory=list)


def _t_tail(t: float, df: int) -> float:
    """P(T > t) for Student's t, by the incomplete beta continued fraction."""
    if df < 1:
        return 1.0
    x = df / (df + t * t)
    tail = 0.5 * _beta(df / 2, 0.5, x)
    return tail if t > 0 else 1 - tail


def _beta(a: float, b: float, x: float) -> float:
    if x <= 0 or x >= 1:
        return float(x >= 1)
    if x > (a + 1) / (a + b + 2):
        return 1 - _beta(b, a, 1 - x)
    front = math.exp(
        math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b) + a * math.log(x) + b * math.log1p(-x)
    )
    f, c, d = 1.0, 1.0, 0.0
    for i in range(300):
        m = i // 2
        if i == 0:
            step = 1.0
        elif i % 2 == 0:
            step = m * (b - m) * x / ((a + 2 * m - 1) * (a + 2 * m))
        else:
            step = -(a + m) * (a + b + m) * x / ((a + 2 * m) * (a + 2 * m + 1))
        d = 1 / max(1 + step * d, 1e-300) if 1 + step * d > 0 else 1 / min(1 + step * d, -1e-300)
        c = 1 + step / (c if abs(c) > 1e-300 else 1e-300)
        f *= c * d
        if i and abs(1 - c * d) < 1e-12:
            break
    return front * (f - 1) / a


def _test(harm: np.ndarray, allowed: float) -> tuple[float, float]:
    """One-sided t-test of "the average harm is at most ``allowed``", and a lower limit."""
    n = len(harm)
    mean = float(harm.mean())
    # Two pseudo-examples, one win and one loss, stop a tiny lucky group from having
    # zero variance and therefore endless confidence.
    spread = math.sqrt(
        (float(((harm - mean) ** 2).sum()) + 2 * float(np.abs(harm).max(initial=0)) ** 2) / n
    )
    error = max(spread, 1e-12) / math.sqrt(n)
    return _t_tail((mean - allowed) / error, n - 1), mean - 1.645 * error


def _suggest(
    masks: np.ndarray, harm: np.ndarray, allowed: float, smallest: int, depth: int, keep: int
):
    """Groups with the strongest evidence of harm, described by up to ``depth`` conditions."""
    m = masks.astype(np.float64)
    excess = harm - allowed
    square = excess**2
    everyone = np.ones(len(harm), dtype=bool)
    beam: list[tuple[tuple[int, ...], np.ndarray]] = [((), everyone)]
    scored: dict[tuple[int, ...], tuple[float, np.ndarray]] = {}
    searched = 0
    for _ in range(depth):
        level: dict[tuple[int, ...], float] = {}
        for chosen, mask in beam:
            inside = m[mask]
            count = inside.sum(0)
            total = excess[mask] @ inside
            squares = square[mask] @ inside
            ok = count >= smallest
            searched += int(ok.sum())
            with np.errstate(divide="ignore", invalid="ignore"):
                mean = total / count
                error = np.sqrt((squares / count - mean**2 + 2 / count) / count)
                strength = np.where(ok, mean / error, -np.inf)
            for i in np.argsort(-strength)[: keep * 2]:
                key = tuple(sorted({*chosen, int(i)}))
                if len(key) == len(chosen) + 1 and strength[i] > 0:
                    level[key] = float(strength[i])
        best = sorted(level, key=level.get, reverse=True)[: keep * 2]
        beam = [(key, masks[:, key].all(1)) for key in best]
        scored.update({key: (level[key], mask) for key, mask in beam})
    picked: list[tuple[int, ...]] = []
    covered: list[np.ndarray] = []
    # Prefer strong groups, and among equals the simpler one. Skip near-duplicates.
    for key in sorted(scored, key=lambda k: scored[k][0] - 0.5 * len(k), reverse=True):
        mask = scored[key][1]
        if all((mask & c).sum() < 0.7 * min(mask.sum(), c.sum()) for c in covered):
            picked.append(key)
            covered.append(mask)
        if len(picked) == keep:
            break
    return picked, searched


def find(
    full: Sequence[float],
    small: Sequence[float],
    table: dict[str, Sequence[str]],
    text_columns: Sequence[str] = (),
    allowed: float = 0.02,
    alpha: float = 0.05,
    smallest: int = 30,
    depth: int = 2,
    keep: int = 10,
    seed: int = 0,
) -> Report:
    """``full`` and ``small`` are scores per example, higher is better.

    A group is harmed if its average loss is more than ``allowed``.
    """
    harm = np.asarray(full, dtype=float) - np.asarray(small, dtype=float)
    n = len(harm)
    if any(len(c) != n for c in table.values()):
        raise ValueError("every column needs one value per example")
    if n < 4 * smallest:
        raise ValueError(f"need at least {4 * smallest} examples, found {n}")
    if not np.isfinite(harm).all():
        raise ValueError("scores must be numbers")
    half = np.zeros(n, dtype=bool)
    half[np.random.default_rng(seed).permutation(n)[: n // 2]] = True
    # Cut-offs and words come from the first half only.
    first = {k: [c for c, h in zip(v, half, strict=True) if h] for k, v in table.items()}
    names, masks = conditions(first, text_columns, smallest)
    picked, searched = ([], 0)
    if names:
        picked, searched = _suggest(masks, harm[half], allowed, smallest, depth, keep)
    rows = [dict(zip(table, cells, strict=True)) for cells in zip(*table.values(), strict=True)]
    held = [r for r, h in zip(rows, half, strict=True) if not h]
    held_harm = harm[~half]
    tests = []
    for key in picked:
        chosen = tuple(names[i] for i in key)
        inside = np.array([all(c.matches(r) for c in chosen) for r in held])
        if inside.sum() >= smallest / 2:
            p, limit = _test(held_harm[inside], allowed)
            tests.append((p, chosen, int(inside.sum()), float(held_harm[inside].mean()), limit))
    report = Report(n, float(harm.mean()), searched, len(tests))
    worst = 0.0
    for i, (p, chosen, size, mean, limit) in enumerate(sorted(tests, key=lambda t: t[0])):
        worst = max(worst, min(1.0, p * (len(tests) - i)))  # Holm's correction
        if worst > alpha:
            break
        report.harmed.append(Slice(chosen, size, mean, limit, worst))
    return report
