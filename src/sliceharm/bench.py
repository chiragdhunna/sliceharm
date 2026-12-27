"""Real compressed models, and planted harm where the right answer is known."""

from __future__ import annotations

import csv
from collections.abc import Sequence
from importlib import resources

import numpy as np

from sliceharm.find import Report, _test, find
from sliceharm.router import Router
from sliceharm.slices import conditions

MODELS = {
    "light": "Half of the weights removed, the rest at 4 bits",
    "heavy": "80% of the weights removed, the rest at 4 bits",
}


def load_adult() -> dict[str, list[str]]:
    path = resources.files("sliceharm").joinpath("adult.csv")
    with path.open(encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    return {k: [r[k] for r in rows] for k in rows[0]}


def real(name: str) -> dict:
    """Find groups with 70% of the people, then measure the router on the other 30%."""
    data = load_adult()
    full, small = (np.array(data.pop(k), dtype=float) for k in ("full", name))
    for other in set(MODELS) & set(data):
        del data[other]
    n = len(full)
    order = np.random.default_rng(1).permutation(n)
    look, final = order[: int(n * 0.7)], order[int(n * 0.7) :]
    report = find(full[look], small[look], {k: [v[i] for i in look] for k, v in data.items()})
    router = Router.from_report(report)
    rows = [{k: v[i] for k, v in data.items()} for i in final]
    sent = np.array([router.needs_full_model(r) for r in rows], dtype=bool)
    f, s = full[final], small[final]
    groups = []
    for g in report.harmed:
        inside = np.array([all(c.matches(r) for c in g.conditions) for r in rows], dtype=bool)
        groups.append(
            {
                "group": str(g),
                "people": int(inside.sum()),
                "full": round(float(f[inside].mean()), 4),
                "small": round(float(s[inside].mean()), 4),
                "p_value": float(f"{g.p_value:.2g}"),
            }
        )
    return {
        "what": MODELS[name],
        "searched": report.searched,
        "final_people": len(final),
        "accuracy_full": round(float(f.mean()), 4),
        "accuracy_small": round(float(s.mean()), 4),
        "accuracy_routed": round(float(np.where(sent, f, s).mean()), 4),
        "sent_to_full": round(float(sent.mean()), 4),
        "groups": groups,
    }


def planted(harm: float, seed: int, n: int = 4000) -> tuple[Report, dict, np.ndarray, np.ndarray]:
    """Scores where one group, language = hi and topic = billing, loses ``harm``."""
    rng = np.random.default_rng(seed)
    table: dict[str, Sequence[str]] = {
        "language": list(rng.choice(["en", "es", "hi", "de"], n, p=[0.4, 0.2, 0.25, 0.15])),
        "topic": list(rng.choice(["billing", "shipping", "account", "other"], n)),
        "channel": list(rng.choice(["chat", "email", "voice"], n)),
        "length": [str(x) for x in rng.integers(1, 500, n)],
        "tier": list(rng.choice(["free", "pro"], n)),
    }
    hurt = (np.array(table["language"]) == "hi") & (np.array(table["topic"]) == "billing")
    full = rng.random(n) < 0.85
    # Compressed language models give many different answers that are neither better nor worse.
    small = np.where(rng.random(n) < 0.6, full, rng.random(n) < 0.85)
    small = small & ~(hurt & (rng.random(n) < harm))
    return find(full, small, table, seed=seed), table, full, small


def shortcut(table: dict, full: np.ndarray, small: np.ndarray, allowed: float = 0.02) -> bool:
    """The tempting version: test every group on the data that suggested it."""
    names, masks = conditions(table)
    harm = full.astype(float) - small
    pairs = (masks[:, i] & masks[:, j] for i in range(len(names)) for j in range(i + 1))
    return any(m.sum() >= 30 and _test(harm[m], allowed)[0] < 0.05 for m in pairs)


def run_bench(repeats: int = 100) -> dict:
    out: dict = {"adult": {name: real(name) for name in MODELS}, "planted": {}}
    for harm in (0.0, 0.1, 0.2, 0.3):
        alarms = found = fooled = 0
        for seed in range(repeats):
            report, table, full, small = planted(harm, seed)
            alarms += bool(report.harmed)
            for s in report.harmed:
                text = {str(c) for c in s.conditions}
                if text & {"language = hi", "topic = billing"}:
                    found += 1
                    break
            if harm == 0:
                fooled += shortcut(table, full, small)
        entry = {"runs": repeats, "reported_something": alarms, "found_planted": found}
        if harm == 0:
            entry = {
                "runs": repeats,
                "false_alarms": alarms,
                "false_alarms_without_holdout": fooled,
            }
        out["planted"][str(harm)] = entry
    return out
