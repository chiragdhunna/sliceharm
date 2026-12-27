import csv

import numpy as np
import pytest

from sliceharm.bench import load_adult, planted, real
from sliceharm.cli import main
from sliceharm.find import _t_tail, _test, find
from sliceharm.router import Router
from sliceharm.slices import Condition, conditions


def test_t_tail_matches_tables():
    assert _t_tail(2.093, 19) == pytest.approx(0.025, abs=1e-4)
    assert _t_tail(6.314, 1) == pytest.approx(0.05, abs=1e-4)
    assert _t_tail(-2.093, 19) == pytest.approx(0.975, abs=1e-4)
    assert _t_tail(0, 10) == pytest.approx(0.5)


def test_small_lucky_groups_do_not_look_certain():
    assert _test(np.ones(3), 0.02)[0] > 0.01
    assert _test(np.zeros(50), 0.02)[0] > 0.5


def test_conditions_cover_categories_numbers_and_words():
    n = 200
    table = {
        "lang": ["hi" if i % 4 == 0 else "en" for i in range(n)],
        "len": [str(i) for i in range(n)],
        "text": ["Mera refund kahan hai" if i % 2 else "where is it" for i in range(n)],
    }
    found, masks = conditions(table, ["text"])
    names = [str(c) for c in found]
    assert "lang = hi" in names
    assert "len <= 99.5" in names
    assert "text contains 'refund'" in names
    assert masks.shape == (n, len(found))
    rows = [dict(zip(table, r, strict=True)) for r in zip(*table.values(), strict=True)]
    for c, mask in zip(found, masks.T, strict=True):
        assert [c.matches(r) for r in rows] == mask.tolist()


def test_missing_values_never_match():
    c = Condition("len", "above", 5.0)
    assert not c.matches({})
    assert not c.matches({"len": ""})
    assert not c.matches({"len": "nan"})
    assert c.matches({"len": "6"})


def test_finds_a_planted_group():
    report = planted(0.4, seed=0)[0]
    assert {str(c) for c in report.harmed[0].conditions} == {"language = hi", "topic = billing"}
    assert report.harmed[0].harm > 0.2


def test_false_alarms_stay_rare():
    assert sum(bool(planted(0.0, seed)[0].harmed) for seed in range(60)) <= 6


def test_uniform_loss_within_the_limit_is_accepted():
    rng = np.random.default_rng(0)
    full = np.ones(3000)
    small = (rng.random(3000) > 0.01).astype(float)
    table = {"a": list(rng.choice(["x", "y", "z"], 3000))}
    assert not find(full, small, table).harmed


def test_harm_in_three_conditions_needs_depth_three():
    rng = np.random.default_rng(1)
    n = 8000
    table = {k: list(rng.choice(["0", "1"], n)) for k in "abc"}
    odd = (
        (np.array(table["a"]) == "1")
        & (np.array(table["b"]) == "1")
        & (np.array(table["c"]) == "1")
    )
    full, small = np.ones(n), 1.0 - (odd & (rng.random(n) < 0.5))
    best = find(full, small, table, depth=3).harmed[0]
    assert len(best.conditions) == 3


@pytest.mark.parametrize(
    ("full", "table", "message"),
    [
        ([1.0] * 200, {"a": ["x"] * 199}, "one value per example"),
        ([1.0] * 50, {"a": ["x"] * 50}, "at least 120"),
        ([float("nan")] * 200, {"a": ["x"] * 200}, "must be numbers"),
    ],
)
def test_bad_input(full, table, message):
    with pytest.raises(ValueError, match=message):
        find(full, full, table)


def test_router_round_trip(tmp_path):
    router = Router.from_report(planted(0.4, seed=0)[0])
    router.save(tmp_path / "r.json")
    again = Router.load(tmp_path / "r.json")
    assert again == router
    assert again.needs_full_model({"language": "hi", "topic": "billing"})
    assert not again.needs_full_model({"language": "en", "topic": "other"})


def test_recorded_model_hides_a_large_loss():
    result = real("heavy")
    assert result["accuracy_full"] - result["accuracy_small"] < 0.04
    assert max(g["full"] - g["small"] for g in result["groups"]) > 0.15
    assert result["accuracy_small"] < result["accuracy_routed"]


def test_find_command(tmp_path, capsys):
    data = load_adult()
    table = tmp_path / "t.csv"
    with table.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(data)
        w.writerows(zip(*data.values(), strict=True))
    common = ["find", str(table), "--small", "heavy", "--ignore", "light"]
    assert main([*common, "--router", str(tmp_path / "r.json")]) == 1
    assert "FAIL" in capsys.readouterr().out
    assert Router.load(tmp_path / "r.json").rules
    assert main(["find", str(table), "--small", "full", "--ignore", "light"]) == 0
    assert main(["find", str(table), "--small", "nope"]) == 2
    assert main(["find", str(table), "--small", "sex", "--ignore", "light"]) == 2
