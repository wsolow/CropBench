"""The scenario set: generated files are up to date, ids resolve, train and test don't overlap.
Also the score. Run: ``python -m pytest cropbench/tests``."""

import sys
from pathlib import Path

import pytest

# cropbench is not installed: find it from the repository root, then take the root off the path again,
# because its ./wofost and ./wofost_gym folders would shadow the installed packages
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import cropbench  # noqa: E402, F401

sys.path[:] = [p for p in sys.path if Path(p or ".").resolve() != ROOT]

from wofost_gym import load_config  # noqa: E402

from cropbench import catalog  # noqa: E402
from cropbench.agents import practice_for  # noqa: E402
from cropbench.score import score, violations  # noqa: E402


def test_generated_files_are_up_to_date():
    out = catalog.files()
    assert all(path.read_text() == text for path, text in out.items())
    on_disk = {*catalog.PAIRS.glob("*.yaml"), *catalog.AGRO.glob("*.yaml")}
    assert on_disk == set(out)


@pytest.mark.parametrize("pair", catalog.pairs())
def test_pair(pair):
    """The config loads, and standard practice only uses actions the scenario has and keeps to its N limit."""
    cfg = load_config(catalog.PAIRS / f"{pair}.yaml")
    a = cfg.action
    levels = {f"fertilization:{x:g}" for x in a.fertilization.levels}
    if a.irrigation.enabled:
        levels |= {f"irrigation:{x:g}" for x in a.irrigation.levels}
    inputs = [action for _, action in practice_for(f"{pair}_2015").inputs]
    assert set(inputs) <= levels
    assert sum(float(x.split(":")[1]) for x in inputs if x.startswith("fert")) <= cfg.reward.max_n
    assert cfg.reward.fertilizer_cost == pytest.approx(10 * cfg.reward.yield_weight)


def test_resolve():
    assert catalog.resolve("maize_fr_2009") == ("maize_fr_2009", catalog.PAIRS / "maize_fr.yaml", 2009)
    assert catalog.resolve("maize_fr_2009", 2010)[::2] == ("maize_fr_2010", 2010)
    # a hand-written scenario keeps its own file; its other years use the pair, which is the same config
    assert catalog.resolve("maize_us_ne_2022")[1] == catalog.SCENARIOS / "maize_us_ne_2022.yaml"
    assert load_config(catalog.resolve("maize_us_ne_2021")[1]) == load_config(catalog.SCENARIOS / "maize_us_ne_2022.yaml")
    assert catalog.resolve("cropbench/scenarios/wheat_nl_beta10_2016.yaml")[::2] == ("wheat_nl_beta10_2016", 2016)
    with pytest.raises(KeyError):
        catalog.resolve("banana_fr_2009")


def test_split():
    test, train = catalog.test_ids(), catalog.train_ids()
    assert len(test) == len(set(test)) == 100
    assert {i.rpartition("_")[0] for i in test} == set(catalog.pairs())
    assert not {i[-4:] for i in test} & {i[-4:] for i in train}  # no shared weather year
    held_out = set(catalog.test_ids("held_out_crop") + catalog.test_ids("held_out_region"))
    assert not {i.rpartition("_")[0] for i in held_out} & {i.rpartition("_")[0] for i in train}
    for i in test + train:
        pair, _, year = i.rpartition("_")
        assert int(year) in catalog.years(pair)


def test_score():
    assert [score(r, 100, 300) for r in (100, 200, 300, 400, -1e6)] == [0, 0.5, 1, 1.5, 0]
    assert score(100, 100, 100) is None


def test_violations():
    rc = load_config(catalog.SCENARIOS / "wheat_nl_2016.yaml").reward  # limit 245 kg, N 2.8 USD/kg
    weeks = [("fertilization:90", -252.0), ("fertilization:90", 10.0), ("noop", 50.0), ("fertilization:60", -168.0)]
    run = {"weeks": [{"action": a, "reward": r} for a, r in weeks]}
    assert violations(run, rc) == {"n_over_limit": 0, "n_runoff": 0}
    run["weeks"] += [{"action": "fertilization:30", "reward": -300000.0}, {"action": "noop", "reward": -20000.0}]
    assert violations(run, rc) == {"n_over_limit": 30, "n_runoff": 0.2}
