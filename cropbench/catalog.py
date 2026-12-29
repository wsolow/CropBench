"""The scenario set: crop x region pairs (cropbench/catalog.yaml), each usable for any weather year.

A scenario id is a pair plus the year its season starts in, e.g. ``maize_us_ne_2012``. Every command
that takes ``--scenario`` accepts an id or the path of a scenario YAML::

    python -m cropbench.catalog --list                 # the pairs
    python -m cropbench.run --scenario rice_it_2009 --agent standard_practice

After editing catalog.yaml, regenerate the pair files (cropbench/scenarios/pairs/ and
wofost_gym/wofost_gym/data/agromanagement/cropbench/)::

    python -m cropbench.catalog --write

``test_ids()`` is the frozen test set (cropbench/splits/test.json), ``train_ids()`` everything that
may be trained on: no test years, no held-out crops or regions.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import random
from functools import lru_cache
from pathlib import Path

import yaml

from cropbench.agents import PRACTICES, Practice

HERE = Path(__file__).resolve().parent
SCENARIOS = HERE / "scenarios"
PAIRS = SCENARIOS / "pairs"
AGRO = HERE.parent / "wofost_gym" / "wofost_gym" / "data" / "agromanagement" / "cropbench"
TEST_SPLIT = HERE / "splits" / "test.json"
YEARS = range(1984, 2025)  # NASA POWER starts in 1984; a season that starts in 2024 ends by 2025
IRRIGATION, FERTILIZER = [0.5, 1, 2], [30, 60, 90]  # default action levels, cm and kg N/ha


@lru_cache
def catalog() -> dict:
    return yaml.safe_load((HERE / "catalog.yaml").read_text())


@lru_cache
def pairs() -> dict[str, dict]:
    """``{"maize_fr": {"crop", "region", plus everything the scenario needs}, ...}``"""
    cat, out = catalog(), {}
    for rid, region in cat["regions"].items():
        for crop, own in region["crops"].items():
            c = {**cat["crops"][crop], **own}
            zone = lambda table: table.get(rid, table.get(rid.split("_")[0], table.get(region["zone"], table["default"])))  # noqa: E731
            out[f"{crop}_{rid}"] = {**c, "crop": crop, "region": rid, "price": zone(c["price"]), "max_n": zone(c["max_n"]),
                                    **{k: own.get(k, region[k]) for k in ("place", "at", "water_price")},
                                    "skip_years": own.get("skip_years", region.get("skip_years", [])),
                                    "irrigation": region.get("irrigation", IRRIGATION), "fertilizer": region.get("fertilizer", FERTILIZER)}
    return out


def years(pair: str) -> list[int]:
    """The start years a pair has complete weather for."""
    return [y for y in YEARS if y not in pairs()[pair]["skip_years"]]


def resolve(scenario: str | Path, year: int | None = None) -> tuple[str, Path, int]:
    """``(id, config path, start year)`` of a scenario given as an id or as a YAML path."""
    path = Path(scenario)
    if path.suffix == ".yaml":
        stem, _, y = path.stem.rpartition("_")
        if y.isdigit():
            return path.stem, path, year if year is not None else int(y)
        if year is None:
            raise ValueError(f"{path.name} has no year in its name: pass --year or an id such as {path.stem}_2015")
        return f"{path.stem}_{year}", path, year
    pair, _, y = str(scenario).rpartition("_")
    if not y.isdigit():
        raise KeyError(f"unknown scenario {scenario!r}: expected <crop>_<region>_<year>")
    sid, year = (str(scenario), int(y)) if year is None else (f"{pair}_{year}", year)
    for path in (SCENARIOS / f"{sid}.yaml", PAIRS / f"{pair}.yaml"):
        if path.exists():
            return sid, path, year
    raise KeyError(f"unknown scenario {scenario!r}; see python -m cropbench.catalog --list")


# --------------------------------------------------------------------------- standard practice
def practice(pair: str) -> Practice:
    """A pair's sowing date and usual inputs, as an ordered list with at most one input a week."""
    p = pairs()[pair]
    if "same_as" in p:
        return PRACTICES[pair]
    month, day = map(int, p["sow"].split("-"))
    sown, todo = dt.date(2001, month, day), []
    for when, kg in p["n"]:
        if isinstance(when, str):
            when = tuple(map(int, when.split("-")))
            d = dt.date(2001, *when)
            week = ((d if d >= sown else d.replace(year=2002)) - sown).days / 7
        else:
            week = when
        todo.append((week, when, f"fertilization:{kg:g}"))
    if "water" in p:
        first, times, every, cm = p["water"]
        todo += [(first + i * every, first + i * every, f"irrigation:{cm:g}") for i in range(times)]
    return Practice((month, day), tuple((when, action) for _, when, action in sorted(todo, key=lambda t: t[0])))


# --------------------------------------------------------------------------- scenario files
def season_start(p: dict) -> dt.date:
    """First day of the one-year season. Crops sown January to July: 1 January. Autumn-sown: the
    1st of the sowing month (or the month before if sown in its first days), so that a winter crop
    is ripe before the season ends; in the southern hemisphere two months earlier."""
    month, day = map(int, p["sow"].split("-"))
    if month <= 7:
        return dt.date(2001, 1, 1)
    return (dt.date(2001, month, day) - dt.timedelta(days=10 if p["at"][0] >= 0 else 60)).replace(day=1)


def scenario_yaml(pair: str, p: dict) -> str:
    if "same_as" in p:
        first = (SCENARIOS / f"{p['same_as']}.yaml").read_text().splitlines()[0]
        return f"{first}\n# Any start year of {p['same_as']}.yaml.\nextends: ../{p['same_as']}.yaml\n"
    water = p["irrigation"]
    levels = lambda xs: "[" + ", ".join(f"{float(x)}" for x in xs) + "]"  # noqa: E731
    return f"""# CropBench scenario: {p['label']}, {p['place']}, any season from {YEARS[0]}, weekly decisions, profit reward with N penalties.
#
# Generated by `python -m cropbench.catalog --write` from cropbench/catalog.yaml, which has the sources
# of the prices and N limits. Don't edit. N penalties and soil as in wheat_nl_2016.yaml.
extends: ../../../_config/_env_config/default.yaml

n_envs: 1
device: cpu
intervention_interval: 7
agromanagement: cropbench/{pair}.yaml
weather:
  latitude: {p['at'][0]}
  longitude: {p['at'][1]}

action:
  calendar:
    finish_at_maturity: true
  irrigation:
    {f'levels: {levels(water)}' if water else 'enabled: false'}
  fertilization:
    levels: {levels(p['fertilizer'])}

reward:
  yield_var: TWSO
  yield_weight: {p['price']}
  irrigation_cost: {float(p['water_price'] if water else 0)}
  fertilizer_cost: {round(10 * p['price'], 4)}
  max_n: {float(p['max_n'])}
  runoff_penalty: 100000.0

site_overrides:
  N_SURFACE: 1
"""


def agro_yaml(p: dict) -> str:
    start = season_start(p)
    sow = dt.date(2001, *map(int, p["sow"].split("-")))
    end = start.replace(year=start.year + 1) - dt.timedelta(days=1)
    return f"""# {p['label']}, {p['place']} (generated by cropbench/catalog.py): crop calendar only.
# The year is shifted with env.reset(options={{"years": Y}}); with planting actions the agent sows.
AgroManagement:
- {start}:
    CropCalendar: {{crop_name: {p['crop']}, variety_name: {p['variety']}, crop_start_date: {sow}, crop_start_type: sowing,
      crop_end_date: null, crop_end_type: maturity, max_duration: 330}}
    TimedEvents: null
    StateEvents: null
- {{{end}: null}}
"""


def files() -> dict[Path, str]:
    """Every generated file and its content."""
    out = {}
    for pair, p in pairs().items():
        out[PAIRS / f"{pair}.yaml"] = scenario_yaml(pair, p)
        if "same_as" not in p:
            out[AGRO / f"{pair}.yaml"] = agro_yaml(p)
    return out


# --------------------------------------------------------------------------- train / test
def group(pair: str) -> str:
    """``seen`` (trained on, in other years), ``held_out_region`` or ``held_out_crop``."""
    p, s = pairs()[pair], catalog()["split"]
    if p["crop"] in s["held_out_crops"]:
        return "held_out_crop"
    return "held_out_region" if p["region"] in s["held_out_regions"] else "seen"


def train_ids() -> list[str]:
    a, b = catalog()["split"]["train_years"]
    return [f"{pair}_{y}" for pair in pairs() if group(pair) == "seen" for y in years(pair) if a <= y <= b]


def test_ids(only: str | None = None) -> list[str]:
    """The frozen test scenarios, or one group of them."""
    split = json.loads(TEST_SPLIT.read_text())
    return [i for g, ids in split["scenarios"].items() if only in (None, g) for i in ids]


def draw_test(sizes: dict[str, int], seed: int = 0) -> dict[str, list[str]]:
    """Every pair once, in a random test year (the hand-written scenarios in their own year), then
    more years of randomly chosen pairs until each group has its size."""
    rng, (a, b) = random.Random(seed), catalog()["split"]["test_years"]
    out = {}
    for g, size in sizes.items():
        mine = [pair for pair in pairs() if group(pair) == g]
        ids = [pairs()[pair].get("same_as") or f"{pair}_{rng.randint(a, b)}" for pair in mine]
        rest = [f"{pair}_{y}" for pair in mine for y in range(a, b + 1) if f"{pair}_{y}" not in ids]
        # spread the extra scenarios: a second year for as many different pairs as possible
        rng.shuffle(rest)
        while len(ids) < size:
            count = {pair: sum(i.rpartition("_")[0] == pair for i in ids) for pair in mine}
            pick = min(rest, key=lambda i: count[i.rpartition("_")[0]])
            rest.remove(pick)
            ids.append(pick)
        out[g] = sorted(ids)
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--list", action="store_true", help="print the pairs")
    ap.add_argument("--ids", choices=["train", "test"], help="print the scenario ids of a split, one per line")
    ap.add_argument("--write", action="store_true", help="regenerate the pair files")
    ap.add_argument("--freeze-test", action="store_true", help="draw the test set; refuses if it exists")
    a = ap.parse_args(argv)
    if a.write:
        out = files()
        for folder in (PAIRS, AGRO):
            folder.mkdir(parents=True, exist_ok=True)
            for old in folder.glob("*.yaml"):
                if old not in out:
                    old.unlink()
        for path, text in out.items():
            path.write_text(text)
        print(f"wrote {len(out)} files")
    if a.freeze_test:
        if TEST_SPLIT.exists():
            ap.error(f"{TEST_SPLIT} exists; the test set is frozen")
        TEST_SPLIT.parent.mkdir(exist_ok=True)
        scenarios = draw_test({"seen": 60, "held_out_region": 20, "held_out_crop": 20})
        TEST_SPLIT.write_text(json.dumps({"what": "frozen test set, drawn once by cropbench.catalog --freeze-test (seed 0)",
                                          "scenarios": scenarios}, indent=1) + "\n")
        print({g: len(i) for g, i in scenarios.items()})
    if a.ids:
        print("\n".join(train_ids() if a.ids == "train" else test_ids()))
    if a.list:
        for pair, p in pairs().items():
            print(f"{pair:20} {p['label']:20} {p['place']:22} {group(pair)}")
        crops, regions = {p["crop"] for p in pairs().values()}, {p["region"] for p in pairs().values()}
        print(f"{len(pairs())} pairs ({len(crops)} crops, {len(regions)} regions) x up to {len(YEARS)} start years "
              f"= {sum(len(years(p)) for p in pairs()):,} scenarios; {len(train_ids()):,} for training")


if __name__ == "__main__":
    main()
