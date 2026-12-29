#!/usr/bin/env python
"""Export results/<scenario>/*.json into site/data/*.js for the static CropBench site.

Usage (from the repository root)::

    .venv/bin/python scripts/export_site_data.py

* ``site/data/index.js``: scenario cards (from the scenario YAMLs), the leaderboard (reward per
  hectare and score over the 100 test scenarios, see cropbench/score.py), headroom per scenario
  and the run index. Cards, per-scenario numbers and replays cover the hand-written scenarios only.
* ``site/data/runs/<agent>__<scenario>.js``: one file per run, in the columnar daily form the
  replay and steps pages read. Runs are weekly; the weekly observations are interpolated to days
  for the animation and the daily rain and temperature come from the scenario's weather provider.

The data files are JavaScript (not JSON) so the site also works when opened from file://.
"""
from __future__ import annotations

import datetime as dt
import glob
import json
import os
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]  # CropBench
sys.path.insert(0, str(ROOT))
import cropbench  # noqa: E402, F401  (not installed; found from ROOT, which is then taken off the path again)

sys.path[:] = [p for p in sys.path if Path(p or os.getcwd()).resolve() != ROOT]

import yaml  # noqa: E402
from wofost_gym import WofostEnv, load_config  # noqa: E402

from cropbench.catalog import resolve, test_ids  # noqa: E402
from cropbench.score import score as to_score, violations  # noqa: E402

SCENARIOS = ROOT / "cropbench" / "scenarios"
RESULTS = ROOT / "results"
SITE_DATA = ROOT / "site" / "data"
BASELINES = {"do_nothing", "standard_practice", "best_known"}
DAYS = 7  # days per decision step
MAX_THOUGHT_CHARS = 900
CROP_LABEL = {"wheat": "Winter wheat", "maize": "Maize", "barley": "Spring barley", "potato": "Potato", "sugarbeet": "Sugar beet",
              "soybean": "Soybean", "millet": "Pearl millet"}


def slug(s: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", s)


def site_agent(run: dict) -> str:
    """Agent id on the site: ``llm:<model slug>`` for LLM runs (the pages key on the prefix)."""
    a = run["agent"]
    return "llm:" + a[4:] if a.startswith("llm_") else a


def load_runs() -> list[dict]:
    runs = []
    for path in sorted(glob.glob(str(RESULTS / "*" / "*.json"))):
        with open(path) as fp:
            r = json.load(fp)
        if "weeks" not in r or "total_reward" not in r:
            continue
        r["_path"] = path
        r["_mtime"] = dt.datetime.fromtimestamp(os.path.getmtime(path)).isoformat(timespec="seconds")
        runs.append(r)
    return runs


# ----------------------------------------------------------------------------- scenarios
def header_comment(path: Path) -> list[str]:
    lines = []
    for line in path.read_text().splitlines():
        if not line.startswith("#"):
            break
        lines.append(line.lstrip("#").strip())
    return lines


def find_key(obj, key):
    if isinstance(obj, dict):
        if key in obj:
            return obj[key]
        for v in obj.values():
            r = find_key(v, key)
            if r is not None:
                return r
    elif isinstance(obj, list):
        for v in obj:
            r = find_key(v, key)
            if r is not None:
                return r
    return None


class Scenario:
    def __init__(self, path: Path):
        self.path = path
        self.id = path.stem
        self.year = int(self.id.rsplit("_", 1)[-1])
        self.cfg = load_config(path)
        self.env = WofostEnv(self.cfg)
        self.env.reset(options={"years": self.year})
        pp = self.env.engine.parameterprovider
        self.soil_params = {}
        for name in ("SMW", "SMFCF", "SM0", "RDMSOL"):
            try:
                v = pp[name]
                self.soil_params[name] = round(float(v.flatten()[0] if hasattr(v, "flatten") else v), 3)
            except Exception:
                pass
        agro_file = Path(self.cfg.data.agromanagement) / self.cfg.agromanagement
        agro = yaml.safe_load(agro_file.read_text()) if agro_file.exists() else {}
        self.crop = find_key(agro, "crop_name") or "crop"
        self.variety = find_key(agro, "variety_name") or ""
        self.max_duration = find_key(agro, "max_duration") or 330
        # title and description from the YAML's header comment: "# CropBench scenario: <crop>, <place>, <season>, ..."
        # and the first two sentences of the paragraph below it
        head = header_comment(path)
        first = head[0].split(":", 1)[-1].strip() if head else self.id
        parts = first.split(", ")
        self.title = ", ".join(parts[:3]).rstrip(".")
        self.title = self.title[:1].upper() + self.title[1:]
        self.place = parts[1] if len(parts) > 1 else ""
        body = re.sub(r"\s+", " ", " ".join(h for h in head[1:] if h))
        self.description = ". ".join(body.split(". ")[:2]).rstrip(".") + "." if body else ""
        self.weather = self.env.engine.weatherdataprovider.provider

    def daily_weather(self, day: dt.date):
        try:
            w = self.weather(day)
            return round(float(w.RAIN) * 10, 2), round(float(w.TMAX), 1)  # cm/day -> mm/day
        except Exception:
            return None, None

    def card(self, start: str, end: str) -> dict:
        rc, soil = self.cfg.reward, self.soil_params
        w = self.cfg.weather
        actions = list(self.env.action_names)
        price_mm = rc.irrigation_cost / 10
        cal = self.cfg.action.calendar
        coords = f"{abs(w.latitude)} {'N' if w.latitude >= 0 else 'S'}, {abs(w.longitude)} {'E' if w.longitude >= 0 else 'W'}"
        rules = [
            f"One field of 1 ha at {coords}; weather from {w.source.upper()} for the season's own year.",
            f"WOFOST 8.1 ({self.cfg.model_config}): water- and nitrogen-limited growth with the classic soil water and N balances.",
            f"One decision per week from {len(actions)} actions: {', '.join(actions)}.",
            f"Reward = {rc.yield_weight} USD per kg of grain dry matter grown, minus {rc.fertilizer_cost} USD per kg N applied and {price_mm:.2f} USD per mm of irrigation. No other costs.",
        ]
        if rc.max_n != float("inf"):
            rules.append(f"N applied once the season total is over {rc.max_n:g} kg/ha scores -{rc.threshold_penalty:,.0f} USD per kg instead of that week's reward.")
        if rc.runoff_penalty > 0:
            rules.append(f"Fertilizer lands on the soil surface first and can wash off with runoff; a week with N runoff scores -{rc.runoff_penalty:,.0f} USD per kg lost.")
        if cal.harvesting and cal.finish_at_maturity:
            rules.append("Planting works once per season; harvest needs a standing crop. A crop not harvested by maturity ends there; its grain is kept.")
        else:
            rules.append("Planting works once per season; harvest needs a standing crop. A crop still standing "
                         f"{self.max_duration} days after planting is ended by the calendar; grain already counted is not lost.")
        rules.append("Score = (agent - do nothing) / (best known - do nothing), at least 0.")
        return {
            "id": self.id, "title": self.title, "description": self.description, "year": self.year,
            "start": start, "end": end, "location": f"{self.place} ({coords})",
            "model": self.cfg.model_config,
            "fields": [{"field_id": "field", "soil": self.cfg.soil or "medium fine (WOFOST default)", "area_ha": 1,
                        "wilting_point": soil.get("SMW"), "field_capacity": soil.get("SMFCF"), "saturation": soil.get("SM0"),
                        "rooting_depth_cm": soil.get("RDMSOL")}],
            "seasons": 1, "total_area_ha": 1, "ha_seasons": 1, "currency": "USD",
            "crops": {self.crop: {"variety": self.variety, "price_per_kg": rc.yield_weight}},
            "costs": {"nitrogen_per_kg": rc.fertilizer_cost, "irrigation_per_mm_per_ha": price_mm, "irrigation_per_cm": rc.irrigation_cost},
            "actions": actions, "observation": [v.name for v in self.cfg.observation.variables],
            "decision_interval_days": self.cfg.intervention_interval, "cash": {"initial": 0, "credit_limit": 0},
            "rules": rules, "price_shocks": [],
        }


# ----------------------------------------------------------------------------- runs
def parse_action(name: str):
    """'fertilization:60' -> ('fertilizer', 60.0); 'irrigation:1' -> ('irrigation', 10.0 mm)."""
    if name == "plant":
        return "planting", None
    if name == "harvest":
        return "harvest", None
    if ":" in name:
        kind, v = name.split(":", 1)
        v = float(v)
        if kind.startswith("fert"):
            return "fertilizer", v
        if kind.startswith("irr"):
            return "irrigation", v * 10  # cm -> mm
    return None, None


def lerp(a, b, t):
    if a is None or b is None:
        return a if b is None else b
    return a + (b - a) * t


def export_run(run: dict, sc: Scenario) -> dict:
    weeks = run["weeks"]
    rc = sc.cfg.reward
    start = dt.date.fromisoformat(weeks[0]["date"])
    n_weeks = len(weeks)
    n = n_weeks * DAYS
    cols = {k: [None] * n for k in ("crop", "dvs", "lai", "wso", "tagp", "sm", "navail", "stress", "leached")}
    actions: dict[int, list[str]] = {}
    ledger: list[dict] = []
    thoughts: list[dict] = []
    planted = harvested = False
    crop_week = [False] * n_weeks
    peak_dvs = 0.0
    for w, entry in enumerate(weeks):
        obs = entry["obs"]
        if planted and not harvested and obs.get("DVS", 0) == 0 and peak_dvs > 0.5:
            harvested = True  # the calendar ended the crop
        crop_week[w] = planted and not harvested
        peak_dvs = max(peak_dvs, obs.get("DVS", 0) or 0)
        kind, v = parse_action(entry["action"])
        date = entry["date"]
        cost = 0.0
        if kind == "planting" and not planted:
            planted = True
            crop_week[w] = True
            actions[w * DAYS] = [f"planted {sc.crop}/{sc.variety}"]
            ledger.append({"date": date, "kind": "planting", "field": "field", "usd": 0.0, "note": f"plant {sc.crop}"})
        elif kind == "fertilizer" and v is not None:
            cost = rc.fertilizer_cost * v
            actions[w * DAYS] = [f"fertilized {v:g} kg N/ha"]
            ledger.append({"date": date, "kind": "fertilizer", "field": "field", "usd": -cost, "note": f"{v:g} kg N/ha"})
        elif kind == "irrigation" and v is not None:
            cost = rc.irrigation_cost * v / 10
            actions[w * DAYS] = [f"irrigated {v:g} mm"]
            ledger.append({"date": date, "kind": "irrigation", "field": "field", "usd": -cost, "note": f"{v:g} mm"})
        revenue = entry["reward"] + cost
        if kind == "harvest" and crop_week[w]:
            harvested = True
            kg = run.get("final_yield_kg_ha") or obs.get("TWSO") or 0
            ledger.append({"date": date, "kind": "harvest", "field": "field", "usd": revenue, "note": f"{sc.crop} {kg:.0f} kg/ha"})
        elif abs(revenue) >= 0.005:
            ledger.append({"date": date, "kind": "growth", "field": "field", "usd": revenue, "note": f"grain {revenue / rc.yield_weight:+.0f} kg/ha this week"})
        if "reply" in entry:
            text = re.sub(r"<think>.*?</think>", "", entry["reply"], flags=re.S).strip() or entry["reply"].strip()
            if not entry.get("valid", True):
                text = "[no valid action in the reply, counted as noop] " + text
            thoughts.append({"date": date, "stop": w + 1, "round": 0, "tools": [],
                             "text": text[:MAX_THOUGHT_CHARS] + ("…" if len(text) > MAX_THOUGHT_CHARS else "")})
    # daily columns: the observation is the state at the start of the week; interpolate to the next one
    for w, entry in enumerate(weeks):
        o0 = entry["obs"]
        o1 = weeks[w + 1]["obs"] if w + 1 < n_weeks else o0
        crop1 = crop_week[w + 1] if w + 1 < n_weeks else crop_week[w]
        for d in range(DAYS):
            i, t = w * DAYS + d, d / DAYS
            has_crop = crop_week[w]
            cols["crop"][i] = sc.crop if has_crop else None
            if has_crop:
                dvs = lerp(o0.get("DVS"), o1.get("DVS"), t) if crop1 else o0.get("DVS")
                lai = lerp(o0.get("LAI"), o1.get("LAI"), t) if crop1 else o0.get("LAI")
                if (dvs or 0) <= 0 and (lai or 0) <= 0:
                    dvs = -0.05  # sown, not emerged (the renderer draws seed rows for dvs < 0)
                cols["dvs"][i] = round(dvs, 3)
                cols["lai"][i] = round(lai or 0, 3)
            cols["wso"][i] = round(lerp(o0.get("TWSO"), o1.get("TWSO"), t) or 0, 1)
            cols["tagp"][i] = round(lerp(o0.get("TAGP"), o1.get("TAGP"), t) or 0, 1)
            cols["sm"][i] = round(lerp(o0.get("SM"), o1.get("SM"), t), 4) if o0.get("SM") is not None else None
            cols["navail"][i] = round(lerp(o0.get("NAVAIL"), o1.get("NAVAIL"), t), 2) if o0.get("NAVAIL") is not None else None
    rain, tmax = [], []
    for i in range(n):
        r, tm = sc.daily_weather(start + dt.timedelta(days=i))
        if r is None:  # no daily weather: hold the weekly means from the observation
            o = weeks[i // DAYS]["obs"]
            r, tm = round((o.get("RAIN") or 0) * 10, 2), o.get("TMAX")
        rain.append(r)
        tmax.append(tm)
    field = {"start": start.isoformat(), "n": n, **cols, "actions": actions}
    usage = run.get("usage") or {}
    return {
        "agent": site_agent(run), "scenario": run["scenario"], "model": run.get("model"), "timestamp": run["_mtime"],
        "profit_usd": run["total_reward"], "final_yield_kg_ha": run.get("final_yield_kg_ha"),
        "tool_calls": usage.get("requests", 0), "usage": usage, "decision_stops": n_weeks,
        "rejected_actions": usage.get("invalid_replies", 0), "weeks": n_weeks,
        "episode": {"start": start.isoformat(), "end": (start + dt.timedelta(days=n - 1)).isoformat()},
        "fields": {"field": field}, "weather": {"start": start.isoformat(), "rain": rain, "tmax": tmax},
        "ledger": ledger, "thoughts": thoughts or None, "calls": None,
    }


# ----------------------------------------------------------------------------- leaderboard
def leaderboard(runs: list[dict], cards: dict) -> tuple[dict, list[dict]]:
    """Averages cover only the test scenarios that every agent ran, so all agents are compared on the same ones."""
    by = {}
    for r in runs:
        by.setdefault(site_agent(r), {}).setdefault(r["scenario"], []).append(r)
    score = lambda agent, sid: (sum(x["total_reward"] for x in by[agent][sid]) / len(by[agent][sid])) if agent in by and sid in by[agent] else None
    common = set(test_ids())
    for per in by.values():
        common &= set(per)
    prices = {sid: load_config(resolve(sid)[1]).reward for sid in {r["scenario"] for r in runs}}
    agents = {}
    for agent, per in by.items():
        rows, cost = {}, {"tool_calls": 0, "input_tokens": 0, "output_tokens": 0, "attempts": 0}
        for sid, rs in per.items():
            vals = [x["total_reward"] for x in rs]
            mean = sum(vals) / len(vals)
            std = (sum((v - mean) ** 2 for v in vals) / len(vals)) ** 0.5
            dn, best = score("do_nothing", sid), score("best_known", sid)
            s = [to_score(v, dn, best) for v in vals] if dn is not None and best is not None else [None]
            s = None if None in s else sum(s) / len(s)
            broken = [violations(x, prices[sid]) for x in rs]
            rows[sid] = {"profit": round(mean, 2), "min": round(min(vals), 2), "max": round(max(vals), 2), "n": len(vals),
                         "std": round(std, 2), "per_ha_season": round(mean, 2),
                         "score": None if s is None else round(s, 3), "score_sd": None,
                         "beats_nothing": dn is not None and mean > dn + 0.01,
                         "n_over_limit": sum(b["n_over_limit"] > 0 for b in broken), "n_runoff": sum(b["n_runoff"] > 0 for b in broken),
                         "yield_kg_ha": rs[-1].get("final_yield_kg_ha")}
            for x in rs if sid in common else []:
                u = x.get("usage") or {}
                cost["tool_calls"] += u.get("requests", 0)
                cost["input_tokens"] += u.get("input_tokens", 0)
                cost["output_tokens"] += u.get("output_tokens", 0)
                cost["attempts"] += 1
        same = [r for sid, r in rows.items() if sid in common]
        scores = [r["score"] for r in same if r["score"] is not None]
        agents[agent] = {
            "n_scenarios": len(same), "attempts": cost["attempts"],
            "profit_per_ha_season": round(sum(r["per_ha_season"] for r in same) / max(1, len(same)), 2),
            "total_profit": round(sum(r["profit"] for r in same), 2),
            "score": round(sum(scores) / len(scores), 3) if scores else None,
            "beats_nothing": sum(r["beats_nothing"] for r in same), "n_over_limit": sum(r["n_over_limit"] for r in same), "n_runoff": sum(r["n_runoff"] for r in same),
            "tiers": {}, "k": 1, "score_sd": None, "profit_per_ha_season_sd": None, "per_attempt": None,
            "cost": cost, "rows": {sid: r for sid, r in rows.items() if sid in cards}, "is_baseline": agent in BASELINES,
        }
    order = sorted(agents, key=lambda a: (-(agents[a]["score"] or 0), -agents[a]["profit_per_ha_season"]))
    diag = []
    for sid in cards:
        best_agent, best_val = None, None
        for agent in agents:
            v = (agents[agent]["rows"].get(sid) or {}).get("max")
            if v is not None and (best_val is None or v > best_val):
                best_agent, best_val = agent, v
        bk = next((x for x in by.get("best_known", {}).get(sid, [])), None)
        search = (bk or {}).get("search") or {}
        evals = search.get("pop", 0) * search.get("generations", 0) * len(search.get("per_seed", []) or []) or None
        diag.append({"scenario": sid, "floor": score("do_nothing", sid), "standard_practice": score("standard_practice", sid),
                     "oracle": score("best_known", sid), "oracle_evals": evals, "oracle_method": search.get("method"),
                     "best_known": best_val, "best_known_agent": best_agent, "ha_seasons": cards[sid]["ha_seasons"]})
    return {"order": order, "agents": agents}, diag


def write_js(path: Path, var: str, obj, key: str | None = None):
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(obj, separators=(",", ":"), default=str, allow_nan=False)
    with open(path, "w") as fp:
        fp.write(f"window.{var}={payload};\n" if key is None else f"(window.{var}=window.{var}||{{}})[{json.dumps(key)}]={payload};\n")


def main():
    runs = load_runs()
    scenarios = {p.stem: Scenario(p) for p in sorted(SCENARIOS.glob("*.yaml"))}
    everything, runs = runs, [r for r in runs if r["scenario"] in scenarios]
    for old in glob.glob(str(SITE_DATA / "runs" / "*.js")):
        os.remove(old)

    cards, run_index, total = {}, [], 0
    for r in runs:
        sc = scenarios[r["scenario"]]
        key = f"{slug(site_agent(r))}__{slug(r['scenario'])}"
        exported = export_run(r, sc)
        cards.setdefault(sc.id, sc.card(exported["episode"]["start"], exported["episode"]["end"]))
        path = SITE_DATA / "runs" / f"{key}.js"
        write_js(path, "AGRI_RUNS", exported, key=key)
        total += path.stat().st_size
        run_index.append({"key": key, "agent": exported["agent"], "scenario": r["scenario"], "model": r.get("model"),
                          "profit_usd": r["total_reward"], "yield_kg_ha": r.get("final_yield_kg_ha"), "tag": None,
                          "tool_calls": exported["tool_calls"], "usage": exported["usage"], "timestamp": r["_mtime"],
                          "has_trace": True, "has_reasoning": bool(exported["thoughts"]), "has_calls": False,
                          "error": False, "latest": True, "file": f"data/runs/{key}.js"})
    for sid, sc in scenarios.items():  # scenarios without runs still get a card
        cards.setdefault(sid, sc.card(f"{sc.year}-10-01", f"{sc.year + 1}-09-30"))
    lb, diag = leaderboard(everything, cards)
    index = {
        "generated": dt.datetime.now().isoformat(timespec="seconds"), "currency": "USD", "version": None,
        "formula": {"headline": "Averages over the 100 test scenarios",
                    "score": "Score = (agent - do nothing) / (best known - do nothing), at least 0, on the season reward: grain revenue minus nitrogen and water, in USD per hectare"},
        "scenarios": list(cards.values()), "leaderboard": lb, "diagnostics": diag, "runs": run_index, "v0": [],
    }
    write_js(SITE_DATA / "index.js", "AGRI_INDEX", index)
    total += (SITE_DATA / "index.js").stat().st_size
    print(f"exported {len(run_index)} runs over {len(cards)} scenario(s), {total / 1e6:.2f} MB -> {SITE_DATA.relative_to(ROOT)}/")
    for a in lb["order"]:
        ag = lb["agents"][a]
        print(f"  {a:<45} {ag['profit_per_ha_season']:>9,.2f} USD/ha  score {ag['score']}")


if __name__ == "__main__":
    main()
