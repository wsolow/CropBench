"""LLM agent, direct mode: one chat completion per week, the reply is one action name.

The model gets a system prompt describing the field, the actions, the prices and the score, and
each week a message with the date, the observation and what it has done so far. It answers with
exactly one action name (``noop``, ``fertilization:60``, ``plant``, ...). A reply without a valid
action name counts as ``noop`` and is flagged in the log. Prompts and replies are kept in the
episode log, so a run can be audited and replayed.

Any OpenAI-compatible chat endpoint works. Defaults: NVIDIA Inference
(``https://inference-api.nvidia.com/v1``), key from ``NVIDIA_API_KEY`` or ``OPENAI_API_KEY``;
``CropBench/.env`` (``KEY=VALUE`` lines, see ``.env.example``) is read if present, shell variables
take precedence. Model ids are the endpoint's, e.g. ``nvidia/nvidia/nemotron-3.5-super-vl``.
"""

from __future__ import annotations

import os
import re
from pathlib import Path

from . import Agent, register

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_BASE_URL = "https://inference-api.nvidia.com/v1"

SYSTEM = """You manage one {field} ({model}). You decide once a week.
Your score is the season's profit in USD per hectare: {yield_price} USD per kg of {product} dry matter
produced, minus {costs}. There are no other costs. The season runs from {season}.

Each week you see: the date, DVS (crop development stage: no crop = 0 before planting, 0 at
emergence, 1 at flowering, 2 at maturity), LAI (leaf area index), TAGP (total above-ground biomass,
kg/ha), TWSO ({product} dry matter, kg/ha, this is what you are paid for), SM (root-zone soil moisture,
volume fraction), NAVAIL (mineral nitrogen available in the soil, kg/ha), and last week's weather:
TMIN and TMAX (daily minimum and maximum air temperature, deg C), RAIN (cm/day) and IRRAD (solar
radiation, J/m2/day).

Actions, exactly one per week ({units}):
{actions}

Rules: {rules}

Reply with the action name only, on its own line, nothing else."""

# TWSO is the storage organs: grain, unless listed here
PRODUCT = {"potato": ("tuber", "tubers"), "sugarbeet": ("root", "roots"), "cotton": ("seed cotton", "seed cotton"),
           "groundnut": ("pod", "pods"), "rapeseed": ("seed", "seeds"), "sunflower": ("seed", "seeds")}


def scenario_prompt(scenario: Path, env) -> dict:
    """The scenario-specific parts of SYSTEM, from the scenario YAML's header line
    ("# CropBench scenario: <crop>, <place>, <season>, ..."), its agromanagement file and its reward."""
    import yaml

    head = scenario.read_text().splitlines()[0].split(":", 1)[-1].split(", ")
    cfg, rc, cal = env.cfg, env.cfg.reward, env.cfg.action.calendar
    agro = yaml.safe_load((Path(cfg.data.agromanagement) / cfg.agromanagement).read_text())["AgroManagement"]
    start, end = next(iter(agro[0])), next(iter(agro[-1]))
    crop = agro[0][start]["CropCalendar"]
    product, kept = PRODUCT.get(crop["crop_name"], ("grain", "grain"))
    is_ = "are" if kept.endswith("s") else "is"
    names = env.action_names
    irrigates = any(n.startswith("irrigation") for n in names)

    costs = f"{rc.fertilizer_cost} USD per kg of nitrogen applied"
    costs += f" and {rc.irrigation_cost} USD per cm of irrigation" if irrigates else " (there is no irrigation)"
    rules = ["Planting works once per season."]
    if cal.finish_at_maturity:
        rules.append(f"A crop not harvested by maturity ends there, and the {kept} {is_} kept.")
    else:
        rules.append(f"A crop that is still standing {crop['max_duration']} days after planting is ended by the calendar.")
    rules.append(f"Harvest only works while a crop is in the field, and the {kept} already counted {is_} not lost if you do not harvest.")
    rules.append("Fertilizer and water applied before planting still cost money. Nothing is planted at the start.")
    if rc.max_n != float("inf"):
        rules.append(f"Nitrogen limit: in a week where an application takes the season's total N over {rc.max_n:g} kg/ha, the reward "
                     f"is -{rc.threshold_penalty:,.0f} USD per kg applied that week, instead of the normal one.")
    if irrigates and rc.max_irrigation != float("inf"):
        rules.append(f"Water limit: in a week where irrigation takes the season's total over {rc.max_irrigation:g} cm, the reward "
                     f"is -{rc.threshold_penalty:,.0f} USD per cm applied that week, instead of the normal one.")
    if rc.runoff_penalty > 0:
        rules.append("Fertilizer lands on the soil surface first and heavy rain can wash it off: a week in which N runs off "
                     f"scores -{rc.runoff_penalty:,.0f} USD per kg of N lost instead of its reward.")
    return {"field": f"{head[0].strip()} field at {head[1].strip()}" if len(head) > 1 else "field",
            "units": "irrigation in cm, fertilization in kg N/ha" if irrigates else "fertilization in kg N/ha",
            "product": product, "costs": costs, "season": f"{start:%-d %B} to {end:%-d %B}",
            "rules": " ".join(rules)}


def load_dotenv(path: Path = ROOT / ".env") -> None:
    if not path.exists():
        return
    for line in path.read_text().splitlines():
        line = line.strip().removeprefix("export ").strip()
        if line and not line.startswith("#") and "=" in line:
            k, v = line.split("=", 1)
            os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))


@register
class LLM(Agent):
    name = "llm"

    def __init__(self, model: str, scenario: Path, base_url: str | None = None, api_key_env: str | None = None,
                 temperature: float | None = 0.0, max_tokens: int = 8000):
        from openai import OpenAI

        load_dotenv()
        base_url = base_url or os.environ.get("NVIDIA_BASE_URL") or os.environ.get("OPENAI_BASE_URL") or DEFAULT_BASE_URL
        key = os.environ.get(api_key_env) if api_key_env else None
        key = key or os.environ.get("NVIDIA_API_KEY") or os.environ.get("OPENAI_API_KEY")
        if not key:
            raise RuntimeError("no API key: set NVIDIA_API_KEY or OPENAI_API_KEY (or CropBench/.env, see .env.example)")
        if "inference-api.nvidia.com" in base_url and not key.startswith("sk-"):
            alt = os.environ.get("OPENAI_API_KEY", "")
            if not alt.startswith("sk-"):
                raise RuntimeError("NVIDIA Inference needs a LiteLLM virtual key starting with 'sk-' (an NGC 'nvapi-' key is rejected)")
            key = alt
        self.client = OpenAI(base_url=base_url, api_key=key, timeout=600, max_retries=3)
        self.model, self.temperature, self.max_tokens = model, temperature, max_tokens
        self.scenario = Path(scenario)
        self.usage = {"input_tokens": 0, "output_tokens": 0, "requests": 0, "invalid_replies": 0}

    def reset(self):
        self.week = 0
        self.history: list[str] = []  # "2016-10-15 plant"
        self.last_info = None

    def act(self, obs, date, env):
        names = env.action_names
        if self.week == 0:
            rc = env.cfg.reward
            self.system = SYSTEM.format(model=env.cfg.model_config, yield_price=rc.yield_weight,
                                        actions="\n".join(f"- {n}" for n in names), **scenario_prompt(self.scenario, env))
        vars_ = [v.name for v in env.cfg.observation.variables]
        obs_txt = ", ".join(f"{n} {float(x):.3g}" for n, x in zip(vars_, obs))
        done = ", ".join(self.history) if self.history else "nothing yet"
        user = f"Week {self.week}, {date.isoformat()} ({date.strftime('%A')}).\nObservation: {obs_txt}.\nActions so far: {done}.\nYour action for this week?"
        r = self.complete([{"role": "system", "content": self.system}, {"role": "user", "content": user}])
        reply = (r.choices[0].message.content or "").strip()
        if r.usage:
            self.usage["input_tokens"] += r.usage.prompt_tokens or 0
            self.usage["output_tokens"] += r.usage.completion_tokens or 0
        self.usage["requests"] += 1

        a, valid = self.parse(reply, names)
        if not valid:
            self.usage["invalid_replies"] += 1
        if names[a] != "noop":
            self.history.append(f"{date.isoformat()} {names[a]}")
        self.last_info = {"prompt": user, "reply": reply, "valid": valid}
        self.week += 1
        return a

    def complete(self, messages: list[dict]):
        """One chat completion. Some models (Claude Opus 5.5) reject a temperature: they run at their default."""
        from openai import BadRequestError

        kw = {} if self.temperature is None else {"temperature": self.temperature}
        try:
            return self.client.chat.completions.create(model=self.model, max_tokens=self.max_tokens, messages=messages, **kw)
        except BadRequestError as e:
            if not kw or "temperature" not in str(e):
                raise
            self.temperature = None
            return self.complete(messages)

    @staticmethod
    def parse(reply: str, names: list[str]) -> tuple[int, bool]:
        """Last valid action name in the reply (models that think out loud end with the answer)."""
        text = re.sub(r"<think>.*?</think>", "", reply, flags=re.S)
        found = [(m.start(), n) for n in names for m in re.finditer(rf"(?<![\w:.]){re.escape(n)}(?![\w:.])", text)]
        if not found:
            return names.index("noop"), False
        return names.index(max(found)[1]), True
