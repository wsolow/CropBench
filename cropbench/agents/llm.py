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

SYSTEM = """You manage one winter-wheat field at Wageningen, the Netherlands ({model}). You decide once a week.
Your score is the season's profit in USD per hectare: {yield_price} USD per kg of grain dry matter
produced, minus {n_price} USD per kg of nitrogen applied and {water_price} USD per cm of irrigation.
There are no other costs. The season runs from 1 October to 30 September.

Each week you see: the date, DVS (crop development stage: no crop = 0 before planting, 0 at
emergence, 1 at flowering, 2 at maturity), LAI (leaf area index), TAGP (total above-ground biomass,
kg/ha), TWSO (grain dry matter, kg/ha, this is what you are paid for), SM (root-zone soil moisture,
volume fraction), NAVAIL (mineral nitrogen available in the soil, kg/ha), and last week's weather:
TMIN and TMAX (daily minimum and maximum air temperature, deg C), RAIN (cm/day) and IRRAD (solar
radiation, J/m2/day).

Actions, exactly one per week:
{actions}

Rules: planting works once per season; a crop that is still standing 330 days after planting is
ended by the calendar; harvest only works while a crop is in the field, and the grain already
counted is not lost if you do not harvest. Fertilizer and water applied before planting still cost
money. Nothing is planted at the start.

Reply with the action name only, on its own line, nothing else."""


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

    def __init__(self, model: str, base_url: str | None = None, api_key_env: str | None = None,
                 temperature: float = 0.0, max_tokens: int = 8000):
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
        self.usage = {"input_tokens": 0, "output_tokens": 0, "requests": 0, "invalid_replies": 0}

    def reset(self):
        self.week = 0
        self.history: list[str] = []  # "2016-10-15 plant"
        self.last_info = None

    def act(self, obs, date, env):
        names = env.action_names
        if self.week == 0:
            rc = env.cfg.reward
            self.system = SYSTEM.format(model=env.cfg.model_config, yield_price=rc.yield_weight, n_price=rc.fertilizer_cost,
                                        water_price=rc.irrigation_cost, actions="\n".join(f"- {n}" for n in names))
        vars_ = [v.name for v in env.cfg.observation.variables]
        obs_txt = ", ".join(f"{n} {float(x):.3g}" for n, x in zip(vars_, obs))
        done = ", ".join(self.history) if self.history else "nothing yet"
        user = f"Week {self.week}, {date.isoformat()} ({date.strftime('%A')}).\nObservation: {obs_txt}.\nActions so far: {done}.\nYour action for this week?"
        r = self.client.chat.completions.create(
            model=self.model, temperature=self.temperature, max_tokens=self.max_tokens,
            messages=[{"role": "system", "content": self.system}, {"role": "user", "content": user}])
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

    @staticmethod
    def parse(reply: str, names: list[str]) -> tuple[int, bool]:
        """Last valid action name in the reply (models that think out loud end with the answer)."""
        text = re.sub(r"<think>.*?</think>", "", reply, flags=re.S)
        found = [(m.start(), n) for n in names for m in re.finditer(rf"(?<![\w:.]){re.escape(n)}(?![\w:.])", text)]
        if not found:
            return names.index("noop"), False
        return names.index(max(found)[1]), True
