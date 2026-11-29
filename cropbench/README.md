# cropbench

The benchmark layer on top of `wofost_gym`: scenarios, agents and a runner that scores one agent
on one scenario for one season.

- `scenarios/`: one YAML per scenario. A scenario is a `wofost_gym` config for a single field with
  weekly decisions and 2023 prices as reward weights, so the season reward is USD per hectare.
- `agents/`: `do_nothing` (the floor, reward 0), `standard_practice` (Dutch winter-wheat
  schedule, the reference score of 1.0) and `llm` (one chat completion per week through any
  OpenAI-compatible endpoint, reply = one action name). An agent is a class with `reset()` and
  `act(obs, date, env) -> action index`.
- `run.py`: runs one agent on one scenario and writes `results/<scenario>/<agent>.json` with every
  week's date, observation, action and reward, plus the season total.
- `search.py`: finds the best-known schedule for a scenario by batched search (the ceiling) and
  writes `results/<scenario>/best_known.json` in the same format.
- `../scripts/export_site_data.py` and `../site/`: the static site over `results/` (leaderboard, replay,
  steps, model pages); see "Site" below.

```bash
python -m cropbench.run --scenario cropbench/scenarios/wheat_nl_2016.yaml --agent do_nothing
python -m cropbench.run --scenario cropbench/scenarios/wheat_nl_2016.yaml --agent standard_practice
python -m cropbench.run --scenario cropbench/scenarios/wheat_nl_2016.yaml --agent llm --model openai/openai/gpt-6.1-sol
python -m cropbench.search --scenario cropbench/scenarios/wheat_nl_2016.yaml            # CPU, 2048 x 30 x 3 seeds, ~7 min
python -m cropbench.search --scenario cropbench/scenarios/wheat_nl_2016.yaml --device cuda --pop 65536
```

## Reward and prices

The score is the season total of `wofost_gym`'s per-step reward
(`wofost_gym/wofost_gym/wofost_env.py`, `_reward`):

```
reward_t = yield_weight * (TWSO_t - TWSO_{t-1}) - irrigation_cost * cm_irrigated_t - fertilizer_cost * kgN_applied_t
```

TWSO is grain dry matter in kg/ha. The three weights default to 1.0, 0, 0 in
`_config/_env_config/default.yaml`, i.e. plain kg of grain. The scenario overrides them with 2023
prices so the season total is **USD per hectare**:

| weight | value | source |
|---|---|---|
| `yield_weight` | 0.28 USD/kg DM | FAOSTAT producer price, wheat, Netherlands, 2023: 239.5 USD/t fresh grain, divided by 0.86 kg DM per kg grain (14 % grain moisture) |
| `fertilizer_cost` | 0.78 USD/kg N | World Bank Commodity Markets (Pink Sheet), urea f.o.b. Black Sea, 2023 average 358 USD/t, at 46 % N: 358 / 1000 / 0.46 |
| `irrigation_cost` | 25 USD/cm | 2.5 USD per mm-ha. Placeholder: no public Dutch source yet; irrigation of winter wheat in NL is rare |

Worked example, `standard_practice`: 8,602 kg DM/ha * 0.28 = 2,409 USD, minus 180 kg N * 0.78 =
140 USD, no irrigation, total 2,268 USD/ha (small differences come from rounding the yield).

What the score does **not** include: seed, machinery, fuel, labour, land, crop protection, drying,
insurance, subsidies, and application costs beyond the price of N and water. It is a gross margin
over nitrogen and water, not farm profit. It also does not price nitrogen leaching or other
externalities; the environment exposes the state needed to add those later. Known limits of the
price inputs: the N price is f.o.b. urea, farm-gate N in the Netherlands is higher; the wheat price
is a national annual average, not a 2017 harvest-time price; the water price is a placeholder.

Agents are compared as a ratio to `standard_practice` on the same scenario, so a uniform price
change leaves rankings intact; relative prices (N versus grain) do affect what the best schedule is.

## First results

`wheat_nl_2016` (winter wheat, Wageningen, Oct 2016 to Sep 2017, NWLP_CWB_CNB):

| agent | yield kg DM/ha | N kg/ha | reward USD/ha | ratio | gap closed |
|---|---|---|---|---|---|
| do_nothing | 0 | 0 | 0 | 0.00 | |
| standard_practice | 8,602 | 180 | 2,268 | 1.00 | 0.00 |
| llm: nvidia/nvidia/nemotron-3.5-super-vl | 9,473 | 300 | 2,418 | 1.07 | 0.24 |
| llm: openai/openai/gpt-6.1-sol | 10,539 | 360 | 2,670 | 1.18 | 0.64 |
| best_known | 11,688 | 480 | 2,898 | 1.28 | 1.00 |

Ratio = reward / standard_practice. Gap closed = (reward - standard_practice) / (best_known -
standard_practice). LLM runs are one attempt each at temperature 0, direct mode (no tools, no
memory beyond the list of its own past actions), via NVIDIA Inference.

Standard practice sowed 15 Oct, applied 60 kg N on 4 Feb, 4 Mar and 1 Apr, and harvested at
maturity on 29 Jul. The best-known schedule sowed 22 Oct, applied 480 kg N in twelve doses from
December to July, never irrigated, and harvested on 2 Sep (the crop had matured on 29 Jul; waiting
costs nothing here). Agents are reported as the ratio to standard practice and as the fraction of
the gap to best-known they close.

## Best-known schedule

`search.py` is a cross-entropy method over open-loop schedules: a planting week, a harvest week (or
none), and one input action per week (no-op, an irrigation amount or an N amount). Each generation
samples `pop` schedules from the current distribution, runs them as one batch of fields, and moves
the distribution toward the best 5 %. Plant and harvest are sampled as single weeks, not per-week
coin flips: with a few percent chance of harvesting in every week, most samples kill the crop early
and the search stalls. The run above used 2,048 schedules x 30 generations x 3 seeds on a laptop
CPU (6 min). All three seeds ended within 0.02 USD/ha of each other (2,898.11 / 2,898.13 /
2,898.13), and a final hill-climb over all 416 single-week changes to the winner found no
improvement, so the schedule is a verified 1-opt local optimum. It is still a lower bound on the
true optimum, not a proof of it (the search is stochastic; multi-week changes are not enumerated).

Two things the ceiling says about the scenario. First, 480 kg N/ha is far above practice (the EU
nitrate rules cap Dutch winter wheat near 245 kg N/ha) and is only profitable because N is priced
at the f.o.b. urea price with no leaching penalty; a farm-gate N price or a nitrate cost would pull
the ceiling toward realistic rates. Second, the 2016/17 season at Wageningen needed no irrigation.

Running `search.py` also found and fixed a bug in `wofost_gym`: `reset()` carried the previous
season's final yield into the next season, so the first growth step after a reset was charged for
it (a second season on the same env scored 0 instead of 1,522). Single-episode runs were not
affected; repeated rollouts and autoreset RL training were. Regression test:
`wofost_gym/tests/test_crop_calendar_actions.py::test_reset_starts_from_zero_yield`.

## LLM agent

`agents/llm.py`. The system prompt states the field, the price of grain, N and water, the meaning
of each observation variable, the nine actions and the rules (one planting per season, harvest
needs a crop, nothing is lost by not harvesting). Each week the model gets the date, the
observation and its own past actions, and must answer with one action name; the last valid action
name in the reply counts, anything else is `noop` and flagged. Prompts, replies, token counts and
invalid-reply counts are in the result file.

### Running it

The agent needs an API key for an OpenAI-compatible chat endpoint. Nothing in the repository holds
one: `.env` is gitignored, `.env.example` is the template.

```bash
pip install openai                       # into the same environment as wofost_gym
cp .env.example .env && chmod 600 .env   # then put your key in it
python -m cropbench.run --scenario cropbench/scenarios/wheat_nl_2016.yaml --agent llm --model openai/openai/gpt-6.1-sol
```

| variable | meaning |
|---|---|
| `NVIDIA_API_KEY` | key for NVIDIA Inference (default endpoint). It must be a LiteLLM virtual key starting with `sk-`; an NGC `nvapi-` key is rejected |
| `NVIDIA_BASE_URL` | endpoint, default `https://inference-api.nvidia.com/v1` |
| `OPENAI_API_KEY`, `OPENAI_BASE_URL` | used when the NVIDIA ones are unset, for any other OpenAI-compatible server (OpenAI, vLLM, ...) |

Variables are read from the shell first, then from `CropBench/.env` (`KEY=VALUE` lines) for any
that are unset. `--base-url` on the command line overrides both. Model ids are whatever the
endpoint expects (`nvidia/nvidia/nemotron-3.5-super-vl`, `openai/openai/gpt-6.1-sol`, ...). The
result goes to `results/<scenario>/llm_<model>.json`; it contains prompts and replies, never keys.

Both models planted on day one, fertilized only in spring and never irrigated. Nemotron harvested
a week before maturity (DVS 1.90) and lost yield to that; GPT-6.1-sol harvested at maturity and
applied more N. Neither found the ceiling's autumn/winter N applications. Nemotron's replies are
long (68k output tokens for 52 decisions; with a 4,000-token reply cap, 6 of 52 replies came back
empty and it scored 2,072); GPT-6.1-sol answered in 1.6k tokens total.

## Site

`site/` is a static site over the results: a leaderboard with ratio and gap closed, a scenario
card per YAML, a day-by-day replay of any run on a pixel farm next to a second run (with the
LLM's weekly replies), a steps page (swimlanes, decision graphs, deviation from a reference run)
and a page per agent. It reads `site/data/*.js`, which `scripts/export_site_data.py` builds from
`results/<scenario>/*.json` and the scenario YAMLs. No build step and no server-side code; the
data files are JavaScript so the pages also open from `file://`.

```bash
.venv/bin/python scripts/export_site_data.py      # results/ + scenarios -> site/data/
python3 -m http.server 8769 --directory site        # then open http://localhost:8769
```

Run the export after every new run or scenario and commit `site/data/` with it; the site then
works as a GitHub Pages checkout of `site/`. Runs are weekly, so the export interpolates the
weekly observations to days for the animation and takes daily rain and temperature from the
scenario's weather provider (the first export downloads the NASA POWER file if it is not cached).
Agents named `llm_<model>` in `results/` appear as `llm:<model>` on the site; `best_known` is
shown as the search ceiling, not ranked as a contestant.

Next: a Harbor adapter under `tasks/`.
