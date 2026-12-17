# cropbench

The benchmark layer on top of `wofost_gym`: scenarios, agents and a runner that scores one agent
on one scenario for one season.

- `scenarios/`: one YAML per scenario. A scenario is a `wofost_gym` config for a single field with
  weekly decisions and 2023 prices as reward weights, so the season reward is USD per hectare.
- `agents/`: `do_nothing` (the floor: sows in the standard window from 15 October, then leaves
  the crop alone with no N, no water and no harvest, like WOFOSTGym's default envs where the
  calendar sows), `standard_practice` (Dutch winter-wheat schedule, the reference score of 1.0) and `llm` (one chat completion per week through any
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
| `fertilizer_cost` | 2.80 USD/kg N | CropGym's N penalty, beta = 10 kg grain per kg N (`gym-crop/gym_crop/envs/fertilization_env.py` in WUR-AI/crop-gym), times 0.28. The market price is 0.78 (World Bank Pink Sheet, urea f.o.b. Black Sea, 2023 average 358 USD/t at 46 % N); the rest stands in for the environmental cost of N |
| `irrigation_cost` | 25 USD/cm | 2.5 USD per mm-ha. Placeholder: no public Dutch source yet; irrigation of winter wheat in NL is rare |

`wheat_nl_2016` also has two N penalties and a different soil N model, all from WOFOSTGym:

- **N limit.** Any N applied once the season total is over 245 kg/ha scores -10,000 USD per kg
  instead of that week's reward (`reward.max_n`, like WOFOSTGym's
  `RewardFertilizationThresholdWrapper`). 245 kg is the Dutch application standard for winter
  wheat on clay. `reward.max_irrigation` does the same for water and is off.
- **Soil N surface pool**, ported into our classic N balance (`wofost/wofost/soil/n_soil_dynamics.py`,
  on with the site parameter `N_SURFACE: 1`). Fertilizer lands on the surface and soaks into the
  soil at 90 % a day, at most 20 kg/ha a day. While it's on the surface, part of it washes off on
  days with surface water runoff (up to 40 % a day at 5 cm of runoff). Soil N the crop can use is
  capped at 50 kg/ha, and anything above that is lost. Values are WOFOSTGym's defaults
  (`env_config/soil/oregon.yaml`). One change from theirs: runoff can't take more than what's left
  on the surface, so the pool can't go negative.
- **Runoff penalty.** A week with any N runoff scores -100,000 USD per kg lost instead of its
  reward (`reward.runoff_penalty`, like WOFOSTGym's `RewardLimitedRunoffWrapper`). WOFOSTGym checks
  only the last day of each step; we count the whole week.

All of these are off in `wofost_gym`'s own defaults; the scenario turns them on.
`wheat_nl_nopenalty_2016` is the earlier setup without them (N at 0.78, no limit, classic soil N).

Worked example, `standard_practice`: 6,243 kg DM/ha * 0.28 = 1,748 USD, minus 180 kg N * 2.80 =
504 USD, no irrigation, total 1,244 USD/ha.

What the score does **not** include: seed, machinery, fuel, labour, land, crop protection, drying,
insurance, subsidies, and application costs beyond the price of N and water. It is a gross margin
over nitrogen and water, not farm profit. N runoff is penalized but N leaching to groundwater is
not modelled. Known limits of the price inputs: the wheat price is a national annual average, not
a 2017 harvest-time price; the water price is a placeholder.

## Reward against doing nothing (CropGym style)

The crop grows even if you never fertilize, so profit gives credit for growth the agent had
nothing to do with. CropGym (Overweg et al. 2021, arXiv:2104.04326) fixes this by only paying for
the extra growth over a crop that got no fertilizer. We do the same:

```
reward_vs_no_inputs_t = yield_weight * (dTWSO_t - dTWSO*_t) - irrigation_cost * cm_t - fertilizer_cost * kgN_t
```

TWSO* is the grain of the `do_nothing` crop on the same field in the same weather: sown in the
standard window, then no N, no water and no harvest. So `do_nothing` scores exactly 0 on this
reward.
`cropbench/baseline.py` simulates it for every weather year at the location (42 seasons,
1984/85 to 2025/26, one batch, about 10 s) and caches the weekly grain per year in
`results/<scenario>/no_inputs_baseline.json`. The cache is rebuilt when the scenario config changes.
`run.py` logs this reward next to the profit for every week, plus a season total.

The baseline doesn't depend on what the agent does. Over a season it just subtracts a fixed amount
for that weather year (1,522 USD/ha for 2016/17, i.e. 5,436 kg/ha of no-input grain), so the best
schedule and the agent ranking are the same as with profit. What changes is the weekly signal,
which now says whether that week's inputs paid off. That should help RL training. We still report
profit as the score.

## Results

`wheat_nl_2016` (winter wheat, Wageningen, Oct 2016 to Sep 2017, NWLP_CWB_CNB), with the N
penalties:

| agent | yield kg DM/ha | N kg/ha | reward USD/ha |
|---|---|---|---|
| do_nothing | 5,436 | 0 | 1,522 |
| standard_practice | 6,243 | 180 | 1,244 |
| best_known | 9,613 | 240 | 2,020 |

Standard practice now earns less than doing nothing. It puts down 60 kg at a time, which goes over
the 50 kg soil ceiling, so part of each dose is lost: its yield drops from 8,602 to 6,243 kg/ha.
So the ratio to standard practice means nothing on this scenario, and the site leaves it blank.
The best-known schedule gets around the ceiling by splitting 240 kg into 30 and 60 kg doses from
mid-April to early June, after sowing on 29 Oct. The LLM agents haven't been run on it yet.

`wheat_nl_nopenalty_2016`, the earlier setup without the penalties:

| agent | yield kg DM/ha | N kg/ha | reward USD/ha | ratio | gap closed |
|---|---|---|---|---|---|
| do_nothing | 5,436 | 0 | 1,522 | 0.00 | |
| standard_practice | 8,602 | 180 | 2,268 | 1.00 | 0.00 |
| llm: nvidia/nvidia/nemotron-3.5-super-vl | 9,473 | 300 | 2,418 | 1.20 | 0.24 |
| llm: openai/openai/gpt-6.1-sol | 10,539 | 360 | 2,670 | 1.54 | 0.64 |
| best_known | 11,688 | 480 | 2,898 | 1.84 | 1.00 |

Ratio = (reward - do_nothing) / (standard_practice - do_nothing), the same as the site. Gap
closed = (reward - standard_practice) / (best_known - standard_practice). LLM runs are one attempt
each at temperature 0, direct mode (no tools, no memory beyond the list of its own past actions),
via NVIDIA Inference.

Standard practice sowed 15 Oct, applied 60 kg N on 4 Feb, 4 Mar and 1 Apr, and harvested at
maturity on 29 Jul. The best-known schedule sowed 22 Oct, applied 480 kg N in twelve doses from
December to July, never irrigated, and harvested on 2 Sep (the crop had matured on 29 Jul; waiting
costs nothing here).

## What each N penalty does

480 kg N/ha is far above Dutch practice (150 to 200). Two more scenarios add the penalties one at
a time, so we can see what each does:

| scenario | adds | best-known N kg/ha | yield kg DM/ha | reward USD/ha | standard_practice USD/ha |
|---|---|---|---|---|---|
| wheat_nl_nopenalty_2016 | nothing | 480 | 11,688 | 2,898 | 2,268 |
| wheat_nl_beta10_2016 | N at 2.80 USD/kg | 330 | 10,808 | 2,102 | 1,905 |
| wheat_nl_capped_2016 | + 245 kg limit | 240 | 9,753 | 2,059 | 1,905 |
| wheat_nl_2016 | + surface pool and runoff penalty | 240 | 9,613 | 2,020 | 1,244 |

- The price alone isn't enough: at 330 kg, WOFOST still turns one more kg of N into more than 10
  kg of grain. WOFOST's classic soil N model loses the same share of every dose however big it is,
  so more N keeps paying off. The limit is what holds N at 240.
- Runoff almost never happens: 2016/17 at Wageningen has 16 days with surface runoff, and
  fertilizer soaks in within about four days. Of a 90 kg dose given in any one week of the
  season, only one week (9 September) loses any N (0.2 kg). The 50 kg soil ceiling matters much
  more.
- The searches with penalties are less settled than the one without. Seeds ended at 2,096 /
  2,098 / 2,094 (beta10), 2,021 / 2,034 / 2,023 (capped) and 1,965 / 1,959 / 1,995 (default), and
  single-week changes then added up to 25. Treat these as lower bounds. The capped schedule also
  puts 30 kg of N down before sowing, which the classic N balance keeps in the soil.

## Best-known schedule

`search.py` is a cross-entropy method over open-loop schedules: a planting week, a harvest week (or
none), and one input action per week (no-op, an irrigation amount or an N amount). Each generation
samples `pop` schedules from the current distribution, runs them as one batch of fields, and moves
the distribution toward the best 5 %. Plant and harvest are sampled as single weeks, not per-week
coin flips: with a few percent chance of harvesting in every week, most samples kill the crop early
and the search stalls. On `wheat_nl_nopenalty_2016` it used 2,048 schedules x 30 generations x 3 seeds on
a laptop CPU (6 min). All three seeds ended within 0.02 USD/ha of each other (2,898.11 / 2,898.13 /
2,898.13), and a final hill-climb over all 416 single-week changes to the winner found no
improvement, so the schedule is a verified 1-opt local optimum. It is still a lower bound on the
true optimum, not a proof of it (the search is stochastic; multi-week changes are not enumerated).

That schedule used 480 kg N/ha, far above practice, which is why `wheat_nl_2016` now has the N
penalties (see above). The 2016/17 season at Wageningen needed no irrigation in any scenario.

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
