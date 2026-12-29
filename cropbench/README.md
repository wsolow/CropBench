# cropbench

The benchmark layer on top of `wofost_gym`: scenarios, agents and a runner that scores one agent
on one scenario for one season.

- `scenarios/`: one YAML per scenario. A scenario is a `wofost_gym` config for a single field with
  weekly decisions and 2023 prices as reward weights, so the season reward is USD per hectare.
  Nine are written by hand: winter wheat in the Netherlands (the default and three variants that add
  the N penalties one at a time) and five other crops and regions (see "More crops and regions").
- `catalog.yaml`, `catalog.py`: the full set, 3,098 scenarios from 76 crop and region pairs, with a
  training split and a frozen test set of 100 (see "The scenario set").
- `agents/`: `do_nothing` (the floor: sows in the scenario's standard window, then leaves the crop
  alone with no N, no water and no harvest, like WOFOSTGym's default envs where the calendar
  sows), `standard_practice` (the region's usual schedule, for comparison) and `llm`
  (one chat completion per week through any OpenAI-compatible endpoint, reply = one action name).
  Sowing windows and standard schedules are in `PRACTICES` in `agents/__init__.py`, one per crop
  and region. An agent is a class with `reset()` and `act(obs, date, env) -> action index`.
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
python -m cropbench.search --scenario cropbench/scenarios/wheat_nl_2016.yaml            # CPU, 1024 x 25 x 2 seeds x 2 starts, ~8 min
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

**The crop ends at maturity.** The agent decides when to harvest, but a crop it hasn't harvested
ends at maturity (DVS 2) as in WOFOST, with its grain kept (`action.calendar.finish_at_maturity`,
on in every scenario, off in `wofost_gym`'s defaults). Without it the crop stays in the field and
keeps adding grain for as long as it has green leaves, which WOFOSTGym's harvest envs also allow.

Worked example, `standard_practice`: 5,916 kg DM/ha * 0.28 = 1,656 USD, minus 180 kg N * 2.80 =
504 USD, no irrigation, total 1,152 USD/ha.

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
for that weather year (1,439 USD/ha for 2016/17, i.e. 5,141 kg/ha of no-input grain), so the best
schedule and the agent ranking are the same as with profit. What changes is the weekly signal,
which now says whether that week's inputs paid off. That should help RL training. We still report
profit as the score.

## Score

```
score = (agent - do_nothing) / (best_known - do_nothing), at least 0
```

per scenario, in USD per hectare, then averaged over the scenarios. Doing nothing scores 0 and the
best-known schedule 1.

- **Why not standard practice as the 1.0?** It beats doing nothing on only 22 of the 100 test
  scenarios, so it can't set the scale. It is still listed for comparison.
- **Why at least 0?** One kg of N lost to runoff costs 100,000 USD, so a single bad week would swamp
  any average. Such a run scores 0 instead.
- **Broken rules are counted next to the score:** scenarios where the agent went over the season N
  limit, and where N ran off. So is the number of scenarios where it did worse than doing nothing.
- **Above 1 is possible.** The best-known schedule comes from a search, so it is a lower bound. An
  agent that beats it has found a better one.
- **Same scenarios for everyone.** `python -m cropbench.score` prints the test set; agents that ran
  only part of it are listed last. The site averages over the test scenarios that every agent ran.

## Results

`wheat_nl_2016` (winter wheat, Wageningen, Oct 2016 to Sep 2017, NWLP_CWB_CNB), with the N
penalties:

| agent | yield kg DM/ha | N kg/ha | reward USD/ha |
|---|---|---|---|
| do_nothing | 5,141 | 0 | 1,439 |
| standard_practice | 5,916 | 180 | 1,152 |
| llm: openai/openai/gpt-6.1-sol | 8,264 | 240 | 1,642 |
| llm: nvidia/nvidia/nemotron-3.5-super-vl | 8,809 | 240 | 1,795 |
| best_known | 9,686 | 240 | 2,040 |

Standard practice earns less than doing nothing. It puts down 60 kg at a time, which goes over
the 50 kg soil ceiling, so part of each dose is lost: its yield drops from 8,257 to 5,916 kg/ha.
The best-known schedule sows on 19 Nov and gets around the ceiling by splitting 240 kg into 30
and 60 kg doses from mid-April to early June. Both LLMs also used 240 kg and stayed under the limit.

`wheat_nl_nopenalty_2016`, the earlier setup without the penalties:

| agent | yield kg DM/ha | N kg/ha | reward USD/ha | score |
|---|---|---|---|---|
| do_nothing | 5,141 | 0 | 1,439 | 0.00 |
| standard_practice | 8,257 | 180 | 2,171 | 0.51 |
| llm: nvidia/nvidia/nemotron-3.5-super-vl | 9,473 | 300 | 2,418 | 0.68 |
| llm: openai/openai/gpt-6.1-sol | 10,154 | 360 | 2,562 | 0.79 |
| best_known | 11,502 | 450 | 2,870 | 1.00 |

LLM runs are one attempt
each at temperature 0, direct mode (no tools, no memory beyond the list of its own past actions),
via NVIDIA Inference. They were run before the crop ended at maturity; their rewards were
recomputed by replaying their actions (each file says so). Nemotron harvested before maturity, so
its score didn't change. GPT-6.1-sol harvested the week after maturity, so the grain the crop added
in those days no longer counts (it scored 2,670 before).

Standard practice sowed 15 Oct and applied 60 kg N on 4 Feb, 4 Mar and 1 Apr; the crop matured in
late July. The best-known schedule sowed 19 Nov, applied 450 kg N in ten doses from November to
July and never irrigated.

## What each N penalty does

450 kg N/ha is far above Dutch practice (150 to 200). Two more scenarios add the penalties one at
a time, so we can see what each does:

| scenario | adds | best-known N kg/ha | yield kg DM/ha | reward USD/ha | standard_practice USD/ha |
|---|---|---|---|---|---|
| wheat_nl_nopenalty_2016 | nothing | 450 | 11,502 | 2,870 | 2,171 |
| wheat_nl_beta10_2016 | N at 2.80 USD/kg | 330 | 10,747 | 2,085 | 1,808 |
| wheat_nl_capped_2016 | + 245 kg limit | 240 | 9,693 | 2,042 | 1,808 |
| wheat_nl_2016 | + surface pool and runoff penalty | 240 | 9,670 | 2,036 | 1,152 |

- The price alone isn't enough: at 330 kg, WOFOST still turns one more kg of N into more than 10
  kg of grain. WOFOST's classic soil N model loses the same share of every dose however big it is,
  so more N keeps paying off. The limit is what holds N at 240.
- Runoff almost never happens: 2016/17 at Wageningen has 16 days with surface runoff, and
  fertilizer soaks in within about four days. Of a 90 kg dose given in any one week of the
  season, only one week (9 September) loses any N (0.2 kg). The 50 kg soil ceiling matters much
  more.
- The searches with penalties are less settled than the one without. Seeds ended at 2,082 /
  2,085 / 2,076 (beta10), 2,004 / 2,004 / 1,992 (capped) and 1,935 / 1,936 / 1,965 (default),
  and single-week changes then added up to 71. Treat these as lower bounds. The beta10 and capped
  schedules also put 30 to 60 kg of N down before sowing, which the classic N balance keeps in the
  soil.

## More crops and regions

Five scenarios on other crops, climates and decisions, all with the same N penalties as
`wheat_nl_2016` (fertilizer at 10 x the grain price, a season N limit, WOFOSTGym's soil N model and
runoff penalty) and the default WOFOST soil:

| scenario | crop and place | what it tests |
|---|---|---|
| `maize_us_ne_2022` | irrigated grain maize, Clay Center, Nebraska | water |
| `potato_nl_2018` | ware potato, Lelystad, Flevoland, in a drought year | N and water on a high-value crop |
| `soybean_us_ia_2023` | soybean, Ames, Iowa (usually rain-fed; irrigation is allowed) | not fertilizing: it fixes 80 % of its own N |
| `millet_niger_2023` | rain-fed pearl millet, Sadoré, Niger (no irrigation) | sowing date and low inputs |
| `wheat_us_ks_2022` | winter wheat, Hays, Kansas, in a drought year (usually rain-fed; irrigation is allowed) | the same crop as wheat NL in a dry climate |

Varieties are the closest European calibrations in the WOFOST crop files (there are no US ones).
Grain prices for the US scenarios are USDA season averages; the potato and millet prices, the
water prices and the N limits are placeholders, marked in each YAML.

| scenario | do_nothing kg/ha | do_nothing USD/ha | standard practice kg/ha | standard practice USD/ha | best-known kg/ha | best-known USD/ha |
|---|---|---|---|---|---|---|
| maize_us_ne_2022 | 2,100 | 445 | 4,867 | 560 | 8,755 | 1,384 |
| potato_nl_2018 | 7,613 | 7,842 | 11,275 | 9,300 | 17,839 | 17,181 |
| soybean_us_ia_2023 | 2,684 | 1,406 | 2,684 | 1,406 | 3,860 | 1,985 |
| millet_niger_2023 | 908 | 336 | 908 | 262 | 2,319 | 858 |
| wheat_us_ks_2022 | 318 | 94 | 318 | -84 | 6,563 | 1,270 |

What the best-known schedules do:

- **Sow much earlier than the standard window.** Maize on 19 Feb, potato on 5 Mar, soybean on 12
  Mar. WOFOST doesn't kill a crop with frost (neither does WOFOSTGym), so a longer season only
  helps. Millet goes the other way: it sows a month later, on 16 Jul.
- **Irrigate the Kansas wheat** with 30.5 cm, which turns a failed crop (318 kg/ha with
  no inputs in 2022/23) into 6.5 t/ha. Irrigation is cheap there (7.5 USD/cm). Maize gets 29 cm,
  some of it in winter before sowing; potato 23 cm.
- **Use little N.** Maize 120 kg, potato 60 kg, Kansas wheat 150 kg (its limit), soybean and
  millet none.

Standard practice doesn't beat doing nothing on soybean (no N, so it's the same crop) or millet
(the 20 kg N dose doesn't change the yield). On Kansas
wheat the crop fails either way. The seeds agreed within 1 %, except millet (779 / 858 / 858);
single-week changes then added up to 115 USD (potato).

## The scenario set

`catalog.yaml` lists 18 crops and 26 regions, combined into 76 pairs such as `maize_fr`. A scenario
is a pair plus the year its season starts in: `maize_fr_2009`. With weather from 1984 on, that makes
3,098 scenarios. Every command that takes `--scenario` accepts such an id:

```bash
python -m cropbench.catalog --list          # the pairs
python -m cropbench.catalog --ids test      # the 100 test scenarios
python -m cropbench.run --scenario rice_it_2009 --agent standard_practice
python -m cropbench.catalog --write         # regenerate the pair files after editing catalog.yaml
```

| split | scenarios | what is in it |
|---|---|---|
| training | 1,640 | start years 1984 to 2013, without the held-out crops and regions |
| test: seen pairs | 60 | crops and regions from training, in start years 2015 to 2024 |
| test: held-out regions | 20 | Argentina, Poland, Idaho and Nigeria, in no training scenario |
| test: held-out crops | 20 | rice, chickpea and sunflower, in no training scenario |

The test set is frozen in `splits/test.json`. It covers all 76 pairs and includes the six hand-written
scenarios with the full N penalties. The remaining scenarios are in neither split: start year 2014,
the other test years, and the held-out crops and regions in training years.

- **Rules** are the same as in `wheat_nl_2016`: N costs 10 x the crop price, a season N limit,
  WOFOSTGym's soil N model and runoff penalty, the default soil, and the crop ends at maturity.
- **Checked in every year:** each pair was run with standard practice and with no inputs in all its
  years. The crop reaches maturity in at least 9 years out of 10 in every pair.
- **Missing years:** NASA POWER has gaps around 1988 to 1993 for Ukraine, North Dakota and Idaho.
  Those years are left out (`skip_years`).
- **Still estimates:** all water prices, several N limits and the potato and millet prices.
  `catalog.yaml` gives the source of each number or marks it as a placeholder.
- **One variety per crop**, a WOFOST calibration that is not tuned to each region. So compare agents
  within a scenario, not yields between regions.

## Best-known schedule

Every test scenario was searched from two starting points, with 1,024 schedules x 25 generations x 2
seeds each: one that rarely applies anything, and one that irrigates often. Both apply little N, because
otherwise nearly every early schedule breaks the N limit. One start is not enough: on 11 scenarios the
two differed by more than 5 %, up to 41 % on Texas cotton, and both seeds of one start can agree on the same
poor schedule. The better result is kept, as is an earlier search from evenly random schedules where that
one was better (9 scenarios). `search.best_per_start` in each file has the scores. No agent has beaten one of
these schedules, but they are still lower bounds.

`search.py` is a cross-entropy method over open-loop schedules: a planting week, a harvest week (or
none), and one input action per week (no-op, an irrigation amount or an N amount). Each generation
samples `pop` schedules from the current distribution, runs them as one batch of fields, and moves
the distribution toward the best 5 %. Plant and harvest are sampled as single weeks, not per-week
coin flips: with a few percent chance of harvesting in every week, most samples kill the crop early
and the search stalls. On `wheat_nl_nopenalty_2016` it used 2,048 schedules x 30 generations x 3 seeds on
a laptop CPU (9 min). All three seeds ended at 2,869.60 USD/ha, and a final hill-climb over all
416 single-week changes to the winner found one more step and then nothing, so the schedule is a
verified 1-opt local optimum. It is still a lower bound on the true optimum, not a proof of it (the
search is stochastic; multi-week changes are not enumerated).

That schedule used 450 kg N/ha, far above practice, which is why `wheat_nl_2016` now has the N
penalties (see above). The 2016/17 season at Wageningen needed no irrigation in any scenario.

Running `search.py` also found and fixed a bug in `wofost_gym`: `reset()` carried the previous
season's final yield into the next season, so the first growth step after a reset was charged for
it (a second season on the same env scored 0 instead of 1,522). Single-episode runs were not
affected; repeated rollouts and autoreset RL training were. Regression test:
`wofost_gym/tests/test_crop_calendar_actions.py::test_reset_starts_from_zero_yield`.

## LLM agent

`agents/llm.py`. The system prompt is built from the scenario. It states the crop, place and season,
the price of grain, N and water, the meaning of each observation variable, the actions and the rules
(one planting per season, harvest needs a crop, the crop ends at maturity, and the N limit and runoff
penalty where the scenario has them). Each week the model gets the date, the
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

### Results on the test set

Four models on the 100 test scenarios, one run per scenario (29 Dec 2026, `python -m cropbench.score`):

| agent | score | 95 % range | seen pairs | new regions | new crops | beats doing nothing | over N limit | N runoff |
|---|---|---|---|---|---|---|---|---|
| gpt-6.1-sol | 0.28 | 0.23 to 0.34 | 0.27 | 0.29 | 0.30 | 65 | 0 | 3 |
| claude-opus-5-5 | 0.20 | 0.16 to 0.25 | 0.21 | 0.18 | 0.19 | 59 | 0 | 0 |
| glm-5.3 | 0.16 | 0.11 to 0.21 | 0.13 | 0.17 | 0.25 | 38 | 13 | 3 |
| nemotron-3.5-super-vl | 0.16 | 0.11 to 0.20 | 0.17 | 0.14 | 0.12 | 43 | 0 | 0 |
| standard practice | 0.04 | | 0.04 | 0.06 | 0.04 | 22 | 0 | 6 |

The last three columns count scenarios out of 100. The 95 % range is a bootstrap over scenarios.

- **The order:** GPT-6.1-sol is ahead of Opus 5.5 (by 0.04 to 0.12, paired bootstrap). The other
  gaps between neighbours are within the noise.
- **All are far from the best-known schedule.** On 19 scenarios no model earns more than doing nothing.
- **Water:** on average the best-known schedules irrigate 14 cm. Nemotron uses 4 cm, and its yield is
  under a tenth of the best on 28 scenarios. GLM uses 29 cm and GPT 22 cm.
- **N:** GLM applies the most (124 kg/ha on average, best known 77) and goes over the limit on 13
  scenarios, which score 0.
- **Same prompt and defaults for all.** Temperature is 0, except for Opus 5.5, which doesn't accept
  one. Nemotron gave 65 empty replies in 5,237 weeks (1.2 %), which count as `noop`.
- **Not covered:** repeat runs of the same scenario, so run-to-run variation is unknown.

The six hand-written test scenarios, USD/ha:

| scenario | do_nothing | standard practice | nemotron | gpt-6.1-sol | glm-5.3 | opus-5-5 | best-known |
|---|---|---|---|---|---|---|---|
| `wheat_nl_2016` | 1,439 | 1,152 | 1,795 | 1,642 | 984 | 1,322 | 2,040 |
| `maize_us_ne_2022` | 445 | 560 | 450 | 828 | 881 | 600 | 1,384 |
| `potato_nl_2018` | 7,842 | 9,300 | 7,991 | 13,933 | 14,233 | 13,300 | 17,181 |
| `soybean_us_ia_2023` | 1,406 | 1,406 | 1,904 | 1,866 | 1,826 | 1,867 | 1,985 |
| `millet_niger_2023` | 336 | 262 | 0 | 277 | 336 | 277 | 858 |
| `wheat_us_ks_2022` | 94 | -84 | -274 | 609 | 668 | -134 | 1,270 |

On `wheat_nl_nopenalty_2016` (run earlier, with a prompt written for that field), both models planted on day one, fertilized only in spring and never
irrigated. Nemotron harvested a week before maturity (DVS 1.90) and lost yield to that;
GPT-6.1-sol let the crop mature and applied more N. Neither found the ceiling's autumn/winter N applications. Nemotron's replies are
long (68k output tokens for 52 decisions; with a 4,000-token reply cap, 6 of 52 replies came back
empty and it scored 2,072); GPT-6.1-sol answered in 1.6k tokens total.

## Site

`site/` is a static site over the results: a leaderboard (see "Score"), a scenario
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
