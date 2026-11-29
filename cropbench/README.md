# cropbench

The benchmark layer on top of `wofost_gym`: scenarios, agents and a runner that scores one agent
on one scenario for one season.

- `scenarios/`: one YAML per scenario. A scenario is a `wofost_gym` config for a single field with
  weekly decisions and 2023 prices as reward weights, so the season reward is USD per hectare.
- `agents/`: `do_nothing` (the floor, reward 0) and `standard_practice` (Dutch winter-wheat
  schedule, the reference score of 1.0). An agent is a class with `reset()` and
  `act(obs, date, env) -> action index`.
- `run.py`: runs one agent on one scenario and writes `results/<scenario>/<agent>.json` with every
  week's date, observation, action and reward, plus the season total.
- `search.py`: finds the best-known schedule for a scenario by batched search (the ceiling) and
  writes `results/<scenario>/best_known.json` in the same format.

```bash
python -m cropbench.run --scenario cropbench/scenarios/wheat_nl_2016.yaml --agent do_nothing
python -m cropbench.run --scenario cropbench/scenarios/wheat_nl_2016.yaml --agent standard_practice
python -m cropbench.search --scenario cropbench/scenarios/wheat_nl_2016.yaml            # CPU, 2048 x 30 x 3 seeds, ~6 min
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

| agent | yield kg DM/ha | N kg/ha | reward USD/ha | ratio |
|---|---|---|---|---|
| do_nothing | 0 | 0 | 0 | 0.00 |
| standard_practice | 8,602 | 180 | 2,268 | 1.00 |
| best_known | 11,688 | 480 | 2,898 | 1.28 |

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
2,898.13), which is the convergence check; the schedule is a lower bound on the true optimum, not
a proof of it.

Two things the ceiling says about the scenario. First, 480 kg N/ha is far above practice (the EU
nitrate rules cap Dutch winter wheat near 245 kg N/ha) and is only profitable because N is priced
at the f.o.b. urea price with no leaching penalty; a farm-gate N price or a nitrate cost would pull
the ceiling toward realistic rates. Second, the 2016/17 season at Wageningen needed no irrigation.

Running `search.py` also found and fixed a bug in `wofost_gym`: `reset()` carried the previous
season's final yield into the next season, so the first growth step after a reset was charged for
it (a second season on the same env scored 0 instead of 1,522). Single-episode runs were not
affected; repeated rollouts and autoreset RL training were. Regression test:
`wofost_gym/tests/test_crop_calendar_actions.py::test_reset_starts_from_zero_yield`.

Next: an LLM agent in direct mode, then a Harbor adapter under `tasks/`.
