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

```bash
python -m cropbench.run --scenario cropbench/scenarios/wheat_nl_2016.yaml --agent do_nothing
python -m cropbench.run --scenario cropbench/scenarios/wheat_nl_2016.yaml --agent standard_practice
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

| agent | yield kg DM/ha | reward USD/ha | ratio |
|---|---|---|---|
| do_nothing | 0 | 0 | 0.00 |
| standard_practice | 8,602 | 2,268 | 1.00 |

Standard practice sowed 15 Oct, applied 60 kg N on 4 Feb, 4 Mar and 1 Apr, and harvested at
maturity on 29 Jul. Next: a best-known schedule by batched search (the ceiling), then an LLM agent.
