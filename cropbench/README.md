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

First results, `wheat_nl_2016` (winter wheat, Wageningen, Oct 2016 to Sep 2017, NWLP_CWB_CNB):

| agent | yield kg DM/ha | reward USD/ha |
|---|---|---|
| do_nothing | 0 | 0 |
| standard_practice | 8,602 | 2,268 |

Standard practice sowed 15 Oct, applied 60 kg N on 4 Feb, 4 Mar and 1 Apr, and harvested at
maturity on 29 Jul. Next: a best-known schedule by batched search (the ceiling), then an LLM agent.
