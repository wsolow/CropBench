# Changes on `jwilber/do-nothing`

These changes are on top of master (8cb63ea). They follow Will's feedback: score against a crop
that gets no inputs, as CropGym does, and bring the best schedule's N down from 480 kg/ha.

All numbers are for winter wheat at Wageningen, Oct 2016 to Sep 2017.

**The N penalties are now the default.** `wheat_nl_2016` has all of them. The old setup, with
no penalties, is kept as `wheat_nl_nopenalty_2016`. Its results, including the two LLM runs,
moved there unchanged; every run was replayed under the new name and gives the same score.

## 1. do_nothing now lets the crop grow

**Before:** `do_nothing` never planted, so it ended with no crop: 0 kg/ha and 0 USD.

**Now:** it sows in the standard window (the first week from 15 Oct) and then does nothing. It
gives no N and no water, and it never harvests. This is how WOFOSTGym's default envs work, where
the crop is sown for you and grows on its own. The crop yields 5,436 kg/ha, worth 1,522 USD/ha.

Files: `cropbench/agents/__init__.py` (new `sowing_week()`, shared with `standard_practice`).

## 2. A reward against doing nothing (CropGym style)

**Before:** reward = profit, i.e. grain value minus water and N costs.

**Now:** we also log a second reward that only pays for grain beyond the do_nothing crop:

```
reward_vs_no_inputs_t = yield_weight * (grain growth_t - do_nothing grain growth_t) - water cost_t - N cost_t
```

This follows CropGym's reward (`gym-crop/gym_crop/envs/fertilization_env.py`, line 87 in
WUR-AI/crop-gym).

- `cropbench/baseline.py` (new) simulates the do_nothing crop for all 42 weather years at the
  site (1984 to 2025) and caches its weekly grain in `results/<scenario>/no_inputs_baseline.json`.
  The cache is rebuilt when the scenario config changes.
- `run.py` and `search.py` log `reward_vs_no_inputs` each week and `total_reward_vs_no_inputs`
  for the season.
- Over a season the new reward is profit minus a fixed 1,522 USD (for 2016/17). So rankings and
  the best schedule don't change, only the weekly signal does. We still report profit as the
  score.

**Effect on the results table** (`wheat_nl_nopenalty_2016`, the old default). The ratio is now measured from do_nothing instead of from zero,
so it spreads agents out more:

| agent | yield kg/ha | N kg/ha | profit USD/ha | ratio before | ratio now |
|---|---|---|---|---|---|
| do_nothing | 0 → 5,436 | 0 | 0 → 1,522 | 0.00 | 0.00 |
| standard_practice | 8,602 | 180 | 2,268 | 1.00 | 1.00 |
| nemotron-3.5-super-vl | 9,473 | 300 | 2,418 | 1.07 | 1.20 |
| gpt-6.1-sol | 10,539 | 360 | 2,670 | 1.18 | 1.54 |
| best_known | 11,688 | 480 | 2,898 | 1.28 | 1.84 |

Ratio now = (profit − do_nothing) / (standard_practice − do_nothing). Only do_nothing's own
numbers changed. The other agents' runs gained the new reward fields, and nothing else in them
changed.

## 3. Penalties for too much N

`wheat_nl_2016` now has all three. The first two are also kept as their own scenarios, so we can
see what each step does.

| scenario | what it adds | config |
|---|---|---|
| `wheat_nl_beta10_2016` | CropGym's N penalty, β = 10 kg grain per kg N. At 0.28 USD/kg grain, N costs 2.80 USD/kg instead of 0.78. | `fertilizer_cost: 2.8` |
| `wheat_nl_capped_2016` | Season limit of 245 kg N/ha, the Dutch legal limit for winter wheat on clay. Once the season total is over it, each kg of N scores −10,000 USD. This copies WOFOSTGym's `RewardFertilizationThresholdWrapper`. | `max_n: 245` |
| `wheat_nl_2016` (the default) | WOFOSTGym's soil N surface pool and runoff penalty (details below). | `N_SURFACE: 1`, `runoff_penalty: 100000` |

**The WOFOSTGym soil N model, ported** (`wofost/wofost/soil/n_soil_dynamics.py`):

- Fertilizer lands on the soil surface first. It soaks in at 90 % a day, at most 20 kg/ha a day.
- While it's on the surface, part of it washes off on days with surface water runoff. That's
  up to 40 % a day at 5 cm of runoff.
- The soil can hold at most 50 kg/ha of N the crop can use. Anything above that is lost.
- Values are WOFOSTGym's defaults, from `env_config/soil/oregon.yaml`.
- One change from WOFOSTGym: runoff can't take more N than is still on the surface, so the pool
  can't go negative.
- The water balance now publishes daily runoff (`DTSR`) so the N model can read it
  (`classic_waterbalance.py`). The new site parameters have defaults in `sitedataproviders.py`.

**The runoff penalty** copies WOFOSTGym's `RewardLimitedRunoffWrapper`: a week with any N runoff
scores −100,000 USD per kg lost, in place of its normal reward. WOFOSTGym checks only the last day
of each step; we check the whole week.

The limit and the penalties are in `wofost_gym/wofost_gym/config.py`,
`wofost_gym/wofost_gym/wofost_env.py` and `_config/_env_config/default.yaml`. They are off in
`wofost_gym`'s own defaults, so Will's gym behaves as before; the CropBench scenario turns them on.

## 4. Results, old versus new

The best-known schedule in each scenario comes from the same search: 2,048 schedules × 30
generations × 3 seeds, then changing one week at a time.

| scenario | best N kg/ha | best yield kg/ha | best USD/ha | standard practice yield kg/ha | standard practice USD/ha | do_nothing USD/ha |
|---|---|---|---|---|---|---|
| `wheat_nl_nopenalty_2016` (old default) | 480 | 11,688 | 2,898 | 8,602 | 2,268 | 1,522 |
| `wheat_nl_beta10_2016`: + CropGym N penalty | 330 | 10,808 | 2,102 | 8,602 | 1,905 | 1,522 |
| `wheat_nl_capped_2016`: + 245 kg cap | 240 | 9,753 | 2,059 | 8,602 | 1,905 | 1,522 |
| `wheat_nl_2016` (new default): + WOFOSTGym soil N and runoff | 240 | 9,613 | 2,020 | 6,243 | 1,244 | 1,522 |

USD/ha is profit at that scenario's prices, so you can compare across rows but it isn't the same
measure in each one.

What this shows:

- **The N penalty helps but isn't enough.** It takes N from 480 to 330 kg. At 330, WOFOST still
  turns one more kg of N into over 10 kg of grain.
- **The cap does the rest.** The best schedule sits just under 245 kg. So N stays at 240 because
  of the cap, not because the reward makes more N unprofitable.
- **Runoff barely matters this season.** 2016/17 has 16 days with surface runoff, and
  fertilizer soaks in within about four days. We tried a 90 kg dose in every week of the season,
  and only one week (9 Sep 2017) lost any N: 0.2 kg.
- **The 50 kg soil ceiling matters a lot.** Standard practice's 60 kg doses go over it, so part
  of each dose is lost. Its yield drops from 8,602 to 6,243 kg/ha, and it earns less than doing
  nothing. So the ratio to standard practice means nothing in this scenario, and the site now
  leaves it blank when standard practice doesn't beat doing nothing (`scripts/export_site_data.py`). The best schedule
  gets around the ceiling by splitting 240 kg into 30 and 60 kg doses from mid-April to early June.
- **Why N runs high: the crop model.** WOFOST's simple soil N model loses the same share of every
  dose, however big it is. Real soils lose more of a big dose. So in the model more N keeps
  paying off. CropGym's high β and WOFOSTGym's hard limits are both workarounds for this.
- **The search isn't fully settled.** The penalty runs' seeds differ by up to 36 USD, and changing
  one week at a time still found +4 to +25 USD. Treat the best-known values as lower bounds.

## 5. Tests

- New `test_n_limit_penalty` in `wofost_gym/tests/test_crop_calendar_actions.py`.
- wofost_gym: 38 passed, 2 skipped.
- Engine (`tests/`): 169 passed, 11 skipped.
- Checked separately:
  - The cached do_nothing grain matches a fresh run to within 0.005 kg/ha (1984, 2016 and 2025).
  - Every agent's new season total equals its profit − 1,522.11.
  - do_nothing scores exactly 0 every week.

## Open questions

- Is a 50 kg/ha soil N ceiling right for Dutch clay? It comes from WOFOSTGym's Oregon soil file.
- Should we try WOFOST's SNOMIN soil N model? It models leaching and losses to the air, and might
  give a more realistic N response without a hard cap.
- A yield-versus-N curve (0 to 480 kg) compared with Dutch trial data would show how far off
  WOFOST's N response is.
- We still need to report constraint violations next to profit (Will's ask).
- The LLM agents have only been run on `wheat_nl_nopenalty_2016`, not the new default.
