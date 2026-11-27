# pcse_gym data files

Input files that `WofostEnv` loads, selected by name in `WofostEnvConfig`. The folders are the
defaults of `pcse_gym.config.DataPaths`. Point those paths at your own folders to use other
files. Generated from the pinned CropBench harness inputs by `python -m harness.export_gym_data`.

| Folder | Content | Config field |
|---|---|---|
| `crops/` | WOFOST 8.1 crop parameters (`crops.yaml` index + one YAML per crop), pinned to WOFOST_crop_parameters commit `4b81668` (`SOURCE.txt`). Read by `YAMLCropDataProvider`, which writes a pickle cache here. | `data.crops` |
| `soils/` | Classic water balance soils `texture_*.yaml` (SMW, SMFCF, SM0, CRAIRC, K0, SOPE, KSUB, RDMSOL = 120 cm), for PP, WLP_CWB and NWLP_CWB_CNB. Layered profiles `layered_{base,fine,coarse}.yaml` (6 layers), for WLP_MLWB, NWLP_MLWB_CNB and SNOMIN. | `soil`, `soil_overrides` |
| `sites/` | `classic.yaml` (all configs except SNOMIN; `WOFOST81SiteDataProvider_Classic`) and `snomin.yaml` (`WOFOST81SiteDataProvider_SNOMIN`, initial NH4/NO3 per layer). | `site`, `site_overrides` |
| `agromanagement/` | PCSE YAML agromanagement: one crop season each. | `agromanagement` |

## Agromanagement files

Names are `<setup>_<weather group>[__<management>].yaml`:

- **`<setup>`**: the harness crop setup, for example:
  - `ww103`: winter wheat 103;
  - `ww106_emerg_harvest`: started at emergence, ended by harvest;
  - `potato_maxdur`: ended by maximum duration;
  - `sugarbeet_earliest`: ended by the earliest of maturity and harvest;
  - `maize204`, `potato_fontane`, `soybean`, `barley`, `maize`;
  - `*_residues`: crop residues calendar, SNOMIN only.
- **`<weather group>`**:
  - `NL_8485`: 1984-10-01 to 1985-09-30;
  - `NL_1976`: 1976-01-01 to 1976-12-31.
  - Both use CABO NL1 weather.
- **No suffix**: crop calendar only, with no scheduled events. This is the usual choice for an agent that manages the crop.
- **`__irrigation`, `__irrigation_n`, `__snomin`**: the scheduled irrigation / N events of the harness scenarios for the water-limited, classic N-limited and SNOMIN configurations. `_mlwb` marks variants used with the layered water balance.

A campaign can be moved to other years with `env.reset(options={"years": ...})` (NL1 has complete
weather for 1976-1989 and 1992-1999; 1990 and 1991 have gaps).
