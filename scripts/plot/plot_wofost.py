"""Run one growing season of the batched WOFOST 8.1 through the pcse_gym wrapper and save the
daily trajectories as a PNG figure (plotly + kaleido).

The env is built by ``pcse_gym.factory.make_config`` from the command line options: the model
configuration (any of the six WOFOST 8.1 variants) and the agromanagement, soil and site files
in ``pcse_gym/pcse_gym/data`` (crop, variety and season come from the agromanagement file). The
season runs in continuous action mode, one simulated day per step. A scripted policy applies the
planting, harvesting, N fertilizer and irrigation schedule as env actions, and every plotted
series is an env observation. Planting defaults to the agromanagement's crop start date and
harvesting to its harvest date (or the day after maturity). Default: ``Wofost81_NWLP_CWB_CNB``,
winter wheat 1984/85 at Wageningen (NL), with the CABO NL1 weather files shipped in
``pcse_gym/pcse_gym/data/weather`` (runs offline).

Examples::

    python plot_wofost.py                                   # -> wofost_run.png
    python plot_wofost.py --model Wofost81_WLP_CWB --irrigate 05-01:2 --no-fertilizer
    python plot_wofost.py --model Wofost81_NWLP_MLWB_SNOMIN --fert 03-15:300 --out snomin.png
    python plot_wofost.py --agro maize204_NL_1976.yaml --soil texture_1_coarse.yaml --fert 05-20:60
    python plot_wofost.py --year 1988                       # the same management, shifted to 1988/89
    python plot_wofost.py --weather nasapower --lat 44.56 --lon -123.26 --year 2019
    python plot_wofost.py --plant 11-01 --harvest 07-20     # plant / harvest actions on these dates
    python plot_wofost.py --harvest none                    # mature crop stays until max_duration
    python plot_wofost.py --calendar                        # no plant/harvest actions: the
                                                            # agromanagement file sows and harvests
"""

from __future__ import annotations

import argparse
import datetime as dt
import os
import sys
from pathlib import Path

# The PCSE source checkout lives at ./pcse, so when Python runs from the project root that folder
# is picked up as an empty namespace package and shadows the installed (editable) pcse. Drop the
# project root from sys.path before importing pcse. pcse_gym is used from its source folder.
_ROOT = Path(__file__).resolve().parent
sys.path[:] = [p for p in sys.path if Path(p or os.getcwd()).resolve() != _ROOT]
sys.path.insert(0, str(_ROOT / "pcse_gym"))

import pandas as pd
import plotly.graph_objects as go
import torch
from pcse.agromanager import shift_agromanagement
from pcse_gym.config import LAYERED_MODELS
from pcse_gym.factory import DEFAULT_MODEL, make_config
from pcse_gym.inputs import first_crop, load_agromanagement
from plotly.subplots import make_subplots

from pcse_gym import MODEL_CONFIGS, ObservationConfig, ObsVar, WofostEnv

# Observed (and plotted) variables. A variable the configuration does not have, or a crop
# variable before emergence / after the crop is removed, is NaN (fill=nan keeps it NaN).
# Per-layer variables of the layered soil models are reduced over the layers.
ENGINE_VARS = [
    ObsVar(v, fill=float("nan"))
    for v in [
        "DVS",
        "LAI",
        "TAGP",
        "TWSO",
        "TWLV",
        "TWST",
        "TWRT",
        "RD",
        "TRAMX",
        "TRA",
        "EVS",
        "RFTRA",
        "RFRGRL",
        "NAVAIL",
        "NuptakeTotal",
        "NamountSO",
    ]
]
ENGINE_VARS += [
    ObsVar("SM", fill=float("nan"), reduce="mean"),
    ObsVar("RFWS", fill=float("nan"), reduce="min"),
    ObsVar("RFOS", fill=float("nan"), reduce="min"),
]
WEATHER_VARS = [ObsVar(v, source="weather", fill=float("nan")) for v in ["TMIN", "TMAX", "RAIN", "ET0"]]

# Light-mode categorical palette (validated order; see dataviz reference palette).
C = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
INK, INK_2, GRID, SURFACE = "#0b0b0b", "#52514e", "#e7e6e2", "#fcfcfb"


def schedule_dates(schedule, start):
    """[((month, day), amount)] -> {date: amount}, each on its first occurrence >= start."""
    out = {}
    for (m, d), amount in schedule:
        day = dt.date(start.year, m, d)
        if day < start:
            day = dt.date(start.year + 1, m, d)
        out[day] = out.get(day, 0.0) + amount
    return out


def make_env_config(args):
    """WofostEnvConfig from the command line options (pcse_gym.factory.make_config)."""
    return make_config(
        args.model,
        n_envs=1,
        device=args.device,
        dtype=torch.float64,
        agromanagement=args.agro,
        soil=args.soil,
        site=args.site,
        weather=args.weather,
        latitude=args.lat,
        longitude=args.lon,
        wav=args.wav,
        co2=args.co2,
        navaili=args.navaili,
        nsoilbase=args.nsoilbase,
        rootable_depth=args.rootable_depth,
        intervention_interval=1,
        observation=ObservationConfig(ENGINE_VARS + WEATHER_VARS),
        action_mode="continuous",
        irrigation_max=max([a for _, a in args.irrigate], default=1.0),
        irrigation_efficiency=args.irrigation_efficiency,
        fertilizer_max=max([a for _, a in args.fert], default=1.0),
        n_recovery=args.n_recovery,
        planting=not args.calendar,
        harvesting=not args.calendar,
    )


def crop_calendar(cfg, start):
    """The first crop calendar of the agromanagement file, shifted to the season that starts on
    ``start`` (the env's first day, after --year)."""
    agro = load_agromanagement(cfg.data.agromanagement / cfg.agromanagement)
    first = next(iter(agro[0]))
    agro = shift_agromanagement(agro, start.year - first.year)
    for campaign in agro:
        for defs in campaign.values():
            for key in ("CropCalendar", "CropCalendarWithCropResidues"):
                if defs and defs.get(key):
                    return defs[key]
    raise ValueError(f"no crop calendar in {cfg.agromanagement}")


def first_date(month_day, start):
    """First occurrence of (month, day) on or after ``start``."""
    m, d = month_day
    day = dt.date(start.year, m, d)
    return day if day >= start else dt.date(start.year + 1, m, d)


def run_wofost(args):
    """Run the season through WofostEnv. Returns the daily table, the engine's outputs and the
    management that was applied."""
    cfg = make_env_config(args)
    env = WofostEnv(cfg)
    obs, _ = env.reset(options={"years": args.year} if args.year else None)
    start = env.engine.day.dates()[0]
    fert = schedule_dates([] if args.no_fertilizer else args.fert, start)
    irr = schedule_dates(args.irrigate, start)

    # planting / harvesting dates (actions); "maturity": the day after the crop reaches DVSEND
    cal = crop_calendar(cfg, start)
    plant_day = harvest_day = None
    harvest_at_maturity = False
    if not args.calendar:
        plant_day = cal["crop_start_date"] if args.plant == "calendar" else first_date(args.plant, start)
        if plant_day <= start:
            # reset() simulates the first day: an action acts on the next day at the earliest
            print(
                f"  note: planting on {plant_day} is not possible by action, planting on {start + dt.timedelta(days=1)}"
            )
            plant_day = start + dt.timedelta(days=1)
        if args.harvest == "calendar":
            if cal["crop_end_type"] in ("harvest", "earliest") and cal["crop_end_date"] is not None:
                harvest_day = cal["crop_end_date"]
            harvest_at_maturity = cal["crop_end_type"] in ("maturity", "earliest")
        elif args.harvest == "maturity":
            harvest_at_maturity = True
        elif args.harvest != "none":
            harvest_day = first_date(args.harvest, plant_day)
    col = {name: i for i, name in enumerate(env.action_names)}

    rows, days = [obs[0]], [start]
    planted = harvested = None
    while True:
        # An action is applied during the next simulated day (like an agromanagement event on
        # that date), so act on the day before the scheduled date.
        tomorrow = days[-1] + dt.timedelta(days=1)
        action = torch.zeros((1, len(col)), dtype=cfg.dtype)
        action[0, col["irrigation"]] = irr.get(tomorrow, 0.0)
        action[0, col["fertilization"]] = fert.get(tomorrow, 0.0)
        if "plant" in col and tomorrow == plant_day:
            action[0, col["plant"]] = 1.0
        if "harvest" in col and planted and not harvested:
            mature = harvest_at_maturity and bool(env.engine.get_variable("DVS")[0] >= dvsend(env))
            if tomorrow == harvest_day or mature:
                action[0, col["harvest"]] = 1.0
        obs, reward, terminated, truncated, info = env.step(action)
        if "planted" in info and bool(info["planted"][0]):
            planted = tomorrow
        if "harvested" in info and bool(info["harvested"][0]):
            harvested = tomorrow
        rows.append(obs[0])
        days.append(env.engine.day.dates()[0])
        if bool((terminated | truncated).all()):
            break

    names = [v.name for v in cfg.observation.variables]
    df = pd.DataFrame(torch.stack(rows).cpu().numpy(), columns=names, index=pd.to_datetime(days))
    df.index.name = "day"
    summary = env.engine.get_summary_output()[0]
    summary = summary[0] if summary else {}
    terminal = env.engine.get_terminal_output()[0]
    pp = env.engine.parameterprovider
    soil_limits = {k: pp.per_env(k)[0] for k in ("SMW", "SMFCF", "SM0") if k in pp}  # classic soils
    crop = first_crop(load_agromanagement(cfg.data.agromanagement / cfg.agromanagement)) or ("no crop", "")
    management = {"planted": planted, "harvested": harvested}
    return df, summary, terminal, soil_limits, sorted(fert.items()), sorted(irr.items()), crop, management


def dvsend(env):
    """Development stage at maturity of the env's crop (DVSEND)."""
    pp = env.engine.parameterprovider
    return float(pp.per_env("DVSEND")[0]) if "DVSEND" in pp else 2.0


PANELS = [
    ("Development stage (DVS)", "-"),
    ("Leaf area index", "m² m⁻²"),
    ("Biomass", "kg ha⁻¹"),
    ("Root-zone soil moisture", "cm³ cm⁻³"),
    ("Rooting depth", "cm"),
    ("Crop water use", "cm day⁻¹"),
    ("Stress factors (1 = no stress)", "-"),
    ("Nitrogen", "kg N ha⁻¹"),
    ("Temperature", "°C"),
    ("Precipitation", "cm day⁻¹"),
]


def _line(fig, df, col, name, color, row, dash=None, show_legend=True):
    if col not in df or df[col].isna().all():
        return
    fig.add_trace(
        go.Scatter(
            x=df.index,
            y=df[col],
            name=name,
            mode="lines",
            line=dict(color=color, width=2, dash=dash),
            legend="legend" if row == 1 else f"legend{row}",
            showlegend=show_legend,
            hovertemplate=f"{name}: %{{y:.3g}}<extra></extra>",
        ),
        row=row,
        col=1,
    )


def plot(df, summary, terminal, soil_limits, fert, irr, crop, args):
    n = len(PANELS)
    # Crop rate variables are only computed after emergence; before that they hold 0.
    df = df.copy()
    doe = summary.get("DOE")
    pre_emergence = df.index <= pd.Timestamp(doe) if doe else df["DVS"].isna() | (df["DVS"] <= 0)
    for col in ("RFTRA", "RFWS", "RFOS", "RFRGRL", "TRA", "TRAMX"):
        if col in df:
            df.loc[pre_emergence, col] = float("nan")
    fig = make_subplots(
        rows=n,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.022,
        subplot_titles=[
            f"{t}{' (layer mean)' if t.startswith('Root-zone') and args.model in LAYERED_MODELS else ''}"
            f"  <span style='color:{INK_2}'>[{u}]</span>"
            for t, u in PANELS
        ],
    )

    # 1 DVS
    _line(fig, df, "DVS", "DVS", C[0], 1, show_legend=False)
    # 2 LAI
    _line(fig, df, "LAI", "LAI", C[0], 2, show_legend=False)
    # 3 Biomass (living + dead per organ)
    for col, name, color in [
        ("TAGP", "Total above-ground", C[0]),
        ("TWSO", "Storage organs", C[1]),
        ("TWLV", "Leaves", C[2]),
        ("TWST", "Stems", C[3]),
        ("TWRT", "Roots", C[4]),
    ]:
        _line(fig, df, col, name, color, 3)
    # 4 Soil moisture with soil water limits
    _line(fig, df, "SM", "Soil moisture", C[0], 4, show_legend=False)
    for k, label in [("SM0", "saturation"), ("SMFCF", "field capacity"), ("SMW", "wilting point")]:
        if k not in soil_limits:  # layered soils: no single value (SM is the layer mean)
            continue
        fig.add_hline(
            y=soil_limits[k],
            line=dict(color=INK_2, width=1, dash="dot"),
            annotation_text=label,
            annotation_position="top left",
            annotation_font=dict(size=10, color=INK_2),
            row=4,
            col=1,
        )
    # 5 Rooting depth
    _line(fig, df, "RD", "Rooting depth", C[0], 5, show_legend=False)
    # 6 Water use
    _line(fig, df, "TRAMX", "Potential transpiration", C[0], 6, dash="dot")
    _line(fig, df, "TRA", "Actual transpiration", C[0], 6)
    _line(fig, df, "EVS", "Soil evaporation", C[1], 6)
    # 7 Stress
    _line(fig, df, "RFTRA", "Transpiration (water+O₂)", C[0], 7)
    _line(fig, df, "RFWS", "Water shortage", C[1], 7)
    _line(fig, df, "RFOS", "Oxygen shortage", C[2], 7)
    _line(fig, df, "RFRGRL", "N (leaf growth)", C[3], 7)
    # 8 Nitrogen
    _line(fig, df, "NAVAIL", "Soil N available", C[0], 8)
    _line(fig, df, "NuptakeTotal", "Crop N uptake (cum.)", C[1], 8)
    _line(fig, df, "NamountSO", "N in storage organs", C[2], 8)
    for d, amount in fert:
        fig.add_vline(
            x=pd.Timestamp(d).timestamp() * 1000,
            line=dict(color=INK_2, width=1, dash="dash"),
            annotation_text=f"+{amount:g} kg {'material' if 'SNOMIN' in args.model else 'N'}",
            annotation_position="top left",
            annotation_font=dict(size=10, color=INK_2),
            row=8,
            col=1,
        )
    for d, amount in irr:
        fig.add_vline(
            x=pd.Timestamp(d).timestamp() * 1000,
            line=dict(color=INK_2, width=1, dash="dash"),
            annotation_text=f"+{amount:g} cm irrigation",
            annotation_position="top left",
            annotation_font=dict(size=10, color=INK_2),
            row=4,
            col=1,
        )
    # 9 Temperature
    _line(fig, df, "TMAX", "Tmax", C[1], 9)
    _line(fig, df, "TMIN", "Tmin", C[0], 9)
    # 10 Rain (bars) + ET0
    if "RAIN" in df:
        fig.add_trace(
            go.Bar(
                x=df.index,
                y=df["RAIN"],
                name="Rain",
                marker_color=C[0],
                legend="legend10",
                hovertemplate="Rain: %{y:.2f} cm<extra></extra>",
            ),
            row=10,
            col=1,
        )
    _line(fig, df, "ET0", "Reference ET₀", C[1], 10)

    # Crop calendar markers on every panel
    for key, label in [
        ("DOS", "sowing"),
        ("DOE", "emergence"),
        ("DOA", "anthesis"),
        ("DOM", "maturity"),
        ("DOH", "harvest"),
    ]:
        d = summary.get(key)
        if d is None:
            continue
        x = pd.Timestamp(d).timestamp() * 1000
        fig.add_vline(x=x, line=dict(color=GRID, width=1.5), layer="below")
        fig.add_annotation(
            x=x,
            y=0.98,
            xref="x",
            yref="y domain",
            text=label,
            showarrow=False,
            yanchor="top",
            textangle=-90,
            xanchor="right" if key == "DOS" else "left",
            font=dict(size=10, color=INK_2),
            row=1,
            col=1,
        )

    fig.update_yaxes(range=[-0.15, 2.1], row=1, col=1)
    fig.update_yaxes(range=[0, 1.1], row=7, col=1)
    fig.update_yaxes(rangemode="tozero")
    fig.update_xaxes(
        showgrid=True,
        gridcolor=GRID,
        linecolor=INK_2,
        showspikes=True,
        spikemode="across",
        spikethickness=1,
        spikecolor=INK_2,
        spikedash="solid",
    )
    fig.update_yaxes(showgrid=True, gridcolor=GRID, zeroline=False, linecolor=INK_2, tickfont_size=10)
    fig.update_annotations(font_size=12, selector=dict(font_size=16))

    yld = summary.get("TWSO")
    title = f"{args.model} — {crop[0]} / {crop[1]} — {df.index[0]:%Y-%m-%d} → {df.index[-1]:%Y-%m-%d}"
    subtitle = []
    if yld is not None:
        subtitle.append(f"Yield (TWSO): <b>{yld:,.0f} kg/ha</b>")
    if summary.get("TAGP") is not None:
        subtitle.append(f"TAGP: {summary['TAGP']:,.0f} kg/ha")
    if summary.get("LAIMAX") is not None:
        subtitle.append(f"LAImax: {summary['LAIMAX']:.2f}")
    if summary.get("CTRAT") is not None:
        subtitle.append(f"Cum. transpiration: {summary['CTRAT']:.1f} cm")
    if summary.get("NuptakeTotal") is not None:
        subtitle.append(f"N uptake: {summary['NuptakeTotal']:.0f} kg/ha")
    if terminal.get("RAINT") is not None:
        subtitle.append(f"Rain: {terminal['RAINT']:.1f} cm")
    fig.update_layout(
        title={
            "text": f"{title}<br><span style='font-size:12px;color:{INK_2}'>{' · '.join(subtitle)}</span>",
            "x": 0.01,
            "font": {"size": 16, "color": INK},
        },
        height=230 * n,
        template="plotly_white",
        paper_bgcolor=SURFACE,
        plot_bgcolor=SURFACE,
        font={"family": "Inter, system-ui, sans-serif", "color": INK},
        hovermode="x unified",
        bargap=0.1,
        margin={"l": 70, "r": 200, "t": 90, "b": 40},
    )
    # One legend per panel, aligned with the top of that panel.
    for r in range(1, n + 1):
        domain = fig.layout[f"yaxis{'' if r == 1 else r}"].domain
        fig.update_layout(
            {
                "legend" if r == 1 else f"legend{r}": {
                    "x": 1.01,
                    "y": domain[1],
                    "xanchor": "left",
                    "yanchor": "top",
                    "bgcolor": "rgba(0,0,0,0)",
                    "font_size": 11,
                }
            }
        )
    return fig


def _month_day(s):
    m, d = s.split("-")
    return int(m), int(d)


def _date_or(*words):
    def parse(s):
        return s if s in words else _month_day(s)

    return parse


def _event(s):
    date, amount = s.split(":")
    return _month_day(date), float(amount)


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", choices=MODEL_CONFIGS, default=DEFAULT_MODEL)
    p.add_argument(
        "--agro",
        default="ww103_NL_8485.yaml",
        help="agromanagement file in pcse_gym/pcse_gym/data/agromanagement (crop, variety, "
        "sowing, season); events in the file are applied too",
    )
    p.add_argument("--soil", default=None, help="soil file in data/soils (default: model's default)")
    p.add_argument("--site", default=None, help="site file in data/sites (default: model's default)")
    p.add_argument(
        "--year",
        type=int,
        default=None,
        help="campaign start year: shift the agromanagement by whole years "
        "(CABO NL1 weather: 1976-1999, gaps in 1990-1991)",
    )
    p.add_argument("--rootable-depth", type=float, default=None, help="RDMSOL [cm], classic soils")
    p.add_argument("--wav", type=float, default=None, help="initial available soil water [cm]")
    p.add_argument("--co2", type=float, default=None)
    p.add_argument("--navaili", type=float, default=None, help="initial available soil N [kg/ha]")
    p.add_argument("--nsoilbase", type=float, default=None, help="mineralisable soil N [kg/ha]")
    p.add_argument(
        "--fert",
        type=_event,
        action="append",
        default=None,
        metavar="MM-DD:KG",
        help="N fertilizer [kg N/ha; SNOMIN: kg material/ha] (repeatable; default 03-15:60 04-25:60)",
    )
    p.add_argument("--no-fertilizer", action="store_true")
    p.add_argument("--n-recovery", type=float, default=0.7)
    p.add_argument(
        "--irrigate",
        type=_event,
        action="append",
        default=[],
        metavar="MM-DD:CM",
        help="irrigation [cm] (repeatable; default none)",
    )
    p.add_argument("--irrigation-efficiency", type=float, default=0.7)
    p.add_argument(
        "--plant",
        type=_date_or("calendar"),
        default="calendar",
        metavar="MM-DD",
        help="plant action on this date (sowing or emergence, per the calendar's crop_start_type; "
        "default: the agromanagement's crop_start_date)",
    )
    p.add_argument(
        "--harvest",
        type=_date_or("calendar", "maturity", "none"),
        default="calendar",
        metavar="MM-DD|maturity|none",
        help="harvest action on this date (first occurrence after planting), the day after "
        "maturity, or never (the crop stays until max_duration). Default: the agromanagement's "
        "harvest date, or the day after maturity",
    )
    p.add_argument(
        "--calendar",
        action="store_true",
        help="no plant/harvest actions: the agromanagement's crop calendar sows and harvests",
    )
    p.add_argument("--weather", choices=["cabo", "nasapower"], default="cabo")
    p.add_argument("--lat", type=float, default=51.97)
    p.add_argument("--lon", type=float, default=5.67)
    p.add_argument("--device", default="cpu", help="torch device of the batched engine")
    p.add_argument("--out", default="wofost_run.png", help="output PNG")
    p.add_argument("--scale", type=float, default=1.5, help="PNG pixel scale")
    p.add_argument("--html", default=None, help="also write an interactive HTML version")
    p.add_argument("--csv", default=None, help="also write the daily table to CSV")
    a = p.parse_args(argv)
    if a.fert is None:
        a.fert = [((3, 15), 60.0), ((4, 25), 60.0)]
    return a


def main(argv=None):
    args = parse_args(argv)
    df, summary, terminal, soil_limits, fert, irr, crop, management = run_wofost(args)
    fig = plot(df, summary, terminal, soil_limits, fert, irr, crop, args)
    fig.write_image(args.out, width=1400, height=fig.layout.height, scale=args.scale)
    print(f"Simulated {len(df) - 1} days through WofostEnv; wrote {args.out}")
    if not args.calendar:
        print(f"  plant action on {management['planted']}, harvest action on {management['harvested']}")
    for k in ("DOS", "DOE", "DOA", "DOM", "DOH", "FINISH_TYPE", "TWSO", "TAGP", "LAIMAX"):
        if k in summary:
            print(f"  {k:7s} {summary[k]}")
    if args.html:
        fig.write_html(args.html, include_plotlyjs="cdn")
    if args.csv:
        df.to_csv(args.csv)


if __name__ == "__main__":
    main()
