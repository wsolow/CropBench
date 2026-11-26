"""Run a single growing season of PCSE/WOFOST and plot the daily outputs with plotly.

Defaults to WOFOST 8.1, nitrogen- and water-limited production with the classic
water balance and classic N balance (``Wofost81_NWLP_CWB_CNB``), winter wheat at
Wageningen (NL) using the CABO weather files bundled with PCSE, so the run works
offline once the crop parameters are cached.

Examples::

    python plot_wofost.py
    python plot_wofost.py --model Wofost81_WLP_CWB --year 1985
    python plot_wofost.py --crop maize --variety Grain_maize_201 --sow 04-25 \
        --season-start 01-01 --year 1990
    python plot_wofost.py --weather nasapower --lat 44.56 --lon -123.26 --year 2020
"""
from __future__ import annotations

import argparse
import datetime as dt
import os
import sys
from pathlib import Path

# The PCSE source checkout lives at ./pcse, so when Python runs from the project root
# that folder is picked up as an empty namespace package and shadows the installed
# (editable) pcse. Drop the project root from sys.path before importing pcse.
_ROOT = Path(__file__).resolve().parent
sys.path[:] = [p for p in sys.path if Path(p or os.getcwd()).resolve() != _ROOT]

import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

import pcse
from pcse import models
from pcse.base import ParameterProvider
from pcse.input import (CABOWeatherDataProvider, CWBSimpleSoilDataProvider,
                        NASAPowerWeatherDataProvider, WOFOST81SiteDataProvider_Classic,
                        YAMLCropDataProvider)

# WOFOST 8.1 configurations that run with the classic soil inputs used here.
# (The multi-layer water balance / SNOMIN variants need a layered soil profile.)
MODELS = {
    "Wofost81_PP": models.Wofost81_PP,
    "Wofost81_WLP_CWB": models.Wofost81_WLP_CWB,
    "Wofost81_NWLP_CWB_CNB": models.Wofost81_NWLP_CWB_CNB,
}
DEFAULT_MODEL = "Wofost81_NWLP_CWB_CNB"

CABO_DIR = Path(pcse.__file__).parent / "tests" / "test_data"

# Extra daily variables on top of each config's OUTPUT_VARS. Variables that do not
# exist in a given configuration (or after the crop is removed) come back as NaN.
EXTRA_OUTPUT_VARS = ["TWSO", "TWLV", "TWST", "TWRT", "TRAMX", "RFWS", "RFOS",
                     "RFRGRL", "NAVAIL", "NuptakeTotal", "RIRR", "TSUM"]

WEATHER_VARS = ["IRRAD", "TMIN", "TMAX", "RAIN", "ET0"]

# Light-mode categorical palette (validated order; see dataviz reference palette).
C = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
INK, INK_2, GRID, SURFACE = "#0b0b0b", "#52514e", "#e7e6e2", "#fcfcfb"


# --------------------------------------------------------------------------- inputs
def make_agromanagement(year, crop, variety, season_start, sow, n_events, max_duration):
    """One campaign covering a single 365-day season, plus a trailing empty campaign
    so the soil keeps running after the crop finishes until the season ends.

    ``season_start``, ``sow`` and the fertilizer dates are (month, day). ``year`` is the
    harvest year: a season starting in Jul-Dec begins in ``year - 1`` (e.g. winter wheat
    sown in October 1984, harvested in summer 1985). Sowing/fertilizer dates are placed
    on their first occurrence on or after the season start.
    """
    start = dt.date(year, *season_start)
    end = dt.date(year + 1, *season_start)
    if start.month >= 7:  # autumn-start season => harvest year is `year`
        start, end = dt.date(year - 1, *season_start), dt.date(year, *season_start)
    sow_date = dt.date(start.year, *sow)
    if sow_date < start:
        sow_date = dt.date(start.year + 1, *sow)
    # the crop must be finished before the season (and the simulation) ends
    max_duration = min(max_duration, (end - sow_date).days - 2)

    timed_events = None
    if n_events:
        events = []
        for (m, d), amount in n_events:
            ev_date = dt.date(start.year, m, d)
            if ev_date < start:
                ev_date = dt.date(start.year + 1, m, d)
            events.append({ev_date: {"N_amount": amount, "N_recovery": 0.7}})
        timed_events = [{"event_signal": "apply_n", "name": "N fertilizer",
                         "comment": "kg N/ha", "events_table": events}]

    agro = [
        {start: {"CropCalendar": {"crop_name": crop, "variety_name": variety,
                                  "crop_start_date": sow_date, "crop_start_type": "sowing",
                                  "crop_end_date": None, "crop_end_type": "maturity",
                                  "max_duration": max_duration},
                 "TimedEvents": timed_events,
                 "StateEvents": None}},
        {end - dt.timedelta(days=1): None},
    ]
    return agro, start, end


def make_weather(args):
    if args.weather == "cabo":
        return CABOWeatherDataProvider("NL1", fpath=str(CABO_DIR))
    return NASAPowerWeatherDataProvider(latitude=args.lat, longitude=args.lon)


def run_wofost(args):
    model_cls = MODELS[args.model]
    cropd = YAMLCropDataProvider(model_cls)  # pulls WOFOST 8.1 params from GitHub (cached 7 days)
    soild = CWBSimpleSoilDataProvider(args.soil, rootable_depth=args.rootable_depth)
    sited = WOFOST81SiteDataProvider_Classic(WAV=args.wav, CO2=args.co2, NAVAILI=args.navaili,
                                             NSOILBASE=args.nsoilbase, SMLIM=0.4)
    params = ParameterProvider(cropdata=cropd, soildata=soild, sitedata=sited)

    n_events = [] if args.no_fertilizer else [((3, 15), 60.0), ((4, 25), 60.0)]
    agro, start, end = make_agromanagement(args.year, args.crop, args.variety,
                                           args.season_start, args.sow, n_events,
                                           args.max_duration)
    wdp = make_weather(args)

    wofost = model_cls(params, wdp, agro, output_vars=list(EXTRA_OUTPUT_VARS))
    wofost.run_till_terminate()

    df = pd.DataFrame(wofost.get_output())
    df = df.loc[:, ~df.columns.duplicated()].set_index("day")
    df.index = pd.to_datetime(df.index)
    df = df.apply(pd.to_numeric, errors="coerce")

    wx = pd.DataFrame([{v: getattr(wdp(d.date()), v, None) for v in WEATHER_VARS}
                       for d in df.index], index=df.index)
    df = df.join(wx)

    summary = wofost.get_summary_output()
    summary = summary[0] if summary else {}
    soil_limits = {k: soild[k] for k in ("SMW", "SMFCF", "SM0")}
    fert = [(list(e)[0], list(e.values())[0]["N_amount"])
            for e in (agro[0][start]["TimedEvents"] or [{}])[0].get("events_table", [])]
    return df, summary, wofost.get_terminal_output(), soil_limits, fert


# --------------------------------------------------------------------------- plotting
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
    fig.add_trace(go.Scatter(x=df.index, y=df[col], name=name, mode="lines",
                             line=dict(color=color, width=2, dash=dash),
                             legend="legend" if row == 1 else f"legend{row}",
                             showlegend=show_legend,
                             hovertemplate=f"{name}: %{{y:.3g}}<extra></extra>"),
                  row=row, col=1)


def plot(df, summary, terminal, soil_limits, fert, args):
    n = len(PANELS)
    # Crop rate variables are only computed after emergence; before that they hold 0.
    df = df.copy()
    doe = summary.get("DOE")
    pre_emergence = df.index <= pd.Timestamp(doe) if doe else df["DVS"].isna() | (df["DVS"] <= 0)
    for col in ("RFTRA", "RFWS", "RFOS", "RFRGRL", "TRA", "TRAMX"):
        if col in df:
            df.loc[pre_emergence, col] = float("nan")
    fig = make_subplots(rows=n, cols=1, shared_xaxes=True, vertical_spacing=0.022,
                        subplot_titles=[f"{t}  <span style='color:{INK_2}'>[{u}]</span>"
                                        for t, u in PANELS])

    # 1 DVS
    _line(fig, df, "DVS", "DVS", C[0], 1, show_legend=False)
    # 2 LAI
    _line(fig, df, "LAI", "LAI", C[0], 2, show_legend=False)
    # 3 Biomass (living + dead per organ)
    for col, name, color in [("TAGP", "Total above-ground", C[0]), ("TWSO", "Storage organs", C[1]),
                             ("TWLV", "Leaves", C[2]), ("TWST", "Stems", C[3]), ("TWRT", "Roots", C[4])]:
        _line(fig, df, col, name, color, 3)
    # 4 Soil moisture with soil water limits
    _line(fig, df, "SM", "Soil moisture", C[0], 4, show_legend=False)
    for k, label in [("SM0", "saturation"), ("SMFCF", "field capacity"), ("SMW", "wilting point")]:
        fig.add_hline(y=soil_limits[k], line=dict(color=INK_2, width=1, dash="dot"),
                      annotation_text=label, annotation_position="top left",
                      annotation_font=dict(size=10, color=INK_2), row=4, col=1)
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
        fig.add_vline(x=pd.Timestamp(d).timestamp() * 1000, line=dict(color=INK_2, width=1, dash="dash"),
                      annotation_text=f"+{amount:g} kg N", annotation_position="top left",
                      annotation_font=dict(size=10, color=INK_2), row=8, col=1)
    # 9 Temperature
    _line(fig, df, "TMAX", "Tmax", C[1], 9)
    _line(fig, df, "TMIN", "Tmin", C[0], 9)
    # 10 Rain (bars) + ET0
    if "RAIN" in df:
        fig.add_trace(go.Bar(x=df.index, y=df["RAIN"], name="Rain", marker_color=C[0],
                             legend="legend10", hovertemplate="Rain: %{y:.2f} cm<extra></extra>"),
                      row=10, col=1)
    _line(fig, df, "ET0", "Reference ET₀", C[1], 10)

    # Crop calendar markers on every panel
    for key, label in [("DOS", "sowing"), ("DOE", "emergence"), ("DOA", "anthesis"), ("DOM", "maturity")]:
        d = summary.get(key)
        if d is None:
            continue
        x = pd.Timestamp(d).timestamp() * 1000
        fig.add_vline(x=x, line=dict(color=GRID, width=1.5), layer="below")
        fig.add_annotation(x=x, y=0.98, xref="x", yref="y domain", text=label, showarrow=False,
                           yanchor="top", textangle=-90,
                           xanchor="right" if key == "DOS" else "left",
                           font=dict(size=10, color=INK_2), row=1, col=1)

    fig.update_yaxes(range=[-0.15, 2.1], row=1, col=1)
    fig.update_yaxes(range=[0, 1.1], row=7, col=1)
    fig.update_yaxes(rangemode="tozero")
    fig.update_xaxes(showgrid=True, gridcolor=GRID, linecolor=INK_2, showspikes=True,
                     spikemode="across", spikethickness=1, spikecolor=INK_2, spikedash="solid")
    fig.update_yaxes(showgrid=True, gridcolor=GRID, zeroline=False, linecolor=INK_2, tickfont_size=10)
    fig.update_annotations(font_size=12, selector=dict(font_size=16))

    yld = summary.get("TWSO")
    title = (f"{args.model} — {args.crop} / {args.variety} — "
             f"{df.index[0]:%Y-%m-%d} → {df.index[-1]:%Y-%m-%d}")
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
        title=dict(text=f"{title}<br><span style='font-size:12px;color:{INK_2}'>"
                        f"{' · '.join(subtitle)}</span>", x=0.01, font=dict(size=16, color=INK)),
        height=230 * n, template="plotly_white", paper_bgcolor=SURFACE, plot_bgcolor=SURFACE,
        font=dict(family="Inter, system-ui, sans-serif", color=INK),
        hovermode="x unified", bargap=0.1,
        margin=dict(l=70, r=200, t=90, b=40),
    )
    # One legend per panel, aligned with the top of that panel.
    for r in range(1, n + 1):
        domain = fig.layout[f"yaxis{'' if r == 1 else r}"].domain
        fig.update_layout({"legend" if r == 1 else f"legend{r}":
                           dict(x=1.01, y=domain[1], xanchor="left", yanchor="top",
                                bgcolor="rgba(0,0,0,0)", font_size=11)})
    return fig


# --------------------------------------------------------------------------- CLI
def _month_day(s):
    m, d = s.split("-")
    return int(m), int(d)


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", choices=MODELS, default=DEFAULT_MODEL)
    p.add_argument("--year", type=int, default=1985,
                   help="harvest year (CABO NL1 weather: 1977-1999, gaps in 1990-1992)")
    p.add_argument("--crop", default="wheat")
    p.add_argument("--variety", default="Winter_wheat_103")
    p.add_argument("--season-start", type=_month_day, default=(10, 1),
                   help="MM-DD start of the 365-day season; autumn dates start in year-1")
    p.add_argument("--sow", type=_month_day, default=(10, 15), help="MM-DD sowing date")
    p.add_argument("--max-duration", type=int, default=330,
                   help="max days from sowing before the crop is force-finished")
    p.add_argument("--soil", default="texture_3_medium_fine",
                   help="CWBSimpleSoilDataProvider soil name")
    p.add_argument("--rootable-depth", type=float, default=120.0)
    p.add_argument("--wav", type=float, default=10.0, help="initial available soil water [cm]")
    p.add_argument("--co2", type=float, default=360.0)
    p.add_argument("--navaili", type=float, default=10.0, help="initial available soil N [kg/ha]")
    p.add_argument("--nsoilbase", type=float, default=30.0, help="mineralisable soil N [kg/ha]")
    p.add_argument("--no-fertilizer", action="store_true")
    p.add_argument("--weather", choices=["cabo", "nasapower"], default="cabo")
    p.add_argument("--lat", type=float, default=51.97)
    p.add_argument("--lon", type=float, default=5.67)
    p.add_argument("--out", default="wofost_run.html")
    p.add_argument("--csv", default=None, help="also write the daily output table to CSV")
    p.add_argument("--show", action="store_true", help="open the figure in a browser")
    return p.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    df, summary, terminal, soil_limits, fert = run_wofost(args)
    fig = plot(df, summary, terminal, soil_limits, fert, args)
    fig.write_html(args.out, include_plotlyjs="cdn")
    print(f"Simulated {len(df)} days; wrote {args.out}")
    for k in ("DOS", "DOE", "DOA", "DOM", "TWSO", "TAGP", "LAIMAX"):
        if k in summary:
            print(f"  {k:7s} {summary[k]}")
    if args.csv:
        df.to_csv(args.csv)
    if args.show:
        fig.show()


if __name__ == "__main__":
    main()
