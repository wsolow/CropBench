"""Every scalar weather reader feeds the batched weather table (round 3).

For each reader the table is built once and a batch of per-environment dates is gathered; the
values must equal the scalar provider's container for that date, and the derived drivers (TEMP,
DTEMP, astronomical quantities) must equal the scalar formulas. NASA POWER is read from an existing
cache file (skipped if none); AgERA5 and Open-Meteo run through their own processing code with
mocked HTTP responses (no network).
"""

import datetime as dt
import glob
import json
import os

import numpy as np
import pytest
import torch
import wofost
from wofost.base.weather import BatchWeatherDataProvider
from wofost.batch.context import BatchCalendar, BatchContext, BatchDate
from wofost.util import astro as scalar_astro

# CABO NL1 files shipped with wofost_gym (1976-1999)
TEST_DATA = os.path.join(os.path.dirname(__file__), "..", "wofost_gym", "wofost_gym", "data", "weather")
VARS = ("IRRAD", "TMIN", "TMAX", "VAP", "RAIN", "WIND", "E0", "ES0", "ET0", "LAT")


def _check(provider, dates, dtype=torch.float64):
    ctx = BatchContext(len(dates), device="cpu", dtype=dtype)
    bw = BatchWeatherDataProvider(provider, ctx)
    cal = BatchCalendar(bw.first, bw.last, ctx.device)
    day = BatchDate(torch.tensor([d.toordinal() for d in dates]), cal, [d.toordinal() for d in dates])
    drv = bw(day)
    for i, d in enumerate(dates):
        w = provider(d)
        for v in VARS:
            assert getattr(drv, v)[i].item() == pytest.approx(float(getattr(w, v)), rel=1e-12, abs=1e-12), (v, d)
        temp = float(w.TEMP) if getattr(w, "TEMP", None) is not None else (w.TMIN + w.TMAX) / 2.0
        assert drv.TEMP[i].item() == pytest.approx(temp, rel=1e-12)
        assert drv.DTEMP[i].item() == pytest.approx((temp + w.TMAX) / 2.0, rel=1e-12)
        a = scalar_astro(d, w.LAT, w.IRRAD)
        for k in BatchWeatherDataProvider.ASTRO:
            assert getattr(drv, k)[i].item() == pytest.approx(getattr(a, k), rel=1e-9, abs=1e-9), (k, d)
    # a second call reuses the same driver object (no per-day objects)
    assert bw(day) is drv
    return bw


def test_cabo_reader():
    p = wofost.input.CABOWeatherDataProvider("NL1", fpath=TEST_DATA)
    bw = _check(p, [dt.date(1976, 3, 1), dt.date(1985, 7, 1), dt.date(1976, 3, 1), dt.date(1999, 12, 31)])
    assert bw.available(dt.date(1976, 1, 1), dt.date(1989, 12, 31))
    assert not bw.available(dt.date(1975, 12, 31), dt.date(1976, 2, 1))
    assert not bw.available(dt.date(1990, 1, 1), dt.date(1990, 12, 31))  # NL1 has gaps in 1990


def _nl1_days(n=500):
    src = wofost.input.CABOWeatherDataProvider("NL1", fpath=TEST_DATA)
    return src, [dt.date(1976, 1, 1) + dt.timedelta(days=i) for i in range(n)]


def test_csv_reader(tmp_path, monkeypatch):
    """CSV file in the reader's format, written from the NL1 data."""
    src, days = _nl1_days()
    lines = [
        "## Site Characteristics",
        "Country = 'Netherlands'",
        "Station = 'NL1'",
        "Description = 'test'",
        "Source = 'test'",
        "Contact = 'test'",
        "Longitude = %s; Latitude = %s; Elevation = %s; AngstromA = 0.18; AngstromB = 0.55; "
        "HasSunshine = False" % (src.longitude, src.latitude, src.elevation),
        "## Daily weather observations (missing values are NaN)",
        "DAY,IRRAD,TMIN,TMAX,VAP,WIND,RAIN,SNOWDEPTH",
    ]
    for d in days:
        w = src(d)
        lines.append(
            "%s,%r,%r,%r,%r,%r,%r,NaN"
            % (d.strftime("%Y%m%d"), w.IRRAD / 1000.0, w.TMIN, w.TMAX, w.VAP / 10.0, w.WIND, w.RAIN * 10.0)
        )
    fn = tmp_path / "w.csv"
    fn.write_text("\n".join(lines) + "\n")
    p = wofost.input.CSVWeatherDataProvider(str(fn), force_reload=True)
    _check(p, [days[5], days[200], days[-1]])


def test_excel_reader(tmp_path):
    """Excel file in the reader's layout, written from the NL1 data."""
    openpyxl = pytest.importorskip("openpyxl")
    src, days = _nl1_days()
    wb = openpyxl.Workbook()
    ws = wb.active
    ws.title = "ObservedWeather"
    rows = [
        ["Site characteristics"],
        ["Country", "Germany"],
        ["Station", "Munich"],
        ["Description", "test"],
        ["Source", "test"],
        ["Contact", "test"],
        ["Missing values", -999],
        ["Longitude", "Latitude", "Elevation", "AngstromA", "AngstromB", "HasSunshine"],
        [src.longitude, src.latitude, src.elevation, 0.18, 0.55, False],
        ["Observed data"],
        ["DAY", "IRRAD", "TMIN", "TMAX", "VAP", "WIND", "RAIN", "SNOWDEPTH"],
        ["date", "kJ/m2/day or hours", "Celsius", "Celsius", "kPa", "m/sec", "mm", "cm"],
    ]
    for d in days:
        w = src(d)
        rows.append([d, w.IRRAD / 1000.0, w.TMIN, w.TMAX, w.VAP / 10.0, w.WIND, w.RAIN * 10.0, -999])
    for r in rows:
        ws.append(r)
    fn = tmp_path / "w.xlsx"
    wb.save(fn)
    p = wofost.input.ExcelWeatherDataProvider(str(fn), force_reload=True)
    _check(p, [days[5], days[200], days[-1]])


def test_nasapower_reader_from_cache(monkeypatch):
    from wofost.settings import settings

    files = glob.glob(os.path.join(settings.METEO_CACHE_DIR, "NASAPowerWeatherDataProvider_LAT*_LON*.cache"))
    if not files:
        pytest.skip("no NASA POWER cache file")
    name = os.path.basename(files[0])
    lat = int(name.split("_LAT")[1].split("_")[0]) / 10.0 + 0.05
    lon = int(name.split("_LON")[1].split(".")[0]) / 10.0 + 0.05
    import wofost.input.nasapower as npw

    def offline(*a, **k):
        raise ConnectionError("offline test")

    monkeypatch.setattr(npw.requests, "get", offline)
    p = npw.NASAPowerWeatherDataProvider(lat, lon)
    days = sorted(k[0] for k in p.store)
    _check(p, [days[100], days[len(days) // 2], days[-30]])


def _synthetic(n_days, start):
    rng = np.random.default_rng(0)
    days = [start + dt.timedelta(days=i) for i in range(n_days)]
    doy = np.array([d.timetuple().tm_yday for d in days])
    tmax = 15 + 10 * np.sin(2 * np.pi * (doy - 100) / 365) + rng.normal(0, 2, n_days)
    tmin = tmax - 8 - rng.uniform(0, 3, n_days)
    rad = 12 + 8 * np.sin(2 * np.pi * (doy - 80) / 365)  # MJ/m2/day
    return days, tmin, tmax, rad, rng


def test_agera5_reader_offline(monkeypatch):
    import wofost.input.agera5_weatherdataprovider as ag

    days, tmin, tmax, rad, rng = _synthetic(420, dt.date(2020, 1, 1))
    payload = {
        "location_info": {"grid_agera5_elevation": 12.0, "grid_agera5_longitude": 5.6, "grid_agera5_latitude": 52.0},
        "weather_variables": [
            {
                "day": d.isoformat(),
                "temperature_max": float(tmax[i]),
                "temperature_min": float(tmin[i]),
                "temperature_avg": float((tmax[i] + tmin[i]) / 2 + 0.3),
                "vapourpressure": 9.0 + i % 5,
                "windspeed": 3.0 + (i % 7) * 0.2,
                "precipitation": float(rng.uniform(0, 5)),
                "radiation": float(rad[i] * 1e6),
                "snowdepth": 0.0,
            }
            for i, d in enumerate(days)
        ],
    }

    class R:
        text = json.dumps(payload)

    monkeypatch.setattr(ag.requests, "get", lambda *a, **k: R())
    p = ag.AgERA5WeatherDataProvider(latitude=52.0, longitude=5.6, startdate=days[0], enddate=days[-1])
    _check(p, [days[3], days[200], days[-1]])


def test_openmeteo_reader_offline(monkeypatch, tmp_path):
    import wofost.input.openmeteo as om

    days, tmin, tmax, rad, rng = _synthetic(420, dt.date(2021, 1, 1))
    hours = [dt.datetime(d.year, d.month, d.day, h) for d in days for h in range(24)]
    payload = {
        "elevation": 3.0,
        "daily": {
            "time": [d.isoformat() for d in days],
            "temperature_2m_max": tmax.tolist(),
            "temperature_2m_min": tmin.tolist(),
            "precipitation_sum": rng.uniform(0, 6, len(days)).tolist(),
            "shortwave_radiation_sum": rad.tolist(),
        },
        "hourly": {
            "time": [h.isoformat() for h in hours],
            "wind_speed_10m": (3 + rng.uniform(0, 2, len(hours))).tolist(),
            "temperature_2m": np.repeat((tmin + tmax) / 2, 24).tolist(),
            "dewpoint_2m": np.repeat(tmin - 1, 24).tolist(),
        },
    }

    class R:
        status_code = 200
        url = "mock"

        def json(self):
            return payload

    monkeypatch.setattr(om.requests, "get", lambda *a, **k: R())
    monkeypatch.setattr(
        om.OpenMeteoWeatherDataProvider, "_get_cache_filename", lambda self, lat, lon: str(tmp_path / "om.cache")
    )
    p = om.OpenMeteoWeatherDataProvider(52.0, 5.6, start_date=days[0], force_update=True)
    have = sorted(k[0] for k in p.store)
    _check(p, [have[3], have[len(have) // 2], have[-1]])
