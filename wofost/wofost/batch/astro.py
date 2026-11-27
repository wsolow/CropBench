"""Batched versions of ``wofost.util.astro`` and ``wofost.util.daylength`` (same formulas, same order)."""

from __future__ import annotations

import math
from collections import namedtuple

import torch
from wofost.util import doy

astro_nt = namedtuple("AstroResults", "DAYL, DAYLP, SINLD, COSLD, DIFPP, ATMTR, DSINBE, ANGOT")


def _w(c, a, b):
    return torch.where(c, a, b)


def _iday(day, like):
    """Day of year as a float tensor: per environment for a BatchDate, broadcast for a date."""
    if hasattr(day, "doy"):
        return day.doy.to(like.dtype)
    return torch.full_like(like, float(doy(day)))


def daylength(day, latitude, angle=-4):
    """latitude: tensor (N,); day: BatchDate (per-env day of year) or date. Returns DAYLP (N,)."""
    IDAY = _iday(day, latitude)
    RAD = math.radians(1.0)
    LAT = latitude
    DEC = -torch.asin(math.sin(23.45 * RAD) * torch.cos(2.0 * math.pi * (IDAY + 10.0) / 365.0))
    SINLD = torch.sin(RAD * LAT) * torch.sin(DEC)
    COSLD = torch.cos(RAD * LAT) * torch.cos(DEC)
    AOB = (-math.sin(angle * RAD) + SINLD) / COSLD
    inside = torch.abs(AOB) <= 1.0
    AOBs = torch.where(inside, AOB, torch.zeros_like(AOB))
    DAYLP = 12.0 * (1.0 + 2.0 * torch.asin(AOBs) / math.pi)
    return _w(inside, DAYLP, _w(AOB > 1.0, torch.full_like(AOB, 24.0), torch.zeros_like(AOB)))


def astro(day, latitude, radiation):
    """latitude, radiation: tensors (N,). Returns ``astro_nt`` of (N,) tensors."""
    LAT = latitude
    IDAY = _iday(day, latitude)
    AVRAD = radiation
    RAD = math.radians(1.0)
    ANGLE = -4.0
    DEC = -torch.asin(math.sin(23.45 * RAD) * torch.cos(2.0 * math.pi * (IDAY + 10.0) / 365.0))
    SC = 1370.0 * (1.0 + 0.033 * torch.cos(2.0 * math.pi * IDAY / 365.0))
    SINLD = torch.sin(RAD * LAT) * torch.sin(DEC)
    COSLD = torch.cos(RAD * LAT) * torch.cos(DEC)
    AOB = SINLD / COSLD
    inside = torch.abs(AOB) <= 1.0
    AOBs = torch.where(inside, AOB, torch.zeros_like(AOB))
    DAYL_in = 12.0 * (1.0 + 2.0 * torch.asin(AOBs) / math.pi)
    sq = torch.sqrt(1.0 - AOBs**2)
    DSINB_in = 3600.0 * (DAYL_in * SINLD + 24.0 * COSLD * sq / math.pi)
    DSINBE_in = 3600.0 * (
        DAYL_in * (SINLD + 0.4 * (SINLD**2 + COSLD**2 * 0.5)) + 12.0 * COSLD * (2.0 + 3.0 * 0.4 * SINLD) * sq / math.pi
    )
    DAYL_out = _w(AOB > 1.0, torch.full_like(AOB, 24.0), torch.zeros_like(AOB))
    DSINB_out = 3600.0 * (DAYL_out * SINLD)
    DSINBE_out = 3600.0 * (DAYL_out * (SINLD + 0.4 * (SINLD**2 + COSLD**2 * 0.5)))
    DAYL = _w(inside, DAYL_in, DAYL_out)
    DSINB = _w(inside, DSINB_in, DSINB_out)
    DSINBE = _w(inside, DSINBE_in, DSINBE_out)

    AOB_CORR = (-math.sin(ANGLE * RAD) + SINLD) / COSLD
    inside_c = torch.abs(AOB_CORR) <= 1.0
    AOBc = torch.where(inside_c, AOB_CORR, torch.zeros_like(AOB_CORR))
    DAYLP = _w(
        inside_c,
        12.0 * (1.0 + 2.0 * torch.asin(AOBc) / math.pi),
        _w(AOB_CORR > 1.0, torch.full_like(AOB, 24.0), torch.zeros_like(AOB)),
    )

    ANGOT = SC * DSINB
    pos = DAYL > 0.0
    ATMTR = _w(pos, AVRAD / torch.where(pos, ANGOT, torch.ones_like(ANGOT)), torch.zeros_like(ANGOT))
    FRDIF = _w(
        ATMTR > 0.75,
        torch.full_like(ATMTR, 0.23),
        _w(
            ATMTR > 0.35, 1.33 - 1.46 * ATMTR, _w(ATMTR > 0.07, 1.0 - 2.3 * (ATMTR - 0.07) ** 2, torch.ones_like(ATMTR))
        ),
    )
    DIFPP = FRDIF * ATMTR * 0.5 * SC
    return astro_nt(DAYL, DAYLP, SINLD, COSLD, DIFPP, ATMTR, DSINBE, ANGOT)
