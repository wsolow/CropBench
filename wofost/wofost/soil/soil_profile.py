import torch as _torch
from wofost import exceptions as exc
from wofost.util import DotMap

ROOTING_STATUS = ["rooted", "partially rooted", "potentially rooted", "never rooted"]


ROOTED, PARTIALLY_ROOTED, POTENTIALLY_ROOTED, NEVER_ROOTED = range(4)


class BatchSoilProfile:
    """Soil profile for N environments with L layers each (same L for all environments).

    Static layer properties are (N, L) tensors; pF curves are ``BatchAfgen`` tables of shape
    (N, L, K). The dynamic part of the scalar profile (rooting status and the weights
    Wtop/Wpot/Wund) is state of the layered water balance, see ``rooting_status()``.

    Curves can be overridden through the parameter provider with tensors (for gradients):
    ``SMfromPF`` / ``CONDfromPF`` as flat (N, L, 2K) tensors in WOFOST layout.
    """

    elog10 = 2.302585092994
    Pgauss = (0.0469100770, 0.2307653449, 0.5000000000, 0.7692346551, 0.9530899230)
    Wgauss = (0.1184634425, 0.2393143352, 0.2844444444, 0.2393143352, 0.1184634425)

    def __init__(self, parvalues, ctx):
        from wofost.batch.afgen import BatchAfgen

        self.ctx = ctx
        dt, dev = ctx.dtype, ctx.device
        descs = [DotMap(d) for d in parvalues.per_env("SoilProfileDescription")]
        Ls = {len(d.SoilLayers) for d in descs}
        if len(Ls) != 1:
            raise exc.WOFOSTError(f"All environments must have the same number of soil layers, got {Ls}")
        self.L = L = Ls.pop()
        for d in descs:
            if d.get("GroundWater", None):
                raise NotImplementedError("Groundwater influence not yet implemented.")
        T = lambda v: _torch.tensor(v, dtype=dt, device=dev)
        layer_attr = lambda name: T([[float(l[name]) for l in d.SoilLayers] for d in descs])

        thick = [[float(l.Thickness) for l in d.SoilLayers] for d in descs]
        for row in thick:
            for t in row:
                if not (5 <= t <= 250):
                    raise exc.WOFOSTError(
                        f"Soil layer should have thickness between 5 and 250 cm. Current value: {t:f}"
                    )
        self.Thickness = T(thick)
        self.CRAIRC = layer_attr("CRAIRC")
        self.CNRatioSOMI = layer_attr("CNRatioSOMI")
        self.FSOMI = layer_attr("FSOMI")
        self.RHOD = layer_attr("RHOD")
        self.Soil_pH = layer_attr("Soil_pH")
        self.SurfaceConductivity = T([float(d.SurfaceConductivity) for d in descs])
        self.PFFieldCapacity = T([float(d.PFFieldCapacity) for d in descs])
        self.PFWiltingPoint = T([float(d.PFWiltingPoint) for d in descs])
        self.GroundWater = None

        sm_tables = [[list(l.SMfromPF) for l in d.SoilLayers] for d in descs]
        cond_tables = [[list(l.CONDfromPF) for l in d.SoilLayers] for d in descs]
        ov_sm = parvalues._override.get("SMfromPF") if hasattr(parvalues, "_override") else None
        ov_cond = parvalues._override.get("CONDfromPF") if hasattr(parvalues, "_override") else None
        self.SMfromPF = (
            BatchAfgen.from_tensor(flat=ov_sm)
            if ov_sm is not None
            else BatchAfgen.from_tables(sm_tables, dtype=dt, device=dev)
        )
        self.CONDfromPF = (
            BatchAfgen.from_tensor(flat=ov_cond)
            if ov_cond is not None
            else BatchAfgen.from_tables(cond_tables, dtype=dt, device=dev)
        )
        self.PFfromSM = self.SMfromPF.inverted()
        self.MFPfromPF = self._mfp_curve()

        # layer equality (scalar SoilLayer.__eq__: same SM and COND curves)
        same = [
            [False] + [(tuple(sm[i]), tuple(cd[i])) == (tuple(sm[i - 1]), tuple(cd[i - 1])) for i in range(1, L)]
            for sm, cd in zip(sm_tables, cond_tables)
        ]
        self.same_as_prev = _torch.tensor(same, dtype=_torch.bool, device=dev)

        PFFC = self.PFFieldCapacity.unsqueeze(1).expand(-1, L)
        PFWP = self.PFWiltingPoint.unsqueeze(1).expand(-1, L)
        self.SM0 = self.SMfromPF(_torch.full_like(PFFC, -1.0))
        self.SMFCF = self.SMfromPF(PFFC)
        self.SMW = self.SMfromPF(PFWP)
        self.WC0 = self.SM0 * self.Thickness
        self.WCW = self.SMW * self.Thickness
        self.WCFC = self.SMFCF * self.Thickness
        self.CondFC = 10.0 ** self.CONDfromPF(PFFC)
        self.CondK0 = 10.0 ** self.CONDfromPF(_torch.full_like(PFFC, -1.0))

        # depths: sequential accumulation as in scalar WOFOST
        lower, z = [], _torch.zeros(ctx.n, dtype=dt, device=dev)
        for il in range(L):
            z = z + self.Thickness[:, il]
            lower.append(z)
        self.lower_boundary = _torch.stack(lower, dim=1)
        self.depth_top = self.lower_boundary - self.Thickness
        self.Thickness_m = self.Thickness * 1e-2
        self.RHOD_kg_per_m3 = self.RHOD * 1e-3 * 1e06
        self._descs = descs

    def _mfp_curve(self):
        """Matric flux potential table (scalar ``MFPCurve``) computed in torch."""
        from wofost.batch.afgen import BatchAfgen

        x = self.SMfromPF.x  # pF values (N, L, K), padded by repeating the last point
        K = x.shape[-1]
        seg = []
        for j in range(K - 1):
            DeltaPF = x[..., j + 1] - x[..., j]
            add = 0.0
            for i in range(len(self.Pgauss)):
                PFg = x[..., j] + self.Pgauss[i] * DeltaPF
                CON = 10.0 ** self.CONDfromPF(PFg)
                add = add + CON * 10.0**PFg * self.elog10 * self.Wgauss[i]
            seg.append(add * DeltaPF)
        y = [None] * K
        y[K - 1] = _torch.zeros_like(x[..., 0])
        for j in range(K - 2, -1, -1):
            y[j] = seg[j] + y[j + 1]
        # padded tail: value of the last valid point is 0 (zero-width segments add 0)
        return BatchAfgen(x, _torch.stack(y, dim=-1), self.SMfromPF.n_valid)

    def max_rootable_depth(self):
        return self.lower_boundary[:, -1]

    def validate_max_rooting_depth(self, RDM, mask=None):
        ok = (abs(RDM.unsqueeze(1) - self.lower_boundary) < 0.01).any(dim=1)
        mask = self.ctx.true() if mask is None else mask
        self.ctx.check(~mask | ok, "SoilProfile: maximum rooting depth does not coincide with a layer boundary")

    def rooting_status(self, RD, RDM):
        """Rooting status (N, L) and layer weights Wtop, Wpot, Wund for depth RD (N,)."""
        lower = self.lower_boundary
        upper = self.depth_top
        RD = RD.unsqueeze(1)
        RDM = RDM.unsqueeze(1)
        st = _torch.where(
            lower <= RD,
            ROOTED,
            _torch.where(
                (upper < RD) & (RD < lower),
                PARTIALLY_ROOTED,
                _torch.where((RD < lower) & (lower <= RDM), POTENTIALLY_ROOTED, NEVER_ROOTED),
            ),
        )
        one, zero = _torch.ones_like(lower), _torch.zeros_like(lower)
        Wtop_part = 1.0 - (lower - RD) / self.Thickness
        Wtop = _torch.where(st == ROOTED, one, _torch.where(st == PARTIALLY_ROOTED, Wtop_part, zero))
        Wpot = _torch.where(st == PARTIALLY_ROOTED, 1.0 - Wtop, _torch.where(st == POTENTIALLY_ROOTED, one, zero))
        Wund = _torch.where(st == NEVER_ROOTED, one, zero)
        return st, Wtop, Wpot, Wund

    def layer_dicts(self, i, status=None, Wtop=None, Wpot=None, Wund=None):
        """Scalar-WOFOST-like list of layer dicts for env i (trace comparison)."""
        out = []
        f = lambda t, il: float(t[i, il])
        for il in range(self.L):
            d = {
                "CNRatioSOMI": f(self.CNRatioSOMI, il),
                "FSOMI": f(self.FSOMI, il),
                "RHOD": f(self.RHOD, il),
                "Soil_pH": f(self.Soil_pH, il),
                "CRAIRC": f(self.CRAIRC, il),
                "Thickness": f(self.Thickness, il),
                "SM0": f(self.SM0, il),
                "SMFCF": f(self.SMFCF, il),
                "SMW": f(self.SMW, il),
                "WC0": f(self.WC0, il),
                "WCW": f(self.WCW, il),
                "WCFC": f(self.WCFC, il),
                "CondFC": f(self.CondFC, il),
                "CondK0": f(self.CondK0, il),
            }
            if status is not None:
                d["rooting_status"] = ROOTING_STATUS[int(status[i, il])]
                d["Wtop"], d["Wpot"], d["Wund"] = f(Wtop, il), f(Wpot, il), f(Wund, il)
            out.append(d)
        return out
