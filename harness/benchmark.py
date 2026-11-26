"""Benchmark: wall time of one full season vs number of environments, device and dtype.

Usage: python -m harness.benchmark [--max-n 3072] [--out harness/BENCHMARK.md]
"""
import argparse
import itertools
import json
import logging
import time

import torch

from . import ROOT
from .inputs import build_inputs
from .scenarios import batch_groups

CFG, GRP = "Wofost81_NWLP_CWB_CNB", "NL_8485"


def season(n, device, dtype, built):
    pps = [built[i % len(built)][1] for i in range(n)]
    agros = [built[i % len(built)][3] for i in range(n)]
    if device == "cuda":
        torch.cuda.synchronize()
    t0 = time.time()
    eng = built[0][0](pps, built[0][2], agros, device=device, dtype=dtype)
    eng.run_till_terminate()
    y = eng.crop.so_dynamics.states.TWSO.sum().item()
    if device == "cuda":
        torch.cuda.synchronize()
    return time.time() - t0, y


def oracle_season(sc):
    from .inputs import build_inputs as bi
    M, p, w, a = bi(sc, "pcse_ref")
    t0 = time.time()
    e = M(p, w, a)
    e.run_till_terminate()
    return time.time() - t0


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-n", type=int, default=3072)
    ap.add_argument("--out", default=str(ROOT / "harness" / "BENCHMARK.md"))
    a = ap.parse_args(argv)
    logging.disable(logging.WARNING)
    scs = batch_groups()[(CFG, GRP)]
    built = [build_inputs(sc, "pcse") for sc in scs]
    t_or = sum(oracle_season(sc) for sc in scs) / len(scs)
    rows = []
    configs = [("cpu", torch.float64), ("cpu", torch.float32)]
    if torch.cuda.is_available():
        configs += [("cuda", torch.float32), ("cuda", torch.float64)]
    ns = [n for n in (6, 48, 384, 3072, 12288) if n <= a.max_n]
    season(6, "cpu", torch.float64, built)   # warm up
    if torch.cuda.is_available():
        season(6, "cuda", torch.float32, built)
    for (dev, dt), n in itertools.product(configs, ns):
        if dev == "cpu" and n > 3072:
            continue
        t, _ = season(n, dev, dt, built)
        rows.append({"device": dev, "dtype": str(dt).replace("torch.", ""), "n_envs": n, "seconds": round(t, 2),
                     "ms_per_env_season": round(1000 * t / n, 2), "speedup_vs_scalar": round(t_or * n / t, 1)})
        print(rows[-1], flush=True)
    lines = ["# Benchmark: one WOFOST 8.1 season (NWLP_CWB_CNB, 365 days)", "",
             f"Scalar oracle (pcse_ref, one field at a time): {t_or:.2f} s per field-season.", "",
             f"GPU: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'n/a'}; torch {torch.__version__}.", "",
             "| device | dtype | N envs | wall time [s] | ms per env-season | speed-up vs scalar |",
             "|---|---|---|---|---|---|"]
    for r in rows:
        lines.append(f"| {r['device']} | {r['dtype']} | {r['n_envs']} | {r['seconds']} | {r['ms_per_env_season']} | {r['speedup_vs_scalar']}x |")
    lines += ["", "Run with `python -m harness.benchmark`. The batched step is launch-bound (thousands of small "
              "kernels plus a few host syncs per day), so wall time is nearly flat in N until the device saturates."]
    open(a.out, "w").write("\n".join(lines) + "\n")
    (ROOT / "harness" / "benchmark.json").write_text(json.dumps(rows, indent=1))


if __name__ == "__main__":
    main()
