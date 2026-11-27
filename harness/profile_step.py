"""Profile one simulated day of the batched engine (wall time, kernel launches, GPU busy time).

    python -m harness.profile_step [--config C] [--device cuda] [--n 6] [--graph] [--cprofile]
"""
from __future__ import annotations

import argparse
import cProfile
import io
import logging
import pstats
import time

import torch

from .inputs import build_inputs
from .scenarios import batch_groups


def make_engine(config, n, device, dtype, graph=False):
    scs = batch_groups()[(config, "NL_8485")]
    built = [build_inputs(s, "pcse") for s in scs]
    reps = (n + len(scs) - 1) // len(scs)
    pps = ([b[1] for b in built] * reps)[:n]
    agros = ([b[3] for b in built] * reps)[:n]
    kw = {"cuda_graph": True} if graph else {}
    return built[0][0](pps, built[0][2], agros, device=device, dtype=dtype, **kw)


def _sync(device):
    if str(device).startswith("cuda"):
        torch.cuda.synchronize()


def ms_per_day(eng, days=20):
    _sync(eng.device)
    t = time.perf_counter()
    for _ in range(days):
        eng._run()
    _sync(eng.device)
    return (time.perf_counter() - t) / days * 1e3


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="Wofost81_NWLP_CWB_CNB")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--dtype", default="float32")
    ap.add_argument("--n", type=int, default=6)
    ap.add_argument("--warmup", type=int, default=150)
    ap.add_argument("--graph", action="store_true")
    ap.add_argument("--cprofile", action="store_true")
    a = ap.parse_args(argv)
    logging.disable(logging.WARNING)
    eng = make_engine(a.config, a.n, a.device, getattr(torch, a.dtype), graph=a.graph)
    for _ in range(a.warmup):
        eng._run()
    print(f"{a.config} N={a.n} {a.device} {a.dtype} graph={a.graph}: {ms_per_day(eng):.2f} ms/day")
    from torch.profiler import profile, ProfilerActivity
    acts = [ProfilerActivity.CPU] + ([ProfilerActivity.CUDA] if a.device.startswith("cuda") else [])
    D = 10
    with profile(activities=acts) as p:
        for _ in range(D):
            eng._run()
        _sync(a.device)
    ka = p.key_averages()
    launches = sum(e.count for e in ka if e.key in ("cudaLaunchKernel", "cuLaunchKernel", "cudaLaunchKernelExC",
                                                    "cudaGraphLaunch"))
    aten = sum(e.count for e in ka if e.key.startswith("aten::"))
    gpu = sum(e.self_device_time_total for e in ka if e.device_type == torch.autograd.DeviceType.CUDA)
    print(f"per day: launches {launches / D:.0f}, aten ops {aten / D:.0f}, GPU busy {gpu / D / 1e3:.2f} ms")
    if a.cprofile:
        pr = cProfile.Profile()
        pr.enable()
        for _ in range(20):
            eng._run()
        pr.disable()
        s = io.StringIO()
        pstats.Stats(pr, stream=s).sort_stats("tottime").print_stats(30)
        print(s.getvalue())


if __name__ == "__main__":
    main()
