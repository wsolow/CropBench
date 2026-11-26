"""Generate golden data from the frozen oracle for every scenario.

Usage: python -m harness.gen_golden [--only SUBSTR] [--out DIR]
"""
import argparse
import logging
import time

from . import GOLDEN_DIR
from .recorder import run_scenario, save_golden
from .scenarios import SCENARIOS


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default=None, help="only scenarios whose name contains this")
    ap.add_argument("--out", default=str(GOLDEN_DIR))
    a = ap.parse_args(argv)
    logging.disable(logging.WARNING)
    from pathlib import Path
    out = Path(a.out)
    todo = [s for n, s in SCENARIOS.items() if a.only is None or a.only in n]
    t0 = time.time()
    for i, sc in enumerate(todo, 1):
        t = time.time()
        rows, calls, meta = run_scenario(sc)
        save_golden(sc, rows, calls, meta, out)
        print(f"[{i:2d}/{len(todo)}] {sc.name:60s} days={len(rows)} calls={len(calls)} {time.time()-t:.1f}s",
              flush=True)
    # alternate trajectories of knife-edge scenarios
    from .scenarios import KNIFE_EDGE, knife_edge_variant
    for name in KNIFE_EDGE:
        if a.only is None or a.only in name:
            sc = knife_edge_variant(name)
            rows, calls, meta = run_scenario(sc)
            save_golden(sc, rows, calls, meta, out / "_alt")
            print(f"[alt] {name} (perturbed: {KNIFE_EDGE[name]})", flush=True)
    print(f"done in {time.time()-t0:.0f}s -> {out}")


if __name__ == "__main__":
    main()
