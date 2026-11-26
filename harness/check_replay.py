"""Replay every module (and the crop/soil trees) of every golden scenario against the oracle.

Usage: python -m harness.check_replay [--only SUBSTR]
"""
import argparse
import logging
import time

from .replay import module_paths, replay
from .scenarios import SCENARIOS


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default=None)
    a = ap.parse_args(argv)
    logging.disable(logging.WARNING)
    t0, bad, n = time.time(), [], 0
    for name in SCENARIOS:
        if a.only and a.only not in name:
            continue
        paths = module_paths(name)
        for p in paths:
            r = replay(name, p)
            n += 1
            if not r["ok"]:
                bad.append((name, p, r.get("error"), r.get("mismatches", [])[:3]))
                print(f"BAD {name} {p}: {r.get('error')} {r.get('mismatches', [])[:2]}", flush=True)
        print(f"{name}: {len(paths)} modules replayed", flush=True)
    print(f"replayed {n} module/scenario pairs in {time.time()-t0:.0f}s; failures: {len(bad)}")
    return bad


if __name__ == "__main__":
    main()
