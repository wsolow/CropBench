"""Profile WofostEnv: step time vs number of envs, and repeated seasons with resets.

Usage (from pcse_gym/):  python -m benchmarks.profile_env [--quick] [--out benchmarks/PROFILE.md]

* scaling: build time, first reset, and steady-state ms per env.step (one simulated day, random
  discrete actions) for N envs on CPU (eager), CUDA (eager) and CUDA graph mode;
* episodes: full seasons back to back with a full reset() in between, and a "rolling" run in
  which finished envs are reset individually (reset_mask, random year) while the others go on.

Envs cycle through the six NL_8485 crop calendars (calendar-only agromanagement files), model
Wofost81_NWLP_CWB_CNB, float32.
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))  # pcse_gym source folder
ROOT = HERE.parent.parent
sys.path[:] = [p for p in sys.path if Path(p or os.getcwd()).resolve() != ROOT]  # ./pcse shadowing

import logging  # noqa: E402

import torch  # noqa: E402

from pcse_gym import WofostEnv, WofostEnvConfig  # noqa: E402

logging.disable(logging.WARNING)
AGRO = [
    "ww103_NL_8485.yaml",
    "barley_NL_8485.yaml",
    "maize_NL_8485.yaml",
    "potato_maxdur_NL_8485.yaml",
    "sugarbeet_earliest_NL_8485.yaml",
    "ww106_emerg_harvest_NL_8485.yaml",
]


def sync(device):
    if str(device).startswith("cuda"):
        torch.cuda.synchronize()


def make_env(n, device, graph=False, **kw):
    cfg = WofostEnvConfig(
        n_envs=n, device=device, cuda_graph=graph, agromanagement=[AGRO[i % len(AGRO)] for i in range(n)], **kw
    )
    return WofostEnv(cfg)


def random_actions(env, gen):
    return torch.randint(0, env.single_action_space.n, (env.num_envs,), generator=gen).to(env.device)


def scaling(n, device, graph, steps, warmup):
    gen = torch.Generator().manual_seed(0)
    t0 = time.perf_counter()
    env = make_env(n, device, graph)
    t_build = time.perf_counter() - t0
    t0 = time.perf_counter()
    env.reset()
    sync(device)
    t_reset = time.perf_counter() - t0
    for _ in range(warmup):  # includes the graph capture in graph mode
        env.step(random_actions(env, gen))
    sync(device)
    t0 = time.perf_counter()
    for _ in range(steps):
        env.step(random_actions(env, gen))
    sync(device)
    dt = (time.perf_counter() - t0) / steps
    return dict(build=t_build, reset=t_reset, step_ms=dt * 1e3, env_steps_per_s=n / dt)


def episodes(n, device, graph, n_episodes):
    """Full seasons with a full reset in between (season = 365 steps)."""
    gen = torch.Generator().manual_seed(0)
    env = make_env(n, device, graph)
    rows = []
    for ep in range(n_episodes):
        sync(device)
        t0 = time.perf_counter()
        env.reset()
        sync(device)
        t_reset = time.perf_counter() - t0
        t0 = time.perf_counter()
        steps = 0
        while True:
            _, _, term, trunc, _ = env.step(random_actions(env, gen))
            steps += 1
            if bool((term | trunc).all()):
                break
        sync(device)
        t_run = time.perf_counter() - t0
        rows.append(dict(episode=ep, reset=t_reset, season=t_run, steps=steps, step_ms=t_run / steps * 1e3))
    return rows


def rolling(n, device, graph, total_steps):
    """Envs that finish are reset individually (random year); the others keep running."""
    gen = torch.Generator().manual_seed(0)
    torch.manual_seed(0)
    env = make_env(n, device, graph)
    env.reset()
    t_step = t_reset = 0.0
    n_resets = n_calls = 0
    for _ in range(total_steps):
        sync(device)
        t0 = time.perf_counter()
        _, _, term, trunc, _ = env.step(random_actions(env, gen))
        done = term | trunc
        sync(device)
        t_step += time.perf_counter() - t0
        if bool(done.any()):
            t0 = time.perf_counter()
            env.reset(options={"reset_mask": done})
            sync(device)
            t_reset += time.perf_counter() - t0
            n_resets += int(done.sum())
            n_calls += 1
    return dict(
        steps=total_steps,
        step_ms=t_step / total_steps * 1e3,
        reset_calls=n_calls,
        envs_reset=n_resets,
        reset_ms_per_call=t_reset / max(n_calls, 1) * 1e3,
        reset_share=t_reset / (t_reset + t_step),
    )


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--out", default=str(HERE / "PROFILE.md"))
    a = ap.parse_args(argv)
    cuda = torch.cuda.is_available()
    modes = [("cpu", False)] + ([("cuda", False), ("cuda", True)] if cuda else [])
    ns = [1, 4, 16, 64, 256, 1024, 4096] if not a.quick else [2, 64]
    steps, warmup = (60, 20) if not a.quick else (10, 5)
    lines = [
        "# WofostEnv profile",
        "",
        f"torch {torch.__version__}, "
        + (torch.cuda.get_device_name(0) if cuda else "no CUDA")
        + f", CPU threads {torch.get_num_threads()}. Model Wofost81_NWLP_CWB_CNB, float32, envs cycle "
        "through 6 NL_8485 crop calendars, random discrete actions (irrigation / N every step).",
        "",
        "## Step time vs number of envs",
        "",
        "| N | mode | build [s] | first reset [ms] | ms / step | env-steps / s |",
        "|---|---|---|---|---|---|",
    ]
    for n in ns:
        for device, graph in modes:
            if device == "cpu" and n > 1024:
                continue
            r = scaling(n, device, graph, steps, warmup)
            mode = "cuda graph" if graph else f"{device} eager"
            lines.append(
                f"| {n} | {mode} | {r['build']:.2f} | {r['reset']*1e3:.1f} | {r['step_ms']:.2f} | "
                f"{r['env_steps_per_s']:,.0f} |"
            )
            print(lines[-1], flush=True)

    lines += [
        "",
        "## Seasons with full resets",
        "",
        "Back-to-back seasons (until every env terminated), `env.reset()` before each.",
        "",
        "| N | mode | episode | reset [ms] | season [s] | steps | ms / step |",
        "|---|---|---|---|---|---|---|",
    ]
    ep_n = [2, 256] if not a.quick else [2]
    for n in ep_n:
        for device, graph in modes:
            for r in episodes(n, device, graph, 3 if not a.quick else 2):
                mode = "cuda graph" if graph else f"{device} eager"
                lines.append(
                    f"| {n} | {mode} | {r['episode']} | {r['reset']*1e3:.1f} | {r['season']:.2f} | "
                    f"{r['steps']} | {r['step_ms']:.2f} |"
                )
                print(lines[-1], flush=True)

    lines += [
        "",
        "## Rolling partial resets",
        "",
        "Finished envs are reset individually (`reset_mask`, random year with complete weather) while "
        "the others continue; 2 seasons worth of steps.",
        "",
        "| N | mode | ms / step | reset calls | envs reset | ms / reset call | reset share of time |",
        "|---|---|---|---|---|---|---|",
    ]
    for n in ep_n:
        for device, graph in modes:
            r = rolling(n, device, graph, 730 if not a.quick else 400)
            mode = "cuda graph" if graph else f"{device} eager"
            lines.append(
                f"| {n} | {mode} | {r['step_ms']:.2f} | {r['reset_calls']} | {r['envs_reset']} | "
                f"{r['reset_ms_per_call']:.1f} | {r['reset_share']:.0%} |"
            )
            print(lines[-1], flush=True)
    Path(a.out).write_text("\n".join(lines) + "\n")
    print("wrote", a.out)


if __name__ == "__main__":
    main()
