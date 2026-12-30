"""Learning curves from the raw per-episode logs (attached to the original repository's v1.0 release).

A curve is the share of the last 100 training episodes that reach the goal: the quantity behind rule R3 ("solved" once
the median of the last 100 returns is optimal). Thin lines: 5 seeds of the better setting; bold: their median. Runs
stop 200k steps after every success rule has fired, so each curve then holds its last value.

    python analysis/learning_curves.py        # needs results/{reruns,custom,shaping_bridge}/**/episodes.csv

Writes assets/learning_curves.png (three cases) and assets/learning_curves_all_tasks.png (all 12 rerun tasks).
"""
import glob
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import FuncFormatter, MaxNLocator

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES, OUT = os.path.join(ROOT, "results"), os.path.join(ROOT, "assets")
BLUE, DARK, ORANGE, GREY = "#2b5fd9", "#222222", "#d2551f", "#9aa0a8"
WIN = 100
TASKS = ["Empty-5x5", "Empty-8x8", "MultiRoom-N2-S4", "DoorKey-5x5", "SimpleCrossingS9N1", "LavaGapS6", "Empty-16x16",
         "Unlock", "KeyCorridorS3R1", "ObstructedMaze-1Dl", "DoorKey-8x8", "FourRooms"]


def share(run_dir, test):
    """(steps, rolling share of episodes whose return passes `test`)."""
    e = pd.read_csv(os.path.join(run_dir, "episodes.csv")).sort_values("step", kind="stable")
    s = test(e.ret.values).astype(float)
    return e.step.values, pd.Series(s).rolling(WIN, min_periods=WIN).mean().fillna(0).values


goal = lambda r: r >= 1 - 1e-6  # noqa: E731  (the goal pays 1; bonuses here are far below 1)


def r3(run_dir):
    """First step at which the median of the last 100 returns is a goal return."""
    e = pd.read_csv(os.path.join(run_dir, "episodes.csv")).sort_values("step", kind="stable")
    hit = np.flatnonzero((e.ret.rolling(WIN).median() >= 1 - 1e-6).values)
    return e.step.values[hit[0]] if len(hit) else np.inf


def better_setting(task_dir, algo):
    by = {}
    for d in sorted(glob.glob(os.path.join(task_dir, f"{algo}_*"))):
        by.setdefault(d.rsplit("_seed", 1)[0], []).append(d)
    med = {s: np.median([r3(d) for d in ds]) for s, ds in by.items()}
    s = min(med, key=med.get)
    return by[s], med[s], os.path.basename(s)


def draw(ax, dirs, test, color, label, xmax, ls="-"):
    grid = np.linspace(0, xmax, 600)
    ys = [np.interp(grid, *share(d, test), left=0) for d in dirs]
    for y in ys:
        ax.plot(grid, y, color=color, lw=0.6, alpha=0.3, ls=ls)
    ax.plot(grid, np.median(ys, axis=0), color=color, lw=2, ls=ls, label=label)


def style(ax, title, xmax):
    ax.axhline(0.5, color=GREY, lw=0.8, ls=":")
    ax.set(xlim=(0, xmax), ylim=(-0.02, 1.03))
    ax.set_title(title, loc="left", fontsize=10.5)
    ax.grid(alpha=0.25, lw=0.5)
    ax.xaxis.set_major_locator(MaxNLocator(5))
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: "0" if v == 0 else f"{v/1e6:g}M" if v >= 1e6 else f"{v/1e3:g}k"))
    ax.spines[["top", "right"]].set_visible(False)


def fmt(m):
    return "unsolved" if np.isinf(m) else f"{m/1e6:.2f}M" if m >= 1e6 else f"{m/1e3:.0f}k"


def three_cases():
    fig, ax = plt.subplots(1, 3, figsize=(13.5, 3.9))
    door = os.path.join(RES, "reruns", "MiniGrid-DoorKey-8x8-v0")
    for algo, c in (("PPO", BLUE), ("DQN", DARK)):
        ds, m, setting = better_setting(door, algo)
        draw(ax[0], ds, goal, c, f"{algo} (solved at {fmt(m)})", 1.6e6)
    style(ax[0], "DoorKey-8x8: our reruns", 1.6e6)
    draw(ax[1], ds, goal, DARK, "no bonus: reaches goal", 2e6)  # ds, setting: DQN from the loop above
    bonus = sorted(glob.glob(os.path.join(RES, "shaping_bridge", "MiniGrid-DoorKey-8x8-PickupShaped-v0", setting + "_seed*")))
    draw(ax[1], bonus, lambda r: r >= 0.2 - 1e-6, ORANGE, "key bonus: picks up key", 2e6, "--")
    draw(ax[1], bonus, goal, ORANGE, "key bonus: reaches goal", 2e6)
    style(ax[1], "DoorKey-8x8, DQN: stuck on the key bonus", 2e6)
    for kind, c in (("Sparse", GREY), ("Trap", BLUE)):
        ds, m, _ = better_setting(os.path.join(RES, "custom", f"MiniGrid-EHRCorridorM-{kind}-v0"), "PPO")
        draw(ax[2], ds, goal, c, f"{kind}: goal (solved at {fmt(m)})", 1.5e5)
    draw(ax[2], ds, lambda r: np.abs(r - 0.5) < 1e-6, ORANGE, "Trap: decoy", 1.5e5, "--")
    style(ax[2], "Medium corridor, PPO: escaping the decoy", 1.5e5)
    ax[0].set_ylabel("share of last 100 episodes")
    for a, loc in zip(ax, ("lower right", "center right", "center right")):
        a.legend(fontsize=8.5, framealpha=0.85, edgecolor="none", loc=loc)
        a.set_xlabel("environment steps")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "learning_curves.png"), dpi=150)


def all_tasks():
    fig, axes = plt.subplots(3, 4, figsize=(13.5, 8.2), sharey=True)
    for ax, t in zip(axes.flat, TASKS):
        sel = {a: better_setting(os.path.join(RES, "reruns", f"MiniGrid-{t}-v0"), a) for a in ("PPO", "DQN")}
        xmax = min(2e6, 1.8 * max(m for _, m, _ in sel.values() if np.isfinite(m)))
        for a, c in (("PPO", BLUE), ("DQN", DARK)):
            draw(ax, sel[a][0], goal, c, f"{a} {fmt(sel[a][1])}", xmax)
        print(t, {a: sel[a][1] for a in sel})
        style(ax, t, xmax)
        ax.legend(fontsize=8.5, framealpha=0.85, edgecolor="none", loc="lower right")
    for ax in axes[-1]:
        ax.set_xlabel("environment steps")
    for ax in axes[:, 0]:
        ax.set_ylabel("share reaching goal")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "learning_curves_all_tasks.png"), dpi=130)


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    three_cases()
    all_tasks()
