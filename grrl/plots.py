"""Figures for the report.

The rubric asks for every method on one set of axes, mean return against
training environment steps, with the random agent as a constant line. That is
figure one. The other two carry the findings that the return axis cannot show:
what the gate learned to do, and what happened when the two modifications were
composed.

Curves from repeated seeds are stored in the same file and separated here by
step index, since every seed evaluates on the same schedule.
"""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

# These figures get scaled down to text width in the report, so anything set at
# a comfortable on-screen size ends up unreadable in print.
plt.rcParams.update({
    "font.size": 11, "axes.titlesize": 12, "axes.labelsize": 11,
    "xtick.labelsize": 10, "ytick.labelsize": 10, "legend.fontsize": 9,
    "figure.titlesize": 13,
})
import numpy as np  # noqa: E402

RESULTS = Path("results")
CURVES = RESULTS / "curves"
FIGURES = RESULTS / "figures"

STYLE = {
    "random": ("#8a8f98", "random agent"),
    "base": ("#444444", "frozen base policy (no learning)"),
    "ppo": ("#d64545", "PPO (on-policy PG)"),
    "sac": ("#d9772e", "SAC (off-policy Q)"),
    "pets": ("#8b5cd6", "PETS (model-based)"),
    "sac_force": ("#b08968", "SAC + forces (mod 2)"),
    "sac_force_aux": ("#8d6e63", "SAC + forces + aux (mod 2)"),
    "sac_residual": ("#3f9d54", "always-on residual"),
    "sac_gated": ("#4b7ade", "gated residual (mod 1)"),
    "sac_gated_force": ("#c8a02a", "gated + forces (mod 1+2)"),
    "sac_gated_force_aux": ("#a08020", "gated + forces + aux (mod 1+2)"),
}


def load_curve(name: str) -> tuple[np.ndarray, np.ndarray, np.ndarray, int] | None:
    """Return (steps, mean, spread, n_seeds), grouping repeated seeds by step."""
    path = CURVES / f"{name}.json"
    if not path.exists():
        return None
    points = json.loads(path.read_text())["points"]
    by_step: dict[int, list[dict]] = defaultdict(list)
    for p in points:
        by_step[int(p["steps"])].append(p)
    steps = np.array(sorted(by_step))
    runs = [by_step[s] for s in steps]
    mean = np.array([np.mean([p["mean_return"] for p in r]) for r in runs])
    spread = np.array([np.std([p["mean_return"] for p in r]) for r in runs])
    n = int(np.median([len(r) for r in runs]))
    return steps, mean, spread, n


def load_final(name: str) -> list[dict]:
    return [json.loads(p.read_text()) for p in RESULTS.glob(f"final_{name}_seed*.json")]


def _flat_line(ax, name: str, xmax: float):
    """A policy that does no learning is a horizontal line, not a curve."""
    finals = load_final(name)
    if not finals:
        return
    value = float(np.mean([f["mean_return"] for f in finals]))
    color, label = STYLE[name]
    ax.axhline(value, color=color, ls="--", lw=1.5,
               label=f"{label} — {value:.0f}")
    _ = xmax


def learning_curves(out: Path | None = None):
    order = ["ppo", "sac", "pets", "sac_force", "sac_force_aux",
             "sac_residual", "sac_gated", "sac_gated_force", "sac_gated_force_aux"]
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.6))

    # left: the figure the rubric asks for, every method on shared axes
    ax = axes[0]
    xmax = 0
    for name in order:
        loaded = load_curve(name)
        if loaded is None:
            continue
        steps, mean, spread, n = loaded
        color, label = STYLE[name]
        xmax = max(xmax, steps.max())
        suffix = f" (n={n})" if n > 1 else ""
        ax.plot(steps, mean, color=color, lw=1.8, label=label + suffix)
        if n > 1:
            ax.fill_between(steps, mean - spread, mean + spread,
                            color=color, alpha=0.15)
    for flat in ("random", "base"):
        _flat_line(ax, flat, xmax)
    ax.set_xlabel("environment steps")
    ax.set_ylabel("mean return over 10 evaluation episodes")
    ax.set_title("Return", fontsize=11)
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8.5, loc="center left", framealpha=0.94)

    # right: success rate, the metric that actually says whether the peg went in.
    # Return and success are not interchangeable here -- a policy can accumulate
    # reward by hovering near the hole without ever inserting.
    ax = axes[1]
    for name in order:
        path = CURVES / f"{name}.json"
        if not path.exists():
            continue
        points = json.loads(path.read_text())["points"]
        by_step: dict[int, list[float]] = defaultdict(list)
        for p in points:
            by_step[int(p["steps"])].append(p["success_rate"] * 100)
        steps = np.array(sorted(by_step))
        mean = np.array([np.mean(by_step[s]) for s in steps])
        color, label = STYLE[name]
        ax.plot(steps, mean, color=color, lw=1.8, label=label)
    base = load_final("base")
    if base:
        v = float(np.mean([f["success_rate"] for f in base])) * 100
        ax.axhline(v, color="#444", ls="--", lw=1.5, label=f"frozen base — {v:.0f}%")
    ax.axhline(0, color="#8a8f98", ls="--", lw=1.5, label="random agent — 0%")
    ax.set_xlabel("environment steps")
    ax.set_ylabel("success rate (%)")
    ax.set_ylim(-4, 104)
    ax.set_title("Task success", fontsize=11)
    ax.grid(alpha=0.25)

    fig.suptitle("Peg insertion, 200k steps per run "
                 "(shaded band = ±1 sd over seeds)", fontsize=12)
    FIGURES.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    path = out or FIGURES / "learning_curves.png"
    fig.savefig(path, dpi=150)
    print("wrote", path)


def gating_behaviour(out: Path | None = None):
    """What the gate actually learned, which the return axis cannot show."""
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.0))

    ax = axes[0]
    for name in ("sac_gated", "sac_gated_force"):
        path = CURVES / f"{name}.json"
        if not path.exists():
            continue
        points = json.loads(path.read_text())["points"]
        by_step: dict[int, list[float]] = defaultdict(list)
        for p in points:
            by_step[int(p["steps"])].append(p.get("intervention_fraction", 0.0) * 100)
        steps = np.array(sorted(by_step))
        mean = np.array([np.mean(by_step[s]) for s in steps])
        sd = np.array([np.std(by_step[s]) for s in steps])
        color, label = STYLE[name]
        ax.plot(steps, mean, color=color, lw=1.8, label=label)
        ax.fill_between(steps, mean - sd, mean + sd, color=color, alpha=0.15)
    ax.axhline(100, color="#3f9d54", ls="--", lw=1.5,
               label="always-on residual (100% by construction)")
    ax.set_xlabel("environment steps")
    ax.set_ylabel("% of timesteps the learned policy holds control")
    ax.set_ylim(0, 108)
    # Titled from what three seeds actually show. On seed 0 alone the rate rose
    # to 76% and then fell to ~34%, which looked like the gate learning to hand
    # control back. That pattern did not replicate: averaged over seeds it climbs
    # and then plateaus near 60%.
    ax.set_title("The gate converges to partial control, not full takeover",
                 fontsize=11)
    ax.legend(fontsize=8, loc="lower right")
    ax.grid(alpha=0.25)

    # right: per-seed success, because the spread is the finding
    ax = axes[1]
    configs = ["sac_residual", "sac_gated", "sac_gated_force"]
    for i, name in enumerate(configs):
        finals = load_final(name)
        if not finals:
            continue
        vals = [f["success_rate"] * 100 for f in finals]
        color, label = STYLE[name]
        ax.scatter([i] * len(vals), vals, color=color, s=70, zorder=3,
                   label=f"{label}: {np.mean(vals):.0f}% ± {np.std(vals):.0f}")
        ax.plot([i - 0.16, i + 0.16], [np.mean(vals)] * 2, color=color, lw=2.5)
    base = load_final("base")
    if base:
        # average over seeds, or this disagrees with the results table
        bv = float(np.mean([f["success_rate"] for f in base])) * 100
        ax.axhline(bv, color="#444", ls="--", lw=1.5,
                   label=f"frozen base policy: {bv:.0f}%")
    ax.set_xticks(range(len(configs)),
                  ["always-on\nresidual", "gated\n(mod 1)", "gated + forces\n(mod 1+2)"],
                  fontsize=9)
    ax.set_ylabel("success rate, 20 evaluation episodes")
    ax.set_ylim(0, 105)
    ax.set_title("Every seed shown: gating is tighter, forces are worse",
                 fontsize=11)
    ax.legend(fontsize=8, loc="lower left")
    ax.grid(axis="y", alpha=0.25)

    fig.tight_layout()
    path = out or FIGURES / "gating.png"
    fig.savefig(path, dpi=150)
    print("wrote", path)


def reward_density(out: Path | None = None):
    """Why the from-scratch curves are flat: the reward a random policy can
    reach carries almost no signal."""
    path = RESULTS / "reward_density.json"
    if not path.exists():
        return
    rows = json.loads(path.read_text())
    fig, ax = plt.subplots(figsize=(7, 4.2))
    labels = [r["label"] for r in rows]
    means = [r["reward_mean_per_step"] for r in rows]
    maxes = [r["reward_max_per_step"] for r in rows]
    x = np.arange(len(rows))
    ax.bar(x - 0.2, means, 0.4, label="mean reward per step", color="#4b7ade")
    ax.bar(x + 0.2, maxes, 0.4, label="max reward seen", color="#4b7ade", alpha=0.45)
    ax.set_yscale("log")
    ax.set_xticks(x, labels, fontsize=9)
    ax.set_ylabel("reward per step (log scale)")
    if len(rows) >= 2 and rows[0]["reward_mean_per_step"] > 0:
        ratio = rows[1]["reward_mean_per_step"] / rows[0]["reward_mean_per_step"]
        ax.set_title(f"The base policy sees {ratio:.0f}x the reward density that "
                     f"random exploration does", fontsize=11)
    ax.legend(fontsize=9)
    ax.grid(axis="y", alpha=0.25, which="both")
    fig.tight_layout()
    p = out or FIGURES / "reward_density.png"
    fig.savefig(p, dpi=150)
    print("wrote", p)


def table() -> str:
    order = ["random", "base", "ppo", "sac", "pets", "sac_force", "sac_force_aux",
             "sac_residual", "sac_gated", "sac_gated_force", "sac_gated_force_aux"]
    lines = ["| method | seeds | success rate | return | intervention |",
             "|---|---|---|---|---|"]
    for name in order:
        finals = load_final(name)
        if not finals:
            continue
        s = np.array([f["success_rate"] for f in finals]) * 100
        r = np.array([f["mean_return"] for f in finals])
        iv = [f.get("intervention_fraction") for f in finals]
        iv = [v for v in iv if v is not None]
        iv_txt = f"{np.mean(iv) * 100:.0f}%" if iv else "—"
        sd_s = f" ± {s.std():.0f}" if len(s) > 1 else ""
        sd_r = f" ± {r.std():.0f}" if len(r) > 1 else ""
        lines.append(f"| {STYLE[name][1]} | {len(finals)} | {s.mean():.0f}%{sd_s} | "
                     f"{r.mean():.0f}{sd_r} | {iv_txt} |")
    out = "\n".join(lines)
    (RESULTS / "results_table.md").write_text(out + "\n")
    return out


if __name__ == "__main__":
    learning_curves()
    gating_behaviour()
    reward_density()
    print("\n" + table())
