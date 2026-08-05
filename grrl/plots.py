"""The figure the rubric asks for: mean return against environment steps, every
method on shared axes, with the random agent as a flat reference line.

The frozen base policy is drawn as a second flat line. It is the number the
modifications have to beat, and leaving it off would let a residual look like a
success for merely exceeding random.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from grrl import agents  # noqa: E402
from grrl.evaluate import RESULTS, load_curve  # noqa: E402

FIGURES = RESULTS / "figures"

STYLE = {
    "ppo": ("#d64545", "-"),
    "sac": ("#4b7ade", "-"),
    "pets": ("#3f9d54", "-"),
    "sac_residual": ("#c8a02a", "--"),
    "sac_gated": ("#8b5cd6", "-"),
    "sac_force": ("#2aa198", "--"),
    "sac_force_aux": ("#d9772e", "-"),
}
CURVE_ORDER = ["ppo", "sac", "pets", "sac_residual", "sac_gated",
               "sac_force", "sac_force_aux"]


def baseline(name: str) -> dict | None:
    path = RESULTS / f"baseline_{name}.json"
    return json.loads(path.read_text()) if path.exists() else None


def learning_curves(out: Path | None = None):
    fig, ax = plt.subplots(figsize=(11, 6))
    plotted = 0

    for name in CURVE_ORDER:
        curve = load_curve(name)
        if not curve or not curve["points"]:
            continue
        pts = sorted(curve["points"], key=lambda p: p["steps"])
        x = np.array([p["steps"] for p in pts])
        y = np.array([p["mean_return"] for p in pts])
        sem = np.array([p.get("sem_return", 0.0) for p in pts])
        color, ls = STYLE.get(name, ("#333", "-"))
        label = agents.get(name).label
        ax.plot(x, y, ls, color=color, lw=1.8, label=label)
        ax.fill_between(x, y - sem, y + sem, color=color, alpha=0.15)
        plotted += 1

    for key, color, text in (("random", "#8a8f98", "random agent"),
                             ("base", "#000000", "frozen base policy")):
        b = baseline(key)
        if not b:
            continue
        ax.axhline(b["mean_return"], color=color, ls=":", lw=1.5,
                   label=f"{text} ({b['mean_return']:.0f}, "
                         f"{b['success_rate']:.0%} success)")

    ax.set_xlabel("environment steps")
    ax.set_ylabel("mean return over 10 held-out episodes")
    ax.set_title("Peg insertion: every method on shared axes "
                 "(shaded band is standard error)", fontsize=12)
    ax.legend(fontsize=9, loc="lower right")
    ax.grid(alpha=0.25)
    FIGURES.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    path = out or (FIGURES / "learning_curves.png")
    fig.savefig(path, dpi=150)
    print(f"wrote {path} ({plotted} learning curves)")


def success_and_gating(out: Path | None = None):
    """Success rate is the task metric; gate-open fraction is what modification 1
    actually claims to control, so they share a figure."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))

    ax = axes[0]
    for name in CURVE_ORDER:
        curve = load_curve(name)
        if not curve or not curve["points"]:
            continue
        pts = sorted(curve["points"], key=lambda p: p["steps"])
        color, ls = STYLE.get(name, ("#333", "-"))
        ax.plot([p["steps"] for p in pts],
                [p.get("success_rate", 0.0) for p in pts], ls, color=color, lw=1.6,
                label=agents.get(name).label)
    for key, color in (("random", "#8a8f98"), ("base", "#000000")):
        b = baseline(key)
        if b:
            ax.axhline(b["success_rate"], color=color, ls=":", lw=1.5)
    ax.set_xlabel("environment steps")
    ax.set_ylabel("success rate")
    ax.set_ylim(-0.02, 1.02)
    ax.set_title("Insertion success rate", fontsize=11)
    ax.legend(fontsize=8, loc="upper left")
    ax.grid(alpha=0.25)

    ax = axes[1]
    drew = False
    for name in ("sac_gated", "sac_residual"):
        curve = load_curve(name)
        if not curve:
            continue
        pts = [p for p in sorted(curve["points"], key=lambda p: p["steps"])
               if p.get("intervention_fraction") is not None]
        if not pts:
            continue
        color, ls = STYLE.get(name, ("#333", "-"))
        ax.plot([p["steps"] for p in pts],
                [p["intervention_fraction"] for p in pts], ls, color=color, lw=1.8,
                label=agents.get(name).label)
        drew = True
    ax.set_xlabel("environment steps")
    ax.set_ylabel("fraction of steps the residual is applied")
    ax.set_ylim(-0.02, 1.02)
    ax.set_title("How often the learner chooses to intervene", fontsize=11)
    if drew:
        ax.legend(fontsize=8)
    ax.grid(alpha=0.25)

    fig.tight_layout()
    path = out or (FIGURES / "success_and_gating.png")
    fig.savefig(path, dpi=150)
    print(f"wrote {path}")


def table() -> str:
    rows = ["| method | role | final return | success | gate open |",
            "|---|---|---|---|---|"]
    for key, label in (("random", "baseline"), ("base", "baseline")):
        b = baseline(key)
        if b:
            rows.append(f"| {b['label']} | {label} | {b['mean_return']:.0f} | "
                        f"{b['success_rate']:.0%} | - |")
    for name in CURVE_ORDER:
        finals = sorted(RESULTS.glob(f"final_{name}_seed*.json"))
        if not finals:
            continue
        blob = json.loads(finals[0].read_text())
        gate = blob.get("intervention_fraction")
        rows.append(f"| {blob['label']} | {agents.get(name).role} | "
                    f"{blob['mean_return']:.0f} | {blob['success_rate']:.0%} | "
                    f"{'-' if gate is None else f'{gate:.0%}'} |")
    out = "\n".join(rows)
    (RESULTS / "results_table.md").write_text(out + "\n")
    return out


if __name__ == "__main__":
    learning_curves()
    success_and_gating()
    print("\n" + table())
