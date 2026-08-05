"""Pick the base-policy degradation.

The residual only has something to learn if the base policy is imperfect, and the
comparison is only readable if it is imperfect by a stated, reproducible amount.
This sweeps candidate degradations and reports success rate, so the choice in
base_policy.DEFAULT_DEGRADATION is a measurement rather than a guess.
"""

from __future__ import annotations

import json
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")

from grrl.base_policy import Degradation, evaluate_base  # noqa: E402

CANDIDATES = [
    ("ideal", Degradation()),
    ("noise_only", Degradation(action_noise=0.10)),
    ("small_offset", Degradation(calibration_offset=(0.0, -0.02, 0.0),
                                 action_noise=0.05)),
    ("medium_offset", Degradation(calibration_offset=(0.0, -0.035, 0.012),
                                  action_noise=0.05, gripper_delay=2)),
    ("large_offset", Degradation(calibration_offset=(0.0, -0.05, 0.02),
                                 action_noise=0.05, gripper_delay=2)),
    ("delay_only", Degradation(gripper_delay=4)),
    ("hard", Degradation(calibration_offset=(0.01, -0.06, 0.02),
                         action_noise=0.10, gripper_delay=3)),
]


def main(episodes: int = 25):
    rows = []
    for name, deg in CANDIDATES:
        res = evaluate_base(episodes=episodes, degradation=deg, seed=0)
        rows.append({"name": name, **deg.as_dict(), **res})
        print(f"{name:14s} success {res['success_rate']:5.1%}  grasp {res['grasp_rate']:5.1%}  "
              f"return {res['mean_return']:8.0f}  dist {res['mean_best_distance']:.3f}")

    out = Path("results/base_policy_sweep.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(rows, indent=2))
    print(f"\nwrote {out}")
    print("target: a base policy near 50% success, so a residual has measurable "
          "headroom in both directions")


if __name__ == "__main__":
    main()
