"""
Audit SRACE-v3 synthetic training occupancy distribution.
"""

from pathlib import Path

import numpy as np
import pandas as pd

from ml.gym_env import SRACEEnv


N_EPISODES = 500

OUTPUT_DIR = Path("runs/ppo/training_audit")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

env = SRACEEnv(scenario="random")

rows = []

try:

    for episode in range(N_EPISODES):

        seed = 400000 + episode

        obs, info = env.reset(seed=seed)

        trajectory = np.asarray(
            env.occupancy_trajectory
        )[:env.max_steps]

        people = trajectory.sum(axis=1)

        occupied_zones = (
            trajectory > 0
        ).sum(axis=1)

        rows.append({
            "episode": episode,
            "seed": seed,
            "scenario": info["scenario"],
            "steps": len(trajectory),
            "mean_people": people.mean(),
            "max_people": people.max(),
            "mean_occupied_zones":
                occupied_zones.mean(),
            "empty_steps":
                int((people == 0).sum()),
            "sparse_steps":
                int(((occupied_zones >= 1) &
                     (occupied_zones <= 2)).sum()),
            "medium_steps":
                int(((occupied_zones >= 3) &
                     (occupied_zones <= 4)).sum()),
            "crowded_steps":
                int((occupied_zones >= 5).sum())
        })

finally:

    env.close()


df = pd.DataFrame(rows)

df.to_csv(
    OUTPUT_DIR / "episode_distribution.csv",
    index=False
)

summary = df.groupby("scenario").agg(
    episodes=("episode", "size"),
    steps=("steps", "sum"),
    mean_people=("mean_people", "mean"),
    mean_occupied_zones=(
        "mean_occupied_zones", "mean"
    ),
    empty_steps=("empty_steps", "sum"),
    sparse_steps=("sparse_steps", "sum"),
    medium_steps=("medium_steps", "sum"),
    crowded_steps=("crowded_steps", "sum")
)

summary["episode_pct"] = (
    100 * summary["episodes"] / N_EPISODES
)

summary.to_csv(
    OUTPUT_DIR / "scenario_distribution.csv"
)

total_steps = int(df["steps"].sum())

categories = [
    "empty_steps",
    "sparse_steps",
    "medium_steps",
    "crowded_steps"
]

assert int(
    df[categories].sum().sum()
) == total_steps

print("=" * 70)
print("SRACE-v3 TRAINING DISTRIBUTION AUDIT")
print("=" * 70)

print("\nEpisodes:", N_EPISODES)
print("Total timesteps:", total_steps)

print("\nSCENARIO DISTRIBUTION")
print(summary.round(4).to_string())

print("\nOCCUPANCY DISTRIBUTION")

for category in categories:

    count = int(df[category].sum())
    percentage = 100 * count / total_steps

    print(
        f"{category:20s}: "
        f"{count:8d} ({percentage:.2f}%)"
    )

print(
    "\nMean people:",
    round(
        np.average(
            df["mean_people"],
            weights=df["steps"]
        ),
        4
    )
)

print(
    "Mean occupied zones:",
    round(
        np.average(
            df["mean_occupied_zones"],
            weights=df["steps"]
        ),
        4
    )
)

print("\nResults saved to:", OUTPUT_DIR)

print("\nTRAINING DISTRIBUTION AUDIT COMPLETED")
