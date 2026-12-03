"""
SRACE-v3 real-image-driven controller evaluation.

Replays saved YOLO occupancy predictions from the
75-image AIRC test dataset.

Each image represents an assumed 60-second interval.
The replay is a simulation, not measured real-time
classroom operation.
"""

import os

os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt

from stable_baselines3 import PPO

from core.occupancy_adapter import (
    load_occupancy_csv,
    ZONE_ORDER
)

from ml.gym_env import (
    SRACEEnv,
    TICK_SECONDS,
    MAX_PEOPLE_PER_ZONE
)

from optimizer.sequential_controller import (
    SequentialController
)


ROOT = Path(__file__).resolve().parents[1]

CSV_PATH = (
    ROOT
    / "runs/airc/zone_occupancy/zone_occupancy.csv"
)

IMAGE_DIR = (
    ROOT
    / "datasets/airc_person/images/test"
)

MODEL_PATH = (
    ROOT
    / "models/srace_v3/extended_energy2_seed42"
    / "checkpoints/ppo_358400_steps.zip"
)

OUTPUT_DIR = (
    ROOT
    / "runs/benchmarks/real_image_replay"
)

CONTROLLERS = [
    "All_ON",
    "All_OFF",
    "Exact",
    "Constrained_Reward",
    "PPO",
    "Hybrid_PPO"
]

HARD_CONSTRAINT_CONTROLLERS = [
    "All_ON",
    "Exact",
    "Constrained_Reward",
    "Hybrid_PPO"
]

SEQUENCES = ["015", "016", "017"]

SECONDS_PER_IMAGE = 60

STEPS_PER_IMAGE = (
    SECONDS_PER_IMAGE // TICK_SECONDS
)


def load_sequences():

    records = load_occupancy_csv(CSV_PATH)

    assert len(records) == 75

    csv_names = {
        record["image"]
        for record in records
    }

    image_names = {
        path.name
        for path in IMAGE_DIR.glob("*.jpg")
    }

    assert len(csv_names) == len(records)

    assert csv_names == image_names, (
        "CSV and test image filenames differ"
    )

    sequences = {}

    for sequence in SEQUENCES:

        selected = [
            record
            for record in records
            if record["image"].startswith(
                sequence + "_"
            )
        ]

        selected.sort(
            key=lambda record: int(
                Path(record["image"])
                .stem.split("_")[1]
            )
        )

        assert len(selected) == 25

        sequences[sequence] = selected

    assert sum(
        len(records)
        for records in sequences.values()
    ) == 75

    return sequences


def choose_action(
    name,
    env,
    obs,
    engine,
    model
):

    decision = {}

    if name == "All_ON":

        action = np.ones(
            env.n_appliances,
            dtype=np.int8
        )

    elif name == "All_OFF":

        action = np.zeros(
            env.n_appliances,
            dtype=np.int8
        )

    elif name == "Exact":

        action = engine.minimum_power(env)

    elif name == "Constrained_Reward":

        action = engine.reward_matched(
            env,
            constrained=True
        )

    elif name in ["PPO", "Hybrid_PPO"]:

        proposed, _ = model.predict(
            obs,
            deterministic=True
        )

        proposed = np.asarray(
            proposed,
            dtype=np.int8
        )

        if name == "PPO":

            action = proposed

        else:

            action = engine.hybrid(
                env,
                proposed
            )

            decision = dict(
                engine.last_decision
            )

    else:

        raise ValueError(
            f"Unknown controller: {name}"
        )

    return action, decision


def replay_sequence(
    controller,
    sequence,
    records,
    model
):

    occupancy = np.stack([
        record["occupancy"]
        for record in records
    ])

    trajectory = np.repeat(
        occupancy,
        STEPS_PER_IMAGE,
        axis=0
    )

    total_steps = len(trajectory)

    env = SRACEEnv(
        scenario="empty",
        max_steps=total_steps
    )

    seed = 900000 + int(sequence)

    env.reset(seed=seed)

    # Replace synthetic occupancy with real-image
    # occupancy. Preserve original physics and reward.

    env.occupancy_trajectory = np.vstack([
        trajectory,
        trajectory[-1]
    ]).astype(np.int32)

    env.zone_people = (
        env.occupancy_trajectory[0].copy()
    )

    env.active_scenario = (
        "real_sequence_" + sequence
    )

    obs = env._get_observation()

    engine = SequentialController(env)

    rows = []

    try:

        for step in range(total_steps):

            frame_index = (
                step // STEPS_PER_IMAGE
            )

            record = records[frame_index]

            np.testing.assert_array_equal(
                env.zone_people,
                record["occupancy"]
            )

            start = time.perf_counter_ns()

            action, decision = choose_action(
                controller,
                env,
                obs,
                engine,
                model
            )

            decision_ms = (
                time.perf_counter_ns() - start
            ) / 1e6

            assert env.action_space.contains(
                action
            )

            (
                obs,
                reward,
                terminated,
                truncated,
                info
            ) = env.step(action)

            people = info["total_people"]

            occupied = info["n_occupied"]

            assert people == record[
                "total_occupancy"
            ]

            if controller in (
                HARD_CONSTRAINT_CONTROLLERS
            ):

                assert info["feasible"], (
                    controller,
                    sequence,
                    step
                )

            if controller == "Hybrid_PPO":

                if people == 0:

                    assert not np.any(action)

            row = {
                "controller": controller,
                "sequence": sequence,
                "image": record["image"],
                "frame_index": frame_index,
                "step": step,
                "simulated_seconds":
                    (step + 1) * TICK_SECONDS,

                "total_people": people,
                "outside_detections":
                    record["outside"],

                "occupied_zones": occupied,
                "served_zones": info["n_served"],

                "served_people":
                    people
                    * info[
                        "occupant_service_fraction"
                    ],

                "feasible":
                    bool(info["feasible"]),

                "power_w":
                    info["total_power_w"],

                "energy_wh":
                    info["energy_wh"],

                "switches":
                    info["switches"],

                "reward": reward,

                "weighted_discomfort_c":
                    info["weighted_discomfort_c"],

                "weighted_effective_temp_c":
                    info["weighted_effective_temp"],

                "weighted_co2_ppm":
                    float(
                        np.dot(
                            info["occupancy"],
                            info["co2"]
                        ) / people
                    ) if people else np.nan,

                "max_occupied_co2_ppm":
                    info["max_occupied_co2"],

                "ventilation_warning":
                    info["ventilation_warning"],

                "decision_ms": decision_ms,

                "active_fans":
                    int(
                        action[:env.n_fans].sum()
                    ),

                "active_lights":
                    int(
                        action[env.n_fans:].sum()
                    ),

                "selected_appliances":
                    ",".join(
                        appliance.id
                        for appliance, state in zip(
                            env.cfg.fans
                            + env.cfg.lights,
                            action
                        )
                        if state
                    ),

                "action":
                    "".join(
                        str(int(value))
                        for value in action
                    ),

                "empty_all_off":
                    bool(
                        people == 0
                        and not np.any(action)
                    ),

                "ann_out_of_range":
                    bool(
                        np.any(
                            info["occupancy"]
                            > MAX_PEOPLE_PER_ZONE
                        )
                    ),

                "hybrid_reason":
                    decision.get("reason", ""),

                "hybrid_action_changed":
                    decision.get(
                        "action_changed",
                        False
                    ),

                "hybrid_corrected_bits":
                    decision.get(
                        "corrected_bits",
                        0
                    )
            }

            for index, zone in enumerate(
                ZONE_ORDER
            ):

                row[f"{zone}_people"] = int(
                    info["occupancy"][index]
                )

                row[f"{zone}_airflow"] = float(
                    info["airflow"][index]
                )

                row[f"{zone}_lux"] = float(
                    info["lux"][index]
                )

                row[f"{zone}_actual_temp"] = float(
                    info["actual_temps"][index]
                )

                row[f"{zone}_effective_temp"] = float(
                    info["effective_temps"][index]
                )

                row[f"{zone}_co2"] = float(
                    info["co2"][index]
                )

            rows.append(row)

            assert (
                terminated or truncated
            ) == (step == total_steps - 1)

    finally:

        env.close()

    return rows


def summarize(group):

    occupied = group[
        group["total_people"] > 0
    ]

    empty = group[
        group["total_people"] == 0
    ]

    people_steps = occupied[
        "total_people"
    ].sum()

    zone_steps = occupied[
        "occupied_zones"
    ].sum()

    hours = (
        len(group) * TICK_SECONDS / 3600
    )

    energy = group["energy_wh"].sum()

    baseline = 690.0 * hours

    def weighted(column):

        if not people_steps:
            return np.nan

        return float(
            (
                occupied[column]
                * occupied["total_people"]
            ).sum() / people_steps
        )

    return {
        "images":
            group["image"].nunique(),

        "steps": len(group),

        "simulated_minutes":
            hours * 60,

        "energy_wh": energy,

        "baseline_energy_wh": baseline,

        "mean_power_w":
            energy / hours,

        "energy_reduction_pct":
            100 * (1 - energy / baseline),

        "feasibility_pct":
            100 * occupied["feasible"].mean()
            if len(occupied) else np.nan,

        "occupant_service_pct":
            100 * occupied["served_people"].sum()
            / people_steps
            if people_steps else np.nan,

        "zone_service_pct":
            100 * occupied["served_zones"].sum()
            / zone_steps
            if zone_steps else np.nan,

        "weighted_discomfort_c":
            weighted("weighted_discomfort_c"),

        "weighted_effective_temp_c":
            weighted(
                "weighted_effective_temp_c"
            ),

        "weighted_co2_ppm":
            weighted("weighted_co2_ppm"),

        "ventilation_warning_pct":
            100
            * occupied["ventilation_warning"].mean()
            if len(occupied) else np.nan,

        "total_switches":
            int(group["switches"].sum()),

        "switches_per_hour":
            group["switches"].sum() / hours,

        "mean_decision_ms":
            group["decision_ms"].mean(),

        "p95_decision_ms":
            group["decision_ms"].quantile(0.95),

        "empty_steps": len(empty),

        "empty_shutdown_pct":
            100 * empty["empty_all_off"].mean()
            if len(empty) else np.nan,

        "out_of_training_range_steps":
            int(group["ann_out_of_range"].sum()),

        "total_reward":
            group["reward"].sum()
    }


def verify_pairing(df):

    for (sequence, step), group in df.groupby(
        ["sequence", "step"]
    ):

        assert len(group) == len(CONTROLLERS)

        assert group["controller"].nunique() == (
            len(CONTROLLERS)
        )

        assert group["image"].nunique() == 1

        assert group["total_people"].nunique() == 1

        for zone in ZONE_ORDER:

            assert group[
                f"{zone}_people"
            ].nunique() == 1

            for field in [
                "actual_temp",
                "co2"
            ]:

                values = group[
                    f"{zone}_{field}"
                ].to_numpy()

                np.testing.assert_allclose(
                    values,
                    values[0],
                    atol=1e-8
                )

    print(
        "[PASS] All controllers received identical "
        "occupancy and environmental trajectories"
    )


def create_plots(summary, df):

    specs = [
        (
            "energy_reduction_pct",
            "Energy savings (%)",
            "energy_savings.png"
        ),
        (
            "feasibility_pct",
            "Occupied-step feasibility (%)",
            "feasibility.png"
        ),
        (
            "occupant_service_pct",
            "Occupant service (%)",
            "occupant_service.png"
        ),
        (
            "total_switches",
            "Total appliance switches",
            "switches.png"
        ),
        (
            "weighted_discomfort_c",
            "Weighted thermal discomfort (C)",
            "thermal_discomfort.png"
        ),
        (
            "mean_decision_ms",
            "Mean decision time (ms)",
            "decision_latency.png"
        )
    ]

    for metric, ylabel, filename in specs:

        fig, ax = plt.subplots(
            figsize=(10, 5)
        )

        ax.bar(
            summary.index,
            summary[metric]
        )

        ax.set_ylabel(ylabel)

        ax.set_title(
            "SRACE-v3 Real-Image Replay"
        )

        ax.tick_params(
            axis="x",
            rotation=25
        )

        ax.grid(
            axis="y",
            alpha=0.25
        )

        fig.tight_layout()

        fig.savefig(
            OUTPUT_DIR / filename,
            dpi=180
        )

        plt.close(fig)

    for sequence in SEQUENCES:

        subset = df[
            df["sequence"] == sequence
        ]

        power = subset.pivot(
            index="simulated_seconds",
            columns="controller",
            values="power_w"
        )

        power.index = power.index / 60

        ax = power.plot(
            figsize=(12, 6),
            drawstyle="steps-post"
        )

        ax.set_xlabel(
            "Simulated minutes"
        )

        ax.set_ylabel("Power (W)")

        ax.set_title(
            f"Sequence {sequence}: "
            "Controller Power Profiles"
        )

        ax.grid(alpha=0.25)

        ax.figure.tight_layout()

        ax.figure.savefig(
            OUTPUT_DIR
            / f"sequence_{sequence}_power.png",
            dpi=180
        )

        plt.close(ax.figure)


def main():

    torch.set_num_threads(2)

    start = time.perf_counter()

    print("=" * 75)
    print("SRACE-v3 REAL-IMAGE CONTROLLER EVALUATION")
    print("=" * 75)

    assert (
        SECONDS_PER_IMAGE % TICK_SECONDS == 0
    )

    sequences = load_sequences()

    print(
        "[PASS] All 75 test images matched "
        "their saved occupancy records"
    )

    records = [
        record
        for group in sequences.values()
        for record in group
    ]

    occupancy_matrix = np.stack([
        record["occupancy"]
        for record in records
    ])

    print(
        "Total detected:",
        sum(
            record["total_detected"]
            for record in records
        )
    )

    print(
        "Total in-zone counts:",
        int(occupancy_matrix.sum())
    )

    print(
        "Outside detections:",
        sum(
            record["outside"]
            for record in records
        )
    )

    print(
        "Maximum people in one zone:",
        int(occupancy_matrix.max())
    )

    print(
        "Images exceeding ANN occupancy range:",
        int(
            np.any(
                occupancy_matrix
                > MAX_PEOPLE_PER_ZONE,
                axis=1
            ).sum()
        )
    )

    model = PPO.load(
        str(MODEL_PATH),
        device="cpu"
    )

    assert model.observation_space.shape == (42,)

    assert model.action_space.shape == (12,)

    assert model.num_timesteps == 358400

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=False
    )

    metadata = {
        "controllers": CONTROLLERS,
        "sequences": SEQUENCES,
        "images": 75,
        "seconds_per_image": SECONDS_PER_IMAGE,
        "seconds_per_step": TICK_SECONDS,
        "steps_per_image": STEPS_PER_IMAGE,
        "timing_is_assumed": True,
        "reset_between_sequences": True,
        "occupancy_source": str(CSV_PATH),
        "model_path": str(MODEL_PATH),
        "zone_order": list(ZONE_ORDER),
        "baseline_power_w": 690,
        "ann_max_training_people_per_zone":
            MAX_PEOPLE_PER_ZONE
    }

    with open(
        OUTPUT_DIR / "evaluation_config.json",
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            metadata,
            file,
            indent=4
        )

    rows = []

    for controller in CONTROLLERS:

        for sequence, records in (
            sequences.items()
        ):

            result = replay_sequence(
                controller,
                sequence,
                records,
                model
            )

            rows.extend(result)

            energy = sum(
                row["energy_wh"]
                for row in result
            )

            print(
                f"{controller:20s} | "
                f"Sequence {sequence} | "
                f"{len(result)} steps | "
                f"{energy:.2f} Wh",
                flush=True
            )

            pd.DataFrame(rows).to_csv(
                OUTPUT_DIR / "partial_results.csv",
                index=False
            )

    df = pd.DataFrame(rows)

    assert len(df) == (
        len(CONTROLLERS)
        * 75
        * STEPS_PER_IMAGE
    )

    verify_pairing(df)

    df.to_csv(
        OUTPUT_DIR / "step_results.csv",
        index=False
    )

    summary = pd.DataFrame({

        controller: summarize(
            df[df["controller"] == controller]
        )

        for controller in CONTROLLERS

    }).T

    summary.index.name = "controller"

    summary.to_csv(
        OUTPUT_DIR / "controller_summary.csv"
    )

    sequence_rows = []

    for (controller, sequence), group in (
        df.groupby(
            ["controller", "sequence"]
        )
    ):

        row = summarize(group)

        row["controller"] = controller

        row["sequence"] = sequence

        sequence_rows.append(row)

    sequence_summary = pd.DataFrame(
        sequence_rows
    ).set_index(
        ["controller", "sequence"]
    )

    sequence_summary.to_csv(
        OUTPUT_DIR / "sequence_summary.csv"
    )

    frame_rows = []

    for (controller, image), group in (
        df.groupby(
            ["controller", "image"]
        )
    ):

        row = summarize(group)

        row["controller"] = controller

        row["image"] = image

        row["sequence"] = group[
            "sequence"
        ].iloc[0]

        row["total_people"] = group[
            "total_people"
        ].iloc[0]

        row["outside_detections"] = group[
            "outside_detections"
        ].iloc[0]

        frame_rows.append(row)

    pd.DataFrame(frame_rows).to_csv(
        OUTPUT_DIR / "image_summary.csv",
        index=False
    )

    hybrid = df[
        df["controller"] == "Hybrid_PPO"
    ]

    occupied_hybrid = hybrid[
        hybrid["total_people"] > 0
    ]

    corrections = int(
        (
            occupied_hybrid["hybrid_reason"]
            == "optimizer_correction"
        ).sum()
    )

    hybrid_summary = {
        "total_steps": len(hybrid),

        "occupied_steps":
            len(occupied_hybrid),

        "optimizer_corrections":
            corrections,

        "occupied_acceptance_pct":
            100 * (
                1
                - corrections
                / len(occupied_hybrid)
            ) if len(occupied_hybrid) else None,

        "changed_actions":
            int(
                hybrid[
                    "hybrid_action_changed"
                ].sum()
            ),

        "corrected_bits":
            int(
                hybrid[
                    "hybrid_corrected_bits"
                ].sum()
            ),

        "energy_delta_vs_raw_ppo_wh":
            float(
                summary.loc[
                    "Hybrid_PPO", "energy_wh"
                ]
                - summary.loc[
                    "PPO", "energy_wh"
                ]
            ),

        "energy_delta_vs_exact_wh":
            float(
                summary.loc[
                    "Hybrid_PPO", "energy_wh"
                ]
                - summary.loc[
                    "Exact", "energy_wh"
                ]
            )
    }

    with open(
        OUTPUT_DIR / "hybrid_summary.json",
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            hybrid_summary,
            file,
            indent=4
        )

    create_plots(summary, df)

    columns = [
        "energy_wh",
        "mean_power_w",
        "energy_reduction_pct",
        "feasibility_pct",
        "occupant_service_pct",
        "weighted_discomfort_c",
        "total_switches"
    ]

    print("\n" + "=" * 75)
    print("REAL-IMAGE CONTROLLER PERFORMANCE")
    print("=" * 75)

    print(
        summary[columns]
        .round(4)
        .to_string()
    )

    print("\n" + "=" * 75)
    print("SEQUENCE-SPECIFIC PERFORMANCE")
    print("=" * 75)

    print(
        sequence_summary[columns]
        .round(4)
        .to_string()
    )

    print("\n" + "=" * 75)
    print("HYBRID PPO REAL-IMAGE INTERVENTIONS")
    print("=" * 75)

    for key, value in hybrid_summary.items():

        print(f"{key}: {value}")

    print("\n" + "=" * 75)
    print("ENVIRONMENTAL AND INFERENCE METRICS")
    print("=" * 75)

    print(
        summary[
            [
                "weighted_co2_ppm",
                "ventilation_warning_pct",
                "mean_decision_ms",
                "p95_decision_ms",
                "out_of_training_range_steps"
            ]
        ].round(4).to_string()
    )

    print("\nTotal images: 75")

    print("Total controllers:", len(CONTROLLERS))

    print("Total replay steps:", len(df))

    print(
        "Simulated minutes per controller:",
        75 * SECONDS_PER_IMAGE / 60
    )

    print(
        "Evaluation duration:",
        round(time.perf_counter() - start, 2),
        "seconds"
    )

    print("Results saved to:", OUTPUT_DIR)

    print(
        "\nREAL-IMAGE CONTROLLER EVALUATION COMPLETED"
    )


if __name__ == "__main__":
    main()
