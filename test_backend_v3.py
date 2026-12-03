"""
SRACE-v3 automated backend integration tests.

Run:
    python test_backend_v3.py
"""

import math

from fastapi.testclient import TestClient

from backend.api import app


def main():

    print("=" * 75)
    print("SRACE-v3 BACKEND INTEGRATION TEST")
    print("=" * 75)

    with TestClient(app) as client:

        def get(path):

            response = client.get(path)

            assert response.status_code == 200, (
                response.text
            )

            return response.json()

        def post(path, body=None):

            response = client.post(
                path,
                json=body
            )

            assert response.status_code == 200, (
                response.text
            )

            return response.json()

        health = get("/health")

        assert health["status"] == "ready"

        assert health["model_loaded"]

        assert health["zones"] == 6

        assert health["appliances"] == 12

        print("[PASS] Backend startup and PPO model")

        state = get("/room_state")

        assert len(state["zones"]) == 6

        assert len(state["appliances"]) == 12

        assert state["max_power_watts"] == 690

        assert state["total_people"] == 0

        assert state["metrics"]["steps"] == 0

        print("[PASS] Classroom configuration")

        for _ in range(10):

            get("/room_state")

            get("/metrics")

        assert get("/metrics")["steps"] == 0

        print("[PASS] Read-only polling")

        result = post(
            "/set_occupancy",
            {"zone_people": [0, 0, 0, 5, 1, 3]}
        )

        assert result["total_people"] == 9

        assert get("/metrics")["steps"] == 0

        state = post("/step")

        assert state["total_people"] == 9

        assert state["feasible"]

        assert state["metrics"]["steps"] == 1

        assert (
            state["metrics"]["simulated_seconds"]
            == 5
        )

        print("[PASS] Occupancy and simulation tick")

        modes = health["available_modes"]

        for mode in modes:

            post("/reset", {"seed": 42})

            post(
                "/set_mode",
                {"mode": mode}
            )

            post(
                "/set_occupancy",
                {"zone_people": [4] * 6}
            )

            for _ in range(12):

                state = post("/step")

                assert state["solver"] == mode

                assert len(state["action"]) == 12

                assert all(
                    value in (0, 1)
                    for value in state["action"]
                )

                if mode != "ppo":

                    assert state["feasible"]

            metrics = get("/metrics")

            assert metrics["steps"] == 12

            assert (
                metrics["simulated_seconds"]
                == 60
            )

            assert math.isclose(
                metrics["baseline_energy_wh"],
                11.5,
                abs_tol=1e-8
            )

            print(
                f"[PASS] {mode:22s} | "
                f"{state['total_power_watts']:.1f} W | "
                f"{metrics['energy_wh']:.4f} Wh | "
                f"Feasible: {state['feasible']}"
            )

        post(
            "/set_mode",
            {"mode": "stable_hybrid_ppo"}
        )

        post(
            "/set_occupancy",
            {"zone_people": [0] * 6}
        )

        state = post("/step")

        assert not any(state["action"])

        assert state["total_power_watts"] == 0

        print("[PASS] Immediate empty-room shutdown")

        result = post(
            "/camera_occupancy",
            {
                "counts": {
                    "Z1": 1,
                    "Z2": 0,
                    "Z3": 0,
                    "Z4": 3,
                    "Z5": 5,
                    "Z6": 0
                },
                "outside": 2
            }
        )

        assert result["zone_people"] == [
            0, 0, 0, 5, 1, 3
        ]

        assert result["outside_detections"] == 2

        state = post("/step")

        assert state["total_people"] == 9

        assert state["occupancy_source"] == "camera"

        assert state["feasible"]

        print("[PASS] Camera zone mapping")

        before = get("/room_state")

        comparison = get("/compare")

        assert len(
            comparison["controllers"]
        ) == 4

        get("/ppo_action")

        after = get("/room_state")

        assert before == after

        print("[PASS] Non-mutating controller previews")

        for values in (
            [1, 2],
            [-1, 0, 0, 0, 0, 0],
            [1.5, 0, 0, 0, 0, 0],
            [1001, 0, 0, 0, 0, 0]
        ):

            response = client.post(
                "/set_occupancy",
                json={"zone_people": values}
            )

            assert response.status_code == 422

        response = client.post(
            "/set_mode",
            json={"mode": "invalid"}
        )

        assert response.status_code == 422

        print("[PASS] Invalid input rejection")

        post("/reset", {"seed": 42})

        post(
            "/set_occupancy",
            {"zone_people": [4] * 6}
        )

        for _ in range(370):

            state = post("/step")

            assert state["feasible"]

        assert state["metrics"]["steps"] == 370

        assert state["total_people"] == 24

        print("[PASS] Continuous simulation beyond training horizon")

        post("/reset")

        assert get("/metrics")["steps"] == 0

        assert get("/metrics")["energy_wh"] == 0

        print("[PASS] Simulation reset")

    print("=" * 75)
    print("ALL BACKEND INTEGRATION TESTS PASSED")
    print("=" * 75)


if __name__ == "__main__":
    main()
