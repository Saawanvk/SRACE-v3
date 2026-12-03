"""
SRACE-v3 FastAPI simulation backend.

Run:
    python -m uvicorn backend.api:app --port 8000
"""

import json

from contextlib import asynccontextmanager
from typing import Literal

from fastapi import (
    FastAPI,
    HTTPException
)

from fastapi.middleware.cors import (
    CORSMiddleware
)

from pydantic import (
    BaseModel,
    Field,
    StrictInt
)

from backend.control_service import (
    ControlService,
    CONFIG_PATH,
    MODES
)


@asynccontextmanager
async def lifespan(app):

    app.state.service = ControlService()

    print(
        "[SRACE-v3] Backend initialized"
    )

    try:

        yield

    finally:

        app.state.service.close()


app = FastAPI(
    title="SRACE-v3 API",
    description=(
        "ANN-driven classroom simulation "
        "and adaptive appliance control"
    ),
    version="3.0.0",
    lifespan=lifespan
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"]
)


def service():

    return app.state.service


class OccupancyRequest(BaseModel):

    zone_people: list[StrictInt] = Field(
        min_length=6,
        max_length=6
    )


class CameraOccupancyRequest(BaseModel):

    counts: dict[str, StrictInt]

    outside: StrictInt = Field(
        default=0,
        ge=0
    )


class ModeRequest(BaseModel):

    mode: Literal[
        "exact",
        "constrained_reward",
        "ppo",
        "hybrid_ppo",
        "stable_hybrid_ppo"
    ]


class ResetRequest(BaseModel):

    seed: StrictInt = Field(
        default=42,
        ge=0
    )


@app.get("/")
def root():

    return {
        "name": "SRACE-v3",
        "version": "3.0.0",
        "documentation": "/docs",
        "simulation_only": True
    }


@app.get("/health")
def health():

    return {
        "status": "ready",
        "model_loaded": True,
        "mode": service().mode,
        "available_modes": list(MODES),
        "zones": service().env.n_zones,
        "appliances":
            service().env.n_appliances,
        "simulation_only": True
    }


@app.get("/room_state")
def room_state():

    return service().state()


@app.get("/config")
def config():

    with open(
        CONFIG_PATH,
        encoding="utf-8-sig"
    ) as file:

        return json.load(file)


@app.post("/set_occupancy")
def set_occupancy(
    request: OccupancyRequest
):

    try:

        return service().set_occupancy(
            request.zone_people
        )

    except ValueError as error:

        raise HTTPException(
            status_code=422,
            detail=str(error)
        )


@app.post("/camera_occupancy")
def camera_occupancy(
    request: CameraOccupancyRequest
):

    try:

        if any(
            value < 0 or value > 1000
            for value in request.counts.values()
        ):

            raise ValueError(
                "Invalid camera occupancy"
            )

        return service().set_camera_occupancy(
            request.counts,
            request.outside
        )

    except (ValueError, KeyError) as error:

        raise HTTPException(
            status_code=422,
            detail=str(error)
        )


@app.post("/set_mode")
def set_mode(request: ModeRequest):

    return service().set_mode(
        request.mode
    )


@app.post("/step")
def step():

    return service().step()


@app.post("/reset")
def reset(
    request: ResetRequest = ResetRequest()
):

    return service().reset(
        seed=request.seed
    )


@app.get("/metrics")
def metrics():

    return service().metrics()


@app.get("/compare")
def compare():

    return service().compare()


@app.get("/ppo_action")
def ppo_action():

    # Read-only ANN preview.
    # Does not advance simulation.

    return service().compare()[
        "controllers"
    ]["ppo"]


@app.post("/ppo_reset")
def ppo_reset():

    return service().reset()


@app.get("/mqtt_status")
def mqtt_status():

    return {
        "enabled": False,
        "connected": False,
        "reason": "Simulation-only backend"
    }


@app.get("/hardware_status")
def hardware_status():

    return {
        "enabled": False,
        "connected": False,
        "simulation_only": True
    }


@app.post("/hardware_test")
def hardware_test():

    raise HTTPException(
        status_code=501,
        detail=(
            "Physical hardware control "
            "is disabled in SRACE-v3"
        )
    )


@app.get("/anomalies")
def anomalies():

    return {
        "enabled": False,
        "alerts": []
    }


@app.get("/anomaly_stats")
def anomaly_stats():

    return {
        "enabled": False,
        "reason": (
            "Legacy anomaly detector "
            "not integrated"
        )
    }


@app.get("/camera_status")
def camera_status():

    state = service().state()

    return {
        "source":
            state["occupancy_source"],

        "outside_detections":
            state["outside_detections"],

        "pending_zone_people":
            state["pending_zone_people"],

        "input_endpoint":
            "/camera_occupancy"
    }
