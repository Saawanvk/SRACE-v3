# SRACE-v3 Development Handover

## Project status

The Python research pipeline and FastAPI backend have been implemented and tested.

Unity integration scripts have been updated but Unity compilation,
runtime validation and camera-to-Unity integration are pending.

## Implemented components

- Fine-tuned YOLOv8n classroom occupancy detection
- Six-zone homography-based occupancy mapping
- Thermal, CO2, airflow and lighting simulation
- Greedy, ILP, GA and exhaustive optimization
- PPO neural network training
- Independent PPO evaluation
- Multi-seed reproducibility evaluation
- Hybrid PPO constraint enforcement
- Stable Hybrid PPO switching stabilization
- Real-image occupancy replay
- FastAPI backend and integration tests

## Selected PPO model

models/srace_v3/extended_energy2_seed42/checkpoints/ppo_358400_steps.zip

## Selected YOLO model

runs/detect/runs/airc/yolov8n_classroom/weights/best.pt

## Classroom configuration

- Dimensions: 10.8 x 7.6 x 2.86 metres
- Zones: 6
- Fans: 6
- Lights: 6
- Maximum power: 690 W
- Zone order: Z3, Z6, Z2, Z5, Z1, Z4

## Python setup

Recommended Python version: 3.12

python -m venv venv

.\venv\Scripts\Activate.ps1

python -m pip install -r requirements.txt

python -m pip install pandas tensorboard httpx

Verify the PuLP CBC solver is available for classical ILP tests.

## Backend test

python test_backend_v3.py

## Start backend

python -m uvicorn backend.api:app --host 127.0.0.1 --port 8000

API documentation:
http://127.0.0.1:8000/docs

Health endpoint:
http://127.0.0.1:8000/health

## Controller modes

- exact
- constrained_reward
- ppo
- hybrid_ppo
- stable_hybrid_ppo

Default: stable_hybrid_ppo

## Unity handover

Unity editor version: 6000.3.14f1

Updated files:

- Assets/SRACE/Scripts/Core/SRACEManager.cs
- Assets/SRACE/Scripts/Core/SRACEApiClient.cs
- Assets/SRACE/Resources/classroom_real.json

Python is authoritative for physics and appliance decisions.
Unity visualizes backend responses and advances the simulation.

Keep only one client responsible for POST /step.

### Keyboard controls

1 - Empty classroom
2 - Single occupant
3 - Middle-zone cluster
4 - Full classroom
5 - Front-row occupancy
M - Cycle controllers
R - Reset simulation
Space - Manual simulation tick
T - Pause or resume automatic ticks

### Remaining Unity tasks

- Verify C# compilation
- Verify scene component references
- Verify six fans, six lights and six zones
- Test keyboard occupancy presets
- Compare Unity HUD with backend room state
- Validate camera occupancy integration
- Complete end-to-end demonstration

## Research results

Results are stored under runs/benchmarks, runs/ppo and runs/airc.

Stable Hybrid PPO real-image replay:

- Energy savings: 47.78 percent
- Airflow and lighting service feasibility: 100 percent
- Occupant service: 100 percent
- Appliance switches: 24
- Switching reduction versus original Hybrid PPO: 71.43 percent

These are simulation results, not measured physical energy savings.

## Limitations

- Raw datasets must be obtained separately.
- Camera calibration and physical parameters contain assumptions.
- Unity runtime validation remains pending.
- Legacy entry points may require adaptation to the v3 configuration.
- No physical hardware deployment has been validated.
- The backend is intended for local simulation use.
- No additional ANN training is required for the planned demonstration.

