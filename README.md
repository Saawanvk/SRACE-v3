# SRACE v3 — Smart Room Automation & Control Engine

SRACE is a research platform for occupancy-aware classroom energy management, combining computer vision, physics-based simulation, mathematical optimization and reinforcement learning. The goal is to reduce unnecessary fan and lighting operation while maintaining service to occupied zones.

## Project status

The Python research pipeline, trained models, evaluation and FastAPI backend are implemented. On December 9, 2026, the local health endpoint confirmed that the model is loaded and the backend is ready in Stable Hybrid PPO mode. Unity integration scripts are implemented; editor compilation, scene validation, camera integration and the final end-to-end demonstration remain pending.

## Architecture

```mermaid
flowchart TD
    A[Classroom images] --> B[Fine-tuned YOLOv8n]
    B --> C[Six-zone occupancy mapping]
    C --> D[Python physics and coverage models]
    D --> E[Optimization and PPO controllers]
    E --> F[Stable Hybrid PPO constraint and switching logic]
    F --> G[FastAPI simulation backend]
    G --> H[Unity visualization]
```

Python is authoritative for physics and appliance decisions. Unity visualizes backend responses and advances the simulation. Keep only one client responsible for POST /step.

## Classroom configuration

| Parameter | Value |
|---|---|
| Room dimensions | 10.8 × 7.6 × 2.86 m |
| Zones | 6 |
| Fans | 6 |
| Lights | 6 |
| Maximum appliance power | 690 W |
| Zone order | Z3, Z6, Z2, Z5, Z1, Z4 |

## Implemented components

- Fine-tuned YOLOv8n classroom person detection and homography-based zone mapping.
- Airflow, thermal, CO2 and lighting simulation with appliance coverage models.
- Greedy, integer linear programming (ILP), genetic algorithm (GA) and exhaustive optimization.
- PPO neural network training using a Gymnasium environment and Stable-Baselines3.
- Independent PPO evaluation and multi-seed reproducibility experiments.
- Hybrid PPO constraint enforcement and Stable Hybrid PPO switching stabilization.
- Real-image occupancy replay and classical/sequential controller benchmarks.
- FastAPI backend, integration tests and Unity C# API client and manager.

### Backend controller modes

| Mode | Description |
|---|---|
| `exact` | Exact optimization |
| `constrained_reward` | Constrained reward-based control |
| `ppo` | Trained PPO policy |
| `hybrid_ppo` | PPO with constraint enforcement |
| `stable_hybrid_ppo` | Hybrid PPO with switching stabilization (default) |

## Research results

Stable Hybrid PPO real-image replay results, as documented in the development handover:

| Metric | Result |
|---|---:|
| Simulated energy savings | 47.78% |
| Airflow and lighting service feasibility | 100% |
| Occupant service | 100% |
| Appliance switches | 24 |
| Switching reduction versus original Hybrid PPO | 71.43% |

These are simulation results, not measured physical energy savings or evidence of physical hardware deployment.

![Energy savings](runs/benchmarks/real_image_replay/energy_savings.png)

![Service feasibility](runs/benchmarks/real_image_replay/feasibility.png)

![Appliance switching](runs/benchmarks/real_image_replay/switches.png)

Additional results are available in [benchmarks](runs/benchmarks), [PPO evaluations](runs/ppo) and [occupancy evaluations](runs/airc).

## Getting started

### 1. Python environment (Windows PowerShell)

Recommended Python version: 3.12.

```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m pip install pandas tensorboard httpx
```

Verify that the PuLP CBC solver is available for ILP tests. Raw datasets must be obtained separately.

### 2. Test and start the backend

```powershell
python test_backend_v3.py
python -m uvicorn backend.api:app --host 127.0.0.1 --port 8000
```

- API documentation: http://127.0.0.1:8000/docs
- Health endpoint: http://127.0.0.1:8000/health

Expected health response (also observed locally on December 9, 2026):

```json
{
  "status": "ready",
  "model_loaded": true,
  "mode": "stable_hybrid_ppo",
  "available_modes": ["exact", "constrained_reward", "ppo", "hybrid_ppo", "stable_hybrid_ppo"],
  "zones": 6,
  "appliances": 12,
  "simulation_only": true
}
```

### 3. Unity integration

Use Unity **6000.3.14f1**. Keep the backend running while opening the existing Unity project. Verify compilation and scene references before entering Play mode.

Key files:
- [SRACEManager.cs](Assets/SRACE/Scripts/Core/SRACEManager.cs)
- [SRACEApiClient.cs](Assets/SRACE/Scripts/Core/SRACEApiClient.cs)
- [Classroom configuration](Assets/SRACE/Resources/classroom_real.json)

Keyboard controls implemented in the handover:

| Key | Action |
|---|---|
| 1 | Empty classroom |
| 2 | Single occupant |
| 3 | Middle-zone cluster |
| 4 | Full classroom |
| 5 | Front-row occupancy |
| M | Cycle controllers |
| R | Reset simulation |
| Space | Manual simulation tick |
| T | Pause or resume automatic ticks |

## Selected trained models

- PPO: `models/srace_v3/extended_energy2_seed42/checkpoints/ppo_358400_steps.zip`
- YOLO: `runs/detect/runs/airc/yolov8n_classroom/weights/best.pt`

No additional ANN training is required for the planned demonstration.

## Repository structure

| Path | Purpose |
|---|---|
| `config/` | Classroom and camera calibration configuration |
| `core/` | Room models, coverage and occupancy adapters |
| `vision/` | Zone mapping |
| `physics/` | Airflow, thermal, CO2 and lighting models |
| `optimizer/` | Classical, sequential and hybrid controllers |
| `ml/` | PPO environments, training and evaluation |
| `backend/` | FastAPI and control service |
| `models/` | Trained model checkpoints |
| `runs/` | Research metrics, plots and selected model outputs |
| `Assets/SRACE/` | Unity integration scripts and resources |

## Final integration checklist

- [x] Python research pipeline and model training
- [x] Independent evaluation and reproducibility experiments
- [x] Backend implementation and documented integration testing
- [x] Unity integration scripts updated
- [x] Local backend health and model loading verified
- [ ] Verify Unity C# compilation
- [ ] Verify scene component references
- [ ] Verify six fans, six lights and six zones
- [ ] Test keyboard occupancy presets
- [ ] Compare Unity HUD with backend room state
- [ ] Validate camera occupancy integration
- [ ] Complete end-to-end demonstration

## Limitations

- Simulation only; physical hardware deployment has not been validated.
- Camera calibration and physical parameters contain assumptions.
- Raw datasets are not bundled.
- Legacy v2 entry points and features may require adaptation to v3.
- Unity runtime validation remains pending.

See [SRACE-v3 Development Handover](SRACE_V3_HANDOVER.md) for detailed technical status, setup and integration notes.
