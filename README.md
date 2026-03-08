# Level-4-Autonomous-Vehicle-Functional-Architecture

# Functional Architecture for Level 4 Autonomous Vehicle

## Overview
Simulation of a modular Level 4 AV architecture with three core modules:
- **Perception**: Sensor fusion using Extended Kalman Filter (Camera + LiDAR + Radar)
- **Decision**: 8-state FSM-based behavioral planning
- **Control**: PID controller for speed regulation

Safety monitoring follows ISO 26262 principles with ASIL classification.

## Architecture
Sensors (Camera, LiDAR, Radar) -> Perception Module (EKF Sensor Fusion) -> Decision Module (8-State FSM) -> Control Module (PID Controller) -> Vehicle Dynamics (Actuation) -> Safety Monitor (ISO 26262 — runs in parallel)

<p align="center">
  <img width="378" height="795" alt="architecture_diagram" src="https://github.com/user-attachments/assets/d8859a22-281d-4f7a-8b89-69a7d54ad3b0" />
</p>


## Key Concepts
EKF Sensor Fusion: Combines noisy sensor data using prediction-update cycle  
FSM States: Startup → Accelerating → Cruise → Follow → Lane Change → Decelerate → Stop → Emergency Stop  
PID Control: Proportional-Integral-Derivative controller for smooth speed regulation  
ISO 26262: Safety monitoring with ASIL levels, sensor health checks, emergency fallback  


## Development Workflow

### Phase 1: Analysis & Prototyping (MATLAB)
- PID gains tuned using transfer function analysis and step response evaluation
- Three gain sets compared (Conservative/Tuned/Aggressive) — Tuned selected
- Stability verified via Bode plot (Gain Margin > 6dB, Phase Margin > 45°)
- EKF sensor fusion validated independently with synthetic sensor data
- RMSE comparison confirmed fusion outperforms any individual sensor

### Phase 2: Implementation & Simulation (Python)
- Full perception-to-actuation pipeline implemented
- 4 driving scenarios simulated over 70 seconds
- 8-state FSM with ISO 26262 safety monitoring

### Phase 3: Architecture Documentation (draw.io)
- Modular architecture diagram with data flow annotations
- ISO 26262 safety layer mapped to each module

## MATLAB Results
| Metric | Camera | LiDAR | Radar | EKF Fusion |
|--------|--------|-------|-------|------------|
| RMSE   | 0.80m  | 0.30m | 1.00m | **0.22m**  |

PID Tuning (Selected): Kp=1.2, Ki=0.08, Kd=0.4
- Rise Time: ~3.5s | Overshoot: <5% | Settling: ~6s




## How to Run
pip install numpy matplotlib
python l4_av_simulation.py
