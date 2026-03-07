# Level-4-Autonomous-Vehicle-Functional-Architecture

# Functional Architecture for Level 4 Autonomous Vehicle

## Overview
Simulation of a modular Level 4 AV architecture with three core modules:
- **Perception**: Sensor fusion using Extended Kalman Filter (Camera + LiDAR + Radar)
- **Decision**: 8-state FSM-based behavioral planning
- **Control**: PID controller for speed regulation

Safety monitoring follows ISO 26262 principles with ASIL classification.

## Architecture
Sensors (Camera, LiDAR, Radar)
│
▼
Perception Module (EKF Sensor Fusion)
│
▼
Decision Module (8-State FSM)
│
▼
Control Module (PID Controller)
│
▼
Vehicle Dynamics (Actuation)
│
▼
Safety Monitor (ISO 26262 — runs in parallel)


## How to Run
pip install numpy matplotlib
python l4_av_simulation.py

## Key Concepts
EKF Sensor Fusion: Combines noisy sensor data using prediction-update cycle
FSM States: Startup → Accelerating → Cruise → Follow → Lane Change → Decelerate → Stop → Emergency Stop
PID Control: Proportional-Integral-Derivative controller for smooth speed regulation
ISO 26262: Safety monitoring with ASIL levels, sensor health checks, emergency fallback
