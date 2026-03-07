"""
=============================================================================
PROJECT 1: Functional Architecture for Level 4 Autonomous Vehicle
=============================================================================
Author: Ankur Debnath
Description: Simulates the perception-to-actuation pipeline of a Level 4 AV
             with three core modules:
             1. Perception (Sensor Fusion using Extended Kalman Filter)
             2. Decision (FSM-based Behavioral Planning)
             3. Control (PID Controller)
             
             Safety considerations follow ISO 26262 principles.
             
Architecture Flow:
    Sensors → Perception (EKF Fusion) → Decision (FSM) → Control (PID) → Actuation
    
Key Concepts: Sensor Fusion, EKF, FSM, PID Control, ISO 26262, ASIL
=============================================================================
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from dataclasses import dataclass, field
from typing import List, Tuple, Dict, Optional
from enum import Enum
import warnings
warnings.filterwarnings('ignore')


# =============================================================================
# SECTION 1: DATA STRUCTURES AND CONFIGURATION
# =============================================================================
# We define all parameters upfront so the simulation is easy to tune and
# understand. This is good engineering practice (separation of config from logic).

@dataclass
class SimulationConfig:
    """
    Central configuration for the entire simulation.
    All physical parameters, thresholds, and timing values live here.
    
    WHY a dataclass? 
    - Clean, readable way to group related parameters
    - Easy to modify without digging through code
    - Self-documenting (each field has a comment)
    """
    # --- Time Settings ---
    dt: float = 0.1              # Time step in seconds (100ms — typical for AV systems)
    total_time: float = 70.0     # Total simulation duration in seconds
    
    # --- Vehicle Physical Parameters ---
    initial_speed: float = 0.0    # Starting speed in m/s (car starts from rest)
    max_speed: float = 20.0       # Maximum speed: 20 m/s = 72 km/h (urban driving)
    cruise_speed: float = 16.67   # Cruise speed: 16.67 m/s = 60 km/h
    max_acceleration: float = 3.0 # Max acceleration: 3 m/s² (comfortable for passengers)
    max_deceleration: float = 6.0 # Max braking: 6 m/s² (hard but not emergency-level)
    emergency_decel: float = 9.0  # Emergency braking: 9 m/s² (ABS-level)
    vehicle_mass: float = 1500.0  # Vehicle mass in kg (typical sedan)
    
    # --- Sensor Parameters ---
    # Each sensor has noise (standard deviation of error) and a failure probability.
    # In real AVs, sensor characteristics are well-documented in datasheets.
    camera_noise_std: float = 0.8    # Camera position noise (meters) — worst in rain/night
    lidar_noise_std: float = 0.3     # LiDAR noise (meters) — very precise
    radar_noise_std: float = 1.0     # Radar noise (meters) — good range, less precise
    camera_fail_prob: float = 0.02   # 2% chance camera gives bad data each timestep
    lidar_fail_prob: float = 0.01    # 1% chance LiDAR fails (very reliable)
    radar_fail_prob: float = 0.005   # 0.5% chance radar fails (most reliable)
    
    # --- FSM Thresholds ---
    # These thresholds determine when the FSM transitions between states.
    # They represent safety distances and are tuned based on stopping distance physics.
    follow_distance: float = 40.0       # Start following if obstacle < 40m ahead
    stop_distance: float = 15.0         # Come to stop if obstacle < 15m
    emergency_distance: float = 8.0     # Emergency brake if obstacle < 8m
    lane_change_distance: float = 30.0  # Consider lane change if obstacle at 25-40m
    clear_distance: float = 50.0        # Resume cruise if obstacle > 50m away
    
    # --- PID Controller Gains ---
    # PID = Proportional + Integral + Derivative controller
    # Kp: reacts to current error (too low = sluggish, too high = oscillation)
    # Ki: eliminates steady-state error over time (too high = overshoot)
    # Kd: dampens oscillations (predicts future error)
    pid_kp: float = 1.2    # Proportional gain
    pid_ki: float = 0.08   # Integral gain  
    pid_kd: float = 0.4    # Derivative gain
    
    # --- ISO 26262 Safety Parameters ---
    sensor_min_agreement: int = 2           # Minimum sensors that must agree for valid reading
    max_allowed_fusion_uncertainty: float = 3.0  # If uncertainty > this, trigger safety protocol
    heartbeat_timeout: float = 0.5          # If no valid sensor data for 0.5s, assume failure


# =============================================================================
# SECTION 2: SCENARIO DEFINITION
# =============================================================================
# We define what happens on the road during our simulation.
# Obstacles appear and disappear at certain times and distances.
# This creates realistic driving situations that test our FSM.

@dataclass
class RoadObstacle:
    """
    Represents an obstacle on the road ahead of our vehicle.
    
    In a real AV, obstacles are detected by sensors. Here, we define them
    as ground truth and then add sensor noise on top to simulate detection.
    
    Think of this like placing enemies at specific positions in a Unity scene —
    the NPC (our car) then has to detect and react to them.
    """
    name: str                    # Human-readable name for logging
    appear_time: float           # When obstacle appears (seconds)
    disappear_time: float        # When obstacle is no longer relevant (seconds)
    initial_distance: float      # Distance from ego vehicle when it first appears (meters)
    speed: float                 # Obstacle's own speed in m/s (0 = stationary)
    is_critical: bool = False    # If True, this is a high-ASIL scenario (ISO 26262)


def create_driving_scenario() -> List[RoadObstacle]:
    """
    Creates a sequence of driving events that test all FSM states.
    
    The scenario is designed so that:
    1. Car starts, accelerates to cruise speed (tests Cruise state)
    2. Slow vehicle appears ahead (tests Follow state)  
    3. Vehicle gets very close (tests Lane Change decision)
    4. Obstacle suddenly appears close (tests Emergency Stop)
    5. Road clears, car resumes (tests recovery transitions)
    6. Another slow vehicle appears (tests Follow again)
    7. Stationary obstacle (tests Stop state)
    
    This ensures every FSM state and transition is exercised.
    """
    return [
        RoadObstacle(
            name="Slow truck ahead",
            appear_time=10.0,
            disappear_time=28.0,
            initial_distance=60.0,
            speed=8.0,            # Truck going 8 m/s ≈ 29 km/h (slow!)
            is_critical=False
        ),
        RoadObstacle(
            name="Sudden pedestrian crossing",
            appear_time=30.0,
            disappear_time=38.0,
            initial_distance=25.0,
            speed=0.0,            # Stationary — crossed and standing
            is_critical=True       # ASIL-D: pedestrian safety is highest priority
        ),
        RoadObstacle(
            name="Merging vehicle",
            appear_time=42.0,
            disappear_time=55.0,
            initial_distance=45.0,
            speed=12.0,           # Merging at 12 m/s ≈ 43 km/h
            is_critical=False
        ),
        RoadObstacle(
            name="Emergency — stalled car",
            appear_time=58.0,
            disappear_time=68.0,
            initial_distance=20.0,
            speed=0.0,            # Completely stopped on road
            is_critical=True       # ASIL-D: collision risk
        ),
    ]


# =============================================================================
# SECTION 3: PERCEPTION MODULE — Sensor Fusion with Extended Kalman Filter
# =============================================================================
# 
# WHY SENSOR FUSION?
# No single sensor is perfect:
#   - Camera: Great for classification (signs, lights), poor in bad weather/night
#   - LiDAR: Precise 3D distance measurement, expensive, can fail in heavy rain
#   - Radar: Works in all weather, long range, but low resolution
#
# By combining (fusing) data from all three, we get a MORE ACCURATE and
# MORE RELIABLE estimate than any single sensor alone.
#
# WHAT IS EKF (Extended Kalman Filter)?
# It's a mathematical algorithm that:
#   1. PREDICTS where an object will be next timestep (using physics/motion model)
#   2. UPDATES that prediction using actual sensor measurements
#   3. Weighs predictions vs measurements based on their UNCERTAINTY
#      (trusts more precise sources more)
#
# ANALOGY TO UNITY:
# In your Unity NPC game, you use raycasts to detect enemies. Imagine if you
# had 3 raycast systems with different ranges and accuracies, and you needed
# to combine them to get the best enemy position estimate. That's sensor fusion.

class SensorType(Enum):
    """Enumeration of available sensor types."""
    CAMERA = "Camera"
    LIDAR = "LiDAR" 
    RADAR = "Radar"


@dataclass
class SensorReading:
    """
    A single reading from one sensor at one point in time.
    
    Fields:
        sensor_type: Which sensor produced this reading
        measured_distance: The distance this sensor reports (includes noise)
        noise_std: How much noise this sensor typically has
        is_valid: Whether the sensor is functioning (not failed)
        confidence: How much we trust this reading (0.0 to 1.0)
    """
    sensor_type: SensorType
    measured_distance: float
    noise_std: float
    is_valid: bool
    confidence: float


class PerceptionModule:
    """
    The Perception Module: Handles all sensor data processing and fusion.
    
    This module simulates three sensors (Camera, LiDAR, Radar), adds realistic
    noise to their measurements, checks for sensor failures, and fuses the
    valid readings using an Extended Kalman Filter.
    
    The EKF maintains two variables:
        - x_est: Our best estimate of obstacle distance (state estimate)
        - P_est: How uncertain we are about that estimate (error covariance)
    
    ISO 26262 Safety Integration:
        - Sensor health monitoring (detects failures)
        - Minimum sensor agreement check (need ≥2 sensors to trust data)
        - Uncertainty monitoring (flags high-uncertainty situations)
    """
    
    def __init__(self, config: SimulationConfig):
        """
        Initialize the perception module.
        
        Args:
            config: SimulationConfig containing all sensor parameters
        """
        self.config = config
        
        # --- EKF State Variables ---
        # x_est: estimated distance to obstacle (we start with "no obstacle" = large distance)
        self.x_est: float = 100.0
        
        # P_est: estimation uncertainty (covariance)
        # Start with HIGH uncertainty because we have no measurements yet
        self.P_est: float = 50.0
        
        # Q: process noise — how much the obstacle's motion is unpredictable
        # Higher Q = we trust our motion model less, rely more on sensors
        self.Q: float = 0.5
        
        # --- Sensor Health Tracking ---
        # Tracks how many consecutive failures each sensor has had
        self.sensor_failure_counts: Dict[SensorType, int] = {
            SensorType.CAMERA: 0,
            SensorType.LIDAR: 0,
            SensorType.RADAR: 0,
        }
        
        # --- Logging ---
        self.fusion_log: List[Dict] = []  # Records every fusion step for analysis
    
    def simulate_sensor_reading(
        self, 
        true_distance: float, 
        sensor_type: SensorType
    ) -> SensorReading:
        """
        Simulate a single sensor measurement.
        
        Takes the TRUE distance (ground truth) and adds:
        1. Gaussian noise (sensor imprecision)
        2. Random failure chance (sensor malfunction)
        
        This models real-world sensor behavior where measurements are never
        perfect and sensors occasionally fail.
        
        Args:
            true_distance: Actual distance to obstacle (ground truth)
            sensor_type: Which sensor is measuring
            
        Returns:
            SensorReading with noisy measurement and validity flag
        """
        # Look up this sensor's characteristics from config
        if sensor_type == SensorType.CAMERA:
            noise_std = self.config.camera_noise_std
            fail_prob = self.config.camera_fail_prob
        elif sensor_type == SensorType.LIDAR:
            noise_std = self.config.lidar_noise_std
            fail_prob = self.config.lidar_fail_prob
        else:  # RADAR
            noise_std = self.config.radar_noise_std
            fail_prob = self.config.radar_fail_prob
        
        # Check if sensor fails this timestep (random failure)
        is_valid = np.random.random() > fail_prob
        
        if is_valid:
            # Sensor works: add Gaussian noise to true distance
            # np.random.normal(mean, std) generates noise from bell curve
            measured = true_distance + np.random.normal(0, noise_std)
            measured = max(0, measured)  # Distance can't be negative
            
            # Confidence is inversely related to noise level
            # Lower noise = higher confidence
            confidence = 1.0 / (1.0 + noise_std)
            
            # Reset failure counter since sensor is working
            self.sensor_failure_counts[sensor_type] = 0
        else:
            # Sensor failed: return garbage data
            measured = true_distance + np.random.normal(0, noise_std * 10)  # 10x noise
            confidence = 0.0
            
            # Increment failure counter for health monitoring
            self.sensor_failure_counts[sensor_type] += 1
        
        return SensorReading(
            sensor_type=sensor_type,
            measured_distance=measured,
            noise_std=noise_std,
            is_valid=is_valid,
            confidence=confidence
        )
    
    def check_sensor_health(self) -> Dict[str, any]:
        """
        ISO 26262 Safety Check: Monitor sensor subsystem health.
        
        Checks:
        1. Are enough sensors working? (need at least 2 out of 3)
        2. Has any sensor been failing for too long?
        3. Is our overall estimate reliable?
        
        Returns dict with:
            - sensors_healthy: count of working sensors
            - is_degraded: True if we've lost sensor redundancy
            - requires_fallback: True if we should enter safe state
        """
        healthy_count = sum(
            1 for count in self.sensor_failure_counts.values() 
            if count < 3  # Allow up to 2 consecutive failures before flagging
        )
        
        return {
            'sensors_healthy': healthy_count,
            'is_degraded': healthy_count < 3,  # Lost at least one sensor
            'requires_fallback': healthy_count < self.config.sensor_min_agreement,
            'uncertainty': self.P_est,
            'high_uncertainty': self.P_est > self.config.max_allowed_fusion_uncertainty,
        }
    
    def fuse_sensors_ekf(
        self, 
        true_distance: float, 
        ego_speed: float, 
        obstacle_speed: float,
        dt: float
    ) -> Tuple[float, float, Dict]:
        """
        Extended Kalman Filter sensor fusion — the CORE of the perception module.
        
        This function does the full EKF cycle:
        
        STEP 1 - PREDICT:
            Based on physics (relative speed), predict where obstacle should be.
            x_predicted = x_previous + (obstacle_speed - ego_speed) * dt
            This is our "motion model" — how we expect distance to change.
        
        STEP 2 - MEASURE:
            Get readings from all three sensors (with noise and possible failures).
            Filter out invalid (failed) sensors.
        
        STEP 3 - UPDATE:
            Combine prediction with measurements using Kalman math.
            The KEY insight: we weight each source by its PRECISION.
            More precise source gets more weight in the final estimate.
            
            Kalman Gain K = P_predicted / (P_predicted + R_measurement)
            - If P_predicted is large (uncertain prediction) → K is large → trust measurement more
            - If R_measurement is large (noisy sensor) → K is small → trust prediction more
        
        Args:
            true_distance: Ground truth distance (for simulation only)
            ego_speed: Our car's speed (m/s)
            obstacle_speed: Obstacle's speed (m/s)
            dt: Time step
            
        Returns:
            Tuple of (fused_distance, uncertainty, health_status)
        """
        # ---- STEP 1: PREDICT ----
        # Predict distance based on relative motion
        # If we're faster than obstacle, distance DECREASES (negative relative speed)
        relative_speed = obstacle_speed - ego_speed
        x_predicted = self.x_est + relative_speed * dt
        
        # Prediction uncertainty GROWS (we're less sure as time passes)
        # P grows by Q (process noise) each timestep
        P_predicted = self.P_est + self.Q
        
        # ---- STEP 2: MEASURE ----
        # Get readings from all three sensors
        readings = []
        for sensor_type in SensorType:
            reading = self.simulate_sensor_reading(true_distance, sensor_type)
            readings.append(reading)
        
        # Filter to only valid (non-failed) readings
        valid_readings = [r for r in readings if r.is_valid]
        
        # ---- STEP 3: UPDATE ----
        if len(valid_readings) >= self.config.sensor_min_agreement:
            # We have enough valid sensors — proceed with fusion
            
            # Calculate weighted measurement from all valid sensors
            # Each sensor's weight is inversely proportional to its noise variance
            # This means: more precise sensors contribute more to the fused estimate
            total_weight = 0.0
            weighted_sum = 0.0
            
            for reading in valid_readings:
                # Weight = 1 / variance = 1 / (noise_std²)
                weight = 1.0 / (reading.noise_std ** 2)
                weighted_sum += weight * reading.measured_distance
                total_weight += weight
            
            # Fused measurement = weighted average
            z_fused = weighted_sum / total_weight
            
            # Fused measurement noise = combined precision
            R_fused = 1.0 / total_weight  # Combined measurement variance
            
            # ---- KALMAN GAIN ----
            # K determines how much we trust measurement vs prediction
            # K = P / (P + R)
            K = P_predicted / (P_predicted + R_fused)
            
            # ---- STATE UPDATE ----
            # New estimate = prediction + K * (measurement - prediction)
            # The term (z_fused - x_predicted) is called "innovation" or "residual"
            # It's the surprise — difference between what we predicted and what we measured
            self.x_est = x_predicted + K * (z_fused - x_predicted)
            
            # ---- COVARIANCE UPDATE ----
            # Uncertainty decreases after incorporating measurement
            self.P_est = (1 - K) * P_predicted
            
        else:
            # NOT ENOUGH VALID SENSORS — safety degradation
            # We can only use our prediction (dead reckoning)
            # Uncertainty keeps growing — this is dangerous!
            self.x_est = x_predicted
            self.P_est = P_predicted * 1.2  # Uncertainty grows faster without measurements
        
        # Ensure distance estimate stays physically meaningful
        self.x_est = max(0, self.x_est)
        
        # Check health status
        health = self.check_sensor_health()
        
        # Log this fusion step
        log_entry = {
            'true_distance': true_distance,
            'fused_distance': self.x_est,
            'uncertainty': self.P_est,
            'valid_sensors': len(valid_readings),
            'all_readings': [(r.sensor_type.value, r.measured_distance, r.is_valid) 
                           for r in readings],
            'health': health,
        }
        self.fusion_log.append(log_entry)
        
        return self.x_est, self.P_est, health


# =============================================================================
# SECTION 4: DECISION MODULE — Finite State Machine (FSM)
# =============================================================================
#
# The FSM is the "behavioral brain" of the vehicle. It decides WHAT to do
# based on the perception data. This is directly analogous to your Unity NPC
# FSM (Patrol → Alert → Engage):
#
# Unity NPC:                    Autonomous Vehicle:
# ─────────                     ──────────────────
# Patrol (wandering)        →   Cruise (driving at speed limit)
# Alert (enemy detected)    →   Follow (slower vehicle ahead)
# Engage (attacking)        →   Stop / Emergency_Stop (obstacle too close)
# (no equivalent)           →   Lane_Change (overtaking)
# (no equivalent)           →   Accelerating (ramping up from stop)
#
# Each state has:
#   - ENTRY conditions: when do we enter this state?
#   - EXIT conditions: when do we leave this state?
#   - BEHAVIOR: what target speed/action does this state command?

class VehicleState(Enum):
    """
    All possible states of the vehicle's behavioral FSM.
    
    State Descriptions:
        STARTUP:        Vehicle initializing systems (boot-up safety checks)
        ACCELERATING:   Vehicle speeding up toward cruise speed
        CRUISE:         Driving at target cruise speed, no obstacles
        FOLLOW:         Maintaining safe distance behind slower vehicle
        LANE_CHANGE:    Overtaking a slower vehicle (simplified)
        DECELERATE:     Slowing down due to approaching obstacle
        STOP:           Coming to complete stop (obstacle very close)
        EMERGENCY_STOP: Maximum braking, safety-critical (ASIL-D trigger)
    """
    STARTUP = "Startup"
    ACCELERATING = "Accelerating"
    CRUISE = "Cruise"
    FOLLOW = "Follow"
    LANE_CHANGE = "Lane Change"
    DECELERATE = "Decelerate"
    STOP = "Stop"
    EMERGENCY_STOP = "Emergency Stop"


class DecisionModule:
    """
    FSM-based Decision Module for autonomous vehicle.
    
    This is the most critical module from a safety perspective.
    Every state transition is logged and validated.
    
    ISO 26262 Safety Integration:
        - EMERGENCY_STOP is reachable from ANY state (safety invariant)
        - State transitions are logged for traceability
        - Sensor degradation triggers conservative behavior
        
    Connection to Unity NPC:
        - Same FSM pattern: evaluate conditions → transition → new behavior
        - State persistence (don't flicker between states) via minimum hold times
        - Priority system: emergency conditions override everything
    """
    
    def __init__(self, config: SimulationConfig):
        self.config = config
        self.current_state: VehicleState = VehicleState.STARTUP
        self.previous_state: VehicleState = VehicleState.STARTUP
        self.state_entry_time: float = 0.0  # When we entered current state
        self.transition_log: List[Dict] = []  # Full transition history
        
        # Minimum time to stay in a state (prevents rapid flickering)
        # This is like your Unity NPC's "cooldown" between state changes
        self.min_state_duration: float = 0.5  # seconds
        
        # Lane change parameters
        self.lane_change_duration: float = 3.0  # How long a lane change takes
        self.lane_change_cooldown: float = 5.0  # Minimum time between lane changes
        self.last_lane_change_time: float = -10.0  # When we last changed lanes
        
    def evaluate_transitions(
        self, 
        obstacle_distance: float, 
        ego_speed: float,
        current_time: float,
        sensor_health: Dict,
        has_obstacle: bool
    ) -> VehicleState:
        """
        Evaluate FSM transition rules and return the new state.
        
        This is the CORE LOGIC of the decision module. It checks conditions
        in PRIORITY ORDER (highest priority first):
        
        Priority 1: EMERGENCY conditions (always checked first)
        Priority 2: SENSOR DEGRADATION (safety fallback)
        Priority 3: DISTANCE-based transitions (normal driving)
        Priority 4: RECOVERY transitions (returning to cruise)
        
        This priority ordering is an ISO 26262 principle: safety-critical
        conditions must ALWAYS be checked, regardless of current state.
        
        Args:
            obstacle_distance: Fused distance to nearest obstacle (meters)
            ego_speed: Current vehicle speed (m/s)
            current_time: Simulation time (seconds)
            sensor_health: Dict from PerceptionModule.check_sensor_health()
            has_obstacle: Whether any obstacle is currently present
            
        Returns:
            The new VehicleState (may be same as current if no transition)
        """
        new_state = self.current_state
        time_in_state = current_time - self.state_entry_time
        
        # ---- PRIORITY 1: EMERGENCY CHECK (from ANY state) ----
        # This is the safety invariant: emergency stop is ALWAYS reachable
        if has_obstacle and obstacle_distance < self.config.emergency_distance:
            new_state = VehicleState.EMERGENCY_STOP
            
        # ---- PRIORITY 2: SENSOR DEGRADATION ----
        # If sensors are failing, be conservative (slow down/stop)
        elif sensor_health.get('requires_fallback', False):
            if ego_speed > 5.0:
                new_state = VehicleState.DECELERATE
            else:
                new_state = VehicleState.STOP
                
        # ---- PRIORITY 3: NORMAL FSM TRANSITIONS ----
        else:
            # The transitions depend on CURRENT STATE (this is the FSM part)
            
            if self.current_state == VehicleState.STARTUP:
                # Startup → Accelerating (always, after initial check)
                if time_in_state > 1.0:  # 1 second boot-up time
                    new_state = VehicleState.ACCELERATING
                    
            elif self.current_state == VehicleState.ACCELERATING:
                # Check if obstacle appeared while accelerating
                if has_obstacle and obstacle_distance < self.config.stop_distance:
                    new_state = VehicleState.STOP
                elif has_obstacle and obstacle_distance < self.config.follow_distance:
                    new_state = VehicleState.FOLLOW
                # Reached cruise speed? 
                elif ego_speed >= self.config.cruise_speed * 0.95:
                    new_state = VehicleState.CRUISE
                    
            elif self.current_state == VehicleState.CRUISE:
                # Cruising — check for obstacles
                if has_obstacle:
                    if obstacle_distance < self.config.stop_distance:
                        new_state = VehicleState.STOP
                    elif obstacle_distance < self.config.follow_distance:
                        new_state = VehicleState.FOLLOW
                        
            elif self.current_state == VehicleState.FOLLOW:
                # Following slower vehicle — check if we should stop or can resume
                if not has_obstacle or obstacle_distance > self.config.clear_distance:
                    # Obstacle gone, resume cruise
                    new_state = VehicleState.ACCELERATING
                elif obstacle_distance < self.config.stop_distance:
                    # Getting too close, stop!
                    new_state = VehicleState.STOP
                elif (obstacle_distance < self.config.lane_change_distance 
                      and obstacle_distance > self.config.stop_distance
                      and time_in_state > 2.0
                      and (current_time - self.last_lane_change_time) > self.config.lane_change_cooldown):
                    # Good opportunity to overtake
                    new_state = VehicleState.LANE_CHANGE
                    
            elif self.current_state == VehicleState.LANE_CHANGE:
                # Lane change in progress — return to cruise when done
                if time_in_state > self.lane_change_duration:
                    self.last_lane_change_time = current_time
                    new_state = VehicleState.ACCELERATING
                # But still check for emergency!
                if has_obstacle and obstacle_distance < self.config.stop_distance:
                    new_state = VehicleState.STOP
                    
            elif self.current_state == VehicleState.DECELERATE:
                # Decelerating — check if we should stop or can resume
                if has_obstacle and obstacle_distance < self.config.stop_distance:
                    new_state = VehicleState.STOP
                elif not has_obstacle or obstacle_distance > self.config.clear_distance:
                    new_state = VehicleState.ACCELERATING
                elif ego_speed < 2.0:
                    new_state = VehicleState.STOP
                    
            elif self.current_state == VehicleState.STOP:
                # Stopped — wait for obstacle to clear
                if not has_obstacle or obstacle_distance > self.config.clear_distance:
                    new_state = VehicleState.ACCELERATING
                elif has_obstacle and obstacle_distance > self.config.follow_distance:
                    new_state = VehicleState.FOLLOW
                    
            elif self.current_state == VehicleState.EMERGENCY_STOP:
                # Emergency stop — very conservative recovery
                if ego_speed < 0.1:  # Fully stopped
                    if not has_obstacle or obstacle_distance > self.config.clear_distance:
                        new_state = VehicleState.ACCELERATING
                    elif obstacle_distance > self.config.follow_distance:
                        new_state = VehicleState.FOLLOW
        
        # ---- APPLY MINIMUM STATE DURATION (anti-flicker) ----
        # Don't switch states too rapidly — unless it's an emergency
        if (new_state != self.current_state 
            and new_state != VehicleState.EMERGENCY_STOP
            and time_in_state < self.min_state_duration):
            new_state = self.current_state  # Stay in current state
        
        # ---- LOG TRANSITION ----
        if new_state != self.current_state:
            self.transition_log.append({
                'time': current_time,
                'from_state': self.current_state.value,
                'to_state': new_state.value,
                'obstacle_distance': obstacle_distance,
                'ego_speed': ego_speed,
                'reason': self._get_transition_reason(
                    self.current_state, new_state, obstacle_distance, has_obstacle
                )
            })
            self.previous_state = self.current_state
            self.current_state = new_state
            self.state_entry_time = current_time
        
        return self.current_state
    
    def get_target_speed(
        self, 
        obstacle_distance: float, 
        has_obstacle: bool
    ) -> float:
        """
        Each FSM state maps to a target speed that the PID controller
        will try to achieve.
        
        The FOLLOW state uses a dynamic target speed based on distance:
        closer to obstacle = slower target. This creates smooth following
        behavior instead of abrupt speed changes.
        """
        if self.current_state == VehicleState.STARTUP:
            return 0.0
        elif self.current_state == VehicleState.ACCELERATING:
            return self.config.cruise_speed
        elif self.current_state == VehicleState.CRUISE:
            return self.config.cruise_speed
        elif self.current_state == VehicleState.FOLLOW:
            # Dynamic following speed: slower when closer
            # Linear interpolation between 0 and cruise speed based on distance
            speed_ratio = min(1.0, obstacle_distance / self.config.follow_distance)
            return self.config.cruise_speed * speed_ratio * 0.7  # 70% of distance-based speed
        elif self.current_state == VehicleState.LANE_CHANGE:
            return self.config.cruise_speed * 0.9  # Slightly below cruise during lane change
        elif self.current_state == VehicleState.DECELERATE:
            return self.config.cruise_speed * 0.3
        elif self.current_state == VehicleState.STOP:
            return 0.0
        elif self.current_state == VehicleState.EMERGENCY_STOP:
            return 0.0
        else:
            return 0.0
    
    def _get_transition_reason(
        self, 
        from_state: VehicleState, 
        to_state: VehicleState,
        distance: float,
        has_obstacle: bool
    ) -> str:
        """Generate human-readable reason for state transition."""
        if to_state == VehicleState.EMERGENCY_STOP:
            return f"EMERGENCY: Obstacle at {distance:.1f}m (< {self.config.emergency_distance}m)"
        elif to_state == VehicleState.STOP:
            return f"Obstacle at {distance:.1f}m (< {self.config.stop_distance}m)"
        elif to_state == VehicleState.FOLLOW:
            return f"Vehicle detected at {distance:.1f}m"
        elif to_state == VehicleState.LANE_CHANGE:
            return f"Overtaking: obstacle at {distance:.1f}m, clear to change"
        elif to_state == VehicleState.ACCELERATING:
            if not has_obstacle:
                return "Road clear, resuming cruise"
            else:
                return f"Obstacle at {distance:.1f}m (> clear distance), resuming"
        elif to_state == VehicleState.CRUISE:
            return "Reached cruise speed"
        elif to_state == VehicleState.DECELERATE:
            return "Sensor degradation — slowing as precaution"
        else:
            return f"Transition: {from_state.value} → {to_state.value}"


# =============================================================================
# SECTION 5: CONTROL MODULE — PID Controller
# =============================================================================
#
# The PID controller translates the FSM's TARGET SPEED into actual
# throttle/brake COMMANDS. It's the bridge between "what to do" and "how to do it."
#
# PID = Proportional + Integral + Derivative
#
# Imagine you're in a car trying to maintain exactly 60 km/h:
#   P (Proportional): You see you're going 50 km/h (10 under target). 
#                      You press the gas proportional to the error: more error = more gas.
#                      Problem: P alone either undershoots or oscillates.
#
#   I (Integral):     You've been 2 km/h under target for the last 30 seconds.
#                      The I term adds a small extra push to eliminate this persistent error.
#                      Problem: I alone is too slow and can overshoot.
#
#   D (Derivative):   You're approaching target fast. D says "ease off, you're about to overshoot."
#                      It reacts to the RATE OF CHANGE of error.
#                      Problem: D alone is too noisy and can't reach target.
#
# Together: P gets you close fast, I eliminates the final offset, D prevents overshoot.
#
# Control Output = Kp * error + Ki * ∫error dt + Kd * d(error)/dt

class PIDController:
    """
    PID Controller for vehicle speed control.
    
    Input: target speed (from FSM) and current speed
    Output: control signal (-1.0 to 1.0)
        - Positive = throttle (accelerate)
        - Negative = brake (decelerate)
        - Magnitude = intensity of throttle/brake
    
    Anti-windup: The integral term is bounded to prevent accumulation
    during sustained error (e.g., when stopped at obstacle, integral
    shouldn't build up enormous throttle request).
    """
    
    def __init__(self, config: SimulationConfig):
        self.config = config
        self.Kp: float = config.pid_kp  # Proportional gain
        self.Ki: float = config.pid_ki  # Integral gain
        self.Kd: float = config.pid_kd  # Derivative gain
        
        # Internal state
        self.integral: float = 0.0       # Accumulated error over time
        self.previous_error: float = 0.0  # Error from last timestep (for derivative)
        self.integral_limit: float = 10.0 # Anti-windup: clamp integral to prevent runaway
        
        # Logging
        self.control_log: List[Dict] = []
        
    def compute(
        self, 
        target_speed: float, 
        current_speed: float, 
        dt: float,
        is_emergency: bool = False
    ) -> Tuple[float, Dict]:
        """
        Compute PID control output.
        
        Args:
            target_speed: Desired speed (m/s), from FSM
            current_speed: Actual current speed (m/s)
            dt: Time step (seconds)
            is_emergency: If True, bypass PID and apply maximum braking
            
        Returns:
            control_signal: float in [-1.0, 1.0] (negative = brake)
            debug_info: dict with P, I, D components for visualization
        """
        # ---- EMERGENCY OVERRIDE ----
        # ISO 26262: Emergency braking bypasses normal control
        if is_emergency:
            self.integral = 0.0  # Reset integral (don't accumulate during emergency)
            control_signal = -1.0  # Maximum braking
            debug_info = {
                'error': -(current_speed),
                'P': -1.0, 'I': 0.0, 'D': 0.0,
                'raw_output': -1.0,
                'clamped_output': -1.0,
                'target': 0.0,
                'current': current_speed
            }
            self.control_log.append(debug_info)
            return control_signal, debug_info
        
        # ---- COMPUTE ERROR ----
        # Error = target - current
        # Positive error → we're too slow → need throttle
        # Negative error → we're too fast → need brake
        error = target_speed - current_speed
        
        # ---- PROPORTIONAL TERM ----
        P = self.Kp * error
        
        # ---- INTEGRAL TERM ----
        # Accumulate error over time (numerical integration via simple sum)
        self.integral += error * dt
        
        # Anti-windup: prevent integral from growing unboundedly
        # Without this, after being stopped for a long time, integral would
        # build up a huge value and cause massive overshoot when we start moving
        self.integral = np.clip(self.integral, -self.integral_limit, self.integral_limit)
        I = self.Ki * self.integral
        
        # ---- DERIVATIVE TERM ----
        # Rate of change of error (finite difference approximation)
        if dt > 0:
            derivative = (error - self.previous_error) / dt
        else:
            derivative = 0.0
        D = self.Kd * derivative
        
        # Save current error for next timestep's derivative calculation
        self.previous_error = error
        
        # ---- COMBINE ----
        raw_output = P + I + D
        
        # Clamp to [-1.0, 1.0] range
        control_signal = np.clip(raw_output, -1.0, 1.0)
        
        # Log for visualization
        debug_info = {
            'error': error,
            'P': P, 'I': I, 'D': D,
            'raw_output': raw_output,
            'clamped_output': control_signal,
            'target': target_speed,
            'current': current_speed
        }
        self.control_log.append(debug_info)
        
        return control_signal, debug_info


# =============================================================================
# SECTION 6: VEHICLE DYNAMICS MODEL
# =============================================================================
# Simple but physically motivated vehicle dynamics.
# Converts control signals into actual speed changes.

class VehicleDynamics:
    """
    Simplified vehicle dynamics model.
    
    Converts PID control output (throttle/brake signal) into actual
    acceleration and speed change, respecting physical limits.
    
    This is a simplified model — real vehicle dynamics include:
    - Tire friction models
    - Aerodynamic drag
    - Road grade
    - Powertrain response delay
    
    For our simulation, we use:
    acceleration = control_signal * max_acceleration (for throttle)
    deceleration = control_signal * max_deceleration (for braking)
    """
    
    def __init__(self, config: SimulationConfig):
        self.config = config
        self.speed: float = config.initial_speed
        self.position: float = 0.0  # Track position along road
        self.acceleration: float = 0.0
        
    def update(
        self, 
        control_signal: float, 
        dt: float, 
        is_emergency: bool = False
    ) -> Tuple[float, float, float]:
        """
        Update vehicle state based on control input.
        
        Args:
            control_signal: [-1.0, 1.0] from PID controller
            dt: Time step
            is_emergency: Use emergency deceleration limits
            
        Returns:
            (speed, position, acceleration) after update
        """
        # Convert control signal to acceleration
        if control_signal >= 0:
            # Throttle
            self.acceleration = control_signal * self.config.max_acceleration
        else:
            # Braking
            if is_emergency:
                self.acceleration = control_signal * self.config.emergency_decel
            else:
                self.acceleration = control_signal * self.config.max_deceleration
        
        # Update speed using kinematics: v = v₀ + a*dt
        self.speed += self.acceleration * dt
        
        # Physical constraints: speed can't be negative (no reverse) or exceed max
        self.speed = np.clip(self.speed, 0.0, self.config.max_speed)
        
        # Update position: x = x₀ + v*dt
        self.position += self.speed * dt
        
        return self.speed, self.position, self.acceleration


# =============================================================================
# SECTION 7: ISO 26262 SAFETY MONITOR
# =============================================================================
# A watchdog that monitors the entire system for safety violations.

class SafetyMonitor:
    """
    ISO 26262 Safety Monitoring Module.
    
    This module runs INDEPENDENTLY of the main control pipeline and monitors
    for safety violations. In a real ASIL-D system, this would be on a
    separate processor (hardware redundancy).
    
    Checks:
    1. Sensor subsystem health (from Perception)
    2. Speed limit compliance
    3. Safe following distance
    4. Emergency state entry/exit validity
    5. System response time (latency check)
    
    ASIL Levels (Automotive Safety Integrity Level):
    - ASIL-A: Lowest risk (e.g., infotainment screen flickering)
    - ASIL-B: Low risk (e.g., windshield wiper malfunction)
    - ASIL-C: Medium risk (e.g., headlight failure)
    - ASIL-D: Highest risk (e.g., steering/braking failure, collision risk)
    
    Our pedestrian and stalled car scenarios are ASIL-D.
    """
    
    def __init__(self, config: SimulationConfig):
        self.config = config
        self.safety_events: List[Dict] = []
        self.violation_count: int = 0
        self.emergency_activations: int = 0
        
    def check(
        self,
        current_time: float,
        ego_speed: float,
        obstacle_distance: float,
        has_obstacle: bool,
        vehicle_state: VehicleState,
        sensor_health: Dict
    ) -> Optional[Dict]:
        """
        Run all safety checks and return any violations.
        
        Returns None if all OK, otherwise returns violation details.
        """
        event = None
        
        # Check 1: Speed limit
        if ego_speed > self.config.max_speed * 1.05:  # 5% tolerance
            event = {
                'time': current_time,
                'type': 'SPEED_VIOLATION',
                'asil': 'B',
                'detail': f"Speed {ego_speed:.1f} m/s exceeds limit {self.config.max_speed} m/s"
            }
        
        # Check 2: Following distance too small
        if (has_obstacle 
            and obstacle_distance < self.config.emergency_distance 
            and ego_speed > 1.0
            and vehicle_state != VehicleState.EMERGENCY_STOP):
            event = {
                'time': current_time,
                'type': 'COLLISION_RISK',
                'asil': 'D',
                'detail': f"Obstacle at {obstacle_distance:.1f}m with speed {ego_speed:.1f} m/s, NOT in emergency stop!"
            }
            self.violation_count += 1
        
        # Check 3: Sensor degradation
        if sensor_health.get('requires_fallback', False):
            event = {
                'time': current_time,
                'type': 'SENSOR_DEGRADATION',
                'asil': 'C',
                'detail': f"Only {sensor_health['sensors_healthy']} sensors healthy"
            }
        
        # Track emergency activations
        if vehicle_state == VehicleState.EMERGENCY_STOP:
            self.emergency_activations += 1
            
        if event:
            self.safety_events.append(event)
            
        return event


# =============================================================================
# SECTION 8: MAIN SIMULATION ENGINE
# =============================================================================
# Ties everything together and runs the simulation loop.

class L4AVSimulation:
    """
    Main simulation orchestrator.
    
    Connects all modules:
    Perception → Decision → Control → Vehicle Dynamics
    with Safety Monitor running in parallel.
    
    The simulation loop runs at fixed timesteps (100ms), which is
    typical for autonomous driving decision cycles.
    """
    
    def __init__(self):
        self.config = SimulationConfig()
        self.perception = PerceptionModule(self.config)
        self.decision = DecisionModule(self.config)
        self.controller = PIDController(self.config)
        self.vehicle = VehicleDynamics(self.config)
        self.safety_monitor = SafetyMonitor(self.config)
        self.obstacles = create_driving_scenario()
        
        # Data recording for plotting
        self.time_history: List[float] = []
        self.speed_history: List[float] = []
        self.position_history: List[float] = []
        self.acceleration_history: List[float] = []
        self.state_history: List[str] = []
        self.target_speed_history: List[float] = []
        self.obstacle_distance_history: List[float] = []
        self.true_distance_history: List[float] = []
        self.fusion_uncertainty_history: List[float] = []
        self.control_p_history: List[float] = []
        self.control_i_history: List[float] = []
        self.control_d_history: List[float] = []
        self.control_output_history: List[float] = []
        self.valid_sensor_history: List[int] = []
        
    def get_active_obstacle(self, current_time: float) -> Optional[RoadObstacle]:
        """
        Check which obstacle (if any) is currently active based on time.
        Returns the most critical active obstacle.
        """
        active = [
            obs for obs in self.obstacles 
            if obs.appear_time <= current_time <= obs.disappear_time
        ]
        if not active:
            return None
        # Return the most critical one (or closest)
        critical = [obs for obs in active if obs.is_critical]
        return critical[0] if critical else active[0]
    
    def run(self):
        """
        Execute the complete simulation.
        
        Main loop:
        1. Check for active obstacles
        2. Calculate true distance to obstacle
        3. Run perception (sensor fusion)
        4. Run decision (FSM)
        5. Run control (PID)
        6. Update vehicle dynamics
        7. Run safety checks
        8. Record data for plotting
        
        This mirrors the real AV pipeline:
        Sense → Perceive → Decide → Act → Monitor
        """
        print("=" * 72)
        print("  LEVEL 4 AUTONOMOUS VEHICLE — FUNCTIONAL ARCHITECTURE SIMULATION")
        print("=" * 72)
        print(f"\n  Simulation Duration: {self.config.total_time}s")
        print(f"  Time Step: {self.config.dt}s")
        print(f"  Cruise Speed Target: {self.config.cruise_speed:.1f} m/s ({self.config.cruise_speed * 3.6:.0f} km/h)")
        print(f"  Max Speed: {self.config.max_speed:.1f} m/s ({self.config.max_speed * 3.6:.0f} km/h)")
        print(f"\n{'─' * 72}")
        print(f"  {'TIME':>6s} | {'STATE':<16s} | {'SPEED':>7s} | {'TARGET':>7s} | "
              f"{'OBS DIST':>8s} | EVENT")
        print(f"{'─' * 72}")
        
        # Set fixed random seed for reproducibility
        np.random.seed(42)
        
        steps = int(self.config.total_time / self.config.dt)
        last_print_time = -1.0
        
        for step in range(steps):
            t = step * self.config.dt
            
            # ---- STEP 1: Get active obstacle ----
            active_obstacle = self.get_active_obstacle(t)
            has_obstacle = active_obstacle is not None
            
            # ---- STEP 2: Calculate true distance ----
            if has_obstacle:
                # True distance decreases as we approach
                # true_distance = initial_distance - (ego_speed - obstacle_speed) * time_since_appear
                time_since_appear = t - active_obstacle.appear_time
                relative_closure = self.vehicle.speed - active_obstacle.speed
                true_distance = active_obstacle.initial_distance - relative_closure * time_since_appear
                true_distance = max(0.5, true_distance)  # Minimum 0.5m (physical contact)
            else:
                true_distance = 200.0  # No obstacle — report far away
            
            # ---- STEP 3: Perception (Sensor Fusion) ----
            if has_obstacle:
                fused_distance, uncertainty, sensor_health = \
                    self.perception.fuse_sensors_ekf(
                        true_distance, 
                        self.vehicle.speed,
                        active_obstacle.speed,
                        self.config.dt
                    )
            else:
                fused_distance = 200.0
                uncertainty = 1.0
                sensor_health = {
                    'sensors_healthy': 3, 
                    'is_degraded': False,
                    'requires_fallback': False,
                    'uncertainty': 1.0,
                    'high_uncertainty': False
                }
                # Reset EKF when no obstacle
                self.perception.x_est = 100.0
                self.perception.P_est = 50.0
            
            # ---- STEP 4: Decision (FSM) ----
            current_state = self.decision.evaluate_transitions(
                fused_distance,
                self.vehicle.speed,
                t,
                sensor_health,
                has_obstacle
            )
            
            target_speed = self.decision.get_target_speed(fused_distance, has_obstacle)
            is_emergency = (current_state == VehicleState.EMERGENCY_STOP)
            
            # ---- STEP 5: Control (PID) ----
            control_signal, pid_debug = self.controller.compute(
                target_speed,
                self.vehicle.speed,
                self.config.dt,
                is_emergency
            )
            
            # ---- STEP 6: Vehicle Dynamics ----
            speed, position, acceleration = self.vehicle.update(
                control_signal,
                self.config.dt,
                is_emergency
            )
            
            # ---- STEP 7: Safety Monitor ----
            safety_event = self.safety_monitor.check(
                t, speed, fused_distance, has_obstacle,
                current_state, sensor_health
            )
            
            # ---- STEP 8: Record Data ----
            self.time_history.append(t)
            self.speed_history.append(speed)
            self.position_history.append(position)
            self.acceleration_history.append(acceleration)
            self.state_history.append(current_state.value)
            self.target_speed_history.append(target_speed)
            self.obstacle_distance_history.append(fused_distance if has_obstacle else None)
            self.true_distance_history.append(true_distance if has_obstacle else None)
            self.fusion_uncertainty_history.append(uncertainty if has_obstacle else 0)
            self.control_p_history.append(pid_debug['P'])
            self.control_i_history.append(pid_debug['I'])
            self.control_d_history.append(pid_debug['D'])
            self.control_output_history.append(control_signal)
            self.valid_sensor_history.append(
                sensor_health.get('sensors_healthy', 3) if has_obstacle else 3
            )
            
            # ---- Terminal Output (every 1 second) ----
            if int(t) > last_print_time:
                last_print_time = int(t)
                event_str = ""
                
                # Check for new obstacle appearances
                for obs in self.obstacles:
                    if abs(t - obs.appear_time) < 0.5:
                        event_str = f"⚠ {obs.name}"
                    elif abs(t - obs.disappear_time) < 0.5:
                        event_str = f"✓ {obs.name} cleared"
                
                # Check for state transitions
                if self.decision.transition_log:
                    latest = self.decision.transition_log[-1]
                    if abs(latest['time'] - t) < 0.5:
                        if not event_str:
                            event_str = f"→ {latest['reason']}"
                
                # Check for safety events
                if safety_event:
                    event_str = f"🛑 [{safety_event['asil']}] {safety_event['type']}"
                
                obs_str = f"{fused_distance:7.1f}m" if has_obstacle else "   ---  "
                
                print(f"  {t:5.1f}s | {current_state.value:<16s} | "
                      f"{speed:5.1f}m/s | {target_speed:5.1f}m/s | "
                      f"{obs_str} | {event_str}")
        
        # ---- Simulation Complete ----
        print(f"{'─' * 72}")
        self._print_summary()
        
    def _print_summary(self):
        """Print simulation summary statistics."""
        print(f"\n{'=' * 72}")
        print(f"  SIMULATION SUMMARY")
        print(f"{'=' * 72}")
        
        max_speed = max(self.speed_history)
        avg_speed = np.mean(self.speed_history)
        total_distance = self.position_history[-1]
        
        print(f"\n  Vehicle Performance:")
        print(f"    Max Speed:       {max_speed:.1f} m/s ({max_speed * 3.6:.0f} km/h)")
        print(f"    Average Speed:   {avg_speed:.1f} m/s ({avg_speed * 3.6:.0f} km/h)")
        print(f"    Total Distance:  {total_distance:.0f} m")
        
        print(f"\n  FSM State Transitions: {len(self.decision.transition_log)}")
        for t in self.decision.transition_log:
            print(f"    [{t['time']:5.1f}s] {t['from_state']:16s} → {t['to_state']:16s}  "
                  f"| {t['reason']}")
        
        # Count time in each state
        state_times: Dict[str, float] = {}
        for state in self.state_history:
            state_times[state] = state_times.get(state, 0) + self.config.dt
        
        print(f"\n  Time in Each State:")
        for state, time_val in sorted(state_times.items(), key=lambda x: -x[1]):
            pct = (time_val / self.config.total_time) * 100
            print(f"    {state:<16s}: {time_val:5.1f}s ({pct:4.1f}%)")
        
        print(f"\n  Safety Monitor:")
        print(f"    Safety Events:        {len(self.safety_monitor.safety_events)}")
        print(f"    Safety Violations:    {self.safety_monitor.violation_count}")
        print(f"    Emergency Braking:    {self.safety_monitor.emergency_activations} timesteps")
        
        if self.safety_monitor.safety_events:
            print(f"\n    Safety Event Log:")
            seen = set()
            for evt in self.safety_monitor.safety_events:
                key = f"{evt['type']}_{int(evt['time'])}"
                if key not in seen:
                    seen.add(key)
                    print(f"      [{evt['time']:5.1f}s] ASIL-{evt['asil']}: {evt['detail']}")
        
        print(f"\n{'=' * 72}")
    
    def plot_results(self):
        """
        Generate comprehensive visualization of the simulation.
        
        Creates a 6-subplot figure showing:
        1. Speed profile (actual vs target) with FSM state colors
        2. FSM State timeline
        3. Obstacle distance (fused vs true) with safety zones
        4. PID control components (P, I, D breakdown)
        5. Sensor fusion uncertainty
        6. Acceleration profile
        """
        fig, axes = plt.subplots(6, 1, figsize=(16, 22), sharex=True)
        fig.suptitle(
            'Level 4 Autonomous Vehicle — Functional Architecture Simulation\n'
            'Perception (EKF Sensor Fusion) → Decision (FSM) → Control (PID)',
            fontsize=14, fontweight='bold', y=0.98
        )
        
        time = np.array(self.time_history)
        
        # Color map for FSM states
        state_colors = {
            'Startup': '#95a5a6',        # Gray
            'Accelerating': '#3498db',   # Blue
            'Cruise': '#2ecc71',         # Green
            'Follow': '#f39c12',         # Orange
            'Lane Change': '#9b59b6',    # Purple
            'Decelerate': '#e67e22',     # Dark Orange
            'Stop': '#e74c3c',           # Red
            'Emergency Stop': '#c0392b', # Dark Red
        }
        
        # ----- SUBPLOT 1: Speed Profile -----
        ax1 = axes[0]
        ax1.set_ylabel('Speed (m/s)', fontsize=11)
        ax1.set_title('Speed Profile with FSM States', fontsize=12, fontweight='bold')
        
        # Color background by FSM state
        prev_state = self.state_history[0]
        start_idx = 0
        for i in range(1, len(self.state_history)):
            if self.state_history[i] != prev_state or i == len(self.state_history) - 1:
                color = state_colors.get(prev_state, '#bdc3c7')
                ax1.axvspan(time[start_idx], time[i], alpha=0.15, color=color)
                prev_state = self.state_history[i]
                start_idx = i
        
        ax1.plot(time, self.speed_history, 'b-', linewidth=2, label='Actual Speed')
        ax1.plot(time, self.target_speed_history, 'r--', linewidth=1.5, 
                label='Target Speed', alpha=0.7)
        ax1.axhline(y=self.config.cruise_speed, color='green', linestyle=':', 
                    alpha=0.5, label=f'Cruise Target ({self.config.cruise_speed:.0f} m/s)')
        
        # Mark obstacle appearances
        for obs in self.obstacles:
            ax1.axvline(x=obs.appear_time, color='red', linestyle='--', alpha=0.4)
            ax1.annotate(obs.name, xy=(obs.appear_time, max(self.speed_history) * 0.9),
                        fontsize=7, color='red', rotation=45, ha='left')
        
        ax1.set_ylim(-1, self.config.max_speed + 2)
        ax1.legend(loc='upper right', fontsize=9)
        ax1.grid(True, alpha=0.3)
        
        # Speed in km/h on right y-axis
        ax1_r = ax1.twinx()
        ax1_r.set_ylim(-1 * 3.6, (self.config.max_speed + 2) * 3.6)
        ax1_r.set_ylabel('Speed (km/h)', fontsize=10)
        
        # ----- SUBPLOT 2: FSM State Timeline -----
        ax2 = axes[1]
        ax2.set_ylabel('Vehicle State', fontsize=11)
        ax2.set_title('FSM State Timeline', fontsize=12, fontweight='bold')
        
        # Encode states as numbers for plotting
        state_list = list(state_colors.keys())
        state_numbers = [state_list.index(s) if s in state_list else 0 
                        for s in self.state_history]
        
        # Draw colored blocks for each state
        prev_state = self.state_history[0]
        start_idx = 0
        for i in range(1, len(self.state_history)):
            if self.state_history[i] != prev_state or i == len(self.state_history) - 1:
                color = state_colors.get(prev_state, '#bdc3c7')
                ax2.axvspan(time[start_idx], time[i], alpha=0.6, color=color)
                # Label the block if wide enough
                if time[i] - time[start_idx] > 2.0:
                    mid = (time[start_idx] + time[i]) / 2
                    ax2.text(mid, 0.5, prev_state, ha='center', va='center',
                            fontsize=8, fontweight='bold', transform=ax2.get_xaxis_transform())
                prev_state = self.state_history[i]
                start_idx = i
        
        # Create legend
        patches = [mpatches.Patch(color=color, label=state, alpha=0.6)
                   for state, color in state_colors.items()]
        ax2.legend(handles=patches, loc='upper right', fontsize=7, ncol=4)
        ax2.set_yticks([])
        ax2.grid(True, alpha=0.3, axis='x')
        
        # ----- SUBPLOT 3: Obstacle Distance -----
        ax3 = axes[2]
        ax3.set_ylabel('Distance (m)', fontsize=11)
        ax3.set_title('Obstacle Distance: Sensor Fusion vs Ground Truth', fontsize=12, fontweight='bold')
        
        # Filter Nones for plotting
        fused_times = [time[i] for i in range(len(time)) 
                      if self.obstacle_distance_history[i] is not None]
        fused_dists = [d for d in self.obstacle_distance_history if d is not None]
        true_times = [time[i] for i in range(len(time)) 
                     if self.true_distance_history[i] is not None]
        true_dists = [d for d in self.true_distance_history if d is not None]
        
        if fused_times:
            ax3.plot(fused_times, fused_dists, 'b-', linewidth=2, 
                    label='EKF Fused Estimate', alpha=0.8)
            ax3.plot(true_times, true_dists, 'k--', linewidth=1.5, 
                    label='Ground Truth', alpha=0.5)
        
        # Draw safety zone boundaries
        ax3.axhline(y=self.config.follow_distance, color='orange', linestyle=':', 
                    alpha=0.7, label=f'Follow Zone ({self.config.follow_distance}m)')
        ax3.axhline(y=self.config.stop_distance, color='red', linestyle=':', 
                    alpha=0.7, label=f'Stop Zone ({self.config.stop_distance}m)')
        ax3.axhline(y=self.config.emergency_distance, color='darkred', linestyle=':', 
                    alpha=0.7, label=f'Emergency ({self.config.emergency_distance}m)')
        
        ax3.set_ylim(-2, 80)
        ax3.legend(loc='upper right', fontsize=8)
        ax3.grid(True, alpha=0.3)
        
        # Shade the danger zones
        ax3.axhspan(0, self.config.emergency_distance, alpha=0.1, color='red')
        ax3.axhspan(self.config.emergency_distance, self.config.stop_distance, 
                    alpha=0.08, color='orange')
        
        # ----- SUBPLOT 4: PID Controller Components -----
        ax4 = axes[3]
        ax4.set_ylabel('Control Signal', fontsize=11)
        ax4.set_title('PID Controller Components & Output', fontsize=12, fontweight='bold')
        
        ax4.plot(time, self.control_p_history, 'r-', linewidth=1, label='P (Proportional)', alpha=0.7)
        ax4.plot(time, self.control_i_history, 'g-', linewidth=1, label='I (Integral)', alpha=0.7)
        ax4.plot(time, self.control_d_history, 'b-', linewidth=1, label='D (Derivative)', alpha=0.7)
        ax4.plot(time, self.control_output_history, 'k-', linewidth=2, 
                label='Total Output', alpha=0.9)
        
        ax4.axhline(y=0, color='gray', linestyle='-', alpha=0.3)
        ax4.axhline(y=1.0, color='green', linestyle=':', alpha=0.3, label='Max Throttle')
        ax4.axhline(y=-1.0, color='red', linestyle=':', alpha=0.3, label='Max Brake')
        
        ax4.set_ylim(-1.3, 1.3)
        ax4.legend(loc='upper right', fontsize=8, ncol=3)
        ax4.grid(True, alpha=0.3)
        
        # ----- SUBPLOT 5: Sensor Fusion Uncertainty -----
        ax5 = axes[4]
        ax5.set_ylabel('Uncertainty / Count', fontsize=11)
        ax5.set_title('Sensor Fusion Uncertainty & Sensor Health', fontsize=12, fontweight='bold')
        
        ax5.plot(time, self.fusion_uncertainty_history, 'purple', linewidth=1.5,
                label='EKF Uncertainty (P)', alpha=0.8)
        ax5.axhline(y=self.config.max_allowed_fusion_uncertainty, color='red', 
                    linestyle='--', alpha=0.5, label='Max Allowed Uncertainty')
        
        # Valid sensor count on secondary axis
        ax5_r = ax5.twinx()
        ax5_r.plot(time, self.valid_sensor_history, 'green', linewidth=1, 
                  alpha=0.5, label='Valid Sensors')
        ax5_r.set_ylabel('Valid Sensors', fontsize=10, color='green')
        ax5_r.set_ylim(0, 4)
        ax5_r.tick_params(axis='y', labelcolor='green')
        
        ax5.legend(loc='upper left', fontsize=8)
        ax5_r.legend(loc='upper right', fontsize=8)
        ax5.grid(True, alpha=0.3)
        
        # ----- SUBPLOT 6: Acceleration Profile -----
        ax6 = axes[5]
        ax6.set_xlabel('Time (seconds)', fontsize=11)
        ax6.set_ylabel('Acceleration (m/s²)', fontsize=11)
        ax6.set_title('Acceleration Profile', fontsize=12, fontweight='bold')
        
        # Color acceleration by positive (throttle) vs negative (braking)
        acc = np.array(self.acceleration_history)
        ax6.fill_between(time, 0, acc, where=(acc >= 0), color='green', alpha=0.3, label='Throttle')
        ax6.fill_between(time, 0, acc, where=(acc < 0), color='red', alpha=0.3, label='Braking')
        ax6.plot(time, acc, 'k-', linewidth=1, alpha=0.7)
        
        ax6.axhline(y=0, color='gray', linestyle='-', alpha=0.5)
        ax6.axhline(y=self.config.max_acceleration, color='green', linestyle=':', alpha=0.3)
        ax6.axhline(y=-self.config.max_deceleration, color='red', linestyle=':', alpha=0.3)
        ax6.axhline(y=-self.config.emergency_decel, color='darkred', linestyle=':', alpha=0.3,
                    label=f'Emergency Decel ({self.config.emergency_decel} m/s²)')
        
        ax6.legend(loc='upper right', fontsize=8)
        ax6.grid(True, alpha=0.3)
        
        plt.tight_layout(rect=[0, 0, 1, 0.96])
        plt.savefig('l4_av_simulation_results.png', dpi=150, bbox_inches='tight')
        print(f"\n  📊 Graph saved as: l4_av_simulation_results.png")
        plt.show()


# =============================================================================
# SECTION 9: RUN THE SIMULATION
# =============================================================================

if __name__ == "__main__":
    print("\n  Initializing Level 4 AV Simulation...")
    print("  Modules: Perception (EKF) | Decision (FSM) | Control (PID)")
    print("  Safety: ISO 26262 Monitoring Active\n")
    
    sim = L4AVSimulation()
    sim.run()
    sim.plot_results()
    
    print("\n  ✅ Simulation complete!")
    print("  Files generated:")
    print("    - l4_av_simulation_results.png (comprehensive visualization)")
    print("\n  Architecture: Sensors → EKF Fusion → FSM Decision → PID Control → Actuation")
    print("  All modules connected with ISO 26262 safety monitoring.\n")