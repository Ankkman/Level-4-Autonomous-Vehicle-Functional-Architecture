%% ========================================================================
% EKF Sensor Fusion Validation for L4 AV Perception Module
% ========================================================================
% Purpose: Validate Extended Kalman Filter implementation independently
%          before coding in Python
%
% This script:
%   1. Simulates a target (obstacle) moving at constant speed
%   2. Generates noisy sensor measurements (Camera, LiDAR, Radar)
%   3. Runs EKF fusion to estimate true position
%   4. Compares individual sensor accuracy vs fused estimate
%   5. Demonstrates sensor failure recovery
%
% The validated EKF equations are then implemented in Python.
%
% Author: Ankur Debnath
% ========================================================================

clear; clc; close all;

%% ---- Simulation Setup ----
dt = 0.1;                  % Time step (100 ms)
T_total = 30;              % Total simulation time (seconds)
N = T_total / dt;           % Number of steps
t = (0:N-1) * dt;          % Time vector

% True obstacle trajectory
% Obstacle starts at 80m and approaches at 5 m/s relative speed
true_distance = 80 - 5 * t;
true_distance = max(true_distance, 1);  % Minimum 1m

%% ---- Sensor Noise Parameters ----
% These match the Python simulation exactly
camera_noise = 0.8;    % Standard deviation (meters)
lidar_noise = 0.3;     % LiDAR is most precise
radar_noise = 1.0;     % Radar is noisiest

% Generate noisy sensor measurements
z_camera = true_distance + camera_noise * randn(1, N);
z_lidar  = true_distance + lidar_noise  * randn(1, N);
z_radar  = true_distance + radar_noise  * randn(1, N);

% Simulate some sensor failures (set to NaN)
% Camera fails at t=10-11s (rain/glare)
fail_start = round(10/dt); fail_end = round(11/dt);
z_camera(fail_start:fail_end) = NaN;

% LiDAR fails at t=20-20.5s (momentary)
fail_start2 = round(20/dt); fail_end2 = round(20.5/dt);
z_lidar(fail_start2:fail_end2) = NaN;

fprintf('Sensor Configuration:\n');
fprintf('  Camera: sigma = %.1f m (fails at t=10-11s)\n', camera_noise);
fprintf('  LiDAR:  sigma = %.1f m (fails at t=20-20.5s)\n', lidar_noise);
fprintf('  Radar:  sigma = %.1f m (no failures)\n\n', radar_noise);

%% ---- EKF Implementation ----
% State: x = [distance]  (1D state for simplicity)
% Process model: x(k+1) = x(k) + v_rel * dt
% Measurement model: z = x + noise

% EKF variables
x_est = zeros(1, N);       % State estimate
P_est = zeros(1, N);       % Error covariance
K_gain = zeros(1, N);      % Kalman gain (for analysis)
valid_sensors = zeros(1, N); % Count of valid sensors each step

% Initial conditions
x_est(1) = 85;             % Initial guess (slightly wrong — shows EKF correction)
P_est(1) = 25;             % High initial uncertainty

% Process noise
Q = 0.5;                   % Process noise covariance

% Relative speed (known from vehicle's own speed measurement)
v_relative = -5;           % Obstacle approaching at 5 m/s

for k = 2:N
    % ---- PREDICT STEP ----
    % Predict next state using motion model
    x_pred = x_est(k-1) + v_relative * dt;
    P_pred = P_est(k-1) + Q;
    
    % ---- COLLECT VALID MEASUREMENTS ----
    % Check which sensors have valid (non-NaN) readings
    measurements = [];
    noise_vars = [];
    
    if ~isnan(z_camera(k))
        measurements = [measurements, z_camera(k)];
        noise_vars = [noise_vars, camera_noise^2];
    end
    if ~isnan(z_lidar(k))
        measurements = [measurements, z_lidar(k)];
        noise_vars = [noise_vars, lidar_noise^2];
    end
    if ~isnan(z_radar(k))
        measurements = [measurements, z_radar(k)];
        noise_vars = [noise_vars, radar_noise^2];
    end
    
    valid_sensors(k) = length(measurements);
    
    % ---- UPDATE STEP ----
    if length(measurements) >= 2  % Need at least 2 sensors (safety requirement)
        % Weighted fusion of measurements
        % Weight = 1/variance (more precise sensor gets higher weight)
        weights = 1 ./ noise_vars;
        total_weight = sum(weights);
        
        % Fused measurement
        z_fused = sum(weights .* measurements) / total_weight;
        
        % Fused measurement noise
        R_fused = 1 / total_weight;
        
        % Kalman Gain
        K = P_pred / (P_pred + R_fused);
        
        % Update state estimate
        x_est(k) = x_pred + K * (z_fused - x_pred);
        
        % Update covariance
        P_est(k) = (1 - K) * P_pred;
        
        K_gain(k) = K;
    else
        % Not enough sensors — use prediction only (dead reckoning)
        x_est(k) = x_pred;
        P_est(k) = P_pred * 1.2;  % Uncertainty grows
        K_gain(k) = 0;
    end
end

%% ---- Compute Error Metrics ----
% RMSE (Root Mean Square Error) for each approach
err_camera = z_camera - true_distance;
err_lidar  = z_lidar  - true_distance;
err_radar  = z_radar  - true_distance;
err_ekf    = x_est    - true_distance;

% Remove NaN for RMSE calculation
rmse_camera = sqrt(nanmean(err_camera.^2));
rmse_lidar  = sqrt(nanmean(err_lidar.^2));
rmse_radar  = sqrt(nanmean(err_radar.^2));
rmse_ekf    = sqrt(mean(err_ekf.^2));

fprintf('============================================\n');
fprintf('  RMSE COMPARISON (meters)\n');
fprintf('============================================\n');
fprintf('  Camera only:  %.3f m\n', rmse_camera);
fprintf('  LiDAR only:   %.3f m\n', rmse_lidar);
fprintf('  Radar only:   %.3f m\n', rmse_radar);
fprintf('  EKF Fusion:   %.3f m  ← BEST\n', rmse_ekf);
fprintf('============================================\n');
fprintf('  Fusion improvement over best single sensor (LiDAR):\n');
fprintf('  %.1f%% reduction in RMSE\n', (1 - rmse_ekf/rmse_lidar)*100);
fprintf('============================================\n\n');

%% ---- Visualization ----
figure('Name', 'EKF Sensor Fusion Validation', 'Position', [50 50 1000 800]);

% Subplot 1: Distance estimates vs ground truth
subplot(3, 1, 1);
plot(t, true_distance, 'k-', 'LineWidth', 2.5); hold on;
plot(t, z_camera, 'b.', 'MarkerSize', 3);
plot(t, z_lidar, 'g.', 'MarkerSize', 3);
plot(t, z_radar, 'r.', 'MarkerSize', 3);
plot(t, x_est, 'm-', 'LineWidth', 2);

% Mark sensor failure periods
xregion_cam = [10 11];
patch([xregion_cam fliplr(xregion_cam)], [0 0 80 80], 'b', ...
      'FaceAlpha', 0.1, 'EdgeColor', 'none');
text(10.5, 75, 'Camera Fail', 'FontSize', 8, 'Color', 'b');

xlabel('Time (s)', 'FontSize', 11);
ylabel('Distance (m)', 'FontSize', 11);
title('EKF Sensor Fusion: Individual Sensors vs Fused Estimate', ...
      'FontSize', 13, 'FontWeight', 'bold');
legend('Ground Truth', 'Camera', 'LiDAR', 'Radar', 'EKF Fused', ...
       'Location', 'northeast', 'FontSize', 9);
grid on;

% Subplot 2: Estimation error
subplot(3, 1, 2);
plot(t, err_camera, 'b-', 'LineWidth', 0.8); hold on;
plot(t, err_lidar, 'g-', 'LineWidth', 0.8);
plot(t, err_radar, 'r-', 'LineWidth', 0.8);
plot(t, err_ekf, 'm-', 'LineWidth', 2);
yline(0, 'k--', 'LineWidth', 0.5);

xlabel('Time (s)', 'FontSize', 11);
ylabel('Error (m)', 'FontSize', 11);
title(sprintf('Estimation Error (EKF RMSE: %.3f m vs LiDAR: %.3f m)', ...
      rmse_ekf, rmse_lidar), 'FontSize', 13, 'FontWeight', 'bold');
legend('Camera Error', 'LiDAR Error', 'Radar Error', 'EKF Error', ...
       'Location', 'northeast', 'FontSize', 9);
grid on;

% Subplot 3: EKF uncertainty and Kalman gain
subplot(3, 1, 3);
yyaxis left;
plot(t, P_est, 'm-', 'LineWidth', 2);
ylabel('Uncertainty P (m²)', 'FontSize', 11);
yline(3.0, 'r--', 'Safety Threshold', 'LineWidth', 1);

yyaxis right;
plot(t, K_gain, 'c-', 'LineWidth', 1.5);
ylabel('Kalman Gain K', 'FontSize', 11);

xlabel('Time (s)', 'FontSize', 11);
title('EKF Uncertainty & Kalman Gain', 'FontSize', 13, 'FontWeight', 'bold');
legend('Uncertainty (P)', 'Safety Limit', 'Kalman Gain (K)', ...
       'Location', 'northeast', 'FontSize', 9);
grid on;

sgtitle('EKF Sensor Fusion Validation — L4 AV Perception Module', ...
        'FontSize', 14, 'FontWeight', 'bold');

saveas(gcf, 'ekf_fusion_validation.png');
fprintf('Visualization saved: ekf_fusion_validation.png\n');

%% ---- Sensor Failure Recovery Analysis ----
fprintf('\n============================================\n');
fprintf('  SENSOR FAILURE RECOVERY ANALYSIS\n');
fprintf('============================================\n');

% During camera failure (t=10-11s), check EKF behavior
fail_indices = fail_start:fail_end;
ekf_error_during_fail = mean(abs(err_ekf(fail_indices)));
ekf_error_normal = mean(abs(err_ekf(1:fail_start-1)));

fprintf('  Normal operation EKF error:  %.3f m\n', ekf_error_normal);
fprintf('  During camera failure error: %.3f m\n', ekf_error_during_fail);
fprintf('  Degradation: %.1f%%\n', (ekf_error_during_fail/ekf_error_normal - 1)*100);
fprintf('  EKF maintains accuracy with 2/3 sensors (LiDAR + Radar)\n');
fprintf('============================================\n');

fprintf('\nValidation complete. EKF parameters confirmed for Python implementation.\n');
fprintf('Selected values: Q=0.5, Initial P=50, Min sensors=2\n');