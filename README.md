# ROS 2 Acceleration-Command Trajectory Tracking on PX4 (Gazebo x500)

A ROS 2 package (`uav_accel_tracking`) that flies a PX4 quadrotor along 300 s helical reference trajectories using
**acceleration setpoints only** (no waypoints), with the full PX4 flight stack in the loop.

**Stack:** ROS 2 · PX4 Autopilot (EKF2, `mc_pos_control`, `mc_att_control`) · Micro XRCE-DDS Agent · Gazebo `gz_x500` ·
QGroundControl · `px4_msgs`

## Architecture

```
uav_accel_tracking node  (reference generation, PD + look-ahead feed-forward, take-off / hand-over / track state machine)
        |  TrajectorySetpoint (acceleration, NED) + OffboardControlMode (acceleration only)
        v
PX4:  mc_pos_control -> mc_att_control -> rate control -> mixer -> Gazebo x500
        |  /fmu/out/vehicle_local_position, /fmu/out/vehicle_attitude  (EKF2 estimates, not ground truth)
        v
CSV log -> plot_results (error, position, velocity, acceleration, attitude/thrust, 3-D path)
```

Control law (NED, yaw = 0):

```
a_cmd = r_d''(t + tau_ff) + Kd (r_d' - r') + Kp (r_d - r)      Kp = wn^2, Kd = 2 zeta wn
T_d = m || a_cmd - g e_z ||,  theta_d = atan2(-f_x, -f_z),  phi_d = asin(m f_y / T_d)      f = a_cmd - g e_z
```

`T_d, phi_d, theta_d` are computed for logging and limit checks (40 N cap); PX4 converts the acceleration setpoint to
thrust and attitude itself. Final runs: `wn = 1.0 rad/s`, `zeta = 1`, `ff_lead = 0.3 s`.

## Results (final runs, 300 s, 14,999 samples, from PX4 EKF2 estimates)

| | Trajectory (a): helix | Trajectory (b): figure-eight helix |
|---|---|---|
| RMS position error after 30 s | **0.236 m** | **0.721 m** |
| Max error after 30 s | 0.383 m | 1.345 m |
| Peak thrust commanded | 22.9 N | 25.9 N |
| Samples limited by 40 N cap | 0 | 0 |
| Peak tilt command | 26.8 deg | 41.6 deg |
| Measured inner-loop acceleration lag | 0.16 s | 0.24 s |

Plots and raw logs: `results/trajectory_a/`, `results/trajectory_b/`.

**Finding.** The look-ahead feed-forward (0.3 s) is a deliberate time shift. In an ideal point-mass model it leaves a
persistent error (RMS 0.49 m / 0.80 m, `analysis/`), but on the real PX4 stack the 0.16-0.24 s attitude-loop lag
largely cancels it, so (a) tracks about twice as accurately. Tuning history: the ideal-model gains (`wn = 1.4`) made the
vehicle unstable because of that lag, which is why the feed-forward path (not just the gains) had to absorb the delay.

## Run

```bash
# build
cd ros2_ws && colcon build --symlink-install && source install/setup.bash     # package in src/
# terminals: PX4 SITL, XRCE agent, QGC, then the node (full list in COMMANDS.txt)
make px4_sitl gz_x500
MicroXRCEAgent udp4 -p 8888
ros2 launch uav_accel_tracking track.launch.py trajectory:=a wn:=1.0 ff_lead:=0.3 log_file:=$HOME/logs/a_final.csv
ros2 run uav_accel_tracking plot_results $HOME/logs/a_final.csv $HOME/logs/a_final
```

Place `uav_accel_tracking/` and `px4_msgs` in `ros2_ws/src/`. `COMMANDS.txt` also lists the PX4 parameters used
(`MPC_THR_HOVER`, tilt limit, battery/disarm checks disabled for the long run).
`analysis/` holds the ideal-model reference used for comparison.
