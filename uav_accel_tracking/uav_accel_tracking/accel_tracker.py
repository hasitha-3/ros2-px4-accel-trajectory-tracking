#!/usr/bin/env python3
"""EC4.402 Assignment II, Q2 - acceleration-command trajectory tracking (PX4 SITL + Gazebo, ROS 2)."""

import csv
import json
import math
import os
import time

import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy

from px4_msgs.msg import (
    OffboardControlMode,
    TrajectorySetpoint,
    VehicleCommand,
    VehicleLocalPosition,
    VehicleStatus,
    VehicleAttitude,
)

from .core import (TRAJECTORIES, pd_ff_accel, limit_accel)

NAN = float('nan')
PH_WARMUP, PH_TAKEOFF, PH_TRACK, PH_DONE = 0, 1, 2, 3

HEADER = ['wall_s', 'sim_s', 'phase', 't',
          'pdx', 'pdy', 'pdz', 'vdx', 'vdy', 'vdz', 'adx', 'ady', 'adz',
          'x', 'y', 'z', 'vx', 'vy', 'vz', 'ax', 'ay', 'az',
          'acx', 'acy', 'acz', 'arx', 'ary', 'arz',
          'T_raw', 'T_d', 'phi_d', 'theta_d', 'roll', 'pitch', 'yaw', 'sat',
          'ex', 'ey', 'ez']


class AccelTracker(Node):
    def __init__(self):
        super().__init__('accel_tracker')
        d = self.declare_parameter
        self.traj_name = d('trajectory', 'a').value
        self.log_file = d('log_file', '/tmp/log_a.csv').value
        self.h_to = float(d('takeoff_height', 2.0).value)
        self.duration = float(d('duration', 300.0).value)
        self.rate_hz = float(d('rate_hz', 50.0).value)      # 50 Hz standard for PX4 SITL
        self.m = float(d('mass', 2.0).value)
        self.g = float(d('gravity', 9.81).value)
        self.t_max = float(d('thrust_max', 40.0).value)
        wn = float(d('wn', 1.0).value)
        zeta = float(d('zeta', 1.0).value)
        self.kp, self.kd = wn ** 2, 2.0 * zeta * wn
        self.lead = float(d('ff_lead', 0.3).value)
        self.land_at_end = bool(d('land_at_end', True).value)
        self.takeoff_timeout = float(d('takeoff_timeout', 120.0).value)
        topic_pos = d('pos_topic', '/fmu/out/vehicle_local_position_v1').value
        topic_status = d('status_topic', '/fmu/out/vehicle_status_v4').value
        topic_att = d('att_topic', '/fmu/out/vehicle_attitude').value
        self.z_offset = -self.h_to
        self.traj = TRAJECTORIES[self.traj_name]

        qos = QoSProfile(reliability=ReliabilityPolicy.BEST_EFFORT,
                         history=HistoryPolicy.KEEP_LAST, depth=1)
        self.pub_mode = self.create_publisher(OffboardControlMode, '/fmu/in/offboard_control_mode', qos)
        self.pub_sp = self.create_publisher(TrajectorySetpoint, '/fmu/in/trajectory_setpoint', qos)
        self.pub_cmd = self.create_publisher(VehicleCommand, '/fmu/in/vehicle_command', qos)
        self.create_subscription(VehicleLocalPosition, topic_pos, self.cb_pos, qos)
        self.create_subscription(VehicleStatus, topic_status, self.cb_status, qos)
        self.create_subscription(VehicleAttitude, topic_att, self.cb_att, qos)

        # state
        self.pos = np.zeros(3); self.vel = np.zeros(3); self.acc = np.zeros(3)
        self.have_pos = False
        self.armed = False; self.nav_state = 0
        self.roll = self.pitch = self.yaw = NAN
        
        self.fresh = False
        self.sim_s = 0.0  # <--- FIXED: Simple bulletproof clock
        self.phase = PH_WARMUP
        self.n_sp = 0
        self.last_cmd_s = -1e9
        self.t_takeoff0 = None
        self.t_track0 = None
        self.warned_takeoff = False
        self.wall0 = time.monotonic()
        self.last_print = (0.0, 0.0)
        self.rows = 0
        self.stat = dict(n=0, sse=0.0, emax=0.0, Tmax=0.0, nsat=0, ntrack=0)

        self.csv = open(self.log_file, 'w', newline='')
        self.writer = csv.writer(self.csv)
        self.writer.writerow(HEADER)
        meta = dict(trajectory=self.traj_name, Kp=self.kp, Kd=self.kd, ff_lead=self.lead,
                    thrust_max=self.t_max, mass=self.m, takeoff_height=self.h_to,
                    duration=self.duration, pos_topic=topic_pos, status_topic=topic_status,
                    att_topic=topic_att, started=time.strftime('%Y-%m-%d %H:%M:%S'))
        with open(self.log_file + '.meta.json', 'w') as f:
            json.dump(meta, f, indent=2)

        self.timer = self.create_timer(1.0 / self.rate_hz, self.step)
        self.get_logger().info(f'tracker started {meta}')

    # ------------------------------------------------------------------ callbacks
    def cb_pos(self, msg):
        self.pos = np.array([msg.x, msg.y, msg.z])
        self.vel = np.array([msg.vx, msg.vy, msg.vz])
        self.acc = np.array([msg.ax, msg.ay, msg.az])
        self.have_pos = bool(msg.xy_valid and msg.z_valid and msg.v_xy_valid and msg.v_z_valid)
        self.fresh = True  # <--- FIXED: Just tell step() a new sample arrived

    def cb_status(self, msg):
        self.armed = (msg.arming_state == 2)
        self.nav_state = msg.nav_state

    def cb_att(self, msg):
        w, x, y, z = (float(q) for q in msg.q)
        self.roll = math.atan2(2 * (w * x + y * z), 1 - 2 * (x * x + y * y))
        self.pitch = math.asin(max(-1.0, min(1.0, 2 * (w * y - z * x))))
        self.yaw = math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))

    # ------------------------------------------------------------------ outputs
    def now_us(self):
        return int(self.get_clock().now().nanoseconds / 1000)

    def publish_accel(self, a):
        mode = OffboardControlMode()
        mode.timestamp = self.now_us()
        mode.position = False; mode.velocity = False; mode.acceleration = True
        mode.attitude = False; mode.body_rate = False
        mode.thrust_and_torque = False; mode.direct_actuator = False
        self.pub_mode.publish(mode)
        
        sp = TrajectorySetpoint()
        sp.timestamp = self.now_us()
        sp.position = [NAN] * 3
        sp.velocity = [NAN] * 3
        sp.acceleration = [float(a[0]), float(a[1]), float(a[2])]
        sp.jerk = [NAN] * 3
        sp.yaw = 0.0  # <--- FIXED: Forces the drone to face North, fixing the phase issue
        sp.yawspeed = NAN
        self.pub_sp.publish(sp)

    def send_command(self, command, p1=0.0, p2=0.0):
        c = VehicleCommand()
        c.timestamp = self.now_us()
        c.command = command
        c.param1 = float(p1); c.param2 = float(p2)
        c.target_system = 1; c.target_component = 1
        c.source_system = 1; c.source_component = 1
        c.from_external = True
        self.pub_cmd.publish(c)

    def log_row(self, sim_s, phase, t, pd, vd, ad, a_raw, a_sent, T_raw, T_d, phi, theta, sat):
        e = pd - self.pos
        self.writer.writerow([time.monotonic() - self.wall0, sim_s, phase, t,
                              *pd, *vd, *ad, *self.pos, *self.vel, *self.acc,
                              *a_sent, *a_raw, T_raw, T_d, phi, theta,
                              self.roll, self.pitch, self.yaw, int(sat), *e])
        self.rows += 1
        if self.rows % 200 == 0:
            self.csv.flush()
            os.fsync(self.csv.fileno())

    # ------------------------------------------------------------------ main loop
    def step(self):
        if not self.fresh:
            return  # Wait for a new PX4 position update
        self.fresh = False
        
        # Advance time by 0.02s (50Hz). Totally immune to PX4 DDS time jumps.
        self.sim_s += 0.02 
        sim_s = self.sim_s
        zero = np.zeros(3)

        if self.phase == PH_WARMUP:
            self.publish_accel(zero)
            self.n_sp += 1
            if self.have_pos and self.n_sp >= 30 and sim_s - self.last_cmd_s >= 2.0:
                self.last_cmd_s = sim_s
                if self.nav_state != 14:
                    self.send_command(176, 1.0, 6.0)        # DO_SET_MODE -> OFFBOARD
                if not self.armed:
                    self.send_command(400, 1.0, 0.0)        # ARM
            if self.armed and self.nav_state == 14:
                self.phase = PH_TAKEOFF
                self.t_takeoff0 = sim_s
                self.get_logger().info('armed + offboard: climbing with acceleration commands')
            return

        if self.phase == PH_TAKEOFF:
            p_ref = np.array([0.0, 0.0, -self.h_to])
            kp_takeoff = 4.0
            kd_takeoff = 4.0
            a_raw = kp_takeoff * (p_ref - self.pos) - kd_takeoff * self.vel
            a_raw[2] = min(a_raw[2], 2.0) 
            
            a_sent, T_raw, T_d, phi, theta, sat = limit_accel(a_raw, self.m, self.g, self.t_max)
            self.publish_accel(a_sent)
            self.log_row(sim_s, PH_TAKEOFF, 0.0, p_ref, zero, zero, a_raw, a_sent,
                         T_raw, T_d, phi, theta, sat)
                         
            if abs(self.pos[2] - p_ref[2]) < 0.15 and np.linalg.norm(self.vel) < 0.15:
                self.phase = PH_TRACK
                self.t_track0 = sim_s
                self.last_print = (sim_s, time.monotonic() - self.wall0)
                self.get_logger().info(f'hover reached at z={self.pos[2]:.2f} m, tracking trajectory {self.traj_name}')
            return

        if self.phase == PH_TRACK:
            t = sim_s - self.t_track0
            if t > self.duration:
                self.finish(sim_s)
                return
            p_d, v_d, a_d = self.traj(t)
            p_d = p_d + np.array([0.0, 0.0, self.z_offset])
            a_ff = self.traj(t + self.lead)[2]
            a_raw = pd_ff_accel(p_d, v_d, a_ff, self.pos, self.vel, self.kp, self.kd)
            a_sent, T_raw, T_d, phi, theta, sat = limit_accel(a_raw, self.m, self.g, self.t_max)
            self.publish_accel(a_sent)
            self.log_row(sim_s, PH_TRACK, t, p_d, v_d, a_d, a_raw, a_sent, T_raw, T_d, phi, theta, sat)
            e = np.linalg.norm(p_d - self.pos)
            s = self.stat
            s['ntrack'] += 1; s['nsat'] += int(sat); s['Tmax'] = max(s['Tmax'], T_d)
            s['emax'] = max(s['emax'], e)
            if t >= 30.0:
                s['n'] += 1; s['sse'] += e * e
            ws = time.monotonic() - self.wall0
            if sim_s - self.last_print[0] >= 10.0:
                rtf = (sim_s - self.last_print[0]) / max(ws - self.last_print[1], 1e-9)
                self.last_print = (sim_s, ws)
                self.get_logger().info(
                    f't={t:6.1f}s (sim)  |e|={e:5.2f} m  T_raw={T_raw:5.1f} T_d={T_d:5.1f} N  '
                    f'tilt={math.degrees(math.hypot(phi, theta)):4.1f} deg  RTF~{rtf:.2f}')

    def finish(self, sim_s):
        self.phase = PH_DONE
        self.csv.flush(); os.fsync(self.csv.fileno()); self.csv.close()
        s = self.stat
        rms = math.sqrt(s['sse'] / s['n']) if s['n'] else float('nan')
        summ = dict(trajectory=self.traj_name, samples=s['ntrack'], rms_error_after_30s=rms,
                    peak_error=s['emax'], peak_thrust_sent=s['Tmax'], saturated_samples=s['nsat'],
                    wall_seconds=time.monotonic() - self.wall0, sim_seconds=sim_s)
        with open(self.log_file + '.summary.json', 'w') as f:
            json.dump(summ, f, indent=2)
        self.get_logger().info(f'TRACKING COMPLETE {summ}')
        if self.land_at_end:
            self.send_command(21)                    # NAV_LAND
            self.get_logger().info('landing commanded')
        self.timer.cancel()


def main(args=None):
    rclpy.init(args=args)
    node = AccelTracker()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        try:
            if not node.csv.closed:
                node.csv.flush(); os.fsync(node.csv.fileno()); node.csv.close()
        except Exception:
            pass
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()