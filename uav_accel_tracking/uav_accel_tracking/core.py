"""ROS-independent maths (NED frame, x North, y East, z Down, yaw psi = 0)."""
import numpy as np

M = 2.0
G = 9.81
T_MAX = 40.0

WN = 1.4
ZETA = 1.0
KP = WN**2
KD = 2.0 * ZETA * WN


def traj_a(t):
    pos = np.array([3*np.sin(t), 3*np.cos(t), -0.2*t])
    vel = np.array([3*np.cos(t), -3*np.sin(t), -0.2 + 0*t])
    acc = np.array([-3*np.sin(t), -3*np.cos(t), 0*t])
    return pos, vel, acc


def traj_b(t):
    # y_d = 4 sin t cos t = 2 sin 2t
    pos = np.array([4*np.sin(t), 2*np.sin(2*t), -0.4*t])
    vel = np.array([4*np.cos(t), 4*np.cos(2*t), -0.4 + 0*t])
    acc = np.array([-4*np.sin(t), -8*np.sin(2*t), 0*t])
    return pos, vel, acc


TRAJECTORIES = {"a": traj_a, "b": traj_b}


def pd_ff_accel(p_d, v_d, a_d, p, v, kp=KP, kd=KD):
    """a_cmd = a_d + Kd (v_d - v) + Kp (p_d - p)."""
    return a_d + kd*(v_d - v) + kp*(p_d - p)


def accel_to_attitude_thrust(a_cmd, m=M, g=G, t_max=T_MAX):
    """a_cmd -> (T, phi_d, theta_d, saturated); thrust-limited, direction kept."""
    f = np.asarray(a_cmd, float) - np.array([0.0, 0.0, g])
    T = m * np.linalg.norm(f)
    sat = False
    if T > t_max:
        f = f * (t_max / T)
        T = t_max
        sat = True
    theta = np.arctan2(-f[0], -f[2])
    phi = np.arcsin(np.clip(m * f[1] / max(T, 1e-9), -1, 1))
    return T, phi, theta, sat


def limit_accel(a_cmd, m=M, g=G, t_max=T_MAX):
    """Enforce T <= t_max on the acceleration that is actually SENT to the vehicle.

    Returns (a_sent, T_raw, T_sent, phi_d, theta_d, saturated).  When the demanded
    thrust T_raw = m |a - g e_z| exceeds t_max the specific-force vector is scaled
    (attitude preserved), so the thrust implied by a_sent is exactly t_max.
    """
    a_cmd = np.asarray(a_cmd, float)
    f = a_cmd - np.array([0.0, 0.0, g])
    T_raw = m * np.linalg.norm(f)
    sat = T_raw > t_max
    fs = f * (t_max / T_raw) if sat else f
    T_sent = m * np.linalg.norm(fs)
    theta = float(np.arctan2(-fs[0], -fs[2]))
    phi = float(np.arcsin(np.clip(m * fs[1] / max(T_sent, 1e-9), -1, 1)))
    return fs + np.array([0.0, 0.0, g]), float(T_raw), float(T_sent), phi, theta, bool(sat)