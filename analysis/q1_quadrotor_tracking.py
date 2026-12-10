#!/usr/bin/env python3
"""
EC4.402 Introduction to UAV Design - Assignment II, Question 1
Acceleration-command trajectory tracking of a quadrotor.

Frame: NED (x North, y East, z Down), yaw psi = 0.
Thrust acts along -z_body.

Dynamics:
    m xdd = -T cos(phi) sin(theta)
    m ydd =  T sin(phi)
    m zdd =  m g - T cos(phi) cos(theta)

Outer loop:
    a_cmd = rdd_d(t + lead) + Kd (rd_d - rd) + Kp (r_d - r)

Inversion:
    T_d     = m * || a_cmd - g e_z ||
    theta_d = atan2(-a_x, g - a_z)
    phi_d   = asin(m a_y / T_d)

Run:
    python3 q1_quadrotor_tracking.py
"""

import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# ----------------------------------------------------------------- parameters
M = 2.0            # kg
G = 9.81           # m/s^2
T_MAX = 40.0       # N
T_SIM = 300.0      # s
DT = 0.005         # s
WN = 1.0           # rad/s (Changed to match Q2)
ZETA = 1.0
KP = WN ** 2
KD = 2.0 * ZETA * WN
FF_LEAD = 0.3      # s (Look-ahead to match Q2)

# ----------------------------------------------------------------- trajectories
def traj_a(t):
    # Added -2.0 offset to Z to match Q2 takeoff altitude
    pos = np.array([3 * np.sin(t), 3 * np.cos(t), -2.0 - 0.2 * t])
    vel = np.array([3 * np.cos(t), -3 * np.sin(t), -0.2 + 0 * t])
    acc = np.array([-3 * np.sin(t), -3 * np.cos(t), 0 * t])
    return pos, vel, acc


def traj_b(t):
    # y_d = 4 sin t cos t = 2 sin 2t; added -2.0 offset to Z
    pos = np.array([4 * np.sin(t), 2 * np.sin(2 * t), -2.0 - 0.4 * t])
    vel = np.array([4 * np.cos(t), 4 * np.cos(2 * t), -0.4 + 0 * t])
    acc = np.array([-4 * np.sin(t), -8 * np.sin(2 * t), 0 * t])
    return pos, vel, acc


# ----------------------------------------------------------------- dynamics
def accel_to_attitude_thrust(a_cmd, t_max=T_MAX):
    f = a_cmd - np.array([0.0, 0.0, G])
    T = M * np.linalg.norm(f)
    saturated = False
    if T > t_max:
        f = f * (t_max / T)
        T = t_max
        saturated = True
    theta = np.arctan2(-f[0], -f[2])
    phi = np.arcsin(np.clip(M * f[1] / T, -1, 1))
    return T, phi, theta, saturated


def realised_accel(T, phi, theta):
    ax = -(T / M) * np.cos(phi) * np.sin(theta)
    ay = (T / M) * np.sin(phi)
    az = G - (T / M) * np.cos(phi) * np.cos(theta)
    return np.array([ax, ay, az])


def simulate(traj, kp=KP, kd=KD, t_end=T_SIM, dt=DT, saturate=True):
    n = int(round(t_end / dt)) + 1
    t = np.arange(n) * dt
    p_d, v_d, a_d = traj(t)
    
    # Feed-forward with 0.3s look-ahead
    _, _, a_ff = traj(t + FF_LEAD)

    p = np.zeros((3, n))
    p[2, 0] = -2.0  # Start at the Q2 hover altitude
    v = np.zeros((3, n))
    a = np.zeros((3, n))
    ang = np.zeros((2, n))
    Tt = np.zeros(n)
    sat = np.zeros(n, dtype=bool)

    for k in range(n):
        a_cmd = (
            a_ff[:, k]
            + kd * (v_d[:, k] - v[:, k])
            + kp * (p_d[:, k] - p[:, k])
        )
        T, phi, theta, s = accel_to_attitude_thrust(
            a_cmd, T_MAX if saturate else 1e9
        )
        a[:, k] = realised_accel(T, phi, theta)
        ang[:, k] = (phi, theta)
        Tt[k] = T
        sat[k] = s

        if k < n - 1:
            p[:, k + 1] = p[:, k] + v[:, k] * dt + 0.5 * a[:, k] * dt ** 2
            v[:, k + 1] = v[:, k] + a[:, k] * dt

    return dict(
        t=t, p=p, v=v, a=a, p_d=p_d, v_d=v_d, a_d=a_d,
        phi=ang[0], theta=ang[1], T=Tt, sat=sat, e=p_d - p
    )


# ----------------------------------------------------------------- plotting
COL = ["tab:blue", "tab:orange", "tab:green"]
ZOOM = 20.0


def two_col(fig_name, title, t, rows, ylabels, labels, zoom=ZOOM, desired=None):
    nr = len(rows)
    fig, ax = plt.subplots(nr, 2, figsize=(12, 2.6 * nr + 0.6), sharex="col")
    ax = np.atleast_2d(ax)
    zi = t <= zoom

    for r, (data, yl, lab) in enumerate(zip(rows, ylabels, labels)):
        data = np.atleast_2d(data)
        for j in range(data.shape[0]):
            ax[r, 0].plot(t, data[j], color=COL[j], lw=0.6, label=lab[j])
            ax[r, 1].plot(t[zi], data[j][zi], color=COL[j], lw=1.2, label=lab[j])

            if desired is not None and desired[r] is not None:
                d = np.atleast_2d(desired[r])
                ax[r, 0].plot(t, d[j], "k--", lw=0.4)
                ax[r, 1].plot(
                    t[zi], d[j][zi], "k--", lw=0.9,
                    label="desired" if j == 0 else None
                )

        ax[r, 0].set_ylabel(yl)
        ax[r, 0].grid(alpha=0.3)
        ax[r, 1].grid(alpha=0.3)
        ax[r, 1].legend(fontsize=7, ncol=4, loc="upper right")

    ax[-1, 0].set_xlabel("time [s]  (full run, 0-300 s)")
    ax[-1, 1].set_xlabel(f"time [s]  (zoom, 0-{zoom:.0f} s)")
    fig.suptitle(title, fontsize=11)
    fig.tight_layout()
    fig.savefig(fig_name, dpi=150)
    plt.close(fig)


def make_plots(tag, name, R):
    t = R["t"]

    two_col(
        f"fig_{tag}_accel.png",
        f"Trajectory {name}: acceleration",
        t,
        [R["a"][0], R["a"][1], R["a"][2]],
        [r"$a_x$ [m/s$^2$]", r"$a_y$ [m/s$^2$]", r"$a_z$ [m/s$^2$]"],
        [["$a_x$"], ["$a_y$"], ["$a_z$"]],
        desired=[R["a_d"][0], R["a_d"][1], R["a_d"][2]],
    )

    two_col(
        f"fig_{tag}_attitude_thrust.png",
        f"Trajectory {name}: desired roll, pitch and thrust",
        t,
        [np.degrees(R["phi"]), np.degrees(R["theta"]), R["T"]],
        [r"$\phi_d$ [deg]", r"$\theta_d$ [deg]", r"$T_d$ [N]"],
        [[r"$\phi_d$"], [r"$\theta_d$"], [r"$T_d$"]],
    )

    two_col(
        f"fig_{tag}_velocity.png",
        f"Trajectory {name}: velocity",
        t,
        [R["v"][0], R["v"][1], R["v"][2]],
        [r"$v_x$ [m/s]", r"$v_y$ [m/s]", r"$v_z$ [m/s]"],
        [["$v_x$"], ["$v_y$"], ["$v_z$"]],
        desired=[R["v_d"][0], R["v_d"][1], R["v_d"][2]],
    )

    two_col(
        f"fig_{tag}_position.png",
        f"Trajectory {name}: position",
        t,
        [R["p"][0], R["p"][1], R["p"][2]],
        [r"$x$ [m]", r"$y$ [m]", r"$z$ [m]"],
        [["$x$"], ["$y$"], ["$z$"]],
        desired=[R["p_d"][0], R["p_d"][1], R["p_d"][2]],
    )

    fig, ax = plt.subplots(1, 2, figsize=(12, 3.8))
    zi = t <= 10.0
    for j, lab in enumerate(["$e_x$", "$e_y$", "$e_z$"]):
        ax[0].plot(t[zi], R["e"][j][zi], color=COL[j], label=lab)
        ax[1].semilogy(
            t, np.maximum(np.abs(R["e"][j]), 1e-16),
            color=COL[j], lw=0.8, label="|" + lab.strip("$") + "|"
        )
    ax[0].set_xlabel("time [s] (zoom, 0-10 s)")
    ax[0].set_ylabel("position error [m]")
    ax[1].set_xlabel("time [s] (full run)")
    ax[1].set_ylabel("|error| [m] (log scale)")
    for a_ in ax:
        a_.grid(alpha=0.3)
        a_.legend()
    fig.suptitle(f"Trajectory {name}: position tracking error $e = r_d - r$")
    fig.tight_layout()
    fig.savefig(f"fig_{tag}_error.png", dpi=150)
    plt.close(fig)

    fig = plt.figure(figsize=(6, 5.5))
    ax3 = fig.add_subplot(111, projection="3d")
    ax3.plot(R["p_d"][0], R["p_d"][1], -R["p_d"][2], "k--", lw=0.8, label="desired")
    ax3.plot(R["p"][0], R["p"][1], -R["p"][2], "tab:red", lw=0.8, label="actual")
    ax3.set_xlabel("x [m]")
    ax3.set_ylabel("y [m]")
    ax3.set_zlabel("altitude -z [m]")
    ax3.legend()
    ax3.set_title(f"Trajectory {name}: 3-D path")
    fig.tight_layout()
    fig.savefig(f"fig_{tag}_path3d.png", dpi=150)
    plt.close(fig)


# ----------------------------------------------------------------- metrics
def metrics(R):
    t = R["t"]
    e = R["e"]
    en = np.linalg.norm(e, axis=0)
    late = t >= 20.0

    # Safely compute settling time below 1cm
    above_1cm = np.where(en > 0.01)[0]
    if len(above_1cm) == 0:
        t_settle = 0.0
    elif above_1cm[-1] >= len(t) - 1:
        t_settle = float('nan') # Never settles due to look-ahead steady-state error
    else:
        t_settle = float(t[above_1cm[-1] + 1])

    return dict(
        T_peak=float(R["T"].max()),
        T_min=float(R["T"].min()),
        T_peak_time=float(t[np.argmax(R["T"])]),
        T_steady_max=float(R["T"][late].max()),
        T_steady_min=float(R["T"][late].min()),
        phi_peak_deg=float(np.degrees(np.abs(R["phi"]).max())),
        theta_peak_deg=float(np.degrees(np.abs(R["theta"]).max())),
        phi_steady_peak_deg=float(np.degrees(np.abs(R["phi"][late]).max())),
        theta_steady_peak_deg=float(np.degrees(np.abs(R["theta"][late]).max())),
        e_peak_x=float(np.abs(e[0]).max()),
        e_peak_y=float(np.abs(e[1]).max()),
        e_peak_z=float(np.abs(e[2]).max()),
        e_norm_peak=float(en.max()),
        e_norm_t20=float(en[np.searchsorted(t, 20.0)]),
        e_norm_final=float(en[-1]),
        e_norm_rms_full=float(np.sqrt(np.mean(en ** 2))),
        e_norm_max_after_10s=float(en[t >= 10.0].max()),
        t_err_below_1cm=t_settle,
        saturation_samples=int(R["sat"].sum()),
        ax_peak=float(np.abs(R["a"][0]).max()),
        ay_peak=float(np.abs(R["a"][1]).max()),
        az_peak=float(np.abs(R["a"][2]).max()),
        vmax=[float(np.abs(R["v"][i]).max()) for i in range(3)],
        p_final=[float(x) for x in R["p"][:, -1]],
        pd_final=[float(x) for x in R["p_d"][:, -1]],
    )


if __name__ == "__main__":
    results = {
        "params": dict(
            m=M, g=G, T_max=T_MAX, dt=DT,
            wn=WN, zeta=ZETA, Kp=KP, Kd=KD, ff_lead=FF_LEAD
        )
    }

    for tag, name, tr in [("a", "(a)", traj_a), ("b", "(b)", traj_b)]:
        R = simulate(tr)
        make_plots(tag, name, R)
        results[tag] = metrics(R)

        np.savez_compressed(
            f"traj_{tag}_data.npz",
            **{k: v for k, v in R.items()}
        )

    with open("results_q1.json", "w") as f:
        json.dump(results, f, indent=2)

    print(json.dumps(results, indent=2))