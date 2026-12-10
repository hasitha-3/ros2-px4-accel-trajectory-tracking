#!/usr/bin/env python3
"""Plots + metrics from the CSV written by accel_tracker (same set as Q1).

usage:  ros2 run uav_accel_tracking plot_results /tmp/log_a.csv ros_a
writes: <prefix>_accel.png, _attitude_thrust.png, _velocity.png, _position.png,
        _error.png, _path3d.png, <prefix>_summary.txt
Only the TRACK phase (phase == 2) is plotted; time axis = simulation seconds since tracking started.
"""
import json
import sys

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

COL = ['tab:blue', 'tab:orange', 'tab:green']
ZOOM = 20.0
T_LIMIT = 40.0


def smooth(x, w):
    w = max(int(w), 1)
    return np.convolve(x, np.ones(w) / w, mode='same')


def grid3(name, title, t, rows, ylabels, unit_note=''):
    """rows: list of (label, data, style) per subplot-row: list of curves."""
    nr = len(rows)
    fig, ax = plt.subplots(nr, 2, figsize=(12, 2.7 * nr + 0.6), sharex='col')
    ax = np.atleast_2d(ax)
    zi = t <= ZOOM
    for r, curves in enumerate(rows):
        for c, (lab, y, kw) in enumerate(curves):
            ax[r, 0].plot(t, y, label=lab, **kw)
            ax[r, 1].plot(t[zi], y[zi], label=lab, **kw)
        ax[r, 0].set_ylabel(ylabels[r]); ax[r, 0].grid(alpha=0.3); ax[r, 1].grid(alpha=0.3)
        ax[r, 1].legend(fontsize=7, loc='upper right')
    ax[-1, 0].set_xlabel('sim time since tracking start [s] (full run)')
    ax[-1, 1].set_xlabel(f'sim time [s] (zoom 0-{ZOOM:.0f} s)')
    fig.suptitle(title); fig.tight_layout(); fig.savefig(name, dpi=150); plt.close(fig)


def estimate_lag(t, a_cmd, a_meas, maxlag=2.0, step=0.02):
    tu = np.arange(t[0], t[-1], step)
    best = (-2, 0.0)
    for ax_i in range(2):                                   # x and y
        c = np.interp(tu, t, a_cmd[ax_i]); m = np.interp(tu, t, a_meas[ax_i])
        for L in range(0, int(maxlag / step)):
            n = len(tu) - L
            if n < 100:
                break
            r = np.corrcoef(c[:n], m[L:L + n])[0, 1]
            if r > best[0]:
                best = (r, L * step)
    return best[1], best[0]


def plot(csv_path, prefix='ros'):
    d = np.genfromtxt(csv_path, delimiter=',', names=True)
    d = d[d['phase'] == 2]
    if len(d) < 10:
        print('no TRACK samples in', csv_path); return
    t = d['t']
    g3 = lambda *k: np.vstack([d[x] for x in k])
    p, pd = g3('x', 'y', 'z'), g3('pdx', 'pdy', 'pdz')
    v, vd = g3('vx', 'vy', 'vz'), g3('vdx', 'vdy', 'vdz')
    a_px4, a_ref = g3('ax', 'ay', 'az'), g3('adx', 'ady', 'adz')
    a_sent, a_raw = g3('acx', 'acy', 'acz'), g3('arx', 'ary', 'arz')
    e = pd - p
    dtm = np.median(np.diff(t))
    # measured acceleration: PX4 estimate if populated, else numerical derivative of velocity
    a_der = np.vstack([np.gradient(smooth(v[i], 0.3 / dtm), t) for i in range(3)])
    a_meas = a_px4 if np.nanmax(np.abs(a_px4)) > 1e-6 else a_der
    src = 'PX4 estimate' if a_meas is a_px4 else 'dv/dt of logged velocity'

    names = ['x', 'y', 'z']
    grid3(f'{prefix}_accel.png', 'Acceleration: commanded (sent), measured, reference', t,
          [[('commanded (sent to PX4)', a_sent[i], dict(color=COL[0], lw=0.8)),
            (f'measured ({src})', a_meas[i], dict(color=COL[1], lw=0.8)),
            ('reference $\\ddot r_d$', a_ref[i], dict(color='k', ls='--', lw=0.8))] for i in range(3)],
          [f'$a_{n}$ [m/s$^2$]' for n in names])
    # attitude and thrust
    Tcurves = [('$T_d$ (sent)', d['T_d'], dict(color=COL[2], lw=0.8)),
               ('$T$ demanded (before limit)', d['T_raw'], dict(color='gray', lw=0.6, ls=':')),
               ('40 N limit', np.full_like(t, T_LIMIT), dict(color='r', ls='--', lw=0.8))]
    grid3(f'{prefix}_attitude_thrust.png', 'Desired roll / pitch / thrust (actual roll, pitch from PX4)', t,
          [[('$\\phi_d$', np.degrees(d['phi_d']), dict(color=COL[0], lw=0.8)),
            ('roll (PX4)', np.degrees(d['roll']), dict(color='k', ls='--', lw=0.6))],
           [('$\\theta_d$', np.degrees(d['theta_d']), dict(color=COL[1], lw=0.8)),
            ('pitch (PX4)', np.degrees(d['pitch']), dict(color='k', ls='--', lw=0.6))],
           Tcurves],
          ['roll [deg]', 'pitch [deg]', 'thrust [N]'])
    grid3(f'{prefix}_velocity.png', 'Velocity (actual vs reference)', t,
          [[('actual', v[i], dict(color=COL[i], lw=0.8)),
            ('reference', vd[i], dict(color='k', ls='--', lw=0.8))] for i in range(3)],
          [f'$v_{n}$ [m/s]' for n in names])
    grid3(f'{prefix}_position.png', 'Position (actual vs reference)', t,
          [[('actual', p[i], dict(color=COL[i], lw=0.8)),
            ('reference', pd[i], dict(color='k', ls='--', lw=0.8))] for i in range(3)],
          [f'${n}$ [m]' for n in names])
    # error
    fig, ax = plt.subplots(1, 2, figsize=(12, 3.8))
    zi = t <= 30.0
    for j, n in enumerate(names):
        ax[0].plot(t[zi], e[j][zi], color=COL[j], label=f'$e_{n}$')
        ax[1].semilogy(t, np.maximum(np.abs(e[j]), 1e-6), color=COL[j], lw=0.7, label=f'|e_{n}|')
    ax[0].set_xlabel('sim time [s] (zoom 0-30 s)'); ax[0].set_ylabel('position error [m]')
    ax[1].set_xlabel('sim time [s] (full run)'); ax[1].set_ylabel('|error| [m] (log)')
    for a_ in ax:
        a_.grid(alpha=0.3); a_.legend()
    fig.suptitle('Position tracking error $e=r_d-r$'); fig.tight_layout()
    fig.savefig(f'{prefix}_error.png', dpi=150); plt.close(fig)
    # 3-D
    fig = plt.figure(figsize=(6, 5.5)); a3 = fig.add_subplot(111, projection='3d')
    a3.plot(pd[0], pd[1], -pd[2], 'k--', lw=0.7, label='reference')
    a3.plot(p[0], p[1], -p[2], 'tab:red', lw=0.7, label='actual')
    a3.set_xlabel('x [m]'); a3.set_ylabel('y [m]'); a3.set_zlabel('altitude -z [m]'); a3.legend()
    fig.tight_layout(); fig.savefig(f'{prefix}_path3d.png', dpi=150); plt.close(fig)

    # ---- summary
    en = np.linalg.norm(e, axis=0); late = t >= 30.0
    lag, corr = estimate_lag(t, a_sent, a_meas)
    mean_vz = float(np.mean(v[2][late])); ref_vz = float(np.mean(vd[2][late]))
    tilt = np.degrees(np.hypot(d['phi_d'], d['theta_d']))
    out = dict(
        samples=int(len(t)), sim_duration_s=float(t[-1]),
        sample_rate_sim_hz=float(1.0 / dtm),
        peak_error_m=float(en.max()), rms_error_after_30s_m=float(np.sqrt(np.mean(en[late] ** 2))),
        max_error_after_30s_m=float(en[late].max()),
        rms_axis_after_30s_m=[float(np.sqrt(np.mean(e[i][late] ** 2))) for i in range(3)],
        peak_T_sent_N=float(d['T_d'].max()), peak_T_demanded_N=float(d['T_raw'].max()),
        samples_limited_by_40N=int(d['sat'].sum()),
        peak_tilt_cmd_deg=float(tilt.max()),
        mean_vz_actual=mean_vz, mean_vz_reference=ref_vz,
        estimated_accel_response_lag_s=lag, lag_correlation=float(corr),
        measured_accel_source=src)
    txt = json.dumps(out, indent=2)
    open(f'{prefix}_summary.txt', 'w').write(txt)
    print(txt)
    if abs(mean_vz - ref_vz) > 0.1 * abs(ref_vz):
        print('WARNING: mean vz differs from the reference climb rate by >10% - time base problem!')


def main(args=None):
    if len(sys.argv) < 2:
        print('usage: plot_results <csv_path> [prefix]'); sys.exit(1)
    plot(sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else 'ros')


if __name__ == '__main__':
    main()