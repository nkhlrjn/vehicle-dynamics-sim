"""Vehicle longitudinal dynamics simulator (simple EV model).

Model: m_eff * dv/dt = F_traction - F_drag - F_rolling - F_grade
Run:   python vehicle_dynamics.py
"""
import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import solve_ivp

# ---- Vehicle parameters (edit these to match a real car) ----
P = dict(
    mass=1800.0,        # kg, including driver
    cd=0.28,            # drag coefficient
    area=2.3,           # frontal area, m^2
    crr=0.010,          # rolling resistance coefficient
    rho=1.2,            # air density, kg/m^3
    r_wheel=0.33,       # wheel radius, m
    gear=9.0,           # total gear ratio (motor to wheel)
    eta=0.92,           # drivetrain efficiency
    t_max=300.0,        # max motor torque, N*m
    p_max=150e3,        # max motor power, W
    rot_factor=0.04,    # extra effective mass from rotating parts
    slope_deg=0.0,      # road slope, degrees
)
G = 9.81


def traction_force(v, p):
    """Motor force at the wheels: torque-limited at low speed, power-limited at high speed."""
    f_torque = p["t_max"] * p["gear"] * p["eta"] / p["r_wheel"]
    f_power = p["p_max"] * p["eta"] / max(v, 0.1)
    return min(f_torque, f_power)


def resistance_force(v, p):
    theta = np.radians(p["slope_deg"])
    drag = 0.5 * p["rho"] * p["cd"] * p["area"] * v**2
    rolling = p["crr"] * p["mass"] * G * np.cos(theta)
    grade = p["mass"] * G * np.sin(theta)
    return drag + rolling + grade


def ode(t, y, p):
    x, v = y
    m_eff = p["mass"] * (1 + p["rot_factor"])
    a = (traction_force(v, p) - resistance_force(v, p)) / m_eff
    return [v, a]


def simulate(p, t_end=40.0):
    target = 100 / 3.6  # 100 km/h in m/s

    def reach_100(t, y, p):
        return y[1] - target
    reach_100.terminal = False

    return solve_ivp(ode, (0, t_end), [0.0, 0.0], args=(p,),
                     events=reach_100, max_step=0.05, dense_output=True)


def top_speed(p):
    """Speed where traction force equals resistance (acceleration = 0)."""
    v = np.linspace(1, 100, 5000)
    net = np.array([traction_force(vi, p) - resistance_force(vi, p) for vi in v])
    return v[np.where(net < 0)[0][0]] if (net < 0).any() else v[-1]


if __name__ == "__main__":
    sol = simulate(P)
    t, x, v = sol.t, sol.y[0], sol.y[1]
    t_100 = sol.t_events[0][0] if len(sol.t_events[0]) else float("nan")
    print(f"0-100 km/h: {t_100:.2f} s")
    print(f"Top speed:  {top_speed(P) * 3.6:.0f} km/h")

    f_trac = np.array([traction_force(vi, P) for vi in v])
    f_res = np.array([resistance_force(vi, P) for vi in v])

    fig, ax = plt.subplots(1, 3, figsize=(14, 4))
    ax[0].plot(t, v * 3.6)
    ax[0].axhline(100, ls="--", c="gray")
    ax[0].set(xlabel="Time (s)", ylabel="Speed (km/h)", title="Acceleration")
    ax[1].plot(v * 3.6, f_trac, label="Traction")
    ax[1].plot(v * 3.6, f_res, label="Resistance")
    ax[1].set(xlabel="Speed (km/h)", ylabel="Force (N)", title="Force balance")
    ax[1].legend()
    ax[2].plot(v * 3.6, f_trac * v / 1000)
    ax[2].set(xlabel="Speed (km/h)", ylabel="Wheel power (kW)", title="Power")
    for a in ax:
        a.grid(True)
    plt.tight_layout()
    plt.savefig("vehicle_dynamics.png", dpi=150)
    plt.show()
