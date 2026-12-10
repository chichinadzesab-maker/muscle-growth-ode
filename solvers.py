import numpy as np
from scipy.integrate import solve_ivp

from model import rhs


def euler_step(y, u, protein, p, h):
    return y + h * rhs(y, u, protein, p)


def rk4_step(y, u, protein, p, h):
    k1 = rhs(y, u, protein, p)
    k2 = rhs(y + 0.5 * h * k1, u, protein, p)
    k3 = rhs(y + 0.5 * h * k2, u, protein, p)
    k4 = rhs(y + h * k3, u, protein, p)
    return y + h / 6.0 * (k1 + 2.0 * k2 + 2.0 * k3 + k4)


def integrate_fixed(step, y0, protein, schedule, days, steps_per_day, p):
    h = 1.0 / steps_per_day
    n = days * steps_per_day
    t = np.arange(n + 1) * h
    Y = np.empty((n + 1, 4))
    Y[0] = y0
    for i in range(n):
        day = i // steps_per_day
        Y[i + 1] = step(Y[i], schedule(day), protein, p, h)
    return t, Y


def integrate_rk45(y0, protein, schedule, days, steps_per_day, p, rtol=1e-8, atol=1e-10):
    n = days * steps_per_day
    t = np.arange(n + 1) / steps_per_day
    Y = np.empty((n + 1, 4))
    Y[0] = y0
    y = np.array(y0, dtype=float)
    for day in range(days):
        u = schedule(day)
        grid = np.linspace(day, day + 1, steps_per_day + 1)
        solution = solve_ivp(
            lambda s, state: rhs(state, u, protein, p),
            (day, day + 1),
            y,
            method="RK45",
            t_eval=grid,
            rtol=rtol,
            atol=atol,
        )
        Y[day * steps_per_day + 1 : (day + 1) * steps_per_day + 1] = solution.y.T[1:]
        y = solution.y[:, -1]
    return t, Y
