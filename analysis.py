import numpy as np
from scipy.linalg import expm

from model import (
    equilibrium,
    initial_state,
    jacobian,
    linear_system,
    workout_schedule,
)
from solvers import euler_step, integrate_fixed, integrate_rk45, rk4_step


def invariance_report(protein, sessions, p, days=84):
    schedule = workout_schedule(sessions)
    _, Y = integrate_fixed(rk4_step, initial_state(protein, p), protein, schedule, days, 16, p)
    return {
        "min_recent_protein": float(Y[:, 0].min()),
        "min_recent_workouts": float(Y[:, 1].min()),
        "min_tiredness": float(Y[:, 2].min()),
        "min_muscle": float(Y[:, 3].min()),
        "max_muscle": float(Y[:, 3].max()),
        "inside_box": bool(
            Y[:, :3].min() >= -1e-12 and Y[:, 3].min() >= 0.0 and Y[:, 3].max() <= p.m_max
        ),
    }


def box_bounds(protein, p):
    return np.array([protein / p.k_p, 1.0 / p.k_w, p.c / p.k_t, p.m_max])


def sampled_lipschitz(protein, p, samples=20000, seed=0):
    rng = np.random.default_rng(seed)
    upper = box_bounds(protein, p)
    worst = 0.0
    for _ in range(samples):
        y = rng.uniform(0.0, 1.0, size=4) * upper
        worst = max(worst, np.linalg.norm(jacobian(y, p), 2))
    return worst


def analytic_lipschitz_bound(protein, p):
    w_max = 1.0 / p.k_w
    boost_max = 1.0 + p.beta * w_max
    entries = [
        p.k_p,
        p.k_w,
        p.k_t,
        p.a * boost_max / p.K,
        p.a * p.beta,
        p.a * boost_max * 0.65 * np.sqrt(p.eta),
        p.a * boost_max / p.m_max + p.b,
    ]
    return float(np.sqrt(np.sum(np.square(entries))))


def convergence_study(protein, sessions, p, days=28, steps_list=(1, 2, 4, 8, 16, 32, 64, 128)):
    schedule = workout_schedule(sessions)
    y0 = initial_state(protein, p)
    _, reference_path = integrate_rk45(y0, protein, schedule, days, 1, p, rtol=1e-12, atol=1e-14)
    reference = reference_path[-1]
    errors = {}
    for name, step in (("euler", euler_step), ("rk4", rk4_step)):
        values = []
        for steps_per_day in steps_list:
            _, Y = integrate_fixed(step, y0, protein, schedule, days, steps_per_day, p)
            values.append(np.max(np.abs(Y[-1] - reference)))
        errors[name] = np.array(values)
    return 1.0 / np.array(steps_list, dtype=float), errors


def observed_order(h, error, floor=1e-11):
    keep = error > floor
    return float(np.polyfit(np.log(h[keep]), np.log(error[keep]), 1)[0])


def euler_stability_demo(k, step_sizes, days=20):
    result = {}
    for h in step_sizes:
        n = int(round(days / h))
        value = 1.0
        for _ in range(n):
            value *= 1.0 - h * k
        result[h] = abs(value)
    return result


def linearization_study(protein, mean_workouts, p, factors=(1.1, 1.5, 2.0, 3.0), days=60):
    A, steady = linear_system(protein, mean_workouts, p)
    schedule = lambda day: mean_workouts
    results = []
    for factor in factors:
        y0 = steady.copy()
        y0[:3] *= factor
        t, nonlinear = integrate_rk45(y0, protein, schedule, days, 4, p)
        linear = np.array([steady + expm(A * time) @ (y0 - steady) for time in t])
        movement = np.max(np.abs(nonlinear[:, 3] - steady[3]))
        error = np.max(np.abs(nonlinear[:, 3] - linear[:, 3])) / movement
        results.append((factor, t, nonlinear, linear, steady, float(error)))
    return results


def muscle_gain_percent(protein, sessions, p, days=84, steps_per_day=4):
    _, Y = integrate_fixed(
        rk4_step,
        initial_state(protein, p),
        protein,
        workout_schedule(sessions),
        days,
        steps_per_day,
        p,
    )
    return 100.0 * (Y[-1, 3] / p.m0 - 1.0)


def sweep(proteins, p, days=84):
    return np.array(
        [[muscle_gain_percent(r, s, p, days) for s in range(8)] for r in proteins]
    )


def equilibrium_table(proteins, sessions_list, p):
    rows = []
    for r in proteins:
        for s in sessions_list:
            rows.append((r, s, equilibrium(r, s / 7.0, p)))
    return rows
