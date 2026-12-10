from dataclasses import dataclass

import numpy as np

STATE_NAMES = ("recent protein", "recent workouts", "tiredness", "muscle mass")


@dataclass(frozen=True)
class Params:
    k_p: float = 2.0
    k_w: float = 0.7
    k_t: float = 0.25
    c: float = 1.0
    K: float = 8.0
    a: float = 1.044
    b: float = 0.01
    m_max: float = 45.0
    beta: float = 0.6
    eta: float = 0.05
    m0: float = 30.0
    rho: float = 1.5


WEEK_PATTERNS = {
    0: (0, 0, 0, 0, 0, 0, 0),
    1: (1, 0, 0, 0, 0, 0, 0),
    2: (1, 0, 0, 1, 0, 0, 0),
    3: (1, 0, 1, 0, 1, 0, 0),
    4: (1, 1, 0, 1, 1, 0, 0),
    5: (1, 1, 1, 0, 1, 1, 0),
    6: (1, 1, 1, 1, 1, 1, 0),
    7: (1, 1, 1, 1, 1, 1, 1),
}


def workout_schedule(sessions_per_week, intensity=1.0):
    pattern = WEEK_PATTERNS[sessions_per_week]

    def u(day):
        return intensity * pattern[day % 7]

    return u


def initial_state(protein, p):
    return np.array([protein / p.k_p, 0.0, 0.0, p.m0])


def growth_rate(P, W, T, M, p):
    saturation = P / (p.K + P)
    training_gain = (1.0 + p.beta * W) / (1.0 + p.eta * T**2)
    room_to_grow = 1.0 - M / p.m_max
    return p.a * saturation * training_gain * room_to_grow


def rhs(y, u, protein, p):
    P, W, T, M = y
    return np.array(
        [
            protein - p.k_p * P,
            u - p.k_w * W,
            p.c * u - p.k_t * T,
            growth_rate(P, W, T, M, p) - p.b * M,
        ]
    )


def jacobian(y, p):
    P, W, T, M = y
    saturation = P / (p.K + P)
    saturation_slope = p.K / (p.K + P) ** 2
    boost = 1.0 + p.beta * W
    fatigue_factor = 1.0 + p.eta * T**2
    room = 1.0 - M / p.m_max
    d_protein = p.a * saturation_slope * boost / fatigue_factor * room
    d_workouts = p.a * saturation * p.beta / fatigue_factor * room
    d_tiredness = -p.a * saturation * boost * 2.0 * p.eta * T / fatigue_factor**2 * room
    d_muscle = -p.a * saturation * boost / fatigue_factor / p.m_max - p.b
    return np.array(
        [
            [-p.k_p, 0.0, 0.0, 0.0],
            [0.0, -p.k_w, 0.0, 0.0],
            [0.0, 0.0, -p.k_t, 0.0],
            [d_protein, d_workouts, d_tiredness, d_muscle],
        ]
    )


def equilibrium(protein, mean_workouts, p):
    P = protein / p.k_p
    W = mean_workouts / p.k_w
    T = p.c * mean_workouts / p.k_t
    phi = (P / (p.K + P)) * (1.0 + p.beta * W) / (1.0 + p.eta * T**2)
    M = p.a * phi / (p.b + p.a * phi / p.m_max)
    return np.array([P, W, T, M])


def linear_system(protein, mean_workouts, p):
    steady = equilibrium(protein, mean_workouts, p)
    return jacobian(steady, p), steady


def relaxation_rate(protein, mean_workouts, p):
    A, _ = linear_system(protein, mean_workouts, p)
    return -A[3, 3]


def performance_change(M, T, p):
    return 100.0 * (M / p.m0 - 1.0) - p.rho * T
