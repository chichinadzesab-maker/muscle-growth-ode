import numpy as np

from analysis import (
    analytic_lipschitz_bound,
    linearization_study,
    convergence_study,
    invariance_report,
    observed_order,
    sampled_lipschitz,
)
from model import Params, equilibrium, jacobian, linear_system, rhs
from solvers import integrate_fixed, integrate_rk45, rk4_step

P = Params()
PROTEIN = 120.0
MEAN_WORKOUTS = 3.0 / 7.0


def test_equilibrium_is_fixed_point():
    steady = equilibrium(PROTEIN, MEAN_WORKOUTS, P)
    assert np.allclose(rhs(steady, MEAN_WORKOUTS, PROTEIN, P), 0.0, atol=1e-12)


def test_jacobian_matches_finite_differences():
    y = np.array([40.0, 0.5, 1.2, 33.0])
    u = 0.4
    numerical = np.zeros((4, 4))
    h = 1e-6
    for j in range(4):
        shift = np.zeros(4)
        shift[j] = h
        numerical[:, j] = (rhs(y + shift, u, PROTEIN, P) - rhs(y - shift, u, PROTEIN, P)) / (2 * h)
    assert np.allclose(jacobian(y, P), numerical, atol=1e-6)


def test_linear_matrix_is_stable_and_triangular():
    A, _ = linear_system(PROTEIN, MEAN_WORKOUTS, P)
    assert np.allclose(np.triu(A, 1), 0.0)
    assert np.all(np.linalg.eigvals(A).real < 0.0)
    assert np.allclose(np.sort(np.linalg.eigvals(A).real), np.sort(np.diag(A)))


def test_solution_stays_in_invariant_box():
    for protein, sessions in ((40, 7), (120, 3), (250, 0), (20, 5)):
        assert invariance_report(protein, sessions, P)["inside_box"]


def test_lipschitz_bound_covers_samples():
    assert sampled_lipschitz(PROTEIN, P, samples=3000) <= analytic_lipschitz_bound(PROTEIN, P)


def test_orders_of_convergence():
    h, errors = convergence_study(PROTEIN, 3, P, days=14)
    assert 0.9 < observed_order(h, errors["euler"]) < 1.2
    assert 3.6 < observed_order(h, errors["rk4"]) < 4.4


def test_linearization_error_is_small_for_small_disturbances_and_grows():
    errors = [r[5] for r in linearization_study(PROTEIN, MEAN_WORKOUTS, P)]
    assert errors[0] < 0.06
    assert errors == sorted(errors)


def test_rk4_and_rk45_agree():
    from model import initial_state, workout_schedule

    schedule = workout_schedule(3)
    y0 = initial_state(PROTEIN, P)
    _, fixed = integrate_fixed(rk4_step, y0, PROTEIN, schedule, 28, 16, P)
    _, adaptive = integrate_rk45(y0, PROTEIN, schedule, 28, 16, P, rtol=1e-10, atol=1e-12)
    assert np.max(np.abs(fixed - adaptive)) < 1e-6


def test_exact_tiredness_formula_matches_ode():
    from data_fit import tiredness_path

    load = np.array([0.0, 1.0, 0.0, 1.0, 1.0, 0.0, 0.0, 0.5])
    exact = tiredness_path(load, P.k_t)
    y = 0.0
    for day, u in enumerate(load):
        assert abs(exact[day] - y) < 1e-9
        solution = integrate_rk45(
            np.array([0.0, 0.0, y, P.m0]), 0.0, lambda d, value=u: value, 1, 1, P, rtol=1e-12, atol=1e-14
        )[1][-1]
        y = solution[2]


if __name__ == "__main__":
    tests = [value for name, value in sorted(globals().items()) if name.startswith("test_")]
    for test in tests:
        test()
        print("passed:", test.__name__)
    print(len(tests), "tests passed")
