from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from analysis import (
    analytic_lipschitz_bound,
    convergence_study,
    euler_stability_demo,
    invariance_report,
    linearization_study,
    observed_order,
    sampled_lipschitz,
    sweep,
)
from model import (
    Params,
    equilibrium,
    initial_state,
    linear_system,
    performance_change,
    relaxation_rate,
    workout_schedule,
)
from solvers import integrate_fixed, rk4_step

FIGURES = Path(__file__).parent / "figures"
PROTEIN = 120.0
SESSIONS = 3


def figure_time_series(p):
    schedule = workout_schedule(SESSIONS)
    t, Y = integrate_fixed(rk4_step, initial_state(PROTEIN, p), PROTEIN, schedule, 84, 8, p)
    weeks = t / 7.0
    muscle_change = 100.0 * (Y[:, 3] / p.m0 - 1.0)
    performance = performance_change(Y[:, 3], Y[:, 2], p)

    fig, axes = plt.subplots(3, 1, figsize=(8, 9), sharex=True)
    axes[0].plot(weeks, Y[:, 0], color="#1baf7a")
    axes[0].set_ylim(0, 1.3 * Y[:, 0].max())
    axes[0].set_ylabel("recent protein (g)")
    axes[1].plot(weeks, Y[:, 1], color="#6250d6", label="recent workouts")
    axes[1].plot(weeks, Y[:, 2], color="#e34948", linestyle="--", label="tiredness")
    axes[1].set_ylabel("units")
    axes[1].legend(frameon=False)
    axes[2].plot(weeks, muscle_change, color="#2a78d6", linewidth=2.5, label="muscle mass")
    axes[2].plot(weeks, performance, color="#eb6834", linestyle="--", label="performance")
    axes[2].set_ylabel("change since week 0 (%)")
    axes[2].set_xlabel("weeks")
    axes[2].legend(frameon=False)
    fig.suptitle(f"{PROTEIN:.0f} g protein per day, {SESSIONS} workouts per week")
    fig.tight_layout()
    fig.savefig(FIGURES / "fig1_time_series.png", dpi=150)
    plt.close(fig)


def figure_sessions_sweep(p, proteins, gains):
    fig, ax = plt.subplots(figsize=(8, 5))
    for r in (40, 80, 120, 200):
        index = list(proteins).index(r)
        ax.plot(range(8), gains[index], marker="o", label=f"{r} g protein")
    ax.set_xlabel("workouts per week")
    ax.set_ylabel("muscle change after 12 weeks (%)")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(FIGURES / "fig2_sessions_sweep.png", dpi=150)
    plt.close(fig)


def figure_heatmap(proteins, gains):
    fig, ax = plt.subplots(figsize=(8, 6))
    image = ax.imshow(
        gains,
        origin="lower",
        aspect="auto",
        extent=[-0.5, 7.5, proteins[0] - 5, proteins[-1] + 5],
        cmap="viridis",
    )
    best = gains.argmax(axis=1)
    ax.plot(best, proteins, color="white", linestyle="--", linewidth=1.5, label="best workouts")
    ax.set_xlabel("workouts per week")
    ax.set_ylabel("protein per day (g)")
    ax.legend(frameon=False, labelcolor="white")
    fig.colorbar(image, label="muscle change after 12 weeks (%)")
    fig.tight_layout()
    fig.savefig(FIGURES / "fig3_heatmap.png", dpi=150)
    plt.close(fig)


def figure_convergence(p):
    h, errors = convergence_study(PROTEIN, SESSIONS, p)
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.loglog(h, errors["euler"], marker="o", label="Euler")
    ax.loglog(h, errors["rk4"], marker="s", label="RK4")
    ax.loglog(h, errors["euler"][0] * (h / h[0]), color="gray", linestyle=":", label="slope 1")
    ax.loglog(h, errors["rk4"][0] * (h / h[0]) ** 4, color="gray", linestyle="--", label="slope 4")
    ax.set_xlabel("step size h (days)")
    ax.set_ylabel("error at day 28")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(FIGURES / "fig4_convergence.png", dpi=150)
    plt.close(fig)
    return observed_order(h, errors["euler"]), observed_order(h, errors["rk4"])


def figure_linearization(p):
    results = linearization_study(PROTEIN, SESSIONS / 7.0, p)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    for ax, index in zip(axes, (0, 3)):
        factor, t, nonlinear, linear, steady, error = results[index]
        ax.plot(t, nonlinear[:, 3] - steady[3], color="#2a78d6", linewidth=2.5, label="nonlinear")
        ax.plot(t, linear[:, 3] - steady[3], color="#eb6834", linestyle="--", label="linearized")
        ax.set_title(
            f"P, W, T start {(factor - 1) * 100:.0f}% above steady state\n"
            f"linear model off by {error * 100:.0f}% of the response"
        )
        ax.set_xlabel("days")
        ax.set_ylabel("muscle minus steady state (kg)")
        ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(FIGURES / "fig5_linearization.png", dpi=150)
    plt.close(fig)
    return [(r[0], r[5]) for r in results]


def figure_stability(p):
    steps = [0.25, 0.5, 0.9, 1.0, 1.1, 1.5]
    values = euler_stability_demo(p.k_p, steps)
    h = np.linspace(0.0, 1.6, 300)
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.plot(h, np.abs(1.0 - h * p.k_p), color="#2a78d6", label="|1 - h k|")
    ax.scatter(steps, [abs(1.0 - s * p.k_p) for s in steps], color="#e34948", zorder=3, label="steps tested")
    ax.axhline(1.0, color="gray", linestyle=":")
    ax.axvline(2.0 / p.k_p, color="gray", linestyle=":")
    ax.set_xlabel("Euler step size h (days)")
    ax.set_ylabel("growth factor per step (above 1 means blow-up)")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(FIGURES / "fig6_euler_stability.png", dpi=150)
    plt.close(fig)
    return values


def main():
    FIGURES.mkdir(exist_ok=True)
    p = Params()

    print("EQUILIBRIUM")
    mean_workouts = SESSIONS / 7.0
    A, steady = linear_system(PROTEIN, mean_workouts, p)
    print("steady state (P, W, T, M):", np.round(steady, 3))
    print("linear matrix A:")
    print(np.round(A, 5))
    eigenvalues = np.linalg.eigvals(A)
    print("eigenvalues:", np.round(np.sort(eigenvalues.real), 5))
    print("relaxation rate of muscle:", round(relaxation_rate(PROTEIN, mean_workouts, p), 5), "per day")
    print("stiffness ratio:", round(eigenvalues.real.min() / eigenvalues.real.max(), 1))

    print("\nINVARIANCE (solution stays in the box)")
    for protein, sessions in ((120, 3), (40, 7), (250, 0)):
        print(protein, "g,", sessions, "per week:", invariance_report(protein, sessions, p))

    print("\nLIPSCHITZ CONSTANT ON THE BOX")
    print("sampled maximum of the Jacobian norm:", round(sampled_lipschitz(PROTEIN, p), 4))
    print("analytic upper bound:", round(analytic_lipschitz_bound(PROTEIN, p), 4))

    print("\nNUMERICAL ORDER")
    euler_order, rk4_order = figure_convergence(p)
    print("Euler observed order:", round(euler_order, 2))
    print("RK4 observed order:", round(rk4_order, 2))

    print("\nEULER STABILITY, y' = -k y with k =", p.k_p)
    for h, value in figure_stability(p).items():
        print("h =", h, "size after 20 days:", f"{value:.3e}")

    print("\nLINEARIZATION ERROR (protein, workouts, tiredness disturbed, error as share of the muscle response)")
    for factor, error in figure_linearization(p):
        print(f"start {(factor - 1) * 100:.0f}% above steady state: linear model off by {error * 100:.1f}% of the response")

    print("\nSWEEP")
    proteins = np.arange(20, 251, 10)
    gains = sweep(proteins, p)
    figure_time_series(p)
    figure_sessions_sweep(p, proteins, gains)
    figure_heatmap(proteins, gains)
    for r in (40, 80, 120, 200, 250):
        row = gains[list(proteins).index(r)]
        print(r, "g: gains", np.round(row, 1), "best workouts per week:", int(row.argmax()))


if __name__ == "__main__":
    main()
