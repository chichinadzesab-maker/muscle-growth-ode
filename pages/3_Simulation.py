import matplotlib.pyplot as plt
import numpy as np
import streamlit as st

from analysis import muscle_gain_percent
from appcommon import sidebar_parameters
from model import initial_state, performance_change, workout_schedule
from solvers import euler_step, integrate_fixed, integrate_rk45, rk4_step

st.set_page_config(page_title="Simulation", layout="wide")
p = sidebar_parameters()

SOLVERS = {"RK4": rk4_step, "Euler": euler_step}
SOLVER_NAMES = ["RK4", "Euler", "RK45 (adaptive, SciPy)"]


def solve(name, protein, sessions, intensity, days, steps_per_day):
    schedule = workout_schedule(sessions, intensity)
    y0 = initial_state(protein, p)
    if name == "RK45 (adaptive, SciPy)":
        return integrate_rk45(y0, protein, schedule, days, steps_per_day, p)
    return integrate_fixed(SOLVERS[name], y0, protein, schedule, days, steps_per_day, p)


@st.cache_data(show_spinner=False)
def gains_by_sessions(protein, params, days):
    return [muscle_gain_percent(protein, s, params, days, 4) for s in range(8)]


@st.cache_data(show_spinner=False)
def heatmap_data(proteins, params, days):
    return np.array(
        [[muscle_gain_percent(r, s, params, days, 2) for s in range(8)] for r in proteins]
    )


st.title("Simulation")
st.write(
    "Choose what you eat and how you train, and watch the four quantities over time. "
    "Turn on a second scenario to compare."
)

left, right = st.columns([1, 3])
with left:
    st.subheader("Scenario A")
    protein_a = st.slider("Protein per day (g)", 20, 300, 120, 10, key="sa_protein")
    sessions_a = st.slider("Workouts per week", 0, 7, 3, key="sa_sessions")
    compare = st.checkbox("Compare with scenario B")
    if compare:
        st.subheader("Scenario B")
        protein_b = st.slider("Protein per day (g)", 20, 300, 60, 10, key="sb_protein")
        sessions_b = st.slider("Workouts per week", 0, 7, 3, key="sb_sessions")
    st.subheader("Numerics")
    weeks = st.slider("Weeks", 2, 52, 12)
    intensity = st.slider("Workout intensity", 0.25, 1.5, 1.0, 0.25)
    solver = st.selectbox("Method", SOLVER_NAMES)
    steps_per_day = st.select_slider("Steps per day", options=[1, 2, 4, 8, 16, 32], value=8)

days = weeks * 7
scenarios = [("A", float(protein_a), sessions_a, "#2a78d6", "-")]
if compare:
    scenarios.append(("B", float(protein_b), sessions_b, "#eb6834", "--"))

runs = []
for label, protein, sessions, color, style in scenarios:
    t, Y = solve(solver, protein, sessions, intensity, days, steps_per_day)
    runs.append((label, protein, sessions, color, style, t / 7.0, Y))

with right:
    figure, axes = plt.subplots(2, 2, figsize=(11, 7), sharex=True)
    for label, protein, sessions, color, style, weeks_axis, Y in runs:
        text = f"{label}: {protein:.0f} g, {sessions} per week"
        axes[0, 0].plot(weeks_axis, Y[:, 0], color=color, linestyle=style, label=text)
        axes[0, 1].plot(weeks_axis, Y[:, 1], color=color, linestyle=style, label=f"{label} recent workouts")
        axes[0, 1].plot(weeks_axis, Y[:, 2], color=color, linestyle=":", label=f"{label} tiredness")
        axes[1, 0].plot(weeks_axis, Y[:, 3], color=color, linestyle=style, label=text)
        axes[1, 1].plot(
            weeks_axis, performance_change(Y[:, 3], Y[:, 2], p), color=color, linestyle=style, label=text
        )
    axes[0, 0].set_title("recent protein (g)")
    axes[0, 0].set_ylim(bottom=0)
    axes[0, 1].set_title("recent workouts (solid or dashed) and tiredness (dotted)")
    axes[0, 1].set_ylim(bottom=0)
    axes[1, 0].set_title("muscle mass (kg)")
    axes[1, 0].axhline(p.m_max, color="gray", linestyle=":")
    axes[1, 1].set_title("performance change (%)")
    axes[1, 1].axhline(0, color="gray", linestyle=":")
    for ax in axes[1]:
        ax.set_xlabel("weeks")
    axes[0, 0].legend(frameon=False, fontsize=8)
    figure.tight_layout()
    st.pyplot(figure)
    plt.close(figure)

st.subheader("Results")
columns = st.columns(len(runs))
for column, (label, protein, sessions, color, style, weeks_axis, Y) in zip(columns, runs):
    muscle_change = 100.0 * (Y[-1, 3] / p.m0 - 1.0)
    performance = performance_change(Y[-1, 3], Y[-1, 2], p)
    with column:
        st.markdown(f"**Scenario {label}**: {protein:.0f} g protein, {sessions} workouts per week")
        first, second, third = st.columns(3)
        first.metric(f"Muscle after {weeks} weeks", f"{muscle_change:+.2f}%")
        second.metric("Performance", f"{performance:+.2f}%")
        third.metric("Final muscle", f"{Y[-1, 3]:.2f} kg")

st.subheader("How many workouts per week are best?")
gains = gains_by_sessions(float(protein_a), p, days)
best = int(np.argmax(gains))
figure, ax = plt.subplots(figsize=(7, 3.4))
ax.plot(range(8), gains, marker="o", color="#2a78d6")
ax.axvline(best, color="gray", linestyle=":")
ax.set_xlabel("workouts per week")
ax.set_ylabel(f"muscle change after {weeks} weeks (%)")
figure.tight_layout()
st.pyplot(figure)
plt.close(figure)
st.write(
    f"With {protein_a} g of protein per day, the model gives the largest gain at **{best} workouts per week**. "
    "This comes from the model's assumptions: workouts help through recent workouts $W$, and they hurt through tiredness $T$."
)
st.caption("This curve and the heatmap use workout intensity 1 and the standard weekly patterns, with RK4.")

st.subheader("Protein and workouts together")
if st.button("Compute the heatmap"):
    proteins = tuple(float(v) for v in range(20, 251, 10))
    with st.spinner("Solving 192 scenarios"):
        grid = heatmap_data(proteins, p, days)
    figure, ax = plt.subplots(figsize=(8, 5))
    image = ax.imshow(
        grid,
        origin="lower",
        aspect="auto",
        extent=[-0.5, 7.5, proteins[0] - 5, proteins[-1] + 5],
        cmap="viridis",
    )
    ax.plot(grid.argmax(axis=1), proteins, color="white", linestyle="--", linewidth=1.5, label="best workouts")
    ax.set_xlabel("workouts per week")
    ax.set_ylabel("protein per day (g)")
    ax.legend(frameon=False, labelcolor="white")
    figure.colorbar(image, label=f"muscle change after {weeks} weeks (%)")
    figure.tight_layout()
    st.pyplot(figure)
    plt.close(figure)
    st.caption("The heatmap uses RK4 with 2 steps per day.")
