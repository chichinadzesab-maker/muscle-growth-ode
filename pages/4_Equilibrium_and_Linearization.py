import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

from analysis import linearization_study
from appcommon import latex_matrix, sidebar_parameters
from model import STATE_NAMES, equilibrium, initial_state, linear_system, relaxation_rate
from solvers import integrate_rk45

st.set_page_config(page_title="Equilibrium and Linearization", layout="wide")
p = sidebar_parameters()

st.title("Equilibrium and linearization")
protein = st.slider("Protein per day (g)", 20, 300, 120, 10)
sessions = st.slider("Workouts per week", 1, 7, 3)
mean_workouts = sessions / 7.0
st.caption(f"The average workout rate is {sessions}/7 = {mean_workouts:.4f} per day, with intensity 1.")

steady = equilibrium(float(protein), mean_workouts, p)
A, _ = linear_system(float(protein), mean_workouts, p)

st.subheader("Steady state")
st.write(
    "With constant averages the right side must be zero. The first three equations solve directly, "
    "and the muscle equation is linear in $M$, so there is exactly one steady muscle level."
)
st.latex(
    r"P^*=\frac{r}{k_P},\quad W^*=\frac{\bar u}{k_W},\quad T^*=\frac{c\bar u}{k_T},\quad "
    r"M^*=\frac{a\Phi}{b+a\Phi/M_{\max}},\quad \Phi=\frac{P^*}{K+P^*}\cdot\frac{1+\beta W^*}{1+\eta T^{*2}}"
)
columns = st.columns(4)
units = ["g", "", "", "kg"]
for column, name, value, unit in zip(columns, STATE_NAMES, steady, units):
    column.metric(name, f"{value:.4f} {unit}".strip())

st.markdown("**Cross-check with a long simulation.** The model is solved for 600 days with the constant average input and compared with the formula.")
_, long_run = integrate_rk45(
    initial_state(float(protein), p), float(protein), lambda day: mean_workouts, 600, 1, p
)
difference = float(np.max(np.abs(long_run[-1] - steady)))
if difference < 1e-5:
    st.success(f"After 600 days the simulation matches the formula to within {difference:.1e}.")
else:
    st.warning(
        f"After 600 days the largest difference is {difference:.1e}. "
        "Muscle may be approaching the steady state slowly with these parameters."
    )

st.subheader("The linear system")
st.write(
    "For small deviations $z=(p,w,\\tau,m)$ from the steady state, the system is $\\dot z=Az$ with $A$ the "
    "Jacobian at the steady state. The solution is $z(t)=e^{At}z(0)$."
)
st.latex(r"A=" + latex_matrix(A))
st.caption("Rows and columns are in the order recent protein, recent workouts, tiredness, muscle.")

eigenvalues = np.linalg.eigvals(A)
st.markdown(
    "$A$ is lower triangular, because the first three equations do not depend on muscle. "
    "So its eigenvalues are the diagonal entries."
)
eigen_table = pd.DataFrame(
    {
        "eigenvalue": np.sort(eigenvalues.real),
        "time scale 1/|λ| (days)": 1.0 / np.abs(np.sort(eigenvalues.real)),
    }
)
st.dataframe(eigen_table, hide_index=True, width="stretch")
if np.all(eigenvalues.real < 0):
    st.success("All eigenvalues are negative, so the steady state is stable: disturbances die out.")
else:
    st.error("An eigenvalue is not negative, so the steady state is not stable with these parameters.")
rate = relaxation_rate(float(protein), mean_workouts, p)
columns = st.columns(2)
columns[0].metric("Muscle relaxation rate λ", f"{rate:.5f} per day")
columns[1].metric("Muscle half-life", f"{np.log(2.0) / rate:.1f} days")
st.metric("Stiffness ratio (fastest to slowest)", f"{np.max(np.abs(eigenvalues.real)) / np.min(np.abs(eigenvalues.real)):.1f}")

st.subheader("Check the closed-form constants")
st.write(
    "The last row of $A$ has the form $(G_P,\\ G_W,\\ -G_T,\\ -\\lambda)$. The closed-form expressions are compared "
    "with the Jacobian computed by the code."
)
phi_star = steady[0] / (p.K + steady[0])
boost = 1.0 + p.beta * steady[1]
fatigue = 1.0 + p.eta * steady[2] ** 2
g_star = boost / fatigue
room = 1.0 - steady[3] / p.m_max
big_phi = phi_star * g_star
formulas = {
    "G_P": (p.a * p.K / (p.K + steady[0]) ** 2 * g_star * room, A[3, 0]),
    "G_W": (p.a * phi_star * p.beta / fatigue * room, A[3, 1]),
    "G_T": (2.0 * p.a * phi_star * p.eta * steady[2] * boost / fatigue**2 * room, -A[3, 2]),
    "λ": (p.b + p.a * big_phi / p.m_max, -A[3, 3]),
}
check = pd.DataFrame(
    {
        "constant": list(formulas.keys()),
        "closed form": [v[0] for v in formulas.values()],
        "from the Jacobian": [v[1] for v in formulas.values()],
        "difference": [abs(v[0] - v[1]) for v in formulas.values()],
    }
)
st.dataframe(check, hide_index=True, width="stretch")
if check["difference"].max() < 1e-12:
    st.success("The closed-form constants match the code to machine precision.")
else:
    st.error("The closed forms and the code disagree.")

st.subheader("How good is the linearization?")
st.write(
    "Protein, workouts and tiredness start above their steady values, with muscle at its steady value. "
    "The error is shown as a share of how much muscle moves."
)
st.caption(
    "Disturbing muscle itself would not be a fair test: given $P$, $W$ and $T$, the muscle equation is "
    "exactly linear in $M$."
)
factor = st.slider("Starting level of P, W, T as a multiple of the steady value", 1.05, 4.0, 2.0, 0.05)
days = st.slider("Days", 20, 120, 60, 10)
result = linearization_study(float(protein), mean_workouts, p, factors=(factor,), days=days)[0]
_, t, nonlinear, linear, steady_state, error = result
figure, ax = plt.subplots(figsize=(8, 4))
ax.plot(t, nonlinear[:, 3] - steady_state[3], color="#2a78d6", linewidth=2.5, label="nonlinear")
ax.plot(t, linear[:, 3] - steady_state[3], color="#eb6834", linestyle="--", label="linearized")
ax.set_xlabel("days")
ax.set_ylabel("muscle minus steady state (kg)")
ax.legend(frameon=False)
figure.tight_layout()
st.pyplot(figure)
plt.close(figure)
st.metric("Linear model error as a share of the muscle response", f"{error * 100:.1f}%")
st.caption("The error grows with the size of the disturbance, which is what linearization predicts.")
