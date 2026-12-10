import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

from analysis import analytic_lipschitz_bound, invariance_report, sampled_lipschitz
from appcommon import sidebar_parameters
from model import initial_state, workout_schedule
from solvers import integrate_rk45

st.set_page_config(page_title="Existence and Uniqueness", layout="wide")
p = sidebar_parameters()


@st.cache_data(show_spinner=False)
def stress_test(params):
    rows = []
    for protein in (20.0, 60.0, 120.0, 250.0):
        for sessions in (0, 3, 7):
            report = invariance_report(protein, sessions, params)
            rows.append(
                {
                    "protein (g)": protein,
                    "workouts per week": sessions,
                    "lowest P, W, T": min(
                        report["min_recent_protein"],
                        report["min_recent_workouts"],
                        report["min_tiredness"],
                    ),
                    "lowest M (kg)": report["min_muscle"],
                    "highest M (kg)": report["max_muscle"],
                    "inside the box": report["inside_box"],
                }
            )
    return pd.DataFrame(rows)


@st.cache_data(show_spinner=False)
def lipschitz_numbers(protein, params):
    return sampled_lipschitz(protein, params, samples=5000), analytic_lipschitz_bound(protein, params)


st.title("Existence and uniqueness")
st.write(
    "The theorem used is Picard-Lindelöf: if the right side of $\\dot y=f(y)$ is locally Lipschitz, "
    "then every initial value has exactly one solution on some time interval, and if the solution "
    "stays bounded it can be continued as long as we like."
)

st.subheader("The argument")
st.markdown(
    r"""
Write the system as $\dot y=f(y)$ with $y=(P,W,T,M)$. On day $d$ the workout $u_d$ is a constant, so each day is an ordinary initial value problem. We apply the theorem day by day and glue the pieces together.

**1. The right side is smooth.** It is built from polynomials and from the fractions $\frac{P}{K+P}$ and $\frac{1}{1+\eta T^2}$. For $P\ge 0$ both denominators are positive ($K>0$ and $1+\eta T^2\ge1$). So $f\in C^1$, hence locally Lipschitz, and Picard-Lindelöf gives a unique local solution.

**2. The solution stays in a box.** $P$, $W$ and $T$ solve linear equations, for example $P(t)=\frac rk+\big(P_0-\frac rk\big)e^{-kt}\ge\min(P_0,\frac rk)\ge0$. For muscle, $\dot M\ge0$ at $M=0$ and $\dot M=-bM_{\max}<0$ at $M=M_{\max}$, so $M$ cannot leave $[0,M_{\max}]$.

**3. No blow-up.** All four variables are bounded: $P\le\max(P_0,r/k_P)$, $W\le 1/k_W$, $T\le c/k_T$, $M\le M_{\max}$. A bounded solution cannot escape in finite time, so it exists for the whole day. Gluing the days gives a solution for all $t\ge0$.

**4. A concrete Lipschitz constant.** Inside the box every Jacobian entry is bounded, for example $|\partial_P f_4|\le a(1+\beta W_{\max})/K$, and $\max_T \frac{2\eta T}{(1+\eta T^2)^2}\le0.65\sqrt\eta$. Taking the Frobenius norm of those bounds gives a constant $L$. By Gronwall's lemma two solutions starting at distance $\delta$ stay within $\delta e^{Lt}$ of each other, which is continuous dependence on the initial values.
"""
)

st.subheader("Check 1: the solution stays in the box")
st.write(
    "Each row solves the system for 12 weeks with RK4 and records the lowest and highest values. "
    "The proof says every row must be inside the box."
)
table = stress_test(p)
st.dataframe(table, hide_index=True, width="stretch")
if table["inside the box"].all():
    st.success("All cases stay inside the box.")
else:
    st.error("At least one case left the box. With these parameters the argument above may not apply.")

st.subheader("Check 2: the Lipschitz constant")
protein = st.slider("Protein per day (g)", 20, 300, 120, 10, key="eu_protein")
sampled, analytic = lipschitz_numbers(float(protein), p)
left, right = st.columns(2)
left.metric("Largest Jacobian norm found by sampling", f"{sampled:.3f}")
right.metric("Analytic upper bound L", f"{analytic:.3f}")
if sampled <= analytic:
    st.success("The sampled value is below the proven bound, as it must be.")
else:
    st.error("The sampled value exceeds the bound, so the bound has an error.")
st.caption(
    "The sampling draws 5000 random points in the box. The bound is a proof; the sampling only supports it."
)

st.subheader("Check 3: continuous dependence (Gronwall)")
st.write(
    "Two solutions start a small distance apart. The orange curve is the proven bound $\\delta e^{Lt}$. "
    "The real distance must stay below it."
)
sessions = st.slider("Workouts per week", 0, 7, 3, key="eu_sessions")
days = st.slider("Days", 7, 84, 42, 7, key="eu_days")
delta = st.select_slider("Starting distance δ", options=[1e-4, 1e-3, 1e-2, 1e-1], value=1e-2)

schedule = workout_schedule(sessions)
y0 = initial_state(float(protein), p)
y1 = y0 + delta * np.full(4, 0.5)
times, first = integrate_rk45(y1, float(protein), schedule, days, 4, p, rtol=1e-10, atol=1e-12)
_, second = integrate_rk45(y0, float(protein), schedule, days, 4, p, rtol=1e-10, atol=1e-12)
distance = np.linalg.norm(first - second, axis=1)
start_distance = distance[0]
bound = start_distance * np.exp(analytic * times)

figure, ax = plt.subplots(figsize=(8, 4))
ax.semilogy(times, np.maximum(distance, 1e-16), color="#2a78d6", linewidth=2, label="actual distance")
ax.semilogy(times, bound, color="#eb6834", linestyle="--", label="bound δ·exp(L t)")
ax.set_xlabel("days")
ax.set_ylabel("distance between the two solutions")
ax.legend(frameon=False)
figure.tight_layout()
st.pyplot(figure)
plt.close(figure)

if np.all(distance <= bound * (1 + 1e-9)):
    st.success("The actual distance stays below the bound for the whole run.")
else:
    st.error("The distance crossed the bound.")
st.caption(
    "The bound is correct but pessimistic: the system is stable, so nearby solutions actually move closer "
    "together, while the bound grows."
)
