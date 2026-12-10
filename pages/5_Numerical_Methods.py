import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

from analysis import convergence_study, observed_order
from appcommon import sidebar_parameters
from model import linear_system

st.set_page_config(page_title="Numerical Methods", layout="wide")
p = sidebar_parameters()

STEPS = (1, 2, 4, 8, 16, 32, 64, 128)


@st.cache_data(show_spinner=False)
def convergence(protein, sessions, params, days):
    return convergence_study(protein, sessions, params, days=days, steps_list=STEPS)


st.title("Numerical methods")
st.write(
    "The right side switches with the workout schedule, so every method here takes steps that never "
    "cross a day boundary. A reference solution comes from SciPy's RK45 with very tight tolerances."
)

st.subheader("Order of convergence")
st.markdown(
    r"""
Euler is a first order method: halving the step halves the error. RK4 is fourth order: halving the step divides the error by 16. On a log-log plot the error is a straight line with slope equal to the order.
"""
)
columns = st.columns(3)
protein = columns[0].slider("Protein per day (g)", 20, 300, 120, 10)
sessions = columns[1].slider("Workouts per week", 0, 7, 3)
days = columns[2].slider("Days", 7, 56, 28, 7)

if st.button("Run the convergence study"):
    with st.spinner("Solving with 8 step sizes and 2 methods"):
        h, errors = convergence(float(protein), sessions, p, days)
    figure, ax = plt.subplots(figsize=(7, 4.5))
    ax.loglog(h, errors["euler"], marker="o", label="Euler")
    ax.loglog(h, errors["rk4"], marker="s", label="RK4")
    ax.loglog(h, errors["euler"][0] * (h / h[0]), color="gray", linestyle=":", label="slope 1")
    ax.loglog(h, errors["rk4"][0] * (h / h[0]) ** 4, color="gray", linestyle="--", label="slope 4")
    ax.set_xlabel("step size h (days)")
    ax.set_ylabel(f"largest error at day {days}")
    ax.legend(frameon=False)
    figure.tight_layout()
    st.pyplot(figure)
    plt.close(figure)
    results = st.columns(2)
    results[0].metric("Euler observed order", f"{observed_order(h, errors['euler']):.2f}")
    results[1].metric("RK4 observed order", f"{observed_order(h, errors['rk4']):.2f}")
    st.dataframe(
        pd.DataFrame({"step h (days)": h, "Euler error": errors["euler"], "RK4 error": errors["rk4"]}),
        hide_index=True,
        width="stretch",
    )
    st.caption(
        "Errors below about 1e-11 are not used for the order, because they reach the accuracy of the reference solution."
    )

st.subheader("Stiffness and the Euler step limit")
A, _ = linear_system(float(protein), max(sessions, 1) / 7.0, p)
rates = np.sort(np.abs(np.linalg.eigvals(A).real))
st.write(
    f"The model has one fast and one slow time scale: the fastest rate is {rates[-1]:.3f} per day and the "
    f"slowest is {rates[0]:.4f} per day, a ratio of {rates[-1] / rates[0]:.0f}. For $\\dot y=-ky$, "
    f"explicit Euler is stable only for $h<2/k$. With the fastest rate $k={rates[-1]:.3f}$ that means "
    f"steps below {2.0 / rates[-1]:.2f} days."
)

fast = st.number_input("Fast rate k (per day)", 0.1, 10.0, float(round(p.k_p, 3)), 0.1)
step = st.slider("Euler step h (days)", 0.1, 2.0, 0.4, 0.05)
factor = abs(1.0 - step * fast)
horizon = 12.0
steps = int(round(horizon / step))
euler_time = np.arange(steps + 1) * step
euler_value = np.empty(steps + 1)
euler_value[0] = 1.0
for i in range(steps):
    euler_value[i + 1] = euler_value[i] * (1.0 - step * fast)
exact_time = np.linspace(0.0, horizon, 400)

figure, ax = plt.subplots(figsize=(8, 4))
ax.plot(exact_time, np.exp(-fast * exact_time), color="gray", label="exact solution")
ax.plot(euler_time, euler_value, marker="o", color="#2a78d6", label=f"Euler, h = {step:.2f}")
ax.set_xlabel("days")
ax.set_ylabel("y")
ax.set_ylim(-3, 3)
ax.legend(frameon=False)
figure.tight_layout()
st.pyplot(figure)
plt.close(figure)

if abs(factor - 1.0) < 1e-9:
    st.warning("The growth factor is exactly 1: Euler flips the sign every step and never decays. This is the stability limit.")
elif factor < 1.0:
    st.success(f"Growth factor per step is {factor:.3f}, below 1, so Euler decays like the exact solution.")
else:
    st.error(f"Growth factor per step is {factor:.3f}, above 1, so Euler blows up.")
st.caption("The plot is cut at ±3. Above the limit the Euler values keep growing.")
