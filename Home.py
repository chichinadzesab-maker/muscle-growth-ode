import numpy as np
import pandas as pd
import streamlit as st

from analysis import analytic_lipschitz_bound, invariance_report
from appcommon import sidebar_parameters
from model import STATE_NAMES, initial_state, jacobian, rhs

st.set_page_config(page_title="Protein, training and muscle", layout="wide")
p = sidebar_parameters()

st.title("Protein, training and muscle")
st.write(
    "A nonlinear ODE system with four equations, its linearization, an existence and uniqueness "
    "analysis, numerical solvers, and fitting to open data. Every number on these pages is computed "
    "by the code in this folder."
)

st.subheader("The assignment")
st.write(
    "Find a mathematical ODE model on some topic, with at least 3 equations, such that open-source "
    "data can be found and the existence and uniqueness theorems can be applied."
)
with st.expander("Original text"):
    st.write(
        "მოვძებნოთ მათემატიკური ODE მოდელი რომელიღაც თოფიქზე, რომელიც შედგება მინიმუმ 3 განტოლებისაგან, "
        "ისეთი, რომ open-source data მოიპოვებოდეს. და შეგვეძლოს არსებობისა და ერთადერთობის თეორემების გამოყენება"
    )

st.subheader("Requirement checklist")

y_a = np.array([40.0, 0.2, 0.5, 30.0])
y_b = np.array([60.0, 0.9, 2.0, 35.0])
nonlinear = not np.allclose(jacobian(y_a, p), jacobian(y_b, p))
equation_count = len(rhs(initial_state(120.0, p), 0.0, 120.0, p))
report = invariance_report(120.0, 3, p)
bound = analytic_lipschitz_bound(120.0, p)
fitted = st.session_state.get("pm_results", [])
real_fits = [row for row in fitted if not row["synthetic"]]

rows = [
    (
        "At least 3 equations",
        f"{equation_count} equations: " + ", ".join(STATE_NAMES),
        equation_count >= 3,
        "Model",
    ),
    (
        "Existence and uniqueness",
        "Smooth right side on each day, solution stays in a bounded box "
        f"(checked for 120 g and 3 workouts per week: {report['inside_box']}), explicit Lipschitz bound {bound:.2f}",
        bool(report["inside_box"]),
        "Existence and Uniqueness",
    ),
    (
        "Open data can be found",
        "PMData (training load and fatigue) and OpenPowerlifting (bodyweight and totals over careers)",
        True,
        "Data",
    ),
    (
        "Nonlinear system with a linear version (extra)",
        "The Jacobian changes with the state, so the system is nonlinear. The linearization is on its own page."
        if nonlinear
        else "The Jacobian does not change with the state.",
        nonlinear,
        "Equilibrium and Linearization",
    ),
    (
        "Model checked against real data (extra)",
        f"{len(real_fits)} real participant fit(s) stored in this session"
        if real_fits
        else "Not yet. Load your downloaded files on the Data page.",
        bool(real_fits),
        "Data",
    ),
]
table = pd.DataFrame(
    {
        "Done": ["yes" if row[2] else "not yet" for row in rows],
        "Requirement": [row[0] for row in rows],
        "Evidence": [row[1] for row in rows],
        "Page": [row[3] for row in rows],
    }
)
st.dataframe(table, hide_index=True, width="stretch")

st.subheader("What is real and what is not")
st.write(
    "The simulations use illustrative parameters, so results such as the percent of muscle gained "
    "come from the model's assumptions and are not findings about real people. Only the Data page "
    "uses real files, and only after you load them. The synthetic demo on that page is fake data "
    "made to test the code, and it is labeled that way."
)

st.subheader("Where to go next")
st.write(
    "Model explains the equations. Existence and Uniqueness has the proof and numerical checks. "
    "Simulation is the interactive part. Equilibrium and Linearization has the steady state and the "
    "linear system. Numerical Methods compares Euler and RK4. Data fits real files. Self Checks runs "
    "the tests. Guide is the written explanation for the presentation."
)
