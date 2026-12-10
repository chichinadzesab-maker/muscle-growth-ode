import time

import pandas as pd
import streamlit as st

import tests
from appcommon import sidebar_parameters

st.set_page_config(page_title="Self Checks", layout="wide")
sidebar_parameters()

DESCRIPTIONS = {
    "test_equilibrium_is_fixed_point": "The steady state makes the right side of the system equal to zero.",
    "test_jacobian_matches_finite_differences": "The Jacobian written by hand matches a numerical derivative.",
    "test_linear_matrix_is_stable_and_triangular": "The linear matrix is lower triangular and all its eigenvalues are negative.",
    "test_solution_stays_in_invariant_box": "The solution stays inside the box from the proof, even for extreme inputs.",
    "test_lipschitz_bound_covers_samples": "The proven Lipschitz bound is above the largest value found by sampling.",
    "test_orders_of_convergence": "Euler converges with order about 1 and RK4 with order about 4.",
    "test_rk4_and_rk45_agree": "Two independent solvers give the same solution.",
    "test_linearization_error_is_small_for_small_disturbances_and_grows": "Linearization is accurate for small disturbances and gets worse for large ones.",
    "test_exact_tiredness_formula_matches_ode": "The exact formula used in the data fit matches the differential equation.",
}

st.title("Self checks")
st.write(
    "These tests compare the code with the mathematics. They use the default parameters, not the ones in the "
    "sidebar, so they stay a fixed reference."
)

names = sorted(name for name in dir(tests) if name.startswith("test_"))

if st.button("Run all checks"):
    rows = []
    for name in names:
        start = time.perf_counter()
        try:
            getattr(tests, name)()
            status, message = "passed", ""
        except AssertionError as error:
            status, message = "failed", str(error) or "assertion failed"
        except Exception as error:
            status, message = "error", f"{type(error).__name__}: {error}"
        rows.append(
            {
                "check": DESCRIPTIONS.get(name, name),
                "result": status,
                "seconds": round(time.perf_counter() - start, 2),
                "message": message,
            }
        )
    frame = pd.DataFrame(rows)
    st.dataframe(frame, hide_index=True, width="stretch")
    passed = int((frame["result"] == "passed").sum())
    if passed == len(frame):
        st.success(f"All {passed} checks passed.")
    else:
        st.error(f"{passed} of {len(frame)} checks passed.")
else:
    st.dataframe(
        pd.DataFrame({"check": [DESCRIPTIONS.get(name, name) for name in names]}),
        hide_index=True,
        width="stretch",
    )
