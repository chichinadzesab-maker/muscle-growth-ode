import matplotlib

matplotlib.use("Agg")
import streamlit as st

from model import Params

SPEC = [
    ("k_p", "k_P  recent protein fades (per day)", 0.05, 10.0, 0.05),
    ("k_w", "k_W  recent workouts fade (per day)", 0.05, 10.0, 0.05),
    ("k_t", "k_T  tiredness fades (per day)", 0.01, 5.0, 0.01),
    ("c", "c  tiredness gained per workout", 0.1, 5.0, 0.1),
    ("K", "K  protein level at half effect (g)", 0.5, 100.0, 0.5),
    ("a", "a  growth strength (kg per day)", 0.0001, 10.0, 0.001),
    ("b", "b  muscle breakdown (per day)", 0.00001, 0.2, 0.0001),
    ("m_max", "M_max  natural limit (kg)", 10.0, 200.0, 1.0),
    ("beta", "beta  workout benefit", 0.0, 5.0, 0.05),
    ("eta", "eta  tiredness penalty", 0.0, 2.0, 0.01),
    ("m0", "M_0  starting muscle (kg)", 5.0, 100.0, 1.0),
    ("rho", "rho  performance lost per unit of tiredness", 0.0, 10.0, 0.1),
]


def key_for(name):
    return f"pp_{name}"


def reset_parameters():
    defaults = Params()
    for name, *_ in SPEC:
        st.session_state[key_for(name)] = float(getattr(defaults, name))
    st.session_state["params"] = defaults


def set_parameters(**changes):
    bounds = {name: (low, high) for name, _, low, high, _ in SPEC}
    clipped = {name: min(max(float(value), bounds[name][0]), bounds[name][1]) for name, value in changes.items()}
    current = st.session_state.get("params", Params())
    st.session_state["params"] = Params(**{**current.__dict__, **clipped})
    for name, value in clipped.items():
        st.session_state[key_for(name)] = value


def sidebar_parameters():
    current = st.session_state.get("params", Params())
    with st.sidebar.expander("Model parameters", expanded=False):
        st.caption("Shared by all pages. The defaults are illustrative, not fitted.")
        values = {}
        for name, label, low, high, step in SPEC:
            options = {}
            if key_for(name) not in st.session_state:
                options["value"] = float(min(max(getattr(current, name), low), high))
            values[name] = st.number_input(
                label,
                min_value=low,
                max_value=high,
                step=step,
                format="%.5f",
                key=key_for(name),
                **options,
            )
        st.button("Reset to defaults", on_click=reset_parameters)
    params = Params(**values)
    if params.m0 >= params.m_max:
        st.sidebar.error("M_0 must be smaller than M_max.")
        st.stop()
    st.session_state["params"] = params
    return params


def latex_matrix(matrix, digits=5):
    rows = [" & ".join(f"{value:.{digits}f}" for value in row) for row in matrix]
    return r"\begin{pmatrix}" + r" \\ ".join(rows) + r"\end{pmatrix}"
