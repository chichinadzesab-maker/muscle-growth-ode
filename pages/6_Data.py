import tempfile
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

from appcommon import set_parameters, sidebar_parameters
from data_fit import (
    career_rates,
    fit_tiredness,
    load_pmdata_daily,
    make_demo_data,
    prepare_career_table,
    tiredness_figure,
)
from model import relaxation_rate

st.set_page_config(page_title="Data", layout="wide")
p = sidebar_parameters()

st.title("Data")
st.write(
    "Two open datasets connect the model to real measurements. Neither contains protein in grams together "
    "with training and muscle, so protein stays a scenario input and is not fitted."
)
st.markdown(
    """
| Dataset | Used for | What is fitted |
|---|---|---|
| PMData (Simula) | the tiredness equation | the fading rate $k_T$, from daily training load and self-reported fatigue |
| OpenPowerlifting | the muscle time scale | how fast lifters' totals approach a plateau, compared with the model's relaxation rate |
"""
)


def pick_source(uploaded, typed):
    if uploaded is not None:
        return uploaded
    if typed.strip():
        path = Path(typed.strip().strip('"'))
        if path.exists():
            return str(path)
        st.error(f"File not found: {path}")
    return None


def use_fitted_k(value):
    set_parameters(k_t=value)


def rescale_growth(factor):
    current = st.session_state["params"]
    set_parameters(a=current.a * factor, b=current.b * factor)


real_tab, powerlifting_tab, demo_tab = st.tabs(["PMData: tiredness", "OpenPowerlifting: muscle time scale", "Synthetic demo"])

with real_tab:
    st.write(
        "Download PMData from datasets.simula.no/pmdata and pick one participant's `srpe.csv` and "
        "`wellness.csv`. Check the dataset page for its terms of use."
    )
    srpe_up = st.file_uploader("srpe.csv (training sessions)", type="csv", key="srpe")
    srpe_path = st.text_input("or a path on your computer", key="srpe_path")
    wellness_up = st.file_uploader("wellness.csv (daily wellness reports)", type="csv", key="wellness")
    wellness_path = st.text_input("or a path on your computer", key="wellness_path")
    label = st.text_input("Participant label", "participant 1")

    if st.button("Fit tiredness to this participant"):
        srpe = pick_source(srpe_up, srpe_path)
        wellness = pick_source(wellness_up, wellness_path)
        if srpe is None or wellness is None:
            st.error("Provide both files.")
        else:
            try:
                daily = load_pmdata_daily(srpe, wellness)
                result = fit_tiredness(daily)
            except KeyError as error:
                st.error(f"A column was not found. {error}")
            else:
                st.session_state.setdefault("pm_results", []).append(
                    {"label": label, "synthetic": False, **result}
                )
                figure = tiredness_figure(daily, result)
                st.pyplot(figure)
                plt.close(figure)
                columns = st.columns(4)
                columns[0].metric("k_T (per day)", f"{result['k_t']:.3f}")
                columns[1].metric("Tiredness half-life", f"{np.log(2.0) / result['k_t']:.1f} days")
                columns[2].metric("R²", f"{result['r2']:.2f}")
                columns[3].metric("Fatigue reports used", result["n_reports"])
                st.caption(
                    "The constant c cannot be separated from the slope of the fatigue line, so c is fixed at 1 here. "
                    "Fatigue scores are whole numbers from 1 to 5, which limits how high R² can be."
                )

    results = st.session_state.get("pm_results", [])
    real = [row for row in results if not row["synthetic"]]
    if real:
        st.subheader("Fits so far")
        frame = pd.DataFrame(real)[["label", "k_t", "offset", "slope", "r2", "rmse", "n_reports"]]
        st.dataframe(frame, hide_index=True, width="stretch")
        median_k = float(np.median(frame["k_t"]))
        st.write(f"Median $k_T$ across {len(frame)} participant(s): **{median_k:.3f} per day**.")
        st.button("Use this median k_T in the model", on_click=use_fitted_k, args=(median_k,))

with powerlifting_tab:
    st.write(
        "Download the OpenPowerlifting data. The full CSV is large, so enter its path on your computer rather "
        "than uploading it. The loader keeps raw, three-lift meets and lifters with enough meets."
    )
    upload = st.file_uploader("CSV file", type="csv", key="pl_upload")
    typed = st.text_input("or a path on your computer", key="pl_path")
    columns = st.columns(3)
    minimum_meets = columns[0].slider("Minimum meets per lifter", 5, 20, 8)
    maximum_lifters = columns[1].slider("Maximum lifters to fit", 50, 1000, 300, 50)
    minimum_span = columns[2].slider("Minimum career length (days)", 180, 1460, 365, 30)

    if st.button("Fit career curves"):
        source = pick_source(upload, typed)
        if source is None:
            st.error("Provide the CSV file.")
        else:
            try:
                with st.spinner("Reading and fitting"):
                    table = prepare_career_table(source, min_meets=minimum_meets)
                    rates = career_rates(table, max_lifters=maximum_lifters, min_span_days=minimum_span)
            except (KeyError, ValueError) as error:
                st.error(f"The file did not have the expected columns. {error}")
            else:
                if len(rates) == 0:
                    st.warning("No lifter met the conditions. Lower the minimum meets or career length.")
                else:
                    st.session_state["career_rate"] = float(np.median(rates))
                    st.session_state["career_count"] = int(len(rates))
                    half_lives = np.log(2.0) / rates
                    figure, ax = plt.subplots(figsize=(8, 4))
                    ax.hist(np.clip(half_lives, 0, 3000), bins=40, color="#2a78d6")
                    ax.set_xlabel("half-life of progress (days, clipped at 3000)")
                    ax.set_ylabel("number of lifters")
                    figure.tight_layout()
                    st.pyplot(figure)
                    plt.close(figure)

    if "career_rate" in st.session_state:
        data_rate = st.session_state["career_rate"]
        model_rate = relaxation_rate(120.0, 3.0 / 7.0, p)
        columns = st.columns(3)
        columns[0].metric("Lifters fitted", st.session_state["career_count"])
        columns[1].metric("Data: median half-life", f"{np.log(2.0) / data_rate:.0f} days")
        columns[2].metric("Model: muscle half-life", f"{np.log(2.0) / model_rate:.0f} days")
        st.write(
            "These are compared on purpose: if real careers progress much more slowly than the model, the "
            "model's growth and breakdown rates need rescaling. Multiplying both $a$ and $b$ by the same "
            "factor keeps the steady muscle level unchanged and changes only the speed."
        )
        factor = data_rate / model_rate
        st.write(f"Rescale factor that matches the data: {factor:.4f}")
        st.caption(
            "This treats a lifter's total as following muscle growth. In reality a total also depends on skill and "
            "technique, so it is a rough guide to the time scale and not a measurement of muscle."
        )
        st.button("Apply the rescale to a and b", on_click=rescale_growth, args=(factor,))

with demo_tab:
    st.warning(
        "This tab uses FAKE data that the code generates itself. It only checks that the fitting code can "
        "recover known values. Nothing from this tab is stored as a real result."
    )
    if st.button("Generate synthetic files and fit them"):
        with tempfile.TemporaryDirectory() as directory:
            true_k, true_rate = make_demo_data(directory)
            daily = load_pmdata_daily(Path(directory) / "srpe.csv", Path(directory) / "wellness.csv")
            result = fit_tiredness(daily)
            table = prepare_career_table(Path(directory) / "openpowerlifting_demo.csv")
            rates = career_rates(table)
        figure = tiredness_figure(daily, result, synthetic=True)
        st.pyplot(figure)
        plt.close(figure)
        columns = st.columns(4)
        columns[0].metric("True k_T", f"{true_k:.3f}")
        columns[1].metric("Recovered k_T", f"{result['k_t']:.3f}")
        columns[2].metric("True career rate", f"{true_rate:.5f}")
        columns[3].metric("Recovered career rate", f"{np.median(rates):.5f}")
