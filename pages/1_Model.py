import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

from appcommon import sidebar_parameters

st.set_page_config(page_title="Model", layout="wide")
p = sidebar_parameters()

st.title("The model")
st.write(
    "Four quantities change over time, measured in days. You choose two inputs: the protein you eat "
    "per day, $r$ (grams), and the workouts, $u(t)$, which is 1 on a training day and 0 on a rest day."
)

st.dataframe(
    pd.DataFrame(
        {
            "Symbol": ["P", "W", "T", "M"],
            "Name": ["recent protein", "recent workouts", "tiredness", "muscle mass"],
            "Meaning": [
                "protein your body has had from food lately",
                "how much you trained lately",
                "builds up with training and fades over days",
                "muscle in kilograms",
            ],
        }
    ),
    hide_index=True,
    width="stretch",
)

st.subheader("The nonlinear system")
st.latex(r"\dot P = r - k_P\,P")
st.latex(r"\dot W = u(t) - k_W\,W")
st.latex(r"\dot T = c\,u(t) - k_T\,T")
st.latex(
    r"\dot M = a\,\frac{P}{K+P}\cdot\frac{1+\beta W}{1+\eta T^{2}}\cdot\Big(1-\frac{M}{M_{\max}}\Big)-b\,M"
)

st.subheader("One sentence per equation")
st.markdown(
    """
- **Recent protein** goes up with the protein you eat and fades as your body uses it.
- **Recent workouts** jump with each session and fade in a day or two.
- **Tiredness** jumps with each session and fades more slowly.
- **Muscle** grows when you have protein and have trained. Growth slows when you are very tired or near your natural limit, and muscle slowly breaks down on its own.
"""
)

st.subheader("Why the muscle equation has this shape")
st.write(
    "The three factors in the growth term are plotted with your current parameters. Each one is a "
    "number between 0 and 1 (or above 1 for the workout benefit) that multiplies the growth."
)

figure, axes = plt.subplots(1, 3, figsize=(12, 3.4))
protein = np.linspace(0, 200, 300)
axes[0].plot(protein, protein / (p.K + protein), color="#1baf7a")
axes[0].axvline(p.K, color="gray", linestyle=":")
axes[0].set_xlabel("recent protein P (g)")
axes[0].set_title("protein effect P/(K+P)")
tiredness = np.linspace(0, 8, 300)
axes[1].plot(tiredness, 1.0 / (1.0 + p.eta * tiredness**2), color="#e34948")
axes[1].set_xlabel("tiredness T")
axes[1].set_title("tiredness penalty 1/(1+eta T^2)")
muscle = np.linspace(0, p.m_max, 300)
axes[2].plot(muscle, 1.0 - muscle / p.m_max, color="#2a78d6")
axes[2].set_xlabel("muscle M (kg)")
axes[2].set_title("room to grow 1 - M/M_max")
for ax in axes:
    ax.set_ylim(0, 1.05)
figure.tight_layout()
st.pyplot(figure)
plt.close(figure)

st.markdown(
    """
- The protein effect rises quickly and then flattens, so more protein helps, but less and less.
- The tiredness penalty is close to 1 when you are fresh and drops when you are very tired. Because $T$ is squared, a little tiredness does almost nothing and a lot hurts.
- The room to grow term slows growth as muscle approaches its limit.
- The workout benefit $1+\\beta W$ is at least 1, so recent workouts multiply growth.
"""
)

st.subheader("Performance")
st.write("Performance is an output computed from the state, not a fifth equation:")
st.latex(r"\text{performance change (\%)}=100\left(\frac{M}{M_0}-1\right)-\rho\,T")
st.write("Muscle helps and tiredness hurts, which produces the dip in the first weeks of training.")

st.subheader("Current parameters")
st.dataframe(
    pd.DataFrame({"parameter": list(p.__dict__.keys()), "value": list(p.__dict__.values())}),
    hide_index=True,
    width="stretch",
)
st.caption("Change them in the sidebar. The defaults are illustrative and not fitted to data.")
