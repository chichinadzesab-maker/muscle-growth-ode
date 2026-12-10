# Does a 4th gym day help? A muscle-growth ODE

A small dynamical model of how protein intake and a weekly training schedule turn into muscle over months, with a Streamlit app to play with it. I built it to see how far a four-equation ODE can go in explaining familiar gym advice, and where it stops being honest.

```bash
pip install -r requirements.txt
streamlit run Home.py
```

## The model

Four states: recent protein $P$, recent training load $W$, accumulated tiredness $T$ and muscle mass $M$. Protein intake $q$ is a constant, and training $u(t)$ is a 0/1 weekly pattern.

$$
\begin{aligned}
P' &= q - k_p P \\
W' &= u(t) - k_w W \\
T' &= c\,u(t) - k_t T \\
M' &= a\,\underbrace{\frac{P}{K+P}}_{\text{protein saturates}}\;\underbrace{\frac{1+\beta W}{1+\eta T^2}}_{\text{training helps, fatigue hurts}}\;\underbrace{\Big(1-\frac{M}{M_{\max}}\Big)}_{\text{genetic ceiling}} \;-\; bM
\end{aligned}
$$

The quadratic fatigue term is what makes the model interesting. Training more raises $W$, but tiredness enters squared, so beyond some number of sessions per week extra days start costing growth. Where that optimum lands depends on how fast you recover ($k_t$). The heat-map in `figures/fig3_heatmap.png` shows it over protein × sessions.

## The maths behind it

- **Existence and uniqueness.** $u(t)$ is piecewise constant, so on each day the right-hand side is smooth and locally Lipschitz, and Picard–Lindelöf gives a unique solution that is glued across days. The state stays in a bounded invariant box ($M \le M_{\max}$, and the others are bounded by their inputs), so solutions exist for all time. `tests.py` checks the invariance numerically.
- **Equilibrium and linearisation.** Replacing $u$ by its weekly mean gives an autonomous system with a closed-form steady state. Its Jacobian is lower-triangular (only $M$ depends on the others), so the eigenvalues are just $-k_p, -k_w, -k_t$ and the diagonal $M$ term, and the slowest one sets how many weeks it takes to see results. `fig5` compares the linear and nonlinear responses.
- **Numerical methods.** Explicit Euler, classical RK4 (both hand-written) and SciPy's RK45 as a reference. `fig4` shows the expected orders of convergence (slopes 1 and 4 on a log-log plot), and `fig6` shows Euler blowing up exactly past $h = 2/k$ for the fastest decaying state.

## What is real and what isn't

No real people's data has been fitted yet. Every number the app shows ("~6% gain", "3 sessions is best") follows from the assumed parameters. The fitting code is ready: [`data_fit.py`](data_fit.py) fits the tiredness equation to daily session-RPE from the open **PMData** dataset, and saturating career curves to **OpenPowerlifting** totals. Until those datasets are downloaded it runs only on clearly labelled synthetic data (`fig7_demo`). [`GUIDE.md`](GUIDE.md) goes through every derivation and limitation in detail.

## Files

| | |
|---|---|
| `model.py` | right-hand side, Jacobian, equilibrium, relaxation rate |
| `solvers.py` | Euler, RK4, RK45 wrapper |
| `analysis.py`, `experiments.py` | convergence, stability and sweeps that produce `figures/` |
| `data_fit.py` | PMData and OpenPowerlifting fits (least squares) |
| `tests.py`, `app_smoke_test.py` | invariants, convergence orders, app smoke test |
| `Home.py`, `pages/` | the Streamlit app |
