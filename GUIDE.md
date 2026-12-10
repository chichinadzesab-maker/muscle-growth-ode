# Protein, training and muscle: project guide

This guide is for explaining the project. Read it in this order: assignment fit, math, code, results, questions, limits.

## Running the app

Install the requirements and start the app from this folder:

```
pip install -r requirements.txt
streamlit run Home.py
```

The sidebar lists the pages: Home, Model, Existence and Uniqueness, Simulation, Equilibrium and Linearization, Numerical Methods, Data, Self Checks, Guide. The parameters in the sidebar are shared by all pages. The Data page is where you load your own downloaded files.

## 0. What is real data and what is not

| Figure | What it shows | Real data? |
|---|---|---|
| fig1, fig2, fig3 | simulations of the model with illustrative parameters | No, pure model output |
| fig4 | numerical error of Euler and RK4 against a reference solution | No, a math check |
| fig5 | linearized model against the nonlinear model | No, a math check |
| fig6 | step size at which Euler becomes unstable | No, a math check |
| fig7 (demo) | a fit to synthetic data that I generated to test the code | No, fake data, labeled as such in the figure |

So **no real data has been used so far.** The real-data steps (the PMData fit and the OpenPowerlifting fit) are written and tested, but they need the downloaded files. Until you run them, "open data exists and fits into the model" is true, while "the model was checked against data" is not.

Numbers such as "about 6% muscle gain" or "best is 3 workouts per week" are consequences of the assumed parameters, not findings about real people.

## 1. The assignment and how the topic fits

The statement, in English: *find a mathematical ODE model on some topic, with at least 3 equations, such that open-source data can be found and we can apply existence and uniqueness theorems.*

| Requirement | How the model meets it | Where to show it |
|---|---|---|
| ODE model on a topic | How protein intake and training change muscle mass over weeks | `model.py` |
| At least 3 equations | 4 equations: recent protein, recent workouts, tiredness, muscle | `model.py`, function `rhs` |
| Open-source data | PMData (daily training load and self-reported fatigue), OpenPowerlifting (bodyweight and totals across careers) | `data_fit.py` |
| Existence and uniqueness applicable | Smooth right side on each day, so Picard-Lindelöf applies, and the solution stays in a bounded box, so it exists for all time | section 3 below, `tests.py`, `analysis.py` |
| Extra: nonlinear and linear versions | Nonlinear system, and its linearization at the steady state | `model.py` functions `jacobian`, `linear_system` |

One honest sentence to say out loud: *protein grams together with training and muscle over time is not available as open data that I found, so the protein effect is explored with the model, while the tiredness equation and the muscle time scale are checked against real data.*

## 2. The model in plain words

Four things change over time (time is in days):

| Symbol | Name | Meaning |
|---|---|---|
| $P$ | recent protein | what your body has had from food lately |
| $W$ | recent workouts | how much you trained lately |
| $T$ | tiredness | builds up with training, fades over days |
| $M$ | muscle mass (kg) | what we care about |

Inputs you choose: protein eaten per day $r$ (grams), and workouts $u(t)$ (1 on a training day, 0 on a rest day).

Each equation comes from one sentence:

1. *Recent protein goes up with what you eat and fades as your body uses it.* $\dot P = r - k_P P$
2. *Recent workouts jump with each session and fade in a day or two.* $\dot W = u(t) - k_W W$
3. *Tiredness jumps with each session and fades more slowly.* $\dot T = c\,u(t) - k_T T$
4. *Muscle grows when you have protein and have trained, slows when you are too tired or near your natural limit, and slowly breaks down.*

$$
\dot M = a\,\underbrace{\frac{P}{K+P}}_{\text{protein helps, with diminishing returns}}\cdot\underbrace{\frac{1+\beta W}{1+\eta T^{2}}}_{\text{training helps, tiredness hurts}}\cdot\underbrace{\Big(1-\frac{M}{M_{\max}}\Big)}_{\text{natural limit}}\;-\;b\,M
$$

Why these shapes:

- $\frac{P}{K+P}$ rises quickly and then flattens. That is "more protein helps, but less and less".
- $\frac{1}{1+\eta T^2}$ is close to 1 when you are fresh and drops when you are very tired. Using $T^2$ means a little tiredness does almost nothing and a lot hurts, which is what creates a best amount of training.
- $(1-M/M_{\max})$ makes growth slow down as you approach a ceiling.
- $-bM$ is slow natural breakdown.

Performance is an output, not a fifth equation: $\text{performance change}(\%) = 100\,(M/M_0-1) - \rho\,T$. Muscle helps, tiredness hurts, which gives the "worse before better" first weeks.

Parameters in `Params` are illustrative: they give a few percent muscle gain in 12 weeks and recover sensible shapes. They are not fitted yet.

## 3. The math, step by step

### 3.1 Existence and uniqueness

Write the system as $\dot y = f(y,u_d,r)$ with $y=(P,W,T,M)$. On day $d$ the workout $u_d$ is a constant, so on each day we have an ordinary autonomous initial value problem.

1. **Smoothness.** $f$ is made of polynomials and of $\frac{P}{K+P}$ and $\frac{1}{1+\eta T^2}$. The denominators are positive for $P\ge 0$, since $K>0$ and $1+\eta T^2\ge 1$. So $f\in C^1$, hence locally Lipschitz.
2. **Picard-Lindelöf.** For each initial state there is a unique local solution on each day.
3. **Invariant box.** The solution stays in $P,W,T\ge 0$ and $0\le M\le M_{\max}$:
   - $P,W,T$ solve linear equations. For example $P(t)=\frac rk+(P_0-\frac rk)e^{-kt}\ge\min(P_0,\frac rk)\ge0$. Same for $W$ and $T$.
   - At $M=0$ we have $\dot M = a\varphi g\ge 0$, so $M$ cannot go below 0. At $M=M_{\max}$ we have $\dot M=-bM_{\max}<0$, so $M$ cannot exceed $M_{\max}$.
4. **No blow-up.** All four variables are bounded: $P\le \max(P_0, r/k_P)$, $W\le 1/k_W$ (if $P_0$ and $W_0$ start within bounds), $T\le c/k_T$, $M\le M_{\max}$. A solution that stays bounded cannot leave every compact set in finite time, so it exists for the whole day. Gluing the days gives a solution for all $t\ge0$.
5. **A concrete Lipschitz constant** on the box. Each entry of the Jacobian is bounded, for example $|\partial_P f_4|\le a(1+\beta W_{\max})/K$, and $\max_T\frac{2\eta T}{(1+\eta T^2)^2}\le 0.65\sqrt\eta$. Taking the Frobenius norm of the bounds gives $L\le 2.26$. The code estimates the largest Jacobian norm on the box by sampling and gets $2.01$, which is below the bound. With a Lipschitz constant, Gronwall's lemma gives continuous dependence: $|y_1(t)-y_2(t)|\le e^{Lt}|y_1(0)-y_2(0)|$.

### 3.2 Steady state

With constant averages $r$ and $\bar u$ (for example $\bar u=3/7$ for three workouts per week):

$$
P^*=\frac{r}{k_P},\quad W^*=\frac{\bar u}{k_W},\quad T^*=\frac{c\bar u}{k_T},\quad M^*=\frac{a\Phi}{b+a\Phi/M_{\max}},\quad
\Phi=\frac{P^*}{K+P^*}\cdot\frac{1+\beta W^*}{1+\eta T^{*2}}
$$

$M^*$ comes from $\dot M=0$: $a\Phi(1-M/M_{\max})=bM$ is linear in $M$, so there is exactly one steady muscle level in $[0,M_{\max}]$.

For 120 g protein and 3 workouts per week the code gives $(P^*,W^*,T^*,M^*)=(60,\,0.612,\,1.714,\,31.92)$.

### 3.3 Linearization

Let $p,w,\tau,m$ be deviations from the steady state. The Jacobian at the steady state is lower triangular:

$$
A=\begin{pmatrix}
-k_P&0&0&0\\
0&-k_W&0&0\\
0&0&-k_T&0\\
G_P&G_W&-G_T&-\lambda
\end{pmatrix},\qquad \dot z=Az,\quad z(t)=e^{At}z(0)
$$

with $\lambda=b+\frac{a\Phi}{M_{\max}}$. The first three equations do not depend on muscle at all, so the matrix is triangular and the eigenvalues are the diagonal entries. For our numbers they are $-2,\,-0.7,\,-0.25,\,-0.0344$, all negative, so the steady state is stable: after a disturbance the system returns.

The numbers in the last row are $G_P=0.00063$, $G_W=0.14007$, $G_T=0.04771$, $\lambda=0.0344$. Reading them: workouts help muscle most ($G_W$), tiredness hurts ($-G_T$), and an extra bit of protein helps a little at this level of protein ($G_P$) because the protein effect has already flattened.

The muscle relaxation rate $0.0344$ per day means a half-life of about 20 days. The other three rates are much faster, so the system is **stiff**: the ratio of fastest to slowest is about 58.

### 3.4 Numerical methods

- **Euler:** $y_{n+1}=y_n+hf(y_n)$. First order: halving the step halves the error.
- **RK4:** four evaluations per step. Fourth order: halving the step divides the error by 16.
- **RK45** (SciPy): adaptive step, used as a high-accuracy reference.
- **Stability.** For $\dot y=-ky$, Euler needs $h<2/k$. The fastest rate here is $k_P=2$, so Euler needs steps below 1 day. At $h=1.1$ days the test solution grows to 26.6 after 20 days instead of decaying, and at $h=1.5$ it reaches 8192. This is the stiffness effect of having one fast and one slow time scale.
- Because the workout input is constant within each day, all methods take steps that never straddle a day boundary, so the order of accuracy is not damaged by the on/off switching.

## 4. The code, file by file

| File | What it does | Math it implements |
|---|---|---|
| `model.py` | parameters, the 4 equations `rhs`, analytic `jacobian`, `equilibrium`, `linear_system`, weekly workout patterns | sections 2, 3.2, 3.3 |
| `solvers.py` | `euler_step`, `rk4_step`, `integrate_fixed` (day by day), `integrate_rk45` (SciPy, day by day) | section 3.4 |
| `analysis.py` | invariance check, Lipschitz estimate and bound, convergence study, Euler stability demo, linearization vs nonlinear, parameter sweeps | sections 3.1, 3.3, 3.4 |
| `experiments.py` | runs everything, prints results, saves figures 1 to 6 | all |
| `Home.py`, `pages/`, `appcommon.py` | the interactive app: every number on its pages comes from the files above | all |
| `app_smoke_test.py` | opens every page without a browser and checks that it runs | proof the app works |
| `data_fit.py` | PMData tiredness fit, OpenPowerlifting career fit, synthetic demo data | section 5 |
| `tests.py` | 9 self-checks that the code matches the math | proof that code is right |

How the code is organized, in one paragraph: `rhs` is the right side $f$. A solver takes `rhs` and steps it forward. The workout schedule is a function of the day, so each day has a constant input. Everything else (equilibrium, Jacobian, sweeps) is built on those pieces.

How you know the code is right, from `tests.py`:

1. The steady state makes `rhs` equal to zero.
2. The analytic Jacobian matches finite differences.
3. The matrix $A$ is triangular with all eigenvalues negative.
4. The solution stays in the invariant box for extreme inputs (40 g with 7 workouts, 250 g with none).
5. The sampled Lipschitz value stays below the analytic bound.
6. Euler converges with order about 1 and RK4 with order about 4.
7. RK4 and RK45 agree to $10^{-6}$.
8. The linearization error is small for small disturbances and grows with the disturbance.
9. The exact formula for tiredness used in the data fit matches the ODE solution.

## 5. Data

### Tiredness from PMData

On a day with constant workout load, the tiredness equation can be solved exactly: $T_{d+1}=T_d e^{-k_T}+u_d\,\frac{1-e^{-k_T}}{k_T}$. The fit finds $k_T$ and a line $\text{fatigue score}=\text{offset}+\text{slope}\cdot T$ that best matches the self-reported fatigue (1 to 5 scale), with the daily load as input.

Notes to say honestly:

- $c$ and the slope cannot be separated (making $c$ twice as large and the slope half as large gives the same predictions), so $c=1$ is fixed and the slope absorbs the scale.
- It was tested on synthetic data only: the fit recovered $k_T=0.3505$ when the true value was $0.35$.
- The loader looks for columns by keyword (exertion, duration, fatigue, time or date) and prints the column names if it fails. Check the real file names and columns after downloading, since I could not access the dataset from here.

Run: `python data_fit.py pmdata --srpe <srpe.csv> --wellness <wellness.csv>`

### Muscle time scale from OpenPowerlifting

For each lifter with at least 8 meets, the code fits $\text{total}(t)=\text{total}_0+\text{gain}\,(1-e^{-\text{rate}\,t})$, the same shape as the model's relaxation $e^{-\lambda t}$. The median rate gives a half-life of progress in days, to compare with the model's $\lambda=0.0344$ per day (half-life about 20 days).

I expect real careers to progress more slowly than 20 days. If so, that is a useful result, not a failure: it tells you to rescale $a$ and $b$ so that $\lambda$ matches the data. The synthetic test recovered the rate $0.00328$ against a true $0.00333$.

Run: `python data_fit.py powerlifting --csv <openpowerlifting.csv>`

Try everything without real data: `python data_fit.py demo` (clearly labeled synthetic).

## 6. Results from the code (`results.txt`)

- Steady state for 120 g and 3 workouts per week: $(60,\,0.612,\,1.714,\,31.92)$.
- Eigenvalues: $-2,\,-0.7,\,-0.25,\,-0.0344$. Stiffness ratio about 58.
- Observed order: Euler 1.06, RK4 4.11.
- Linearization, with protein, workouts and tiredness disturbed (the muscle equation is exactly linear in $M$ itself, so disturbing $M$ would prove nothing): the linear model is off by 4% of the muscle response for a 10% disturbance, 17% for 50%, 26% for 100% and 33% for 200%. So linearization is good for small disturbances and gets worse for large ones, as it should.
- Muscle change after 12 weeks at 120 g protein, for 0 to 7 workouts per week: $0.7,\,3.5,\,5.3,\,6.0,\,5.6,\,4.8,\,3.5,\,1.9$ percent. Best is 3 per week at every protein level tried.
- Protein, at 3 workouts per week: 40 g gives $-0.5\%$, 80 g gives $4.2\%$, 120 g gives $6.0\%$, 200 g gives $7.4\%$, 250 g gives $7.8\%$. Diminishing returns.

Figures: `figures/fig1_time_series.png` (the main picture), `fig2_sessions_sweep.png`, `fig3_heatmap.png`, `fig4_convergence.png`, `fig5_linearization.png`, `fig6_euler_stability.png`.

## 7. Questions you may get

**Why four equations and not one?** Muscle depends on what you ate and did recently, not just today. $P$ and $W$ are memory variables with different forgetting times, and $T$ is the cost of training. The best amount of training only appears because $W$ helps and $T$ hurts on different time scales.

**Why is it nonlinear?** Protein has diminishing returns ($\frac{P}{K+P}$), tiredness acts squared, and the three effects multiply each other and the natural limit.

**Is the steady state unique?** Yes: $P^*,W^*,T^*$ are explicit, and $M^*$ solves a linear equation in $[0,M_{\max}]$.

**Why did you linearize, and is it accurate?** The linear system can be solved exactly with the matrix exponential and shows stability through its eigenvalues. It is accurate for small disturbances (off by 4% of the response for a 10% disturbance) and gets worse as the disturbance grows (33% at 200%), because the protein saturation and the tiredness square are curved.

**Why RK4 and not Euler?** RK4 costs four function evaluations per step instead of one, but it is fourth order against first, so it reaches the same accuracy with far fewer steps. Euler also needs steps under 1 day for stability because of the fast protein rate.

**What does the piecewise workout input do to the theorem?** Nothing, since we apply the theorem on each day where the input is constant and glue the pieces.

**What data do you actually use?** PMData for the tiredness equation (training load in, self-reported fatigue out) and OpenPowerlifting for the muscle time scale.

**What can't the model say?** See the next section.

## 8. Honest limits

1. The parameters are illustrative. Only $k_T$ and the muscle time scale can be fitted to the open data I found.
2. Protein effects are model scenarios. I did not find open data with protein grams, training and muscle together.
3. Muscle mass is not directly measured in either dataset. Bodyweight is a rough stand-in, and the powerlifting total mixes muscle and skill.
4. "Training every day is worse" comes from my choice of the $\frac{1}{1+\eta T^2}$ form. It matches the idea of overtraining, but the strength of the effect is an assumption.
5. The linear system treats workouts as a steady weekly average, not a daily schedule.
6. `data_fit.py` was tested on synthetic files only. Real files may need small changes to column names.
7. Figure 1's top panel is a flat line: protein intake is constant and the system starts at its steady state, so recent protein never changes in that scenario.
8. "3 workouts per week is best" holds for every way of spreading the sessions that I tried (3 spread out: 5.95 to 6.0%, 4 spread out: 5.73%, 3 back to back: 5.44%, 2 spread out: 5.28%), but how big the differences are depends on the assumed $\beta$ and $\eta$.
9. PMData's own description is inconsistent about its size (12 people for 3 months on the dataset page, 16 people for 5 months in the paper), so check what the download contains.
