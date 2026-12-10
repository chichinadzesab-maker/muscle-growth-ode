import sys
from pathlib import Path

ROOT = Path(__file__).parent
sys.path.insert(0, str(ROOT))

from streamlit.testing.v1 import AppTest

PAGES = [
    "Home.py",
    "pages/1_Model.py",
    "pages/2_Existence_and_Uniqueness.py",
    "pages/3_Simulation.py",
    "pages/4_Equilibrium_and_Linearization.py",
    "pages/5_Numerical_Methods.py",
    "pages/6_Data.py",
    "pages/7_Self_Checks.py",
    "pages/8_Guide.py",
]


def report(name, app):
    problems = [str(item.value) for item in app.exception]
    errors = [str(item.value) for item in app.error]
    status = "ok" if not problems else "EXCEPTION"
    print(f"{status:10s} {name}" + (f"  {problems}" if problems else "") + (f"  st.error: {errors}" if errors else ""))
    return not problems


def main():
    ok = True
    for page in PAGES:
        app = AppTest.from_file(str(ROOT / page), default_timeout=180).run()
        ok &= report(page, app)

    app = AppTest.from_file(str(ROOT / "pages/3_Simulation.py"), default_timeout=180).run()
    app.checkbox[0].check().run()
    ok &= report("Simulation with scenario B", app)
    app.selectbox[0].select("Euler").run()
    ok &= report("Simulation with Euler", app)
    app.selectbox[0].select("RK45 (adaptive, SciPy)").run()
    ok &= report("Simulation with RK45", app)
    clicked = [b for b in app.button if b.label == "Compute the heatmap"][0]
    clicked.click().run()
    ok &= report("Simulation heatmap", app)

    app = AppTest.from_file(str(ROOT / "pages/5_Numerical_Methods.py"), default_timeout=180).run()
    [b for b in app.button if b.label == "Run the convergence study"][0].click().run()
    ok &= report("Numerical methods convergence study", app)

    app = AppTest.from_file(str(ROOT / "pages/6_Data.py"), default_timeout=180).run()
    [b for b in app.button if b.label == "Generate synthetic files and fit them"][0].click().run()
    ok &= report("Data synthetic demo", app)

    app = AppTest.from_file(str(ROOT / "pages/7_Self_Checks.py"), default_timeout=180).run()
    [b for b in app.button if b.label == "Run all checks"][0].click().run()
    ok &= report("Self checks run", app)


    import tempfile

    import numpy as np

    from data_fit import make_demo_data
    from model import Params, equilibrium

    with tempfile.TemporaryDirectory() as directory:
        make_demo_data(directory)
        app = AppTest.from_file(str(ROOT / "pages/6_Data.py"), default_timeout=180).run()
        app.text_input(key="srpe_path").set_value(str(Path(directory) / "srpe.csv"))
        app.text_input(key="wellness_path").set_value(str(Path(directory) / "wellness.csv"))
        app.run()
        [b for b in app.button if b.label == "Fit tiredness to this participant"][0].click().run()
        ok &= report("Data page: PMData-format fit from file paths", app)
        fitted = app.session_state["pm_results"][-1]["k_t"]
        print("   fitted k_T from the synthetic files:", round(fitted, 4))
        [b for b in app.button if b.label == "Use this median k_T in the model"][0].click().run()
        ok &= report("Data page: use fitted k_T", app)
        in_state = app.session_state["params"].k_t
        print("   k_T stored in the model parameters:", round(in_state, 4))
        ok &= abs(in_state - fitted) < 1e-9

        app.text_input(key="pl_path").set_value(str(Path(directory) / "openpowerlifting_demo.csv"))
        app.run()
        [b for b in app.button if b.label == "Fit career curves"][0].click().run()
        ok &= report("Data page: OpenPowerlifting-format fit from a file path", app)
        before = app.session_state["params"]
        [b for b in app.button if b.label == "Apply the rescale to a and b"][0].click().run()
        ok &= report("Data page: rescale a and b", app)
        after = app.session_state["params"]
        same_steady_state = np.allclose(equilibrium(120.0, 3 / 7, before), equilibrium(120.0, 3 / 7, after))
        print("   a and b before:", round(before.a, 4), round(before.b, 5), " after:", round(after.a, 4), round(after.b, 5))
        print("   steady state unchanged by the rescale:", same_steady_state)
        ok &= same_steady_state

    print("ALL PAGES OK" if ok else "SOME PAGES FAILED")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
