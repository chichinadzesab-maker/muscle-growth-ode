import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.optimize import least_squares

FIGURES = Path(__file__).parent / "figures"


def find_column(frame, options):
    lowered = {name: name.lower() for name in frame.columns}
    for keywords in options:
        for name, text in lowered.items():
            if all(word in text for word in keywords):
                return name
    raise KeyError(f"none of {options} found in columns {list(frame.columns)}")


def to_day(series):
    return pd.to_datetime(series, utc=True, errors="coerce").dt.tz_localize(None).dt.normalize()


def load_pmdata_daily(srpe_path, wellness_path):
    srpe = pd.read_csv(srpe_path)
    wellness = pd.read_csv(wellness_path)
    session_date = find_column(srpe, [("end", "time"), ("date",), ("time",)])
    exertion = find_column(srpe, [("exertion",), ("rpe",)])
    duration = find_column(srpe, [("duration",)])
    wellness_date = find_column(wellness, [("time",), ("date",)])
    fatigue = find_column(wellness, [("fatigue",)])

    sessions = pd.DataFrame(
        {
            "day": to_day(srpe[session_date]),
            "load": srpe[exertion].astype(float) * srpe[duration].astype(float),
        }
    )
    daily_load = sessions.groupby("day")["load"].sum()
    reports = pd.DataFrame(
        {"day": to_day(wellness[wellness_date]), "fatigue": wellness[fatigue].astype(float)}
    )
    daily_fatigue = reports.groupby("day")["fatigue"].mean()

    index = pd.date_range(
        min(daily_load.index.min(), daily_fatigue.index.min()),
        max(daily_load.index.max(), daily_fatigue.index.max()),
        freq="D",
    )
    daily = pd.DataFrame(index=index)
    daily["load"] = daily_load.reindex(index).fillna(0.0)
    daily["fatigue"] = daily_fatigue.reindex(index)
    scale = daily["load"][daily["load"] > 0].quantile(0.9)
    daily["u"] = daily["load"] / scale
    return daily


def tiredness_path(u, k_t):
    decay = np.exp(-k_t)
    gain = (1.0 - decay) / k_t
    T = np.zeros(len(u))
    for day in range(1, len(u)):
        T[day] = T[day - 1] * decay + u[day - 1] * gain
    return T


def fit_tiredness(daily):
    u = daily["u"].to_numpy()
    observed = daily["fatigue"].to_numpy()
    mask = ~np.isnan(observed)

    def residuals(theta):
        k_t, offset, slope = theta
        return offset + slope * tiredness_path(u, k_t)[mask] - observed[mask]

    best = None
    for k_start in (0.05, 0.25, 0.7, 1.5):
        start = [k_start, float(np.nanmean(observed)), 0.5]
        fit = least_squares(residuals, start, bounds=([0.01, 0.0, 0.0], [3.0, 6.0, 50.0]))
        if best is None or fit.cost < best.cost:
            best = fit
    total = float(np.sum((observed[mask] - observed[mask].mean()) ** 2))
    return {
        "k_t": float(best.x[0]),
        "offset": float(best.x[1]),
        "slope": float(best.x[2]),
        "rmse": float(np.sqrt(np.mean(best.fun**2))),
        "r2": 1.0 - float(np.sum(best.fun**2)) / total,
        "n_reports": int(mask.sum()),
    }


def tiredness_figure(daily, result, synthetic=False):
    T = tiredness_path(daily["u"].to_numpy(), result["k_t"])
    predicted = result["offset"] + result["slope"] * T
    fig, axes = plt.subplots(2, 1, figsize=(9, 6), sharex=True)
    axes[0].bar(daily.index, daily["load"], color="#6250d6")
    axes[0].set_ylabel("daily training load")
    axes[1].plot(daily.index, daily["fatigue"], "o", color="#898781", label="reported fatigue")
    axes[1].plot(daily.index, predicted, color="#e34948", label="model")
    axes[1].set_ylabel("fatigue score")
    axes[1].legend(frameon=False)
    prefix = "SYNTHETIC DATA, NOT REAL: " if synthetic else ""
    fig.suptitle(f"{prefix}k_T = {result['k_t']:.2f} per day, R2 = {result['r2']:.2f}")
    fig.tight_layout()
    return fig


def plot_tiredness_fit(daily, result, path, synthetic=False):
    fig = tiredness_figure(daily, result, synthetic)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def prepare_career_table(csv_path, min_meets=8):
    columns = ["Name", "Sex", "Event", "Equipment", "Age", "BodyweightKg", "TotalKg", "Date"]
    frame = pd.read_csv(csv_path, usecols=columns, low_memory=False)
    frame = frame[(frame["Event"] == "SBD") & (frame["Equipment"] == "Raw")]
    frame = frame.dropna(subset=["TotalKg", "BodyweightKg", "Date"])
    frame = frame[frame["TotalKg"] > 0].copy()
    frame["Date"] = pd.to_datetime(frame["Date"])
    counts = frame.groupby("Name")["Date"].transform("count")
    frame = frame[counts >= min_meets].sort_values(["Name", "Date"])
    first = frame.groupby("Name")["Date"].transform("min")
    frame["days"] = (frame["Date"] - first).dt.days
    return frame.reset_index(drop=True)


def fit_career_curve(days, totals):
    start_total = totals[0]

    def residuals(theta):
        gain, rate = theta
        return start_total + gain * (1.0 - np.exp(-rate * days)) - totals

    best = None
    for rate_start in (0.001, 0.003, 0.01):
        guess = max(totals.max() - start_total, 1.0)
        fit = least_squares(residuals, [guess, rate_start], bounds=([0.0, 1e-5], [1000.0, 0.5]))
        if best is None or fit.cost < best.cost:
            best = fit
    return float(best.x[0]), float(best.x[1])


def career_rates(table, max_lifters=500, min_span_days=365):
    rates = []
    for _, group in table.groupby("Name"):
        days = group["days"].to_numpy(dtype=float)
        totals = group["TotalKg"].to_numpy(dtype=float)
        if days.max() < min_span_days:
            continue
        gain, rate = fit_career_curve(days, totals)
        rates.append(rate)
        if len(rates) >= max_lifters:
            break
    return np.array(rates)


def make_demo_data(directory, seed=1):
    rng = np.random.default_rng(seed)
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)

    days = pd.date_range("2024-01-01", periods=120, freq="D")
    pattern = np.array([1, 0, 1, 0, 1, 0, 0])
    load = pattern[np.arange(120) % 7] * rng.uniform(300, 900, size=120)
    true_k = 0.35
    scale = np.quantile(load[load > 0], 0.9)
    T = tiredness_path(load / scale, true_k)
    fatigue = np.clip(np.round(1.5 + 1.2 * T + rng.normal(0, 0.4, size=120)), 1, 5)

    sessions = pd.DataFrame(
        {
            "end_date_time": days[load > 0].strftime("%Y-%m-%dT18:00:00.000"),
            "activity_names": "weights",
            "perceived_exertion": rng.integers(5, 9, size=int((load > 0).sum())),
            "duration_min": 0.0,
        }
    )
    sessions["duration_min"] = np.round(load[load > 0] / sessions["perceived_exertion"])
    sessions.to_csv(directory / "srpe.csv", index=False)
    pd.DataFrame(
        {"effective_time_frame": days.strftime("%Y-%m-%dT08:00:00.000"), "fatigue": fatigue}
    ).to_csv(directory / "wellness.csv", index=False)

    rows = []
    true_rate = 1.0 / 300.0
    for lifter in range(60):
        meets = rng.integers(8, 16)
        offsets = np.sort(rng.choice(np.arange(0, 1100), size=meets, replace=False))
        offsets[0] = 0
        start = rng.uniform(250, 450)
        gain = rng.uniform(60, 160)
        totals = start + gain * (1 - np.exp(-true_rate * offsets)) + rng.normal(0, 6, size=meets)
        for offset, total in zip(offsets, totals):
            rows.append(
                {
                    "Name": f"Lifter {lifter}",
                    "Sex": "M",
                    "Event": "SBD",
                    "Equipment": "Raw",
                    "Age": 25,
                    "BodyweightKg": 82.0,
                    "TotalKg": round(total, 1),
                    "Date": (pd.Timestamp("2019-01-01") + pd.Timedelta(days=int(offset))).strftime("%Y-%m-%d"),
                }
            )
    pd.DataFrame(rows).to_csv(directory / "openpowerlifting_demo.csv", index=False)
    return true_k, true_rate


def run_pmdata(srpe_path, wellness_path, figure_name="fig7_tiredness_fit.png", synthetic=False):
    daily = load_pmdata_daily(srpe_path, wellness_path)
    result = fit_tiredness(daily)
    FIGURES.mkdir(exist_ok=True)
    plot_tiredness_fit(daily, result, FIGURES / figure_name, synthetic)
    print("tiredness fit:", {key: round(value, 4) for key, value in result.items()})
    return result


def run_powerlifting(csv_path):
    table = prepare_career_table(csv_path)
    rates = career_rates(table)
    half_lives = np.log(2.0) / rates
    print("lifters fitted:", len(rates))
    print("median rate per day:", round(float(np.median(rates)), 5))
    print("median half-life of progress (days):", round(float(np.median(half_lives)), 1))
    return rates


def main():
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command", required=True)
    pm = sub.add_parser("pmdata")
    pm.add_argument("--srpe", required=True)
    pm.add_argument("--wellness", required=True)
    pl = sub.add_parser("powerlifting")
    pl.add_argument("--csv", required=True)
    demo = sub.add_parser("demo")
    demo.add_argument("--dir", default="demo_data")
    args = parser.parse_args()

    if args.command == "pmdata":
        run_pmdata(args.srpe, args.wellness)
    elif args.command == "powerlifting":
        run_powerlifting(args.csv)
    else:
        true_k, true_rate = make_demo_data(args.dir)
        print("SYNTHETIC DATA, true tiredness rate:", true_k, "true career rate:", round(true_rate, 5))
        run_pmdata(Path(args.dir) / "srpe.csv", Path(args.dir) / "wellness.csv", "fig7_demo_tiredness_fit.png", synthetic=True)
        run_powerlifting(Path(args.dir) / "openpowerlifting_demo.csv")


if __name__ == "__main__":
    main()
