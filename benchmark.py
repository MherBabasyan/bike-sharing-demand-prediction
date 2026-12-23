import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import GradientBoostingRegressor, HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, root_mean_squared_error, r2_score


def load_data():
    df = pd.read_csv("bike_sharing.csv", parse_dates=["date"])
    df.index = df.pop("date") + pd.to_timedelta(df.hour, unit="h")
    df = df.sort_index()
    assert df.index.is_unique and not df.isna().any().any()
    assert (df.casual + df.registered == df["count"]).all()
    X = df.drop(columns=["casual", "registered", "count"])
    y = df["count"]
    train = X.index < "2012-10-01"
    return X[train], X[~train], y[train], y[~train]


def compare():
    X, test, y, actual = load_data()
    models = {
        "Training mean": DummyRegressor(),
        "Linear regression": LinearRegression(),
        "Random forest": RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=2),
        "Histogram boosting": HistGradientBoostingRegressor(max_iter=300, early_stopping=False, random_state=42),
        "Gradient boosting": GradientBoostingRegressor(n_estimators=600, max_depth=6,
                                                        subsample=0.5, random_state=42),
    }
    scores = []
    predictions = pd.DataFrame({"Observed": actual})
    for name, model in models.items():
        pred = model.fit(X, y).predict(test)
        predictions[name] = pred
        scores.append([name, root_mean_squared_error(actual, pred),
                       mean_absolute_error(actual, pred), r2_score(actual, pred)])
    results = pd.DataFrame(scores, columns=["Model", "RMSE", "MAE", "R2"])
    return results.set_index("Model").sort_values("RMSE"), predictions


def plot_profile(predictions):
    hourly = predictions.groupby(predictions.index.hour).mean()
    fig, ax = plt.subplots(figsize=(9, 4), layout="constrained")
    for name, color in zip(["Observed", "Histogram boosting", "Random forest"],
                           ["#102940", "#009586", "#ce5b27"]):
        ax.plot(hourly.index, hourly[name], label=name, color=color, lw=2.4, marker=".")
    ax.set(xlabel="Hour of day", ylabel="Mean rentals per hour", xticks=range(0, 24, 2))
    ax.set_title("Washington, DC   /   October to December 2012", loc="left", weight="bold")
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", alpha=.2)
    ax.legend(frameon=False)
    fig.savefig("hourly-demand.png", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    results, predictions = compare()
    print(results.round(3))
    results.to_csv("scores.csv", float_format="%.3f")
    plot_profile(predictions)
