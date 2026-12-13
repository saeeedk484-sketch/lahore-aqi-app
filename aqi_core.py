"""Core ML logic for the Lahore AQI app (same pipeline as Stage 2: cleaning -> features -> tuned SVR)."""
from datetime import date as _date
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR

TARGET = "aqi_pm2.5"
HERE = Path(__file__).parent
DATA_PATH = HERE / "lahore_aqi_2019_to_2023.csv"

# Best hyper-parameters found in Stage 2 (RandomizedSearchCV + TimeSeriesSplit, seed 42)
SVR_PARAMS = dict(C=162.3776739188721, gamma=0.0026366508987303583, epsilon=0.05)

AQI_BANDS = [  # (upper limit, label, colour)
    (50, "Good", "#2ecc71"),
    (100, "Moderate", "#f1c40f"),
    (150, "Unhealthy for Sensitive Groups", "#e67e22"),
    (200, "Unhealthy", "#e74c3c"),
    (300, "Very Unhealthy", "#8e44ad"),
    (10_000, "Hazardous", "#7f1d1d"),
]


def aqi_category(v):
    for lim, label, colour in AQI_BANDS:
        if v <= lim:
            return label, colour
    return AQI_BANDS[-1][1], AQI_BANDS[-1][2]


# ------------------------------------------------------------------ data
def load_data():
    df = pd.read_csv(DATA_PATH, encoding="utf-8-sig")
    df["date"] = pd.to_datetime(df["date"], format="%d-%m-%y")
    return df.sort_values("date").set_index("date")


def clean_data(df):
    df = df.copy()
    bad = {
        "max_temp_f": (None, 125), "max_dew_point_f": (None, 100),
        "max_wind_speed_mph": (None, 60), "max_pressure_in": (25, 32),
        "avg_pressure_in": (25, 32), "min_pressure_in": (25, 32),
    }
    for col, (lo, hi) in bad.items():
        if lo is not None:
            df.loc[df[col] < lo, col] = np.nan
        if hi is not None:
            df.loc[df[col] > hi, col] = np.nan
    weather = [c for c in df.columns if c != TARGET]
    df[weather] = df[weather].interpolate(limit=5, limit_direction="both")
    df[weather] = df[weather].fillna(df[weather].median())
    return df


def make_features(df):
    d = df.copy()
    aqi_f = d[TARGET].interpolate(limit=3)
    d["aqi_today"] = aqi_f
    for k in (1, 2, 6, 13):
        d[f"aqi_lag{k}"] = aqi_f.shift(k)
    d["aqi_roll3"] = aqi_f.rolling(3).mean()
    d["aqi_roll7"] = aqi_f.rolling(7).mean()
    d["aqi_roll7_std"] = aqi_f.rolling(7).std()
    d["temp_range"] = d["max_temp_f"] - d["min_temp_f"]
    d["humid_range"] = d["max_humidity_percent"] - d["min_humidity_percent"]
    d["temp_dew_gap"] = d["avg_temp_f"] - d["avg_dew_point_f"]
    d["month_sin"] = np.sin(2 * np.pi * d.index.month / 12)
    d["month_cos"] = np.cos(2 * np.pi * d.index.month / 12)
    d["doy_sin"] = np.sin(2 * np.pi * d.index.dayofyear / 365)
    d["doy_cos"] = np.cos(2 * np.pi * d.index.dayofyear / 365)
    d["y_next"] = d[TARGET].shift(-1)
    d = d.drop(columns=[TARGET]).dropna()
    return d.drop(columns="y_next"), d["y_next"]


def build_model():
    return Pipeline([("sc", StandardScaler()), ("m", SVR(**SVR_PARAMS))])


def metrics(y, p):
    return {"MAE": mean_absolute_error(y, p),
            "RMSE": float(np.sqrt(mean_squared_error(y, p))),
            "R2": r2_score(y, p)}


def feature_group(name):
    if name.startswith("aqi"):
        return "AQI history (persistence)"
    if "temp" in name and "dew" not in name:
        return "Temperature"
    if "dew" in name or "humid" in name:
        return "Humidity / dew point"
    if "wind" in name:
        return "Wind speed"
    if "pressure" in name:
        return "Atmospheric pressure"
    return "Season (month / day of year)"


def train_all():
    """Train on the first 80 % (chronological), evaluate on the last 20 %."""
    raw = load_data()
    df = clean_data(raw)
    X, y = make_features(df)
    split = int(len(X) * 0.8)
    X_tr, X_te, y_tr, y_te = X.iloc[:split], X.iloc[split:], y.iloc[:split], y.iloc[split:]
    model = build_model().fit(X_tr, y_tr)
    pred = model.predict(X_te)
    base = X_te["aqi_today"].values

    pi = permutation_importance(model, X_te, y_te, n_repeats=10, random_state=42,
                                scoring="neg_root_mean_squared_error", n_jobs=1)
    imp = pd.DataFrame({"feature": X.columns, "importance": pi.importances_mean,
                        "std": pi.importances_std}).sort_values("importance", ascending=False)
    imp["group"] = imp["feature"].map(feature_group)

    # typical daily max/min offsets around the daily mean (used to complete the model's inputs)
    off = {
        "dew_max": (df.max_dew_point_f - df.avg_dew_point_f).median(),
        "dew_min": (df.min_dew_point_f - df.avg_dew_point_f).median(),
        "hum_max": (df.max_humidity_percent - df.avg_humidity_percent).median(),
        "hum_min": (df.min_humidity_percent - df.avg_humidity_percent).median(),
        "wind_max": (df.max_wind_speed_mph - df.avg_wind_speed_mph).median(),
        "wind_min": (df.min_wind_speed_mph - df.avg_wind_speed_mph).median(),
        "pres_max": (df.max_pressure_in - df.avg_pressure_in).median(),
        "pres_min": (df.min_pressure_in - df.avg_pressure_in).median(),
    }
    return dict(model=model, X=X, y=y, X_te=X_te, y_te=y_te, pred=pred, base=base,
                m_model=metrics(y_te, pred), m_base=metrics(y_te, base),
                importance=imp, offsets=off, columns=list(X.columns), df=df,
                split_date=X_te.index.min())


# ------------------------------------------------------------------ user inputs -> model features
def dew_point_c(t_c, rh):
    """Magnus approximation for dew point (deg C)."""
    a, b = 17.62, 243.12
    g = np.log(max(rh, 1.0) / 100.0) + a * t_c / (b + t_c)
    return b * g / (a - g)


def build_row(inp, off, columns):
    """inp: dict with date, aqi_today, aqi_lag1, aqi_lag2, aqi_roll7, [aqi_lag6], [aqi_lag13],
    temp_c, swing_c, rh, wind_kmh, pres_hpa"""
    t_f = inp["temp_c"] * 9 / 5 + 32
    swing_f = inp["swing_c"] * 9 / 5
    dew_f = dew_point_c(inp["temp_c"], inp["rh"]) * 9 / 5 + 32
    dew_f = min(dew_f, t_f)
    wind = inp["wind_kmh"] / 1.609344
    pres = inp["pres_hpa"] * 0.0295300
    rh = inp["rh"]
    a0, a1, a2, r7 = inp["aqi_today"], inp["aqi_lag1"], inp["aqi_lag2"], inp["aqi_roll7"]
    lag6 = inp.get("aqi_lag6") if inp.get("aqi_lag6") is not None else r7
    lag13 = inp.get("aqi_lag13") if inp.get("aqi_lag13") is not None else r7
    std7 = inp.get("aqi_roll7_std")
    if std7 is None:
        std7 = float(np.std([a0, a1, a2, r7], ddof=1))
    d = inp["date"]
    hum_max, hum_min = min(rh + off["hum_max"], 100.0), max(rh + off["hum_min"], 0.0)
    r = {
        "max_temp_f": t_f + swing_f / 2, "avg_temp_f": t_f, "min_temp_f": t_f - swing_f / 2,
        "max_dew_point_f": dew_f + off["dew_max"], "avg_dew_point_f": dew_f,
        "min_dew_point_f": dew_f + off["dew_min"],
        "max_humidity_percent": hum_max, "avg_humidity_percent": rh, "min_humidity_percent": hum_min,
        "max_wind_speed_mph": wind + off["wind_max"], "avg_wind_speed_mph": wind,
        "min_wind_speed_mph": max(wind + off["wind_min"], 0.0),
        "max_pressure_in": pres + off["pres_max"], "avg_pressure_in": pres,
        "min_pressure_in": pres + off["pres_min"],
        "aqi_today": a0, "aqi_lag1": a1, "aqi_lag2": a2, "aqi_lag6": lag6, "aqi_lag13": lag13,
        "aqi_roll3": (a0 + a1 + a2) / 3, "aqi_roll7": r7, "aqi_roll7_std": std7,
        "temp_range": swing_f, "humid_range": hum_max - hum_min, "temp_dew_gap": t_f - dew_f,
        "month_sin": np.sin(2 * np.pi * d.month / 12), "month_cos": np.cos(2 * np.pi * d.month / 12),
        "doy_sin": np.sin(2 * np.pi * d.timetuple().tm_yday / 365),
        "doy_cos": np.cos(2 * np.pi * d.timetuple().tm_yday / 365),
    }
    return pd.DataFrame([r])[columns]


def predict(model, off, columns, inp):
    p = float(model.predict(build_row(inp, off, columns))[0])
    return float(np.clip(p, 0, 500))


def sweep(model, off, columns, inp, key, values):
    out = []
    for v in values:
        i = dict(inp); i[key] = v
        out.append(predict(model, off, columns, i))
    return np.array(out)
