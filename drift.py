"""Data-drift check: how different is a new file of bookings from the training data?

build_reference() summarises the training data once (used in the notebook).
compare() measures, for every input field, how far a new batch has moved away from that summary.

The shift score is the Population Stability Index (PSI), a standard drift measure:
    PSI = sum over bins of (share_new - share_train) * ln(share_new / share_train)
Common reading: below 0.10 small change, 0.10 to 0.25 moderate, above 0.25 large.
Small files give noisy PSI values, so the limits are raised by 2.5 * (bins - 1) / rows, which
covers the chance fluctuation of a same-distribution file.
"""
import numpy as np
import pandas as pd

N_BINS = 10            # quantile bins for numeric fields
MAX_DISCRETE = 15      # numeric fields with this many values or fewer are treated as categories
RARE_SHARE = 0.005     # categories below this share of the training data are grouped as "(other)"
OTHER = "(other)"
MIN_ROWS = 200         # below this the shift scores are too noisy to judge
MODERATE, LARGE = 0.10, 0.25
NOISE_FACTOR = 2.5     # PSI of a same-distribution sample is about chi-square(bins - 1) / rows
# Arrival date fields change with the season, so a file from one season always differs.
# They are shown but not counted in the verdict.
SEASONAL = ("arrival_date_month", "arrival_date_week_number", "arrival_date_day_of_month")


def _key(value):
    """Text key for a category (3.0 and 3 give the same key)."""
    if isinstance(value, (float, np.floating)) and float(value).is_integer():
        return str(int(value))
    return str(value)


def _is_categorical(series, col):
    return (not pd.api.types.is_numeric_dtype(series)) or col == "agent" \
        or series.nunique() <= MAX_DISCRETE


def _num(value):
    return f"{value:.3g}"


def psi(expected, actual, eps=1e-4):
    e = np.clip(np.asarray(expected, dtype=float), eps, None)
    a = np.clip(np.asarray(actual, dtype=float), eps, None)
    return float(np.sum((a - e) * np.log(a / e)))


def build_reference(X, test_scores=None):
    """Summary of the training inputs (small, JSON-friendly)."""
    ref = {"n_rows": int(len(X)), "columns": {}}
    for col in X.columns:
        s = X[col]
        if _is_categorical(s, col):
            share = s.map(_key).value_counts(normalize=True)
            props = {str(k): float(v) for k, v in share[share >= RARE_SHARE].items()}
            rest = 1.0 - sum(props.values())
            if rest > 1e-9:
                props[OTHER] = float(rest)
            ref["columns"][col] = {"kind": "categorical", "props": props}
        else:
            x = s.astype(float).to_numpy()
            edges = np.unique(np.quantile(x, np.linspace(0, 1, N_BINS + 1)))
            inner = edges[1:-1]
            counts = np.bincount(np.searchsorted(inner, x, side="left"),
                                 minlength=len(inner) + 1)
            ref["columns"][col] = {"kind": "numeric",
                                   "inner": [float(e) for e in inner],
                                   "props": [float(c) / len(x) for c in counts],
                                   "mean": float(x.mean())}
    ref["mean_test_score"] = None if test_scores is None else float(np.mean(test_scores))
    return ref


def _status(score, k, n, col):
    if col in SEASONAL:
        return "Seasonal"
    noise = NOISE_FACTOR * (k - 1) / n
    if score >= LARGE + noise:
        return "Large"
    if score >= MODERATE + noise:
        return "Moderate"
    return "OK"


def compare(ref, X, scores=None):
    """Compare a batch X (same columns as the training inputs) with the reference."""
    n = len(X)
    reliable = n >= MIN_ROWS
    rows = []
    for col, info in ref["columns"].items():
        if col not in X.columns:
            continue
        s = X[col]
        if info["kind"] == "categorical":
            cats = list(info["props"])
            expected = [info["props"][c] for c in cats]
            keys = s.map(_key)
            keys = keys.where(keys.isin(cats), OTHER)
            if OTHER not in cats:
                cats.append(OTHER)
                expected.append(0.0)
            share = keys.value_counts(normalize=True)
            actual = [float(share.get(c, 0.0)) for c in cats]
            i = int(np.argmax(np.abs(np.array(actual) - np.array(expected))))
            name = "rare or new values" if cats[i] == OTHER else f"{col} = {cats[i]}"
            detail = f"{name}: {actual[i]:.0%} of the file vs {expected[i]:.0%} in training"
        else:
            x = s.astype(float).to_numpy()
            idx = np.searchsorted(np.array(info["inner"]), x, side="left")
            counts = np.bincount(idx, minlength=len(info["props"]))
            expected = info["props"]
            actual = (counts / n).tolist()
            detail = f"average {_num(x.mean())} vs {_num(info['mean'])} in training"
        score = psi(expected, actual)
        status = _status(score, len(expected), n, col) if reliable else \
            ("Seasonal" if col in SEASONAL else "Too few rows")
        rows.append({"Field": col, "Shift score (PSI)": round(score, 3),
                     "Status": status, "What changed": detail})

    table = pd.DataFrame(rows, columns=["Field", "Shift score (PSI)", "Status", "What changed"])
    table = table.sort_values("Shift score (PSI)", ascending=False).reset_index(drop=True)
    large = table.loc[table["Status"] == "Large", "Field"].tolist()
    moderate = table.loc[table["Status"] == "Moderate", "Field"].tolist()
    if not reliable:
        verdict = "small"
    elif large:
        verdict = "large"
    elif moderate:
        verdict = "moderate"
    else:
        verdict = "ok"
    return {"n": n, "verdict": verdict, "table": table, "large": large, "moderate": moderate,
            "mean_score": None if scores is None else float(np.mean(scores)),
            "ref_mean_score": ref.get("mean_test_score")}
