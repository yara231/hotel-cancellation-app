import json
from datetime import date, timedelta

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
import xgboost as xgb

import features  # the saved pipeline needs features.add_features

st.set_page_config(page_title="Hotel Cancellation Risk", page_icon="🏨", layout="centered")


# ---------------------------------------------------------------- loading
@st.cache_resource
def load_artifacts():
    saved = joblib.load("final_model.joblib")
    explain_model = joblib.load("best_model.joblib")
    with open("schema.json") as f:
        schema = json.load(f)
    return saved["model"], saved["threshold"], explain_model, schema


try:
    model, THRESHOLD, best_model, SCHEMA = load_artifacts()
except Exception as e:
    st.error(f"Could not load the model files. Make sure final_model.joblib, "
             f"best_model.joblib, schema.json and features.py are next to app.py. ({e})")
    st.stop()

COLUMNS = SCHEMA["columns"]
CAT = SCHEMA["cat_cols"]
RANGES = SCHEMA["ranges"]
OPTIONS = SCHEMA["categorical"]
KNOWN_AGENTS = set(SCHEMA["known_agents"])

# The app must send exactly the columns the pipeline was trained on.
expected = getattr(best_model, "feature_names_in_", None)
if expected is not None and list(expected) != COLUMNS:
    st.error("The app's feature schema does not match the trained model. "
             "Re-create schema.json from the notebook.")
    st.stop()

READABLE = {
    "hotel": "Hotel", "lead_time": "Lead time (days)",
    "arrival_date_month": "Arrival month", "arrival_date_week_number": "Arrival week",
    "arrival_date_day_of_month": "Arrival day of month",
    "stays_in_weekend_nights": "Weekend nights", "stays_in_week_nights": "Week nights",
    "adults": "Adults", "children": "Children", "babies": "Babies", "meal": "Meal plan",
    "market_segment": "Market segment", "distribution_channel": "Distribution channel",
    "is_repeated_guest": "Repeated guest", "previous_cancellations": "Previous cancellations",
    "previous_bookings_not_canceled": "Previous completed stays",
    "reserved_room_type": "Reserved room type", "deposit_type": "Deposit type",
    "agent": "Travel agent ID", "customer_type": "Customer type",
    "adr": "Price per night (adr)", "total_of_special_requests": "Special requests",
    "total_nights": "Total nights", "total_guests": "Total guests",
    "adr_per_person": "Price per person", "has_agent": "Booked through an agent",
}


def rng(col):
    lo, hi = RANGES[col]
    return lo, hi


# ---------------------------------------------------------------- input form
st.title("🏨 Hotel Booking Cancellation Risk")
st.write("Enter the details known **when the booking is made**. The app estimates how likely "
         "the booking is to be canceled and explains which details drive the estimate.")

with st.form("booking"):
    st.subheader("Stay")
    c1, c2 = st.columns(2)
    hotel = c1.selectbox("Hotel", OPTIONS["hotel"])
    arrival = c2.date_input("Arrival date", value=date.today() + timedelta(days=30))
    lead_time = c1.number_input("Lead time (days from booking to arrival)", min_value=0,
                                max_value=int(rng("lead_time")[1]), value=30, step=1)
    reserved_room_type = c2.selectbox("Reserved room type", OPTIONS["reserved_room_type"])
    weekend_nights = c1.number_input("Weekend nights", min_value=0,
                                     max_value=int(rng("stays_in_weekend_nights")[1]),
                                     value=1, step=1)
    week_nights = c2.number_input("Week nights", min_value=0,
                                  max_value=int(rng("stays_in_week_nights")[1]),
                                  value=2, step=1)
    meal = c1.selectbox("Meal plan", OPTIONS["meal"])
    adr = c2.number_input("Price per night (adr)", min_value=0.0,
                          max_value=float(rng("adr")[1]), value=100.0, step=5.0)

    st.subheader("Guests")
    c1, c2, c3 = st.columns(3)
    adults = c1.number_input("Adults", min_value=1, max_value=int(rng("adults")[1]),
                             value=2, step=1)
    children = c2.number_input("Children", min_value=0, max_value=int(rng("children")[1]),
                               value=0, step=1)
    babies = c3.number_input("Babies", min_value=0, max_value=int(rng("babies")[1]),
                             value=0, step=1)
    special_requests = c1.number_input("Special requests", min_value=0,
                                       max_value=int(rng("total_of_special_requests")[1]),
                                       value=0, step=1)

    st.subheader("Booking channel")
    c1, c2 = st.columns(2)
    market_segment = c1.selectbox("Market segment", OPTIONS["market_segment"])
    distribution_channel = c2.selectbox("Distribution channel", OPTIONS["distribution_channel"])
    customer_type = c1.selectbox("Customer type", OPTIONS["customer_type"])
    deposit_type = c2.selectbox("Deposit type", OPTIONS["deposit_type"])
    has_agent = c1.checkbox("Booked through a travel agent")
    agent_id = c2.number_input("Agent ID (only if booked through an agent)", min_value=1,
                               value=9, step=1)

    st.subheader("Guest history")
    c1, c2, c3 = st.columns(3)
    repeated = c1.checkbox("Repeated guest")
    prev_cancel = c2.number_input("Previous cancellations", min_value=0,
                                  max_value=int(rng("previous_cancellations")[1]),
                                  value=0, step=1)
    prev_ok = c3.number_input("Previous completed stays", min_value=0,
                              max_value=int(rng("previous_bookings_not_canceled")[1]),
                              value=0, step=1)

    submitted = st.form_submit_button("Predict cancellation risk", type="primary")


# ---------------------------------------------------------------- validation
def build_row():
    agent = int(agent_id) if has_agent else 0
    return {
        "hotel": hotel,
        "lead_time": lead_time,
        "arrival_date_month": arrival.strftime("%B"),
        "arrival_date_week_number": arrival.isocalendar()[1],
        "arrival_date_day_of_month": arrival.day,
        "stays_in_weekend_nights": weekend_nights,
        "stays_in_week_nights": week_nights,
        "adults": adults,
        "children": children,
        "babies": babies,
        "meal": meal,
        "market_segment": market_segment,
        "distribution_channel": distribution_channel,
        "is_repeated_guest": int(repeated),
        "previous_cancellations": prev_cancel,
        "previous_bookings_not_canceled": prev_ok,
        "reserved_room_type": reserved_room_type,
        "deposit_type": deposit_type,
        "agent": agent,
        "customer_type": customer_type,
        "adr": adr,
        "total_of_special_requests": special_requests,
    }


def validate(row):
    errors, warnings = [], []

    missing = [c for c in COLUMNS if c not in row or row[c] is None or row[c] == ""]
    if missing:
        errors.append("Missing fields: " + ", ".join(READABLE.get(c, c) for c in missing))
        return errors, warnings
    extra = [c for c in row if c not in COLUMNS]
    if extra:
        errors.append("Unexpected fields: " + ", ".join(extra))

    for col, allowed in OPTIONS.items():
        if col in row and str(row[col]) not in allowed:
            errors.append(f"Unknown value for {READABLE.get(col, col)}: '{row[col]}'.")

    for col, (lo, hi) in RANGES.items():
        if col == "agent" or col not in row:
            continue
        try:
            value = float(row[col])
        except (TypeError, ValueError):
            errors.append(f"{READABLE.get(col, col)} must be a number.")
            continue
        if not lo <= value <= hi:
            errors.append(f"{READABLE.get(col, col)} must be between {lo:g} and {hi:g} "
                          f"(range seen in the training data).")

    if row["adults"] < 1:
        errors.append("A booking needs at least one adult.")
    if row["stays_in_weekend_nights"] + row["stays_in_week_nights"] == 0:
        warnings.append("0 nights: same-day stays are rare in the training data.")
    if row["adr"] == 0:
        warnings.append("Price is 0: free (complimentary) stays are rare in the training data.")
    if row["agent"] != 0 and row["agent"] not in KNOWN_AGENTS:
        warnings.append(f"Agent {row['agent']} was not seen in training. It is treated as an "
                        "infrequent agent, so the estimate is less reliable.")
    return errors, warnings


# ---------------------------------------------------------------- explanation
PREP = best_model[:-1]
XGB_MODEL = best_model.named_steps["model"]
FEATURE_NAMES = [n.split("__", 1)[1]
                 for n in best_model.named_steps["prep"].get_feature_names_out()]


def original_feature(name):
    for col in CAT:
        if name.startswith(col + "_"):
            return col
    return name


def explain(X):
    Xt = PREP.transform(X)
    Xt = Xt.toarray() if hasattr(Xt, "toarray") else np.asarray(Xt, dtype=float)
    contrib = XGB_MODEL.get_booster().predict(xgb.DMatrix(Xt), pred_contribs=True)[0]
    shap_values = pd.Series(contrib[:-1], index=[original_feature(n) for n in FEATURE_NAMES])
    return shap_values.groupby(level=0).sum()


def fmt(value):
    if isinstance(value, (float, np.floating)):
        return f"{value:.2f}".rstrip("0").rstrip(".")
    return str(value)


def fmt_prob(p):
    if p < 0.01:
        return "< 1%"
    if p > 0.99:
        return "> 99%"
    return f"{p:.0%}"


# ---------------------------------------------------------------- prediction
if submitted:
    row = build_row()
    errors, warnings = validate(row)

    if errors:
        for msg in errors:
            st.error(msg)
        st.stop()
    for msg in warnings:
        st.warning(msg)

    try:
        X = pd.DataFrame([row])[COLUMNS].astype(SCHEMA["dtypes"])
        p = float(model.predict_proba(X)[0, 1])
        contrib = explain(X)
        shown = features.add_features(X).iloc[0]
    except Exception as e:
        st.error(f"The prediction could not be made for these inputs. ({e})")
        st.stop()

    st.divider()
    st.subheader("Result")
    high = p >= THRESHOLD
    c1, c2 = st.columns(2)
    c1.metric("Estimated cancellation probability", fmt_prob(p))
    c2.metric("Decision", "High risk" if high else "Low risk")

    if abs(p - THRESHOLD) < 0.10:
        st.warning(f"Borderline case: the estimate is close to the decision threshold "
                   f"({THRESHOLD:.2f}). On the test set, 41% of bookings in this zone were "
                   f"misclassified, so treat this result as uncertain.")
    elif high:
        st.error("This booking looks likely to be canceled. Consider confirming it with the guest.")
    else:
        st.success("This booking looks likely to be kept.")

    st.caption(f"The probability comes from the XGBoost model with isotonic calibration "
               f"(fitted on training data only). Read it as an estimate for bookings similar to "
               f"the 2015-2017 training data. Bookings at or above {THRESHOLD:.2f} are labeled "
               f"high risk (threshold chosen for the best F1 score).")

    st.subheader("Why this estimate?")
    top = contrib.reindex(contrib.abs().sort_values(ascending=False).index).head(8)[::-1]
    labels = [f"{READABLE.get(c, c)} = {fmt(shown[c])}" for c in top.index]
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.barh(labels, top.values, color=["#d62728" if v > 0 else "#1f77b4" for v in top.values])
    ax.axvline(0, color="gray", linewidth=0.8)
    ax.set_xlabel("Effect on the prediction (log-odds):  ← lowers risk  |  raises risk →")
    plt.tight_layout()
    st.pyplot(fig)

    ups = contrib[contrib > 0].sort_values(ascending=False).head(3)
    downs = contrib[contrib < 0].sort_values().head(3)
    c1, c2 = st.columns(2)
    c1.markdown("**Raises the risk**")
    c1.markdown("\n".join(f"- {READABLE.get(c, c)}: {fmt(shown[c])}" for c in ups.index) or "- none")
    c2.markdown("**Lowers the risk**")
    c2.markdown("\n".join(f"- {READABLE.get(c, c)}: {fmt(shown[c])}" for c in downs.index) or "- none")

    st.caption("Explanation: SHAP values of the XGBoost model before calibration, with one-hot "
               "columns added back into their original field. They show what the model relies "
               "on, not what causes cancellations.")
