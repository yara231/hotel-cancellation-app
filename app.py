import io
import json
from datetime import date, timedelta

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
import xgboost as xgb

import drift      # data-drift check for uploaded batches
import features   # the saved pipeline needs features.add_features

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

BAND = 0.10               # estimates this close to the threshold are flagged as uncertain
MAX_BATCH_ROWS = 5000     # largest CSV file accepted in the batch tab
EXPLAIN_LIMIT = 500       # SHAP is slow: explain at most this many bookings per file
NUM_COLS = [c for c in COLUMNS if SCHEMA["dtypes"][c] != "object"]
INT_COLS = [c for c in NUM_COLS if SCHEMA["dtypes"][c].startswith("int")]

# The app must send exactly the columns the pipeline was trained on.
expected = getattr(best_model, "feature_names_in_", None)
if expected is not None and list(expected) != COLUMNS:
    st.error("The app's feature schema does not match the trained model. "
             "Re-create schema.json from the notebook.")
    st.stop()

@st.cache_resource
def load_drift_reference():
    """Summary of the training inputs (drift_reference.json). None if it is missing or does not match."""
    try:
        with open("drift_reference.json") as f:
            ref = json.load(f)
    except (FileNotFoundError, json.JSONDecodeError):
        return None
    return ref if set(ref.get("columns", {})) == set(COLUMNS) else None


DRIFT_REF = load_drift_reference()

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


# ---------------------------------------------------------------- validation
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


def explain_many(X):
    """SHAP values (log-odds) for every row of X, one-hot columns summed back to the original field."""
    Xt = PREP.transform(X)
    Xt = Xt.toarray() if hasattr(Xt, "toarray") else np.asarray(Xt, dtype=float)
    contrib = XGB_MODEL.get_booster().predict(xgb.DMatrix(Xt), pred_contribs=True)[:, :-1]
    frame = pd.DataFrame(contrib, columns=[original_feature(n) for n in FEATURE_NAMES])
    return frame.T.groupby(level=0).sum().T


def explain(X):
    return explain_many(X).iloc[0]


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


# ---------------------------------------------------------------- batch scoring
TEMPLATE_ROWS = [
    {"hotel": "City Hotel", "lead_time": 30, "arrival_date_month": "March",
     "arrival_date_week_number": 10, "arrival_date_day_of_month": 8,
     "stays_in_weekend_nights": 1, "stays_in_week_nights": 2, "adults": 2, "children": 0,
     "babies": 0, "meal": "BB", "market_segment": "Direct", "distribution_channel": "Direct",
     "is_repeated_guest": 0, "previous_cancellations": 0, "previous_bookings_not_canceled": 0,
     "reserved_room_type": "A", "deposit_type": "No Deposit", "agent": 0,
     "customer_type": "Transient", "adr": 100.0, "total_of_special_requests": 1},
    {"hotel": "Resort Hotel", "lead_time": 220, "arrival_date_month": "August",
     "arrival_date_week_number": 33, "arrival_date_day_of_month": 14,
     "stays_in_weekend_nights": 2, "stays_in_week_nights": 5, "adults": 2, "children": 1,
     "babies": 0, "meal": "BB", "market_segment": "Online TA", "distribution_channel": "TA/TO",
     "is_repeated_guest": 0, "previous_cancellations": 0, "previous_bookings_not_canceled": 0,
     "reserved_room_type": "A", "deposit_type": "No Deposit", "agent": 9,
     "customer_type": "Transient", "adr": 140.0, "total_of_special_requests": 0},
]


def template_csv():
    return pd.DataFrame(TEMPLATE_ROWS)[COLUMNS].to_csv(index=False).encode("utf-8")


def format_guide():
    rows = []
    for c in COLUMNS:
        if c in OPTIONS:
            allowed = ", ".join(OPTIONS[c])
        elif c == "agent":
            allowed = "0 = no agent, otherwise the agent ID (whole number)"
        else:
            lo, hi = RANGES[c]
            kind = "whole number" if c in INT_COLS else "number"
            allowed = f"{kind} from {lo:g} to {hi:g}"
        rows.append({"Column": c, "Meaning": READABLE.get(c, c), "Allowed values": allowed})
    return pd.DataFrame(rows)


def top_factors(contrib, shown, n=2, min_effect=0.2):
    """For each booking, up to n fields that push its risk up clearly (SHAP above min_effect)."""
    values = contrib.to_numpy()
    cols = list(contrib.columns)
    order = np.argsort(-values, axis=1)[:, :n]
    out = []
    for i in range(len(values)):
        parts = [f"{READABLE.get(cols[j], cols[j])} = {fmt(shown.iloc[i][cols[j]])}"
                 for j in order[i] if values[i, j] > min_effect]
        out.append("; ".join(parts))
    return out


@st.cache_data(show_spinner="Checking and scoring the bookings...")
def score_file(content: bytes):
    """Validate every row of an uploaded CSV, score the valid ones and explain them."""
    if not content.strip():
        raise ValueError("The file is empty.")
    try:
        raw = pd.read_csv(io.BytesIO(content), sep=None, engine="python", dtype=str,
                          keep_default_na=False, encoding="utf-8-sig")
    except Exception as e:
        raise ValueError(f"The file could not be read as a CSV file. ({e})")
    raw.columns = [str(c).strip() for c in raw.columns]

    if len(raw) == 0:
        raise ValueError("The file has no booking rows.")
    if len(raw) > MAX_BATCH_ROWS:
        raise ValueError(f"The file has {len(raw):,} rows. The limit is {MAX_BATCH_ROWS:,} rows "
                         "per file, so please split it into smaller files.")
    missing_cols = [c for c in COLUMNS if c not in raw.columns]
    if missing_cols:
        raise ValueError("The file is missing these columns: " + ", ".join(missing_cols)
                         + ". Download the template to see the expected columns.")

    ignored = [c for c in raw.columns if c not in COLUMNS]
    data = raw[COLUMNS].apply(lambda s: s.str.strip())

    # Numbers arrive as text: convert them and remember which cells are not valid numbers.
    problems = {i: [] for i in range(len(data))}
    for c in NUM_COLS:
        conv = pd.to_numeric(data[c].replace("", np.nan), errors="coerce")
        not_number = ((data[c] != "") & conv.isna()).to_numpy()
        not_whole = (conv.notna() & (conv != np.floor(conv))).to_numpy() if c in INT_COLS \
            else np.zeros(len(data), dtype=bool)
        for i in np.flatnonzero(not_number):
            problems[i].append(f"{READABLE.get(c, c)} must be a number.")
        for i in np.flatnonzero(not_whole):
            problems[i].append(f"{READABLE.get(c, c)} must be a whole number.")
        data[c] = conv

    rows, warn, rejected = {}, {}, []
    for i, rec in enumerate(data.to_dict("records")):
        row = {}
        for k, v in rec.items():
            if v == "" or (isinstance(v, float) and np.isnan(v)):
                row[k] = None
            elif k in INT_COLS and v is not None:
                row[k] = int(v)
            else:
                row[k] = v
        errors = list(problems[i])
        warnings = []
        if not errors:
            errors, warnings = validate(row)
        if errors:
            rejected.append({"CSV row": i + 2, "Problem": " ".join(errors)})
        else:
            rows[i] = row
            warn[i] = " ".join(warnings)

    rejected = pd.DataFrame(rejected, columns=["CSV row", "Problem"])
    if not rows:
        return {"results": pd.DataFrame(), "rejected": rejected, "ignored": ignored,
                "n_rows": len(raw), "drift": None}

    valid = pd.DataFrame.from_dict(rows, orient="index")
    X = valid[COLUMNS].astype(SCHEMA["dtypes"])
    p = model.predict_proba(X)[:, 1]

    # SHAP is the slow step, so only the highest-risk bookings at or near the threshold
    # (at most EXPLAIN_LIMIT of them) get "Main risk factors". Every row still gets a score.
    order = np.argsort(-p)[:EXPLAIN_LIMIT]
    explain_pos = [int(i) for i in order if p[i] >= THRESHOLD - BAND]
    factors = [""] * len(p)
    if explain_pos:
        X_top = X.iloc[explain_pos]
        for pos, text in zip(explain_pos,
                             top_factors(explain_many(X_top), features.add_features(X_top))):
            factors[pos] = text

    res = valid[COLUMNS].copy()
    res.insert(0, "CSV row", valid.index + 2)
    res.insert(1, "Cancel probability (%)", np.round(p * 100, 1))
    res.insert(2, "Decision", np.where(p >= THRESHOLD, "High risk", "Low risk"))
    res.insert(3, "Borderline", np.where(np.abs(p - THRESHOLD) < BAND, "Yes", ""))
    res.insert(4, "Main risk factors", factors)
    res.insert(5, "Warnings", [warn[i] for i in valid.index])
    res = res.sort_values("Cancel probability (%)", ascending=False).reset_index(drop=True)
    drift_result = drift.compare(DRIFT_REF, X, scores=p) if DRIFT_REF else None
    return {"results": res, "rejected": rejected, "ignored": ignored, "n_rows": len(raw),
            "drift": drift_result}


def render_drift_banner(d):
    """One-line verdict: does this file look like the data the model was trained on?"""
    if d is None:
        st.caption("Data check unavailable: drift_reference.json was not found next to app.py.")
        return
    names = lambda cols: ", ".join(READABLE.get(c, c) for c in cols)
    if d["verdict"] == "ok":
        st.success("Data check: this file looks similar to the bookings the model was trained on.")
    elif d["verdict"] == "moderate":
        st.warning(f"Data check: moderate difference from the training data in {names(d['moderate'])}. "
                   "The scores are probably still usable, but read them with care.")
    elif d["verdict"] == "large":
        st.warning(f"Data check: large difference from the training data in {names(d['large'])}. "
                   "The model has seen few bookings like these, so its scores may be less reliable.")
    else:
        st.info(f"Data check skipped: the shift tests need at least {drift.MIN_ROWS} scored rows "
                f"and this file has {d['n']}.")


def render_drift_details(d):
    if d is None or d["verdict"] == "small":   # too few rows: the scores would only mislead
        return
    with st.expander("Data drift details: how different is this file from the training data?"):
        st.write("Each field of the file is compared with the same field in the training data. "
                 "The shift score is the Population Stability Index (PSI): below 0.10 is a small "
                 "change, 0.10 to 0.25 moderate, above 0.25 large (limits are raised a little for "
                 "small files, which vary by chance). Arrival date fields are shown but not counted, "
                 "because a file from one season always differs from two years of data.")
        if d["mean_score"] is not None and d["ref_mean_score"] is not None:
            c1, c2 = st.columns(2)
            c1.metric("Average predicted risk in this file", f"{d['mean_score']:.1%}")
            c2.metric("Average predicted risk on the test set", f"{d['ref_mean_score']:.1%}")
        st.dataframe(d["table"], hide_index=True, width="stretch")
        st.caption("Why this matters: the model learned from bookings made in 2015-2017. In the "
                   "notebook's time-ordered check (section 5.8), the models got worse when they "
                   "predicted later periods: ROC-AUC fell to about 0.77-0.78 and the recall of "
                   "XGBoost fell from 0.69 to 0.46. When a file has shifted, treat its scores with "
                   "extra care, and retrain the model regularly on recent bookings.")


def render_batch():
    st.write("Upload a CSV file with many bookings. Each row is checked with the same rules as "
             "the single-booking form, then scored and sorted from the highest to the lowest "
             "risk, so staff can start with the bookings that need attention first.")
    st.download_button("Download CSV template", template_csv(), "bookings_template.csv",
                       "text/csv")
    with st.expander("File format: required columns and allowed values"):
        st.write("One row per booking. The column names must match exactly. Extra columns "
                 "are ignored. Use 0 in `agent` when the booking has no travel agent.")
        st.dataframe(format_guide(), hide_index=True, width="stretch")

    uploaded = st.file_uploader("Upload a CSV file", type=["csv"])
    if uploaded is None:
        return

    try:
        out = score_file(uploaded.getvalue())
    except ValueError as e:
        st.error(str(e))
        return
    except Exception as e:
        st.error(f"The file could not be processed. ({e})")
        return

    res, rejected = out["results"], out["rejected"]
    if out["ignored"]:
        st.info("Ignored extra columns: " + ", ".join(out["ignored"]))

    n_high = int((res["Decision"] == "High risk").sum()) if len(res) else 0
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Rows in file", f"{out['n_rows']:,}")
    c2.metric("Scored", f"{len(res):,}")
    c3.metric("High risk", f"{n_high:,}")
    c4.metric("Rejected", f"{len(rejected):,}")

    if len(res):
        render_drift_banner(out.get("drift"))
        st.subheader("Scored bookings")
        view = st.radio("Show", ["All scored bookings", "High risk only", "Borderline only"],
                        horizontal=True)
        shown_rows = res
        if view == "High risk only":
            shown_rows = res[res["Decision"] == "High risk"]
        elif view == "Borderline only":
            shown_rows = res[res["Borderline"] == "Yes"]
        columns = ["CSV row", "Cancel probability (%)", "Decision", "Borderline",
                   "Main risk factors", "Warnings", "hotel", "arrival_date_month",
                   "lead_time", "adr", "market_segment", "deposit_type"]
        st.dataframe(shown_rows[columns], hide_index=True, width="stretch",
                     column_config={"Cancel probability (%)": st.column_config.ProgressColumn(
                         "Cancel probability (%)", min_value=0, max_value=100, format="%.1f")})
        st.download_button("Download all scored bookings (CSV)",
                           res.to_csv(index=False).encode("utf-8-sig"),
                           "scored_bookings.csv", "text/csv")
        st.caption(f"Bookings at or above {THRESHOLD:.2f} are labeled high risk. Borderline "
                   f"means the estimate is within {BAND:.2f} of the threshold, where the model "
                   "is often wrong. Main risk factors (SHAP) show the fields that push a booking's "
                   f"risk up the most. They are listed for high-risk and borderline bookings, "
                   f"up to {EXPLAIN_LIMIT} per file. A probability of 100% means very high risk, not "
                   "certainty: isotonic calibration can give extreme values. The score is a "
                   "warning for staff to check, not an automatic decision about a guest.")
    else:
        st.error("None of the rows could be scored. See the problems below.")

    render_drift_details(out.get("drift"))

    if len(rejected):
        with st.expander(f"Rejected rows ({len(rejected)}): not scored", expanded=not len(res)):
            st.write("The CSV row number counts the header as row 1.")
            st.dataframe(rejected, hide_index=True, width="stretch")
            st.download_button("Download rejected rows (CSV)",
                               rejected.to_csv(index=False).encode("utf-8-sig"),
                               "rejected_rows.csv", "text/csv")


# ---------------------------------------------------------------- page
st.title("🏨 Hotel Booking Cancellation Risk")
st.write("Enter the details known **when the booking is made**. The app estimates how likely "
         "the booking is to be canceled and explains which details drive the estimate.")

tab_single, tab_batch = st.tabs(["Single booking", "Batch (CSV file)"])

# The batch tab is built first: st.stop() in the single-booking flow ends the script.
with tab_batch:
    render_batch()

with tab_single:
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

        if abs(p - THRESHOLD) < BAND:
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
