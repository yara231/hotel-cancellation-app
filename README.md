# Hotel Booking Cancellation Risk

A Streamlit app that estimates how likely a hotel booking is to be canceled, using only details known when the booking is made, and explains the main reasons behind each estimate (SHAP).

**Live app:** https://hotel-cancellation-risk.streamlit.app

## How it works
- **Model:** tuned XGBoost pipeline with isotonic calibration. Test set results: F1 0.642, ROC-AUC 0.842, recall 0.672.
- **Decision threshold:** 0.33 (best F1 on training data). Estimates within 0.10 of the threshold are flagged as uncertain.
- **Explanation:** SHAP values of the XGBoost model, grouped by original input field.
- **Input checks:** required fields, valid ranges from the training data, known categories, and a warning for travel agents not seen in training.

## Files
| File | Purpose |
|---|---|
| `app.py` | Streamlit interface |
| `final_model.joblib` | Calibrated model + decision threshold |
| `best_model.joblib` | Uncalibrated XGBoost pipeline (used for SHAP) |
| `features.py` | Feature engineering used inside the pipeline |
| `schema.json` | Input columns, data types, allowed categories and valid ranges |
| `requirements.txt` | Exact package versions used for training |

## Run locally
Requires Python 3.13.

    pip install -r requirements.txt
    streamlit run app.py

Then open http://localhost:8501 in the browser.

## Dataset
Hotel booking demand datasets: bookings from a resort hotel and a city hotel in Portugal, arriving between July 2015 and August 2017 (119,390 bookings, 31 variables).

Antonio, N., de Almeida, A. & Nunes, L. (2019). *Hotel booking demand datasets.* Data in Brief, 22, 41-49. https://doi.org/10.1016/j.dib.2018.11.126 (open access, CC BY 4.0).

## Limitations
- Data from two hotels in Portugal (2015-2017). Patterns may not hold for other hotels or later years.
- Scores drop when the model predicts later periods, so it should be retrained regularly.
- Most last-minute cancellations (0-7 days lead time) are missed.
- The estimate is a warning for staff to check, not an automatic decision about a guest.

## Batch scoring and data-drift check

The app has two tabs. **Single booking** scores one booking and explains it with SHAP.
**Batch (CSV file)** takes a CSV with up to 5,000 bookings (a template can be downloaded
in the app), checks every row, scores the valid ones and ranks them from the highest to
the lowest risk. Rejected rows are listed with the reason.

The batch tab also compares the uploaded file with the training data (`drift.py`,
`drift_reference.json`) and warns when the file looks different, because the notebook
(section 5.8) showed that the models get worse when the data shifts over time.

Files: `app.py`, `features.py`, `drift.py`, `final_model.joblib`, `best_model.joblib`,
`schema.json`, `drift_reference.json`, `requirements.txt`.
