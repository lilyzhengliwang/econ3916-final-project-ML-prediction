# econ3916-final-project-ML-prediction


# Predicting Unsafe Bacteria Levels at Chicago Beaches

**Can we predict, at the time of morning sampling, whether a Chicago beach will exceed the swim-advisory threshold for bacteria, and is that prediction good enough to act on?**

- **Live dashboard:** https://econ3916-final-project-ml-prediction-chicago-beach-bacteria.streamlit.app/
- **Video presentation (3 min):** https://youtu.be/Au3dtq96B20

Lily Wang · ECON 3916 Final Project

---

## Why this matters

The Chicago Park District tests the water at each beach every morning for enterococci, bacteria that indicate sewage or runoff contamination. When a sample exceeds **1,000 CCE per 100 ml** (CCE: calibrator cell equivalents, the unit of the rapid DNA test), the beach gets a yellow swim-advisory flag.

Samples are collected before 8:30 am, but results are not posted until about 1:30 pm. Every morning, beaches are open with no same-day reading. The only information available is yesterday's result, and in the 2025–2026 seasons, acting on it flagged just **22 of 163 unsafe beach-days (13%)**.

**Stakeholder:** the Chicago Park District's beach water quality team, which decides each day whether to post swim advisories.

---

## Headline result

On the held-out 2025–2026 seasons, at a threshold chosen in advance from training data:

| | Unsafe days flagged (recall) | 95% interval | Share of flags that were correct (precision) |
|---|---|---|---|
| **Morning model (logistic regression)** | **44%** (72 of 163) | 34%–53% | 13% |
| Current practice (yesterday's result) | 13% (22 of 163) | 8%–19% | 13% |

Intervals come from 2,000 bootstrap resamples of test-season *days* (not rows), because beaches on the same day share weather and contamination events.

The model catches about **three times as many unsafe days** as current practice, and the intervals do not overlap. The cost is false alarms: about **9 in 10 flags are safe water**, roughly 12 extra flags per beach per season.

---

## Data

All data comes from the [City of Chicago Data Portal](https://data.cityofchicago.org), pulled via its public API:

| Dataset | Use |
|---|---|
| [Beach Lab Data](https://data.cityofchicago.org/d/2ivx-z93u) | Target: daily enterococci DNA readings |
| [Beach Weather Stations – Automated Sensors](https://data.cityofchicago.org/d/k7hf-8y75) | Hourly rain, temperature, humidity, wind, solar radiation, pressure |
| [Beach Water and Weather Sensor Locations](https://data.cityofchicago.org/d/g3ip-u8rb) | Matching each beach to its nearest weather station |
| [Beach E. coli Predictions](https://data.cityofchicago.org/d/xvsz-3xcj) | The city's own DNA-model forecasts, used as a benchmark |
| [Beach Water Quality – Automated Sensors](https://data.cityofchicago.org/d/qmqz-2xku) | Considered but excluded (covered only 3.4% of beach-days) |

**Final table:** 16,514 beach-days across 20 beaches, 2017–2026 swim seasons (2020 excluded because of the pandemic lakefront closure). About 7% of beach-days exceed the threshold.

### Key cleaning decisions

- Kept only DNA (enterococci) tests from 2017 onward, the method the city uses today.
- Corrected 19 records with the year entered as `0023` instead of `2023`; collapsed duplicate beach-day entries.
- Built weather features from the **24 hours before 8 am** only, so no information from after sampling leaks into predictions.
- Matched each beach to its nearest weather station, **falling back to the next-nearest** when a station was offline. The 63rd Street station has been largely offline since 2023, so South Side beaches in later years use weather from up to 31 km away.
- Found and repaired several sensor failures: a stuck Foster station in August 2020, Foster's solar sensor recording zeros throughout 2017–2019, and an unreliable maximum wind speed column.

---

## Method

**Features:** yesterday's reading at the same beach (log scale), whether yesterday was over the threshold, a flag for no prior reading, rainfall over 24 and 48 hours (log scale), air temperature, humidity, wind speed, onshore wind, solar radiation, pressure, and beach identity.

**Split:** a **time-based split**, training on 2017–2024 and testing on 2025–2026. A random split would leak information through the lag features and through beaches sharing the same days, and would hide the drop in exceedance rates over time (about 8% in training years vs. 4.5% in test years). The test set was used only once, at the end.

**Cross-validation:** leave-one-season-out on the training years. Each of the seven training seasons takes a turn as the held-out year. Models were tuned on **average precision**, which measures how well a model ranks unsafe days above safe ones and suits a rare outcome.

**Models:**

1. **Logistic regression** with elastic-net regularization (cross-validation selected pure L2, C = 0.1) and balanced class weights.
2. **Random forest** with balanced class weights, depth and leaf size tuned by cross-validation.

Decision thresholds were chosen from out-of-fold predictions on the training years, then applied unchanged to the test set.

---

## Results

### Cross-validation (training years, average precision)

| Model | Mean AP | Spread (SD) | Lift over chance |
|---|---|---|---|
| Logistic regression | 0.184 | ±0.096 | 2.5× on average (1.7×–3.3× by season) |
| Random forest | 0.169 | — | lower in all 7 held-out seasons |

Logistic regression beat the random forest in **every** held-out season, by small margins. Gradient boosting was also explored and did not clearly improve on logistic regression.

### Test set (2025–2026)

| Model | Avg. precision | Recall | Precision | Missed | False alarms |
|---|---|---|---|---|---|
| Persistence (yesterday's result) | 0.057 | 0.135 | 0.135 | 141 | 141 |
| Logistic regression (F1 threshold) | 0.115 | 0.301 | 0.134 | 114 | 318 |
| Random forest (F1 threshold) | 0.113 | 0.417 | 0.129 | 95 | 459 |
| **Logistic regression (recall-oriented, recommended)** | 0.115 | 0.442 | 0.126 | 91 | 499 |

Test base rate: 4.5% (163 of 3,641 beach-days). Logistic regression's test lift (about 2.6×) closely matches its cross-validation lift, so the signal carries over to new seasons.

**Against the city's model** (2025 only, the 1,137 rows where the city published predictions): the city's model never predicted a level above 1,000 CCE, so it flagged no days. On ranking quality, logistic regression scored an average precision of 0.170 vs. 0.089 for the city's model.

### What the model relies on

Beach identity matters most (some beaches exceed the threshold on 2% of days, others on up to 24%), followed by recent rainfall, yesterday's reading, air temperature, and humidity.

**These importances show what predicts an exceedance, not what causes one.** For example, higher solar radiation goes with higher predicted risk, most likely because sunny days are also warm days.

---

## Recommendation

**Situation.** Beaches open each morning without a same-day reading, and acting on yesterday's result catches only 13% of unsafe days, because contamination is mostly short-lived.

**Complication.** The model ranks risk about 2.5 times better than chance, consistently across seasons, and outperforms both current practice and the city's published predictions. But at a threshold set to catch about half of unsafe days, it caught 44% in the test years, and about 9 in 10 flags were false alarms. Contamination rates have also fallen since the training years, and weather data has degraded since the 63rd Street station went largely offline.

**Resolution.** Run a **one-season pilot**. Each morning, if a beach's predicted risk is above the threshold, post an **"elevated risk" notice**, labeled as a prediction. The 1:30 pm lab result continues to set the official advisory. Recalibrate the model before each season, and let the Park District set the final threshold based on how it weighs missed exceedances against false alarms.

### How it could fail, and what to monitor

The main risk is **drift**: contamination rates change from year to year, and a model trained on dirtier seasons already caught fewer unsafe days than expected in the test years. **Monitor weekly the share of notices confirmed by the afternoon lab result**, and retrain if it moves outside its expected range. Restoring the 63rd Street weather station and expanding in-water sensors are the most promising ways to improve accuracy.

---

## Repository contents

| File | Description |
|---|---|
| `ECON 3916 Final Project Milestone 2 Pt 1. - Getting Data.ipynb` | Pulls all datasets from the Chicago Data Portal API |
| `ECON 3916 Final Project Milestone 2 Pt 2. - EDA.ipynb` | Cleaning, merging, missingness assessment, and exploratory figures |
| `[MODELING NOTEBOOK NAME].ipynb` | Baselines, both models, cross-validation, test evaluation, feature importance |
| `app.py` | Streamlit dashboard |
| `model.pkl` | Fitted logistic regression pipeline |
| `model_meta.json` | Threshold, feature list, and test metrics used by the app |
| `beach_data.csv` | Cleaned beach-day table (16,514 rows) |
| `requirements.txt` | Pinned package versions for deployment |

## Reproducing the analysis

1. Run the Getting Data notebook to download the raw data from the city's API (raw files are not stored in this repo).
2. Run the EDA notebook to produce the cleaned table.
3. Run the modeling notebook to fit, evaluate, and export the model.

To run the dashboard locally:

```
pip install -r requirements.txt
streamlit run app.py
```

The deployed app uses Python 3.11.
