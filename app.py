"""
Chicago Beach Bacteria Risk: a morning early-warning dashboard.

Predicts, before the ~1:30 pm lab result is posted, whether a beach's enterococci
(DNA / qPCR) reading will exceed the 1,000 CCE swim-advisory threshold.

The app retrains the Milestone 3 model from beach_data.csv on startup (cached), so it
needs no pickled model and reproduces the notebook's headline numbers:
  - logistic regression, L2 penalty (C = 0.1), class_weight="balanced"
  - trained on 2017-2024 seasons, tested on 2025-2026 seasons
  - alert threshold chosen on out-of-fold training predictions to reach 50% recall
"""

import numpy as np
import pandas as pd
import altair as alt
import streamlit as st
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, precision_recall_curve
from sklearn.inspection import permutation_importance
from sklearn.model_selection import LeaveOneGroupOut, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

st.set_page_config(page_title="Chicago Beach Bacteria Risk", page_icon="🌊", layout="wide")

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
FEATURES = ["log_reading_prev", "exceed_prev", "no_prev", "log_rain_24h", "log_rain_48h",
            "air_temp_mean", "humidity_mean", "wind_speed_mean", "onshore_wind_mean",
            "solar_mean", "pressure_mean", "beach"]
NUMERIC = [f for f in FEATURES if f != "beach"]
TARGET = "exceed"
LAST_TRAIN_YEAR = 2024
N_BOOT_MODELS = 100      # refits used for the 90% range on a single prediction
N_BOOT_METRICS = 1000    # resamples of test days used for metric intervals

LAKE = "#1f6f8b"         # model
GREY = "#9aa5ad"         # baselines
ALERT = "#c0392b"        # advisory threshold / unsafe


# ---------------------------------------------------------------------------
# Data and model (cached so they run once per deployment)
# ---------------------------------------------------------------------------
@st.cache_data
def load_data():
    df = pd.read_csv("beach_data.csv", parse_dates=["date"])
    df["year"] = df["date"].dt.year
    # same missing-value handling as the Milestone 3 notebook
    df["no_prev"] = df["log_reading_prev"].isna().astype(int)
    df["exceed_prev"] = df["exceed_prev"].fillna(0)
    df["rain_48h"] = df["rain_48h"].fillna(df["rain_24h"])
    df["log_rain_24h"] = np.log1p(df["rain_24h"])
    df["log_rain_48h"] = np.log1p(df["rain_48h"])

    train = df[df["year"] <= LAST_TRAIN_YEAR].copy()
    test = df[df["year"] > LAST_TRAIN_YEAR].copy()
    prev_median = train["log_reading_prev"].median()      # training median only
    train["log_reading_prev"] = train["log_reading_prev"].fillna(prev_median)
    test["log_reading_prev"] = test["log_reading_prev"].fillna(prev_median)
    return train, test, float(prev_median)


def make_pipeline(exact=True):
    prep = ColumnTransformer([("num", StandardScaler(), NUMERIC),
                              ("beach", OneHotEncoder(handle_unknown="ignore"), ["beach"])])
    if exact:
        # the tuned Milestone 3 model (GridSearchCV picked C=0.1, l1_ratio=0)
        model = LogisticRegression(penalty="elasticnet", solver="saga", l1_ratio=0, C=0.1,
                                   class_weight="balanced", max_iter=5000, random_state=42)
    else:
        # same objective (l1_ratio=0 is a pure L2 penalty), faster solver for the bootstrap refits
        model = LogisticRegression(C=0.1, class_weight="balanced", max_iter=2000)
    return Pipeline([("prep", prep), ("model", model)])


@st.cache_resource(show_spinner="Training the model on 2017–2024 seasons…")
def fit_everything():
    train, test, prev_median = load_data()
    X, y = train[FEATURES], train[TARGET]

    model = make_pipeline(exact=True).fit(X, y)

    # out-of-fold scores, one season held out per fold, used only to choose thresholds
    oof = cross_val_predict(make_pipeline(exact=True), X, y, groups=train["year"],
                            cv=LeaveOneGroupOut(), method="predict_proba")[:, 1]
    prec, rec, thr = precision_recall_curve(y, oof)
    i = np.where(rec[:-1] >= 0.5)[0][-1]
    default_threshold = float(thr[i])

    # bootstrap refits: resample whole training DAYS (all beaches on a day share weather)
    rng = np.random.default_rng(42)
    day_codes, days = pd.factorize(train["date"])
    rows_by_day = [np.where(day_codes == d)[0] for d in range(len(days))]
    boot_models = []
    for _ in range(N_BOOT_MODELS):
        pick = rng.integers(0, len(days), size=len(days))
        idx = np.concatenate([rows_by_day[d] for d in pick])
        boot_models.append(make_pipeline(exact=False).fit(X.iloc[idx], y.iloc[idx]))

    test = test.copy()
    test["score"] = model.predict_proba(test[FEATURES])[:, 1]
    return dict(model=model, boot_models=boot_models, oof=oof, y_train=y.to_numpy(),
                default_threshold=default_threshold, test=test, prev_median=prev_median)


@st.cache_data
def test_day_arrays():
    """Per-day arrays for the test seasons, plus a fixed set of bootstrap day resamples."""
    fit = fit_everything()
    t = fit["test"]
    day_codes, days = pd.factorize(t["date"])
    rng = np.random.default_rng(7)
    boot_idx = rng.integers(0, len(days), size=(N_BOOT_METRICS, len(days)))
    return day_codes, len(days), boot_idx


def score_rows(rows):
    fit = fit_everything()
    point = fit["model"].predict_proba(rows[FEATURES])[:, 1]
    boot = np.column_stack([m.predict_proba(rows[FEATURES])[:, 1] for m in fit["boot_models"]])
    lo, hi = np.percentile(boot, [5, 95], axis=1)
    return point, lo, hi


def wilson(k, n, z=1.96):
    if n == 0:
        return 0.0, 1.0
    p = k / n
    centre = (p + z**2 / (2 * n)) / (1 + z**2 / n)
    half = z * np.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / (1 + z**2 / n)
    return max(0.0, centre - half), min(1.0, centre + half)


def confusion_by_day(flag, y, day_codes, n_days):
    """Daily counts of true positives, false positives and unsafe beach-days."""
    tp = np.bincount(day_codes, weights=(flag & (y == 1)).astype(float), minlength=n_days)
    fp = np.bincount(day_codes, weights=(flag & (y == 0)).astype(float), minlength=n_days)
    pos = np.bincount(day_codes, weights=(y == 1).astype(float), minlength=n_days)
    return tp, fp, pos


def evaluate_rule(flag, cost_ratio):
    """Point metrics and day-bootstrap 95% intervals for a flagging rule on the test seasons."""
    fit = fit_everything()
    t = fit["test"]
    y = t[TARGET].to_numpy()
    day_codes, n_days, boot_idx = test_day_arrays()
    tp, fp, pos = confusion_by_day(flag, y, day_codes, n_days)
    n_rows = np.bincount(day_codes, minlength=n_days).astype(float)

    TP, FP, P, N = tp.sum(), fp.sum(), pos.sum(), len(y)
    FN = P - TP
    cost = (cost_ratio * FN + FP) / N * 100

    b_tp, b_fp, b_pos, b_n = (a[boot_idx].sum(axis=1) for a in (tp, fp, pos, n_rows))
    b_recall = b_tp / np.maximum(b_pos, 1)
    b_prec = np.where(b_tp + b_fp > 0, b_tp / np.maximum(b_tp + b_fp, 1), np.nan)
    b_cost = (cost_ratio * (b_pos - b_tp) + b_fp) / b_n * 100

    seasons = t.groupby(["beach", "year"]).ngroups
    return dict(
        caught=int(TP), unsafe=int(P), flags=int(TP + FP), false_alarms=int(FP),
        recall=TP / P, recall_ci=np.percentile(b_recall, [2.5, 97.5]),
        precision=(TP / (TP + FP)) if TP + FP else np.nan,
        precision_ci=np.nanpercentile(b_prec, [2.5, 97.5]) if TP + FP else (np.nan, np.nan),
        cost=cost, cost_ci=np.percentile(b_cost, [2.5, 97.5]),
        flags_per_beach_season=(TP + FP) / seasons,
    )


@st.cache_data
def headline_ap():
    """Test-season average precision with a day-bootstrap 95% interval."""
    fit = fit_everything()
    t = fit["test"]
    day_codes, n_days, boot_idx = test_day_arrays()
    rows_by_day = [np.where(day_codes == d)[0] for d in range(n_days)]
    y, s = t[TARGET].to_numpy(), t["score"].to_numpy()
    aps = []
    for b in boot_idx[:300]:
        idx = np.concatenate([rows_by_day[d] for d in b])
        if y[idx].sum() > 0:
            aps.append(average_precision_score(y[idx], s[idx]))
    return average_precision_score(y, s), np.percentile(aps, [2.5, 97.5]), y.mean()


@st.cache_data
def importance_table():
    """Drop in test average precision when each input is shuffled (as in Milestone 3)."""
    fit = fit_everything()
    t = fit["test"]
    r = permutation_importance(fit["model"], t[FEATURES], t[TARGET], scoring="average_precision",
                               n_repeats=20, random_state=42)
    return pd.DataFrame({"feature": FEATURES, "drop": r.importances_mean,
                         "sd": r.importances_std})


# ---------------------------------------------------------------------------
# Header
# ---------------------------------------------------------------------------
fit = fit_everything()
test = fit["test"]
DEFAULT_T = fit["default_threshold"]

st.title("Chicago beach bacteria: morning risk check")
st.markdown(
    "Lab results for enterococci arrive around 1:30 pm, after beaches have already opened. "
    "This tool uses only what is known **by 8 am** (overnight weather, yesterday's lab result, "
    "and the beach) to flag days likely to exceed the **1,000 CCE** swim-advisory level. "
    "It is a prediction tool for deciding where to post an early caution, not an explanation "
    "of what causes contamination."
)

tab_predict, tab_threshold, tab_limits = st.tabs(
    ["Check a beach-day", "Choose the alert threshold", "How good is it, and when would it fail?"])

# ---------------------------------------------------------------------------
# Sidebar: inputs
# ---------------------------------------------------------------------------
with st.sidebar:
    st.header("Morning conditions")
    beaches = sorted(test["beach"].unique())
    default_beach = beaches.index("63rd Street") if "63rd Street" in beaches else 0
    beach = st.selectbox("Beach", beaches, index=default_beach)

    beach_days = test[test["beach"] == beach].sort_values("date")
    day_labels = beach_days["date"].dt.strftime("%a %d %b %Y").tolist()
    day_pick = st.selectbox(
        "Start from a real 2025–26 morning", range(len(day_labels)),
        index=len(day_labels) - 1, format_func=lambda i: day_labels[i],
        help="Loads that morning's actual conditions. These seasons were never used in training.")
    day = beach_days.iloc[day_pick]
    k = f"{beach}_{day['date']:%Y%m%d}"   # widget keys reset when the day changes

    st.caption("Adjust any value to see how the prediction responds.")
    rain24 = st.slider("Rain, last 24 h (mm)", 0.0, 60.0,
                       float(min(round(day["rain_24h"], 1), 60.0)), 0.5, key=f"r24_{k}")
    extra48 = max(0.0, float(day["rain_48h"] - day["rain_24h"]))
    rain_prev_day = st.slider("Rain the day before that (mm)", 0.0, 60.0,
                              float(min(round(extra48, 1), 60.0)), 0.5, key=f"r48_{k}")
    no_sample = st.checkbox("No lab sample yesterday", value=bool(day["no_prev"]), key=f"np_{k}")
    prev_reading_default = 10 ** day["log_reading_prev"] - 1 if not day["no_prev"] else 100.0
    prev_reading = st.number_input(
        "Yesterday's lab reading (CCE per 100 ml)", 0.0, 50000.0,
        float(round(prev_reading_default)), 10.0, key=f"pr_{k}", disabled=no_sample)
    air_temp = st.slider("Air temperature, avg (°C)", 5.0, 35.0,
                         float(round(day["air_temp_mean"], 1)), 0.5, key=f"at_{k}")
    humidity = st.slider("Humidity, avg (%)", 20.0, 100.0,
                         float(round(day["humidity_mean"], 0)), 1.0, key=f"hu_{k}")
    with st.expander("Wind, sun and pressure"):
        wind = st.slider("Wind speed (m/s)", 0.0, 12.0,
                         float(round(day["wind_speed_mean"], 1)), 0.1, key=f"ws_{k}")
        onshore = st.slider("Onshore wind component (m/s)", -8.0, 8.0,
                            float(round(day["onshore_wind_mean"], 1)), 0.1, key=f"on_{k}")
        solar = st.slider("Solar radiation (W/m²)", 0.0, 500.0,
                          float(round(day["solar_mean"], 0)), 5.0, key=f"so_{k}")
        pressure = st.slider("Barometric pressure (hPa)", 960.0, 1010.0,
                             float(round(day["pressure_mean"], 1)), 0.5, key=f"pa_{k}")
    st.caption("Weather is averaged over 8 am the previous day to 7 am today at the nearest "
               "working station, so every input is available before the morning decision.")


def build_row(rain_24h, rain_day_before):
    return pd.DataFrame([{
        "beach": beach,
        "log_reading_prev": fit["prev_median"] if no_sample else np.log10(prev_reading + 1),
        "exceed_prev": 0 if no_sample else int(prev_reading > 1000),
        "no_prev": int(no_sample),
        "log_rain_24h": np.log1p(rain_24h),
        "log_rain_48h": np.log1p(rain_24h + rain_day_before),
        "air_temp_mean": air_temp, "humidity_mean": humidity, "wind_speed_mean": wind,
        "onshore_wind_mean": onshore, "solar_mean": solar, "pressure_mean": pressure,
    }])


# ---------------------------------------------------------------------------
# Tab 1: single prediction
# ---------------------------------------------------------------------------
with tab_predict:
    threshold = st.session_state.get("threshold", DEFAULT_T)
    point, lo, hi = score_rows(build_row(rain24, rain_prev_day))
    point, lo, hi = float(point[0]), float(lo[0]), float(hi[0])

    # translate the score into an observed rate: test-season days with similar scores
    edges = np.quantile(test["score"], np.linspace(0, 1, 11))
    edges[0], edges[-1] = 0.0, 1.0
    bins = pd.cut(test["score"], edges, include_lowest=True)
    calib = test.groupby(bins, observed=False)[TARGET].agg(["sum", "size"]).reset_index()
    calib["rate"] = calib["sum"] / calib["size"]
    ci = [wilson(s, n) for s, n in zip(calib["sum"], calib["size"])]
    calib["lo"], calib["hi"] = [c[0] for c in ci], [c[1] for c in ci]
    calib["group"] = [f"{i + 1}" for i in range(len(calib))]
    my_bin = int(np.clip(np.searchsorted(edges, point, side="right") - 1, 0, len(calib) - 1))
    row = calib.iloc[my_bin]

    flagged = point >= threshold
    unsure = lo < threshold <= hi
    c1, c2, c3 = st.columns(3)
    with c1:
        st.metric("Risk score", f"{point:.2f}", help="Model output from 0 to 1. Because the model "
                  "up-weights the rare unsafe days during training, this is a ranking score, not a "
                  "literal probability. The middle card translates it into an observed rate.")
        st.caption(f"90% range across 100 refits of the model: **{lo:.2f} to {hi:.2f}**")
    with c2:
        st.metric("Days like this that exceeded 1,000 CCE",
                  f"{row['rate']:.0%}",
                  delta=f"{(row['rate'] - test[TARGET].mean()) * 100:+.1f} pts vs. the average day",
                  delta_color="inverse")
        st.caption(f"{int(row['sum'])} of {int(row['size'])} test-season beach-days in this score "
                   f"range (95% interval {row['lo']:.0%} to {row['hi']:.0%})")
    with c3:
        if flagged:
            st.error(f"**Flag: elevated risk.** The score is above the alert threshold of "
                     f"{threshold:.2f}.")
        else:
            st.success(f"**No flag.** The score is below the alert threshold of {threshold:.2f}.")
        if unsure:
            st.caption("The model's 90% range straddles the threshold, so this call could go "
                       "either way.")
        st.caption("A flag means a morning caution while the lab sample is processed. The lab "
                   "result still sets the official advisory.")

    actual = day["dna_reading_mean"]
    st.info(f"**What actually happened on {day['date']:%d %b %Y} at {beach}:** the lab reading was "
            f"{actual:,.0f} CCE ({'over' if actual > 1000 else 'under'} the advisory level). "
            "If you have changed any inputs, the prediction above is for your edited morning, "
            "not this one.")

    left, right = st.columns([3, 2])
    with left:
        st.subheader("How the risk responds to rainfall")
        grid = np.linspace(0, 50, 51)
        curve = pd.concat([build_row(r, rain_prev_day) for r in grid], ignore_index=True)
        cp, clo, chi = score_rows(curve)
        cdf = pd.DataFrame({"rain": grid, "score": cp, "lo": clo, "hi": chi})
        base = alt.Chart(cdf).encode(x=alt.X("rain:Q", title="Rain in the last 24 hours (mm)"))
        band = base.mark_area(opacity=0.25, color=LAKE).encode(
            y=alt.Y("lo:Q", title="Risk score", scale=alt.Scale(domain=[0, 1])), y2="hi:Q")
        line = base.mark_line(color=LAKE, strokeWidth=2.5).encode(y="score:Q")
        rule = alt.Chart(pd.DataFrame({"t": [threshold]})).mark_rule(
            color=ALERT, strokeDash=[6, 4]).encode(y="t:Q")
        rule_label = alt.Chart(pd.DataFrame({"t": [threshold], "x": [50]})).mark_text(
            align="right", dy=-7, color=ALERT).encode(x="x:Q", y="t:Q", text=alt.value("alert threshold"))
        me = alt.Chart(pd.DataFrame({"rain": [rain24], "score": [point], "lo": [lo], "hi": [hi]}))
        me_bar = me.mark_rule(color="black", strokeWidth=2).encode(x="rain:Q", y="lo:Q", y2="hi:Q")
        me_pt = me.mark_point(color="black", filled=True, size=90).encode(
            x="rain:Q", y="score:Q",
            tooltip=[alt.Tooltip("score:Q", format=".2f"), alt.Tooltip("lo:Q", format=".2f"),
                     alt.Tooltip("hi:Q", format=".2f")])
        st.altair_chart((band + line + rule + rule_label + me_bar + me_pt).properties(height=330),
                        use_container_width=True)
        st.caption("Line: the model's score as rainfall changes, with every other input held at "
                   "your settings. Shaded band and black bar: 90% range across 100 bootstrap "
                   "refits (each refit resamples whole training days). The band shows "
                   "uncertainty in the model itself and widens at heavy rain, where training "
                   "days are scarce. Whether a given day actually exceeds is far less certain, "
                   "as the chart on the right shows.")
    with right:
        st.subheader("What a score means in practice")
        calib["you"] = ["Your morning" if i == my_bin else "Other score ranges"
                        for i in range(len(calib))]
        bars = alt.Chart(calib).mark_bar().encode(
            x=alt.X("group:N", sort=None, title="Score range, lowest tenth to highest"),
            y=alt.Y("rate:Q", title="Share that exceeded 1,000 CCE", axis=alt.Axis(format="%")),
            color=alt.Color("you:N", scale=alt.Scale(domain=["Your morning", "Other score ranges"],
                                                     range=[LAKE, "#c9d6dc"]), legend=None),
            tooltip=[alt.Tooltip("rate:Q", format=".1%", title="exceeded"),
                     alt.Tooltip("sum:Q", title="unsafe days"), alt.Tooltip("size:Q", title="beach-days")])
        errs = alt.Chart(calib).mark_rule(color="black").encode(x=alt.X("group:N", sort=None),
                                                                 y="lo:Q", y2="hi:Q")
        st.altair_chart((bars + errs).properties(height=330), use_container_width=True)
        st.caption("Each bar is one tenth of the test-season beach-days, sorted by score, with a "
                   "95% interval. Even the riskiest tenth exceeds on only a minority of days, "
                   "which is why most flags are false alarms.")

# ---------------------------------------------------------------------------
# Tab 2: threshold and cost
# ---------------------------------------------------------------------------
with tab_threshold:
    st.markdown("Every alert rule trades missed unsafe days against false alarms. Set how much "
                "worse a missed unsafe day is than a needless caution, then move the threshold. "
                "All numbers are measured on the 2025–26 seasons, which the model never saw.")
    a, b = st.columns(2)
    with a:
        cost_ratio = st.slider("A missed unsafe day costs as much as this many false alarms",
                               1, 30, 10, 1)
    with b:
        threshold = st.slider("Alert threshold (flag when risk score is at least this)",
                              0.20, 0.95, float(round(DEFAULT_T, 3)), 0.005, key="threshold",
                              help=f"Default {DEFAULT_T:.3f} was chosen on held-out training "
                                   "seasons to catch about half of unsafe days.")

    # the threshold a planner would pick for this cost ratio, using training seasons only
    grid_t = np.round(np.arange(0.20, 0.901, 0.005), 3)
    oof, y_tr = fit["oof"], fit["y_train"]
    train_cost = [cost_ratio * ((oof < g) & (y_tr == 1)).sum() + ((oof >= g) & (y_tr == 0)).sum()
                  for g in grid_t]
    best_train_t = float(grid_t[int(np.argmin(train_cost))])

    scores = test["score"].to_numpy()
    y_te = test[TARGET].to_numpy()
    m = evaluate_rule(scores >= threshold, cost_ratio)
    m_best = evaluate_rule(scores >= best_train_t, cost_ratio)
    m_pers = evaluate_rule(test["exceed_prev"].to_numpy() == 1, cost_ratio)
    m_never = evaluate_rule(np.zeros(len(test), bool), cost_ratio)
    m_always = evaluate_rule(np.ones(len(test), bool), cost_ratio)

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Unsafe days caught", f"{m['recall']:.0%}")
    c1.caption(f"{m['caught']} of {m['unsafe']}. 95% interval {m['recall_ci'][0]:.0%} to "
               f"{m['recall_ci'][1]:.0%}")
    c2.metric("Flags that were truly unsafe", f"{m['precision']:.0%}" if m["flags"] else "n/a")
    if m["flags"]:
        c2.caption(f"95% interval {m['precision_ci'][0]:.0%} to {m['precision_ci'][1]:.0%}")
    c3.metric("Flags per beach per season", f"{m['flags_per_beach_season']:.1f}")
    c3.caption(f"{m['flags']} flags, {m['false_alarms']} of them false alarms")
    c4.metric("Cost per 100 beach-days", f"{m['cost']:.1f}",
              f"{m['cost'] - m_never['cost']:+.1f} vs. never flagging", delta_color="inverse")
    c4.caption(f"In false-alarm units. 95% interval {m['cost_ci'][0]:.1f} to {m['cost_ci'][1]:.1f}")

    rows = []
    for g in grid_t:
        f = scores >= g
        tp = (f & (y_te == 1)).sum()
        fp = (f & (y_te == 0)).sum()
        rows += [{"threshold": g, "metric": "Share of unsafe days caught",
                  "value": tp / y_te.sum()},
                 {"threshold": g, "metric": "Share of flags truly unsafe",
                  "value": tp / (tp + fp) if tp + fp else np.nan}]
    curves = pd.DataFrame(rows)
    lines = alt.Chart(curves).mark_line(strokeWidth=2.5).encode(
        x=alt.X("threshold:Q", title="Alert threshold"),
        y=alt.Y("value:Q", title="Share", axis=alt.Axis(format="%"), scale=alt.Scale(domain=[0, 1])),
        color=alt.Color("metric:N", title=None, legend=alt.Legend(orient="top", labelLimit=300),
                        scale=alt.Scale(domain=["Share of unsafe days caught",
                                                "Share of flags truly unsafe"],
                                        range=[LAKE, "#e67e22"])))
    now = alt.Chart(pd.DataFrame({"t": [threshold]})).mark_rule(
        color="black", strokeWidth=2).encode(x="t:Q")
    trn = alt.Chart(pd.DataFrame({"t": [best_train_t]})).mark_rule(
        color=ALERT, strokeDash=[6, 4]).encode(x="t:Q")
    st.altair_chart((lines + now + trn).properties(height=320), use_container_width=True)
    st.caption(f"Black line: your threshold. Red dashed line: the threshold that minimises "
               f"cost on the 2017–24 training seasons at a {cost_ratio}:1 cost ratio "
               f"({best_train_t:.3f}). Choosing it on training data and judging it on test "
               "data keeps the comparison honest.")

    def fmt(r, name):
        return {"Rule": name,
                "Unsafe days caught": f"{r['caught']}/{r['unsafe']} ({r['recall']:.0%})",
                "Flags": r["flags"], "False alarms": r["false_alarms"],
                "Cost per 100 days": f"{r['cost']:.1f}"}
    table = pd.DataFrame([
        fmt(m, f"Model at your threshold ({threshold:.3f})"),
        fmt(m_best, f"Model at training-chosen threshold ({best_train_t:.3f})"),
        fmt(m_pers, "Yesterday's result (current practice)"),
        fmt(m_never, "Never flag"),
        fmt(m_always, "Flag every day"),
    ])
    st.dataframe(table, hide_index=True, use_container_width=True)
    st.caption("Intervals come from resampling whole test days 1,000 times, so days with "
               "shared weather move together. With only 163 unsafe beach-days in the test "
               "seasons, every rate here carries an interval of roughly ±10 points.")

# ---------------------------------------------------------------------------
# Tab 3: performance, importance, failure conditions
# ---------------------------------------------------------------------------
with tab_limits:
    ap, ap_ci, base_rate = headline_ap()
    m50 = evaluate_rule(scores >= DEFAULT_T, 10)
    st.subheader("Headline result (2025–26 seasons, never used in training)")
    st.markdown(
        f"- At the default threshold the model caught **{m50['caught']} of {m50['unsafe']} unsafe "
        f"beach-days ({m50['recall']:.0%}, 95% interval {m50['recall_ci'][0]:.0%} to "
        f"{m50['recall_ci'][1]:.0%})**. Acting on yesterday's result caught "
        f"{m_pers['caught']} ({m_pers['recall']:.0%}, {m_pers['recall_ci'][0]:.0%} to "
        f"{m_pers['recall_ci'][1]:.0%}).\n"
        f"- The cost is false alarms: only **{m50['precision']:.0%}** of flags were truly unsafe, "
        f"about {m50['flags_per_beach_season']:.0f} flags per beach per season.\n"
        f"- Ranking quality (average precision) was **{ap:.3f}** (95% interval {ap_ci[0]:.3f} to "
        f"{ap_ci[1]:.3f}), against {base_rate:.3f} for random guessing, about "
        f"{ap / base_rate:.1f}× better. On the 2025 days where the city published its own "
        "predictions, the model scored 0.170 against the city's 0.089 (from the Milestone 3 notebook).")

    st.subheader("Which inputs the model leans on")
    labels = {"beach": "Which beach","log_reading_prev": "Yesterday's reading (log)", "exceed_prev": "Yesterday exceeded",
              "no_prev": "No sample yesterday", "log_rain_24h": "Rain, last 24 h (log)",
              "log_rain_48h": "Rain, last 48 h (log)", "air_temp_mean": "Air temperature",
              "humidity_mean": "Humidity", "wind_speed_mean": "Wind speed",
              "onshore_wind_mean": "Onshore wind", "solar_mean": "Solar radiation",
              "pressure_mean": "Pressure"}
    imp = importance_table()
    imp["feature"] = imp["feature"].map(labels)
    chart = alt.Chart(imp).mark_bar().encode(
        x=alt.X("drop:Q", title="Drop in test average precision when this input is shuffled"),
        y=alt.Y("feature:N", sort="-x", title=None, axis=alt.Axis(labelLimit=250, labelOverlap=False)),
        color=alt.condition(alt.datum.drop > 0, alt.value(LAKE), alt.value(GREY)),
        tooltip=[alt.Tooltip("drop:Q", format=".4f"), alt.Tooltip("sd:Q", format=".4f")])
    st.altair_chart(chart.properties(height=380), use_container_width=True)
    st.markdown(
        "Which beach it is matters most, followed by the last 24 hours of rain and yesterday's "
        "reading. Shuffling a grey input left the test score unchanged or slightly better, so it "
        "adds nothing measurable on the test seasons. **This "
        "is predictive importance, not a causal effect.** Solar radiation carries a positive "
        "weight because sunny days are warm days, not because sunlight feeds bacteria. Knowing "
        "what actually drives exceedances would take a different design, such as sampling "
        "before and after sewer overflow events or measuring every pollution source. None of "
        "these inputs is a lever the Park District can pull; the decision the model informs is "
        "*when to post a caution*, and that is the only action it supports.")

    st.subheader("When not to trust it, and what to watch")
    st.markdown(
        "- **A shift in the base rate.** Exceedances fell from 7.7% of beach-days in 2017–24 to "
        "4.5% in 2025–26, so a threshold learned on older seasons flags too often. Recalibrate "
        "before each season and track the weekly share of flags that are confirmed by the lab.\n"
        "- **Broken weather stations.** The 63rd Street station has been largely offline since "
        "2023, so south-side beaches borrow weather from farther away. Watch station uptime and "
        "the distance to the station used.\n"
        "- **New beaches or new conditions.** Howard, Rogers and Humboldt have fewer seasons of "
        "data, and a storm larger than anything in 2017–26 is outside what the model has seen.\n"
        "- **A change in the lab method or the 1,000 CCE standard** would change what an "
        "exceedance means and void the training labels.\n"
        "- **Monitor:** each month, compare flags with the afternoon lab results. If the share "
        "of unsafe days caught falls toward the 13% that yesterday's result achieves, or the "
        "share of flags that are truly unsafe falls toward the 4.5% base rate, the model has "
        "stopped adding value and should be retrained.")
    st.caption("Data: City of Chicago Data Portal (beach lab results, beach weather stations), "
               "2017–2026 swim seasons, excluding 2020. Model retrained from beach_data.csv each "
               "time the app starts.")
