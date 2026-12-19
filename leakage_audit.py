# %% [markdown]
# ## Leakage audit: is every feature known by the 8:00 am decision?
# Paste each cell block below into its own notebook cell, in the same folder as beach_data.csv.
# weather.csv and lab.csv are optional; the checks that need them are skipped if they are missing.

# %%
# ---------------------------------------------------------------------------
# MECHANISM CHECKS (answers in comments)
#
# 1) Does (timestamp + 16h).dt.normalize() put the 8:00 reading in day D or D-1?
#    Worked example, decision day D = 2024-07-16:
#      2024-07-15 08:00 + 16h = 2024-07-16 00:00 -> normalize -> 2024-07-16 (day D)
#      2024-07-16 07:00 + 16h = 2024-07-16 23:00 -> normalize -> 2024-07-16 (day D)
#      2024-07-16 08:00 + 16h = 2024-07-17 00:00 -> normalize -> 2024-07-17 (day D+1)
#    So the window for D is [D-1 08:00, D 07:00]. The 8:00 reading of D-1 is in it;
#    the 8:00 reading of D is not, it goes to D+1. Two caveats the cell below tests:
#    any off-the-hour stamp up to D 07:59 would also land in D, and the 07:00 row
#    is only safe if it summarizes the hour *before* 07:00 (interval_rain trailing),
#    not 07:00-08:00.
#
# 2) Can collapsing duplicate beach-days to their max leak a same-day value into
#    exceed_prev?
#    No, not through the collapse itself. groupby(["beach","date"]).max() only pools
#    samples that share a calendar date, and the lag then takes the row whose date
#    is exactly D-1 (consecutive check). Every value pooled into that row was sampled
#    on D-1, so no day-D sample can reach it. The one way it could still be unknown
#    at 8:00 on D: a D-1 duplicate collected late on D-1 (an afternoon resample)
#    whose result posted after 8:00 on D. beach_data.csv has dropped the time of
#    day, so that can only be checked against lab.csv (done below if present).
#
# 3) Could the fallback station supply hours after 07:00?
#    No. The fallback loop merges the same weather_daily table on (station, date),
#    and every station's weather_daily row was built with the same +16h rule, so a
#    fallback row has exactly the same [D-1 08:00, D 07:00] window. The solar fill
#    (city mean for the same date) and rain_48h (that station's previous window)
#    also stay inside windows ending at 07:00 on D. What the fallback does allow is
#    a station with very few hours (n_hours can be 2): a quality problem, not a
#    timing one.
# ---------------------------------------------------------------------------

import os
import numpy as np
import pandas as pd

bd = pd.read_csv("beach_data.csv", parse_dates=["date"]).sort_values(["beach", "date"])

# --- empirical checks that need only beach_data.csv --------------------------
# lag features: recompute from the file's own readings, previous calendar day only
prev = bd.groupby("beach")[["date", "dna_reading_mean"]].shift(1)
consec = prev["date"] == bd["date"] - pd.Timedelta(days=1)
lag_re = np.log10(prev["dna_reading_mean"] + 1).where(consec)
both = lag_re.notna() & bd["log_reading_prev"].notna()
lag_maxdiff = (lag_re - bd["log_reading_prev"])[both].abs().max()
lag_orphan = (bd["log_reading_prev"].notna() & lag_re.isna()).sum()  # D-1 row dropped later by dropna
ties = np.isclose(bd["log_reading_prev"], np.log10(bd["dna_reading_mean"] + 1))
ties_exceed = int(bd.loc[ties, "exceed"].sum())
ep_re = ((10 ** bd["log_reading_prev"] - 1) > 1000).astype(float).where(bd["log_reading_prev"].notna())
ep_bad = int((ep_re != bd["exceed_prev"])[bd["exceed_prev"].notna()].sum())

# weather: one value per (station, date), i.e. nothing beach-specific or same-day leaks in
wx = ["rain_24h", "air_temp_mean", "humidity_mean", "wind_speed_mean",
      "onshore_wind_mean", "pressure_mean", "rain_48h"]
wx_unique = int(bd.groupby(["station_used", "date"])[wx].nunique().max().max())

# rain_48h must equal rain_24h(D) + rain_24h(D-1) from the same station
sd = bd.drop_duplicates(["station_used", "date"])[["station_used", "date", "rain_24h"]]
sd_next = sd.assign(date=sd["date"] + pd.Timedelta(days=1)).rename(columns={"rain_24h": "r_prev"})
m = bd.merge(sd_next, on=["station_used", "date"], how="left")
ok = m["r_prev"].notna() & m["rain_48h"].notna()
r48_maxdiff = (m["rain_48h"] - m["rain_24h"] - m["r_prev"])[ok].abs().max()

# --- optional raw-file checks -------------------------------------------------
raw_note = "weather.csv not found: raw-hour check skipped"
if os.path.exists("weather.csv"):
    w = pd.read_csv("weather.csv", parse_dates=["measurement_timestamp"])
    w = w.drop_duplicates(["station_name", "measurement_timestamp"])
    w["date"] = (w["measurement_timestamp"] + pd.Timedelta(hours=16)).dt.normalize()
    used = bd[["station_used", "date"]].drop_duplicates().rename(columns={"station_used": "station_name"})
    wu = w.merge(used, on=["station_name", "date"])
    lag_h = (wu["date"] - wu["measurement_timestamp"])  # time from reading to midnight of D
    latest = wu.loc[lag_h.idxmin(), "measurement_timestamp"]
    hours_after_7 = int(((wu["measurement_timestamp"].dt.normalize() == wu["date"])
                         & (wu["measurement_timestamp"].dt.hour >= 8)).sum())
    off_hour = int((wu["measurement_timestamp"].dt.minute != 0).sum())
    raw_note = (f"raw rows feeding beach_data: latest clock time on day D = "
                f"{latest:%H:%M}; rows at/after 08:00 on D = {hours_after_7}; "
                f"off-the-hour stamps = {off_hour}")

lab_note = "lab.csv not found: sample-time check skipped"
if os.path.exists("lab.csv"):
    lab = pd.read_csv("lab.csv", usecols=["beach", "dna_sample_timestamp", "dna_reading_mean"])
    ts = pd.to_datetime(lab["dna_sample_timestamp"].str.replace(r"^0023-", "2023-", regex=True),
                        format="ISO8601", errors="coerce")
    lab = lab.assign(ts=ts).dropna(subset=["ts", "dna_reading_mean"])
    late = lab[(lab["ts"].dt.hour * 60 + lab["ts"].dt.minute) > 8 * 60 + 30]
    date_only = (lab["ts"].dt.hour.eq(0) & lab["ts"].dt.minute.eq(0)).mean()
    lab_note = (f"lab samples stamped after 08:30: {len(late):,} of {len(lab):,}; "
                f"share stamped exactly 00:00 (time unknown): {date_only:.0%}")

# --- the audit table ----------------------------------------------------------
W = "D 07:00 (hourly reading; window D-1 08:00 to D 07:00)"
wx_ev = (f"+16h/normalize rule; one value per station-day (max distinct = {wx_unique}); "
         f"fallback uses same window. {raw_note}")
rows = [
    ("beach", "static", "yes", "beach identity, fixed"),
    ("rain_24h", W, "yes", wx_ev),
    ("log_rain_24h", W, "yes", "log1p of rain_24h"),
    ("rain_48h", W + "; starts D-2 08:00", "yes",
     f"= rain_24h(D) + rain_24h(D-1) same station, max diff {r48_maxdiff:.1e} on {ok.sum():,} rows"),
    ("log_rain_48h", W, "yes", "log1p of rain_48h (NaN filled with rain_24h)"),
    ("air_temp_mean", W, "yes", wx_ev),
    ("humidity_mean", W, "yes", wx_ev),
    ("wind_speed_mean", W, "yes", wx_ev),
    ("onshore_wind_mean", W, "yes", wx_ev),
    ("pressure_mean", W, "yes", wx_ev),
    ("solar_mean", W, "yes", wx_ev + "; zero-solar fill = city mean of the same window"),
    ("log_reading_prev", "D-1 sample (<=08:30), posted D-1 ~13:30", "yes",
     f"recomputed from D-1 row, max diff {lag_maxdiff:.1e} on {both.sum():,} rows; "
     f"{lag_orphan} from D-1 rows later dropped; {ties.sum()} exact ties with today, "
     f"{ties_exceed} of them exceedances. {lab_note}"),
    ("exceed_prev", "D-1 sample (<=08:30), posted D-1 ~13:30", "yes",
     f"matches log_reading_prev > 1000 ({ep_bad} mismatches)"),
    ("no_prev", "D-1 (whether D-1 was sampled)", "yes", "missingness of the D-1 lag"),
    # in the file but not model features
    ("station_used / station_dist_km / n_hours", W, "yes", "chosen by which stations had rows in the window"),
    ("dna_reading_mean / exceed", "D sample, posted D ~13:30", "no", "TARGET: must never be a feature"),
]
audit = pd.DataFrame(rows, columns=["feature", "latest timestamp it can contain", "known by 8 am", "evidence"])
with pd.option_context("display.max_colwidth", None):
    display(audit)

# %%
# ---------------------------------------------------------------------------
# ITERATE: recompute rain_24h and air_temp_mean by hand for five random beach-days
# ---------------------------------------------------------------------------
w = pd.read_csv("weather.csv", parse_dates=["measurement_timestamp"])
w = w.drop_duplicates(["station_name", "measurement_timestamp"])  # same as EDA

sample = bd.dropna(subset=["station_used"]).sample(5, random_state=3916)
for _, r in sample.iterrows():
    D = r["date"]
    start, end = D - pd.Timedelta(hours=16), D + pd.Timedelta(hours=7)  # D-1 08:00 .. D 07:00
    raw = w[(w["station_name"] == r["station_used"])
            & w["measurement_timestamp"].between(start, end)].sort_values("measurement_timestamp")
    rain_hand = raw["interval_rain"].sum()
    temp_hand = raw["air_temperature"].mean()
    ok_rain = np.isclose(rain_hand, r["rain_24h"])
    ok_temp = np.isclose(temp_hand, r["air_temp_mean"])
    ok_n = len(raw) == r["n_hours"]
    print(f"{r['beach']:<14} {D:%Y-%m-%d} via {r['station_used']}: "
          f"hours {raw['measurement_timestamp'].min()} to {raw['measurement_timestamp'].max()} (n={len(raw)} vs n_hours {r['n_hours']:.0f}{'' if ok_n else ' COUNT MISMATCH'}) | "
          f"rain {rain_hand:.2f} vs {r['rain_24h']:.2f} {'OK' if ok_rain else 'MISMATCH'} | "
          f"temp {temp_hand:.2f} vs {r['air_temp_mean']:.2f} {'OK' if ok_temp else 'MISMATCH'}")
    if not (ok_rain and ok_temp and ok_n):
        print(raw[["measurement_timestamp", "interval_rain", "air_temperature"]].to_string(index=False))

    # is interval_rain trailing? if so it equals the change in total_rain over the previous hour,
    # which means the 07:00 row holds rain from 06:00-07:00 and nothing after 07:00
    if "total_rain" in raw and raw["total_rain"].notna().sum() > 2:
        d_total = raw["total_rain"].diff()
        trailing = np.isclose(d_total, raw["interval_rain"], atol=0.05)[1:].mean()
        print(f"   interval_rain == diff(total_rain) on {trailing:.0%} of hours (high = trailing hour)")
