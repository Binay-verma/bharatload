# Protocol: how well can daily electricity demand be forecast 1 to 14 days ahead in every Indian state?

Status: written before any forecast error for a day after 31 December 2022 was computed in this study.
The commit that adds this file is the time stamp. Later changes go into `PROTOCOL_CHANGES.md` with date and reason;
this file is not edited.

## 1. Questions

1. How accurate are current methods for daily energy (GWh) and daily peak demand (MW) in every state, 1 to 14 days ahead?
2. How much do weather forecasts help when they are the forecasts that really existed at that time, not the actual weather?
3. How much does a festival calendar help, on festival days and over the whole year?
4. Do ready-made time-series foundation models beat models trained on the Indian data, and does that change for days after
   the models were released?
5. Does combining models help, and are the prediction ranges honest?
6. How does the all-India forecast compare with the day-ahead errors that Grid-India publishes for its own forecast?

## 2. What had been looked at before this file

- Model settings were chosen on origins from July 2021 to December 2022 with data up to 31 December 2022 only. The numbers
  seen there are in `DEVELOPMENT.md`.
- Demand values after 2022 were read by the data quality rules (`src/ops_v1/build_panel.py`). No forecast was made for them.
- The earlier study of festival flags (registrations yw7mr, f9tv4) scored seven-day windows around five festivals up to
  2025 in 17 states. It used no weather, and no result for ordinary days after 2022 is known from it.
- Other people's published errors for some of these days were read: open-source projects report 1.0 % one day ahead for
  all-India energy (arun0786-co) and 1.8 % two days ahead for the all-India peak (Grid-Sentinel, whose notes also compare weather
  and no weather for 22 states on one fixed split). Grid-India's own published day-ahead energy error averages 1.9 %.

## 3. Data

- Demand: Grid-India daily Power Supply Position reports, 31 December 2018 to 24 December 2026, 34 areas, five regions, India.
  Snapshot, licences and commit numbers: `data/ops_v1/source/SOURCES.json`. Repairs: `data/ops_v1/quality_log.csv`.
  Values that a rule repaired or doubts are used as input after repair and are never scored.
- Festivals: 53 typed day flags and one public-holiday flag per state (`src/ops_v1/festivals.py`).
- Weather: daily mean temperature. Observed values: Open-Meteo, ERA5-based. Forecasts: Open-Meteo Previous Runs archive of
  the US GFS model, issued 1 to 7 full days before the hour concerned. A forecast used for horizon h is at least h days old
  at the target hour, so it existed at the end of the origin day. Every forecast is corrected by a regression on the forecast
  anomaly, the last observed anomaly and the last known forecast error, refitted every day on errors known at the origin
  (`src/ops_v1/weather_build.py`). For days 8 to 14 the same regression uses the 7-day forecast. Days without an archived
  forecast (30 December 2023 to 25 January 2024) use the seasonal normal and the fading last anomaly.
- Rain, humidity and sunshine forecasts are archived only from January 2024. They enter a separate comparison (level L3 below),
  each corrected by the same regression.

## 4. Forecast design

- Origin t: the last day with known demand. The report for day t appears on the morning of day t + 1.
  Horizon 1 is the day of that morning. **Horizon 2 is the day-ahead forecast**: the grid code asks for it by 10:00 on the
  previous day, when the last complete day is two days before the target.
- Origins: every day from 1 July 2022 to 24 December 2026 (1,638). Scored target days: 1 January 2023 to 24 December 2026.
  The second half of 2022 only fills the error history that the prediction ranges need. The last origin has no known target
  day yet: it is the live forecast (section 9).
- Horizons 1 to 14 days. Series: 34 areas, five regions, India. Targets: energy (main), peak demand (second).

## 5. Information levels

| Level | The model sees |
|---|---|
| L0 | past demand and the calendar (weekday, season) |
| L1 | L0 + festivals |
| L2 | L1 + observed temperature up to the origin + archived temperature forecasts for the target days |
| L2* | L2 with the actual temperature of the target days (cannot exist in real use; upper bound) |
| L3 | L2 + rain, humidity and sunshine, observed and archived forecasts (origins from 2024 on only; 23 large states) |

## 6. Models (settings frozen here)

- **SN**: the same weekday of the last known week.
- **ETS**: automatic exponential smoothing with a weekly season on log demand, last 728 days; form and parameters chosen every
  28 days, states filtered to every origin.
- **Ridge**: two stages. (1) Effects of temperature (linear plus five hinges at the 15/35/55/75/90 % points of 2019-2022; target
  day, day before, mean of two and three days before) and of festivals, from differences to the same weekday one and two
  weeks before and after; half-life 1460 days; ridge weight 60 for temperature, 2 for festival flags around the all-India mean
  effect (its own weight 5); March to June 2020 left out. (2) Direct ridge regression per series and horizon on what is left:
  last seven days, weekly and monthly means, the same weekday two and three weeks ago, the change over the same days one and
  two years ago, weekday, season; half-life 730 days, last 1460 days, ridge weight 10. Both stages are refitted every 28 days.
- **LightGBM**: one model for all series in each of the horizon groups 1, 2, 3-5, 6-10, 11-14; median loss, 63 leaves, 500 trees,
  learning rate 0.05; trained on actual weather; refitted every quarter.
- **GRU**: one encoder-decoder recurrent network for all series, nine deciles; refitted every half-year; mean of two seeds.
- **Foundation models**, used as released, last 730 days as context: Chronos-2 (October 2025), TimesFM-3.0 (August 2026),
  Chronos-3-small (December 2026), each in one pass without averaging over transformed copies. *Raw*: demand only (L0).
  *Adjusted*: the stage-1 effects of the ridge model are taken out of the history and the effects of the target days are put
  back (L1, L2, L2*). FM = mean of the three medians in logs.
- **Combination**: one third ridge, one third LightGBM, one third FM, in logs, at the same information level.
- Secondary versions of the foundation models (energy only): Chronos-3-base and Chronos-3-large; the whole known history as context
  (L0); temperature and public holiday given to the model as covariates ("native"); Chronos-2 fine-tuned every half-year on the 40
  series up to the origin (adjusted series, and raw series with the two covariates; 1,000 steps, batch 64). The fine-tuning
  setting (all weights or LoRA, two learning rates each) is picked by the lowest mean absolute log error on origins from July 2021
  to December 2022 after training on days up to 1 July 2021 (`src/ops_v1/fm_gpu.py`).

## 7. Prediction ranges

Deciles of the combination: its forecast plus the empirical deciles of its own log errors for the same series and horizon over
the last 365 days known at the origin (at least 150). The foundation models and the GRU are scored with their own deciles and with
this correction. The 80 % range (10 % to 90 %) should contain 80 % of the days.

## 8. Scores and tests

- Point: absolute percentage error (MAPE) and absolute error divided by the mean absolute change to the same weekday one week
  earlier over the two years before the origin (MASE). Ranges: mean pinball loss over nine deciles, scaled the same way, and coverage.
  State results are averaged with equal weight over the 34 areas; energy-weighted errors are also given.
- Test of A against B at one horizon: daily mean over the 34 areas of the difference in scaled absolute error; its mean is tested
  with a Newey-West standard error (Bartlett weights, 28 lags). Intervals for relative changes: moving-block bootstrap,
  28-day blocks, 5,000 draws.

Primary tests (energy, target days 2023-01-01 to 2026-12-24), Holm correction over all of them, 5 % level:

| No. | Statement | Side |
|---|---|---|
| T1 | Combination L2 has a lower error than combination L1 at horizon 2 | one |
| T2 | the same at horizon 7 | one |
| T3 | the same at horizon 14 | one |
| T4 | On days with a typed festival flag, combination L1 has a lower error than combination L0 at horizon 2 | one |
| T5 | Combination L2 has a lower error than each of its three members at horizon 2 (largest of the three p-values) | one |
| T6 | FM L2 and LightGBM L2 have different errors at horizon 2 | two |
| T7 | All-India energy, days with a published figure: the absolute percentage error of combination L2 at horizon 2 is lower than Grid-India's published day-ahead energy error | one |

Everything else is secondary and is reported without a claim of confirmation: other horizons; peak demand; single states (with the
Benjamini-Hochberg correction); encodings of the festival calendar (typed only, public holiday only, both); level L3 from 2024; the
secondary versions of the foundation models; reconciliation of states, regions and India; the live forecast; and the foundation
models on days that they cannot have seen in training. These are the days after 15 January 2025 for Chronos-3 (the end of its training
data as its authors state it), from 1 November 2025 for Chronos-2 (released in October 2025) and from 1 September 2026 for TimesFM-3.0
(released in August 2026; neither states an end of the training data).

## 9. Live forecast

The frozen system makes one forecast for the 14 days after the last published day (25 December 2026 to 7 January 2027), with the GFS
run that was out on 25 December. The forecast file is written before any of these days is in the data and is scored later with
a script that is committed with it.
