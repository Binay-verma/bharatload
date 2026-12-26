# Extension: demand of India for every quarter hour of the next day

Written on 26 December 2026, 05:56 IST, before any quarter-hour forecast for a day after 2022 was made or scored. It is an addition to the main
study (`PROTOCOL.md`), decided after the main results had been seen. The Grid Code asks the load despatch centres for a forecast of every time block of
the next day; the main study gives only the energy and the peak of the day.

## Data

- Quarter hours: "demand met" of India, 96 values a day, from the daily reports of Grid-India as parsed by Grid-Sentinel, 4 November 2024 to
  24 December 2026 (`gs_quarter_hours.csv.gz`).
- Hours: demand of India, January 2019 to April 2024, from the same project (`gs_hourly_load.csv.gz`). Used to choose settings and to train the regression.
- Looked at so far: number of values per day and agreement with the daily reports (mean of the 96 values times 24 hours against the energy met: median 1.0006;
  highest value against the reported peak: 0.999). Eighteen days have no quarter hours, two days have one value; days with more than six missing values are not
  scored, single gaps are bridged.

## Forecast

Target: the 96 values of day t + 2 for every origin t, as in the main study (day-ahead forecast made on the morning of t + 1). The demand of a quarter hour
is the mean demand of the day times the shape of the day.

- Mean of the day: energy forecast of the main system for India (combination L2, horizon 2), converted with the median ratio of mean demand to energy over the last
  28 known days.
- Shape: mean of Chronos-2, TimesFM-3.0 and Chronos-3-small in logs. Every model reads the last 2,048 quarter hours (21 days) up to the end of day t and forecasts
  192 steps; the last 96, divided by their mean, are the shape. Missing days in the input take the values of the same weekday one week before.
- Compared with: (a) the same weekday of last week as it was; (b) the last known day; (c) last week's shape with our mean of the day; (d) a ridge regression for the
  shape of every hour (change against last week from the newest known days, temperature forecast, festivals) with our mean of the day; (e) the foundation models
  without our mean of the day; (f) the mean of the shapes of (d) and of the foundation models; (g) the shape of the system with the true energy of the day.

## Choice of the settings

On hourly data, target days July 2021 to December 2022, error of the shape alone (mean of the day taken as known): last week's shape 1.63 %, regression 1.28 to
1.36 % for twelve settings (half-life 730 days and ridge weight 1 chosen: 1.28 %). On 79 of these days, one in seven: last week 1.54 %, regression 1.19 %,
foundation models 0.93 % (Chronos-2 0.98, TimesFM-3.0 0.99, Chronos-3-small 0.92), mean of regression and foundation models 0.99 %. The foundation models have the
lowest error and therefore give the shape of the system.

## Score and tests

Test days: 1 January 2025 to 24 December 2026. Error of a day: mean absolute percentage error over its 96 quarter hours. Three comparisons, one-sided, with the
test of Diebold and Mariano (28 lags) and Holm's correction over the three:

- Q1: the system has a lower error than the same weekday of last week.
- Q2: the system has a lower error than last week's shape with the same mean of the day.
- Q3: the system has a lower error than the day-ahead error that Grid-India publishes. From 14 January 2026 its daily notes give this error as a mean over the time
  blocks of the day ("demand met"). The notes do not say when the forecast was made.

Everything else (error by time of day and season, highest value and its time, ranges from the errors of the last 60 known days) is descriptive.
