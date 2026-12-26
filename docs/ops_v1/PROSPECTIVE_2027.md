# Prospective test of BharatLoad, January to June 2027

Written on 26 December 2026, before the first target day. The back-test of the study uses demand data that were public when the rules were written. This test
uses only days that nobody could know. Its rules are fixed here. The script is `src/ops_v1/prospective.py`, committed together with this file.

## Forecasts

- System: BharatLoad (combination L2 of the study: ridge, LightGBM and the mean of Chronos-2, TimesFM-3.0 and Chronos-3-small, one third each in logs), run by
  `src/ops_v1/daily.py` once a day on GitHub (`.github/workflows/daily_forecast.yml`). Every forecast is committed to the repository at once, and GitHub keeps the time.
- Target days: 1 January to 30 June 2027 (181 days).
- Forecast that counts for day d: horizon 2, made from the data up to day d - 2 and before 00:00 Indian time of day d. The column `made` gives the time; the time of
  the commit on GitHub is the evidence. A day without such a forecast is left out, and the number of these days is reported.
- Models, settings, the equal weights of the combination and the weights of the foundation models stay as they are. Ridge and LightGBM are fitted again on newer data by the
  fixed rules in `daily.py`, as in the back-test. An error in a program that stops the daily run may be repaired. Every repair is logged in `PROTOCOL_CHANGES.md` with date and
  reason, and forecasts that were already made are never made again.

## Observed values

- Energy and peak demand: Power Supply Position reports of Grid-India as parsed by Grid-Sentinel, with the repair rules of the study. A value that was added once is not
  changed later. Repaired values are not scored.
- Error of Grid-India: absolute value of the day-ahead error of the energy in its daily note, from the same source.

## Tests

| No. | Comparison | Measure per day |
|---|---|---|
| P1 | India, energy: BharatLoad against the published error of Grid-India | absolute percentage error |
| P2 | 34 areas, energy: BharatLoad against the same weekday of last week | mean over the areas of the absolute error divided by its scale |
| P3 | 34 areas, peak: BharatLoad against the same weekday of last week | mean over the areas of the absolute error divided by its scale |

- Scale of an area: mean absolute weekly difference over the two years up to 24 December 2026.
- Test of Diebold and Mariano, one-sided (BharatLoad has the lower error), Newey-West variance with 28 lags, as in the study. Holm's correction over the three tests, level 5 %.
- A test is made once, after the values of 30 June 2027 have been published, and only with at least 120 valid days. With fewer days the result is only described.
- All three results are reported, whatever they are.
- Described without a test: share of values inside the 80 % range, results by month and by area, horizons 1 and 3 to 14, and the number of days without a forecast.

## What the back-test suggests

The same tests were applied to every window of 181 days that begins on the first of a month in the back-test (`prospective.py power`). P2 and P3 were significant in all
42 windows, P1 in 33 of 35 windows with enough published errors (p below 0.05 without correction). The error of BharatLoad for India was 8 to 41 % below that of Grid-India. A
failure of P1 is therefore possible, for example if Grid-India improves its forecast.

## Limits

The published error of Grid-India is not defined in its notes. The festival calendar for 2027 is already in the repository (`festival_typed.csv`, `festival_pooled.csv`); festivals
that depend on the moon can fall one day earlier or later. The licence of TimesFM-3.0 allows
non-commercial use only.
