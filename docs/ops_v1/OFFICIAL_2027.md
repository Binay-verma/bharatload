# Comparison with the forecasts of the load despatch centres, January to June 2027

Written on 2 January 2027, 18:52 IST, before the first target day. The program is `src/ops_v1/official_2027.py`, committed together with this file.

## Why there is a second document

The first test of `PROSPECTIVE_2027.md` compares BharatLoad with the error in the daily notes of Grid-India. On 2 January 2027 the newest note on its page was that of
13 November 2026. If the notes do not return, this test will have no days and can only be reported as not possible. The load despatch centres of the north and the east
publish their day-ahead forecasts and errors almost every day, and Grid-India publishes a forecast for every week. This document fixes a comparison with these forecasts.

It is an addition. The registered test, its rules, its program and its correction for several tests stay as they are and are reported first, whatever they give. The
comparison here is not part of the registration at the OSF. It is shown as a comparison with rules that were fixed in public before the days began, no more.

## Comparisons

| No. | Official forecast | Measure | BharatLoad |
|---|---|---|---|
| O1 | India, coming week: chart of Grid-India, total of the 672 quarter hours | absolute error of the energy of the week in % | sum of the forecasts with horizons 6 to 12, made from the data up to the Tuesday before |
| O2 | Northern region, next day | absolute error of the energy of the day in % | forecast with horizon 2, data up to day d - 2 |
| O3 | Eastern region, next day | as O2 | as O2 |
| O4 | Southern region, next day | as O2 | as O2 |
| O5 | Western region, next day, if the forecasts are published again | as O2 | as O2 |

- Forecasts of BharatLoad: those of the registered daily run (`daily.py`, files in `data/ops_v1_daily`), made before 00:00 Indian time of the target day, or of the first day
  of the week.
- Target days: 4 January to 30 June 2027. Weeks: Mondays from 11 January to 21 June 2027, 24 weeks. The forecast of Grid-India for the week of 4 January was already public.
- Day-ahead forecasts of the centres: column "day ahead" of their daily files. Each side is judged by its own record of the demand, as in the back-test. A day counts only with
  all 96 quarter hours and if the two records of the energy differ by 3 % at most. Days on which the official forecast is more than 1.5 times or less than two thirds of the
  demand are taken as faulty files, left out, and their number is reported.
- Chart of Grid-India: the first version that was published before the week begins, read from the line in the PDF (`official.py`). It is judged by the energy in the daily
  reports, like ours. If the centre also publishes its own error for the week, both are given.
- Test of Diebold and Mariano, two-sided, because the southern centre was better than BharatLoad in the back-test. Newey-West variance with 28 lags for days and 4 for weeks.
  Holm's correction over the comparisons that have at least 120 valid days or 20 valid weeks, level 5 %. With fewer the result is only described.
- The comparisons are made once, after the values of 30 June 2027 and the files for this day have been published, and not before 15 July 2027. All of them are reported.
- No comparison of the two sides is computed before that. The files are only collected.
- Described without a test: the exploratory system with all additions on the same days, and the errors by month.

## Collecting the files

Some of the files disappear from the pages after a few months. `official_2027.py collect` stores the quarter hours of every file in `data/ops_v1_official`. A value that was
stored once is not changed. If the sites do not answer the automatic job, the author loads the files with the same program from his own computer, at least once a month.

## What the back-test suggests

`official_2027.py power` applies O1, O2, O4 and O5 to windows of the same length in the back-test. BharatLoad was clearly better in 15 of 28 windows for the coming week, in all 3
windows for the north and in 13 of 14 windows for the west, and the southern centre was clearly better in all 33 windows (p below 0.05 without correction). For the east no
comparison had been made when this was written.
