# BharatLoad

Day-ahead to 14-day forecasts of the daily electricity demand (energy and peak) of India, its five regions and 34 state-level areas, made from public data only.

BharatLoad is the mean of three forecasts on the log scale: a two-stage ridge regression, gradient-boosted trees (LightGBM), and the mean of three pretrained foundation models
(Chronos-2, TimesFM-3.0, Chronos-3-small) that receive the effects of temperature and festivals through the regression. The three foundation models are the work of
their authors and are used without training.

This repository holds the data, the code, the rules and the results of the study "Short-term electricity demand forecasting for all Indian states using archived
weather forecasts and festival calendars".

## Results of the back-test, 1 January 2023 to 24 December 2026

Mean absolute percentage error:

| Series | 1 day ahead | 2 days (day-ahead) | 7 days | 14 days | same weekday of last week, day-ahead |
|---|---|---|---|---|---|
| Energy, mean of 34 areas | 3.1 | 4.0 | 5.6 | 6.6 | 7.8 |
| Energy, India | 0.9 | 1.4 | 2.6 | 3.4 | 4.0 |
| Peak, mean of 34 areas | 3.2 | 3.8 | 5.2 | 6.1 | 7.1 |
| Peak, India | 1.3 | 1.6 | 2.8 | 3.6 | 4.1 |

For the energy of India, BharatLoad has a day-ahead error of 1.37 % on 1,125 days with a published error of Grid-India, which has 1.92 %.
For the 96 quarter hours of the next day the errors are 1.96 and 2.55 % (293 days).

Every forecast uses only what was known on the forecast day, including archived weather forecasts. The error of Grid-India is taken from its daily notes, which do not define it.

## A new forecast every day

An automatic job ([daily_forecast.yml](.github/workflows/daily_forecast.yml)) reads the newest report and weather forecast every day, writes a forecast for the next 14 days to
`data/ops_v1_daily/` and scores the earlier ones (`scores.csv`, `summary.csv`). **The newest forecast and the errors so far are on [this page](data/ops_v1_daily/README.md).** The rules of a test on the days from January to June 2027 are in
[PROSPECTIVE_2027.md](docs/ops_v1/PROSPECTIVE_2027.md) and were registered on OSF before the first of these days: <https://osf.io/ts653>.

## Where things are

| Folder | Content |
|---|---|
| `docs/ops_v1/` | `PROTOCOL.md` (rules, fixed before the test period was scored), `PROTOCOL_CHANGES.md` (all later changes), `DEVELOPMENT.md` (what was tried before), `HOW_TO_RUN.md` |
| `data/ops_v1/` | demand of every area from 2018 on with a log of repairs, festival calendar to 2027, temperatures and archived forecasts, `source/SOURCES.json` |
| `src/ops_v1/` | all programs |
| `results/ops_v1/` | all tables, the forecasts of the system and its members, the quarter hours |
| `data/ops_v1_daily/` | the daily forecasts since 26 December 2026 |

To check the main numbers without running any model (about one minute):

    pip install -r docs/ops_v1/requirements-daily.txt
    python src/ops_v1/check_numbers.py

## Comparison with official forecasts

Mean absolute percentage error of BharatLoad and of the official forecasts on the same days or weeks. Change: negative if BharatLoad is better, with 95 % interval. Only the first and the third row were fixed before the results were known.

| Forecast | Period | Number | BharatLoad, % | Official, % | Change, % | BharatLoad closer, % |
|:-----------------|:---------------------|-----------:|------------:|----------:|-----------------:|-----------:|
| *India* |  |  |  |  |  |  |
| Energy, next day | Oct 2023 to Nov 2026 | 1,125 days | 1.37 | 1.92 | −28 (−34 to −22) | 62 |
| Peak, next day | Oct 2023 to Jan 2026 | 832 days | 1.54 | 2.37 | −35 (−40 to −30) | 74 |
| Quarter hours | Jan 2026 to Nov 2026 | 293 days | 1.96 | 2.55 | −23 (−27 to −18) | 70 |
| Energy, week | Sep 2023 to Nov 2026 | 165 weeks | 1.97 | 3.06 | −36 (−46 to −24) | 64 |
| Peak, week | Sep 2023 to Nov 2026 | 165 weeks | 2.48 | 2.59 | −4 (−18 to 12) | 48 |
| *Northern region* |  |  |  |  |  |  |
| Energy, next day | May 2026 to Dec 2026 | 198 days | 2.54 | 3.53 | −28 (−40 to −12) | 66 |
| Peak, next day | May 2026 to Dec 2026 | 198 days | 2.40 | 4.33 | −44 (−52 to −30) | 74 |
| *Western region* |  |  |  |  |  |  |
| Energy, next day | Jan 2025 to Jul 2026 | 545 days | 1.43 | 1.83 | −22 (−28 to −14) | 57 |
| Peak, next day | Jan 2025 to Jul 2026 | 545 days | 1.85 | 2.17 | −15 (−23 to −5) | 57 |
| *Southern region* |  |  |  |  |  |  |
| Energy, next day | Oct 2023 to Dec 2026 | 1,130 days | 2.25 | 1.02 | 121 (100 to 141) | 28 |
| Peak, next day | Oct 2023 to Dec 2026 | 1,130 days | 2.66 | 1.58 | 69 (51 to 88) | 35 |

The southern load despatch centre forecasts its own region better than BharatLoad. Sources and programs: `data/ops_v1/source/SOURCES.json`, `src/ops_v1/official.py`.

## Known errors in the festival calendar

Nine dates of the calendar used in the study are one day wrong for all or nearly all areas (Muharram 2021; Eid al-Adha and Onam 2026; Makar Sankranti 2023 and 2024; Chhath 2023 to 2026),
and 32 more for single states. They are listed in [festival_corrections.csv](data/ops_v1/festival_corrections.csv). The results of the study and the registered test use the calendar as it was.
What the corrections and a separate weight for every festival change is in `results/ops_v1/tables/x_festival_check*.csv`: the day-ahead error falls by 4.5 % on festival days and by 0.7 % on all days.

## Newer foundation models

Toto 2.0 (4, 22, 313 and 1,041 million weights), t0-gamma, Timestral-209M and TiRex-2 were tested afterwards on the same days and with the same input (`results/ops_v1/tables/n_*.csv`).
None of them changes the error of BharatLoad by an amount that matters.

## Read a forecast

`data/ops_v1_daily/forecast_DATE.csv` has one line per area, day and quantity: `forecast` (GWh or MW), the 80 % range `low10` to `high90`, and `made`, the time at which it was made.
DATE is the last day whose demand was known.

## Licences

- Code: MIT (see `LICENSE`).
- Demand data and everything derived from them: CC BY-SA 4.0, because they come from [Grid-Sentinel](https://github.com/HalcyonVector/Grid-Sentinel), which reads the daily reports of Grid-India.
- State energy for 2013 to 2024 from Hunt and Bloomfield (Zenodo, [10.5281/zenodo.14983362](https://doi.org/10.5281/zenodo.14983362)): CC BY 4.0.
- Weather data: [Open-Meteo.com](https://open-meteo.com/), CC BY 4.0.
- The weights of the foundation models are not in this repository. TimesFM-3.0 may be used for non-commercial purposes only.

The history of the commits is the one of the private working repository, reduced to the files shown here. `docs/COMMITS.csv` gives the original commit identifiers.
