# Daily forecasts of BharatLoad

This page is written by the daily job after every new report.

Last day with known demand: Fri, 1 Jan 2027. Forecast made on Sat, 2 Jan 2027 at 12:10 Indian time. All 40 series are in `forecast_2027-01-01.csv`.

## India, next 14 days

| Day | Energy, GWh | 80 % range | Daily peak, GW | 80 % range |
|---|---|---|---|---|
| Sat, 2 Jan 2027 | 4,806 | 4,743 to 4,873 | 250.1 | 245.5 to 255.3 |
| Sun, 3 Jan 2027 | 4,649 | 4,577 to 4,758 | 241.4 | 236.3 to 248.6 |
| Mon, 4 Jan 2027 | 4,801 | 4,701 to 4,937 | 249.8 | 244.3 to 259.0 |
| Tue, 5 Jan 2027 | 4,846 | 4,747 to 5,008 | 250.5 | 244.3 to 261.0 |
| Wed, 6 Jan 2027 | 4,860 | 4,763 to 5,050 | 251.1 | 244.7 to 263.5 |
| Thu, 7 Jan 2027 | 4,864 | 4,745 to 5,071 | 251.5 | 243.5 to 264.2 |
| Fri, 8 Jan 2027 | 4,860 | 4,729 to 5,074 | 252.8 | 244.6 to 265.9 |
| Sat, 9 Jan 2027 | 4,844 | 4,712 to 5,074 | 251.8 | 243.1 to 266.6 |
| Sun, 10 Jan 2027 | 4,671 | 4,528 to 4,905 | 242.8 | 234.7 to 258.0 |
| Mon, 11 Jan 2027 | 4,844 | 4,690 to 5,102 | 253.0 | 243.9 to 268.5 |
| Tue, 12 Jan 2027 | 4,894 | 4,714 to 5,168 | 254.8 | 244.9 to 271.8 |
| Wed, 13 Jan 2027 | 4,915 | 4,735 to 5,220 | 255.2 | 245.8 to 273.4 |
| Thu, 14 Jan 2027 | 4,902 | 4,707 to 5,215 | 254.7 | 244.9 to 272.9 |
| Fri, 15 Jan 2027 | 4,733 | 4,550 to 5,041 | 248.7 | 238.4 to 267.9 |

## Errors so far

Mean absolute percentage error on the days from Fri, 25 Dec 2026 to Fri, 1 Jan 2027. Two days ahead is the day-ahead forecast. Single weeks say little; in the back-test of four years the day-ahead error was 1.4 % for the energy of India and 4.0 % over the areas.

| Days ahead | Days scored | Energy: India | Energy: 34 areas | Areas inside the 80 % range, % | Peak: India | Peak: 34 areas | Areas inside the 80 % range, % |
|---|---|---|---|---|---|---|---|
| 1 | 8 | 0.7 | 2.8 | 86 | 0.8 | 2.9 | 82 |
| 2 | 7 | 0.6 | 3.3 | 90 | 1.1 | 3.3 | 86 |
| 3 | 6 | 0.8 | 3.4 | 90 | 1.4 | 3.3 | 88 |
| 4 | 5 | 0.8 | 3.3 | 89 | 1.4 | 3.5 | 82 |
| 5 | 4 | 0.5 | 3.1 | 86 | 0.9 | 3.4 | 83 |
| 6 | 3 | 0.8 | 3.3 | 85 | 1.0 | 3.7 | 83 |
| 7 | 2 | 0.2 | 3.4 | 88 | 0.4 | 3.9 | 82 |
| 8 | 1 | 1.2 | 4.4 | 79 | 0.5 | 4.8 | 76 |

## Registered test

The test uses the target days from 1 January to 30 June 2027 (rules: [PROSPECTIVE_2027.md](../../docs/ops_v1/PROSPECTIVE_2027.md), registration: <https://osf.io/ts653>). So far 3 of its 181 days have a day-ahead forecast, 3 of them made before the day began. At least 120 are needed. The test is made once, after the last day.
