# Daily forecasts of BharatLoad

This page is written by the daily job after every new report.

Last day with known demand: Thu, 31 Dec 2026. Forecast made on Fri, 1 Jan 2027 at 22:57 Indian time. All 40 series are in `forecast_2026-12-31.csv`.

## India, next 14 days

| Day | Energy, GWh | 80 % range | Daily peak, GW | 80 % range |
|---|---|---|---|---|
| Fri, 1 Jan 2027 | 4,764 | 4,699 to 4,830 | 247.6 | 243.0 to 252.8 |
| Sat, 2 Jan 2027 | 4,844 | 4,765 to 4,958 | 250.1 | 244.9 to 257.6 |
| Sun, 3 Jan 2027 | 4,698 | 4,601 to 4,831 | 241.9 | 236.6 to 250.9 |
| Mon, 4 Jan 2027 | 4,848 | 4,749 to 5,011 | 250.8 | 244.5 to 261.2 |
| Tue, 5 Jan 2027 | 4,895 | 4,798 to 5,087 | 251.8 | 245.4 to 264.2 |
| Wed, 6 Jan 2027 | 4,897 | 4,777 to 5,105 | 252.1 | 244.1 to 264.9 |
| Thu, 7 Jan 2027 | 4,896 | 4,764 to 5,111 | 251.8 | 243.7 to 264.9 |
| Fri, 8 Jan 2027 | 4,901 | 4,768 to 5,134 | 252.7 | 244.0 to 267.5 |
| Sat, 9 Jan 2027 | 4,866 | 4,717 to 5,110 | 250.9 | 242.5 to 266.6 |
| Sun, 10 Jan 2027 | 4,700 | 4,550 to 4,950 | 241.9 | 233.2 to 256.7 |
| Mon, 11 Jan 2027 | 4,864 | 4,684 to 5,136 | 253.2 | 243.3 to 270.1 |
| Tue, 12 Jan 2027 | 4,916 | 4,737 to 5,221 | 254.1 | 244.7 to 272.2 |
| Wed, 13 Jan 2027 | 4,936 | 4,739 to 5,251 | 254.8 | 245.0 to 273.0 |
| Thu, 14 Jan 2027 | 4,928 | 4,737 to 5,248 | 254.8 | 244.2 to 274.5 |

## Errors so far

Mean absolute percentage error on the days from Fri, 25 Dec 2026 to Thu, 31 Dec 2026. Two days ahead is the day-ahead forecast. Single weeks say little; in the back-test of four years the day-ahead error was 1.4 % for the energy of India and 4.0 % over the areas.

| Days ahead | Days scored | Energy: India | Energy: 34 areas | Areas inside the 80 % range, % | Peak: India | Peak: 34 areas | Areas inside the 80 % range, % |
|---|---|---|---|---|---|---|---|
| 1 | 7 | 0.7 | 2.8 | 87 | 0.8 | 2.8 | 84 |
| 2 | 6 | 0.6 | 3.3 | 91 | 1.0 | 3.2 | 88 |
| 3 | 5 | 1.0 | 3.3 | 92 | 1.5 | 3.3 | 90 |
| 4 | 4 | 1.0 | 3.1 | 90 | 1.5 | 3.2 | 86 |
| 5 | 3 | 0.5 | 2.9 | 86 | 1.1 | 3.0 | 87 |
| 6 | 2 | 0.8 | 3.0 | 88 | 1.2 | 3.0 | 88 |
| 7 | 1 | 0.0 | 2.9 | 91 | 0.2 | 3.0 | 91 |

## Registered test

The test uses the target days from 1 January to 30 June 2027 (rules: [PROSPECTIVE_2027.md](../../docs/ops_v1/PROSPECTIVE_2027.md), registration: <https://osf.io/ts653>). So far 2 of its 181 days have a day-ahead forecast, 2 of them made before the day began. At least 120 are needed. The test is made once, after the last day.
