# Daily forecasts of the system with all additions

**Exploratory.** This page is no part of the registered test. The registered forecasts are in [ops_v1_daily](../ops_v1_daily/README.md). Here the same models also read a second weather model, rain, humidity and sunshine; a recurrent network and corrected festival dates are added (`src/ops_v1/daily_plus.py`). Forecasts with data up to 2 January 2027 or later also use AIFS, the machine-learning weather model of the ECMWF, as third source of the temperature. On past days since August 2025 this lowered the day-ahead error for India by 7 %.

Last day with known demand: 2027-01-01. Forecast made on 2027-01-02 14:46:11+05:30.

## India, next 14 days

| Day | Energy, GWh | Registered system | Daily peak, GW | Registered system |
|---|---|---|---|---|
| 2027-01-02 | 4,855 | 4,806 | 251.4 | 250.1 |
| 2027-01-03 | 4,678 | 4,649 | 243.8 | 241.4 |
| 2027-01-04 | 4,820 | 4,801 | 250.9 | 249.8 |
| 2027-01-05 | 4,877 | 4,846 | 251.8 | 250.5 |
| 2027-01-06 | 4,876 | 4,860 | 251.9 | 251.1 |
| 2027-01-07 | 4,847 | 4,864 | 249.7 | 251.5 |
| 2027-01-08 | 4,866 | 4,860 | 250.9 | 252.8 |
| 2027-01-09 | 4,844 | 4,844 | 249.9 | 251.8 |
| 2027-01-10 | 4,674 | 4,671 | 242.3 | 242.8 |
| 2027-01-11 | 4,834 | 4,844 | 251.6 | 253.0 |
| 2027-01-12 | 4,891 | 4,894 | 253.3 | 254.8 |
| 2027-01-13 | 4,911 | 4,915 | 254.0 | 255.2 |
| 2027-01-14 | 4,890 | 4,902 | 253.3 | 254.7 |
| 2027-01-15 | 4,749 | 4,733 | 248.7 | 248.7 |
