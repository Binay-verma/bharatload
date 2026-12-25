# What was seen while the settings were chosen (origins July 2021 to December 2022, no data after 31 December 2022)

MASE averaged over areas unless a line says otherwise; lower is better.

**Which weather variables (ridge, 23 states, actual weather, horizons 1, 2, 3, 7, 14, change against temperature only):**
no weather +11.3, +17.9, +21.5, +25.8, +26.8 %; rain added -2.9, -4.6, -5.5, -6.6, -5.9 %; humidity about -2.7 %, sunshine -3.2 %,
wind -1.4 %, daily maximum and minimum -2.1 % on average; everything added -2.4, -7.1, -8.8, -10.7, -10.0 %.

**Temperature forecasts, root mean square error (degC, June 2021 to December 2022):** raw GFS 2.09 (1 day) to 2.46 (7 days);
corrected 0.64, 0.80, 0.91, 0.98, 1.05 for 1 to 5 days, 1.18 (7), 1.33 (9), 1.46 (11), 1.54 (14); seasonal normal 1.60;
yesterday's temperature 0.82 (1 day), 1.86 (7 days).

**Ridge by information level (34 areas, horizons 1, 2, 3, 5, 7, 10, 14):**

| Target | Level | 1 | 2 | 3 | 5 | 7 | 10 | 14 |
|---|---|---|---|---|---|---|---|---|
| energy | L0 | .500 | .676 | .770 | .883 | .951 | 1.032 | 1.111 |
| energy | L1 | .507 | .667 | .755 | .863 | .929 | 1.010 | 1.093 |
| energy | L2 | .480 | .613 | .688 | .783 | .853 | .952 | 1.050 |
| energy | L2* | .464 | .583 | .640 | .710 | .762 | .833 | .897 |
| peak | L1 | .553 | .681 | .761 | .868 | .932 | 1.016 | 1.096 |
| peak | L2, mean temperature | .531 | .635 | .704 | .798 | .864 | .958 | 1.046 |

The daily maximum temperature was slightly worse than the daily mean for the peak, so the mean is used for both targets.

**LightGBM and the mean of the two (34 areas, energy):**

| Model | Level | 1 | 2 | 3 | 5 | 7 | 10 | 14 |
|---|---|---|---|---|---|---|---|---|
| LightGBM | L2 | .460 | .592 | .674 | .758 | .819 | .896 | .961 |
| LightGBM | L2* | .448 | .566 | .627 | .683 | .724 | .773 | .811 |
| mean with ridge | L2 | .452 | .579 | .653 | .743 | .802 | .886 | .961 |
| mean with ridge | L2* | .437 | .549 | .602 | .662 | .700 | .754 | .797 |

All-India energy, mean absolute percentage error of the mean with ridge at L2: 1.04, 1.57, 1.91, 2.30, 2.69, 3.19, 3.70 %.

**Foundation models (60 origins, 23 states, actual weather, horizons 1, 2, 3, 7, 14):**

| Model | 1 | 2 | 3 | 7 | 14 |
|---|---|---|---|---|---|
| ridge | .443 | .591 | .620 | .755 | .861 |
| LightGBM | .439 | .582 | .615 | .708 | .803 |
| Chronos-2 raw / adjusted | .465 / .438 | .672 / .580 | .746 / .609 | .860 / .724 | 1.023 / .819 |
| TimesFM-3.0 raw / adjusted | .467 / .435 | .678 / .577 | .750 / .604 | .861 / .722 | 1.038 / .812 |
| Chronos-3-small raw / adjusted | .482 / .445 | .680 / .584 | .745 / .603 | .847 / .703 | 1.009 / .785 |
| one third ridge, LightGBM, FM | .418 | .556 | .577 | .684 | .755 |

**Tuning.** Ridge: 25 settings of half-life and ridge weights changed the result by less than 1 %. LightGBM: the features without
stage-1 adjustment were kept because their average with ridge was better. GRU, one seed, against ridge: +6.8, +3.1, +2.2, -1.8, -5.2 %.

**Ranges (mean of ridge and LightGBM, February to December 2022):** own errors of the last 365 days gave 80 % ranges that held
79.9, 79.9, 79.1, 78.8, 78.2 % of the days at horizons 1, 2, 3, 7, 14; the last 180 days gave 78.6, 78.4, 78.1, 77.1, 76.7 %.
