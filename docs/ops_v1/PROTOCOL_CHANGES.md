# Changes after the protocol was committed (commit 016174e, 25 December 2026, 20:14 IST)

- 25 December 2026, 20:25 IST, before any forecast for a day after 2022 was scored. Two kinds of secondary foundation-model runs were
  added for energy: the festival calendar in one encoding only (typed flags; public holidays), which section 8 already lists as a
  secondary comparison for the other models, and runs in which Chronos-2 and Chronos-3-small see the 40 series of one origin together.
  The primary tests did not change.
- 25 December 2026, 20:46 IST. Clarification, nothing changed in the analysis: the model card of TimesFM-3.0 dates two of its four training
  sources (Wikipedia page views to November 2023, Google Trends to the end of 2022) but gives no end date for the whole. The later and
  therefore safer release date stays in use for the comparison of days before and after.
- 25 December 2026, 20:45 IST. The local back-tests were restarted with one processor per job. LightGBM gives identical forecasts with one and
  two threads (checked on 20,000 rows).
- 25 December 2026, 21:25 IST, after the ridge and LightGBM results for energy had been seen (level L2), before any result of a foundation model or of
  the combination for a day after 2022. Added as exploratory, outside the protocol: (1) a second weather model (ECMWF, archived from February 2024, one
  place in each of 23 states) alone and averaged with the GFS, scored on days from July 2024 (`explore.py weather, shifts, gbm`); (2) LightGBM trained on
  archived temperature forecasts where they exist (`explore.py gbmfc`); (3) weights of the combination fitted on the last 365 days (`secondary.py weights`);
  (4) a comparison with the errors that three open projects report for the same series and periods (`secondary.py published`); (5) a table and a figure of the
  effects that stage 1 has learnt (`secondary.py effects`). The primary tests and the main system stay as they were.
- 25 December 2026, 21:12 IST. A wrong label in `data/ops_v1/festival_dates.csv` was corrected (the column `source` called the dates of the two Eid festivals
  "fixed date"; they come from the library). No date and no variable changed.
- 25 December 2026, 22:00 IST. Error in the code of the exponential smoothing baseline (ETS), found because its error for two days ahead was larger than for
  three. The states were updated on a window that started on another weekday than the window of the fit, so the weekly pattern was shifted for six of
  seven origins. Corrected as the protocol describes it (the window keeps its first day); on 48 test origins the corrected forecasts differ from
  complete refits by 0.0014 in logs on average, the wrong ones by 0.057. ETS is in none of the primary tests and not in the combination.
- 26 December 2026, 00:03 IST. Added as exploratory after the coverage by season had been seen for the mean of ridge and LightGBM: ranges built from the errors of the last 60 days
  together with those of the same season one year before (`explore.py`, function `seasonal_deciles`). The setting (60 days, plus or minus 45 days) was chosen once and not tuned.
- 26 December 2026, 00:59 IST. The test that no forecast reads the future (`test_no_future.py`) now also covers the inputs of the foundation models. It passes; nothing in the
  models changed.
- 26 December 2026, 01:21 IST, after the first result of the recurrent network at level L2 had been seen (from two days ahead on it has a lower error than ridge and LightGBM). Added as
  exploratory: the network at level L1 and for the peak demand, and a combination of four members (ridge, LightGBM, FM and network, one quarter each). The main combination and the primary
  tests stay as they were fixed.
- 26 December 2026, 02:10 IST. The GPU run on Kaggle is complete except for one part: the two low-rank-adapter (LoRA) settings of the fine-tuning could not be tried, because the version of a
  library on Kaggle (torchao 0.10.0) does not fit the adapter package. The setting was therefore chosen by the fixed rule between the two settings that train all weights (learning rates 1e-5 and
  1e-6); the rule picked 1e-6. The fine-tuned models are secondary and enter no primary test.
- 26 December 2026, 02:13 IST. Check, no change: the three small foundation models were also run on a processor without GPU for the last 380 origins (energy, L2). The medians differ from the GPU
  results by at most 0.0006 in logs (0.06 %).
- 26 December 2026, 02:24 IST. Added as exploratory after the comparison of foundation models before and after their training period had been seen (a small common shift against LightGBM):
  comparisons between two foundation models of which only one can have seen the later days (`secondary.py clean_pairs`), and a table of the errors for India on every festival date
  (`secondary.py festival_dates`).
- 26 December 2026, 02:49 IST. Added as exploratory: the days with the largest errors for India and the mean signed error by the change of rain (`secondary.py rain_errors`). It uses measured rain and
  only describes errors of forecasts that were already made.
- 26 December 2026, 04:28 IST. Added as exploratory, after the results of the main system had been seen: (1) combinations with other members (`explore.py analyse`, table x_members), to show what the
  foundation models, TimesFM-3.0 and the recurrent network contribute; (2) ranges in which every error is divided by the mean size of the recent errors (`scaled_deciles`). Half-lives of 15, 30 and 60 days were
  tried and gave similar results (coverage of all days 79.5, 79.2 and 79.1 % two days ahead and 78.1, 78.1 and 77.9 % 14 days ahead); the table shows 30 days. The ranges of the main system stay as they are.
- The computer was switched off from about 03:15 to 04:21 IST on 26 December; two runs were started again from the beginning with the same seeds.
- 26 December 2026, 04:28 to 05:20 IST. Added as descriptive, after the main results had been seen: a benchmark regression without recent demand (`run_local.py vanilla`) and other error measures (`secondary.py
  measures`: MAE, RMSE, mean signed error). None of the primary tests changed; `primary.py` was run again and gives the same seven results.
- 26 December 2026, 05:56 IST. Extension to the 96 quarter hours of the next day for India, with its own rules and three comparisons, written before any quarter-hour forecast for a day after 2022 was made:
  `PROTOCOL_QUARTER_HOURS.md`.
- 26 December 2026, 06:03 IST. The forecasts of rain, humidity and sunshine for level L3 were loaded from the Open-Meteo service in quarterly pieces, two requests at a time, because the service refused larger requests.
  Nothing changed in the analysis.
- 26 December 2026, 06:21 IST. Added as exploratory, before any hourly forecast for a region was made: the method of the quarter-hour extension, unchanged, on the hourly demand of the five regions and of India for target
  days from January 2023 to April 2024, where the hourly data end (`quarter.py regions_fm`, `quarter.py regions`).
- 26 December 2026, 06:25 IST, before any result of level L3 was known. Added as exploratory: all additions in one system (`explore.py together`). The steps are fixed: main system; the mean of two weather models as
  temperature forecast; rain, humidity and sunshine (level L3); the recurrent network as fourth member, all with equal weights. Scored on target days from 15 July 2024, like the second weather model. For this,
  `level3.py` also makes L3 forecasts with the mean temperature of both weather models (files `L3both`), and the recurrent network of the main run is trained again with the same seeds for the half-years from
  July 2024 (`explore.py gru`), because its weights had not been stored.
- 26 December 2026, 06:25 IST. Added as descriptive, after all results of the main models had been seen: the model confidence set of Hansen, Lunde and Nason (`secondary.py mcs`), blocks of 28 days as in the other tests.
- 26 December 2026, 07:06 IST, before any result with a longer history was known. Added as exploratory: the models of the main system with demand from 2013 on instead of 2019 (`long_history.py`), to see whether six more
  years of every festival improve the forecasts on festival days. Same settings; demand of 2013 to 2018 from the compilation of Hunt and Bloomfield, measured temperature from the Open-Meteo archive.
- 26 December 2026, 06:47 to 07:06 IST. A script for a new forecast every day after the end of the study was written (`daily.py`). It uses the main system without any change of a setting. Its forecasts are not part of the
  back-test.
- 26 December 2026, 09:34 IST, after the first full version of the paper. Added as exploratory during the audit of the paper: ridge with one weather place per area in place of up to three (`explore.py places`), and the
  quarter hours with the daily energy of the system with all additions (`quarter.py extended`).
- 26 December 2026, 09:43 IST. The test that no forecast reads the future (`test_no_future.py`) now also covers rain, humidity and sunshine (level L3) and the quarter hours. It passes; nothing in the models changed.
- 26 December 2026, 09:40 IST. Longer history: Telangana was part of Andhra Pradesh before June 2014. Its demand of that time is filled from the later days as for any missing value, is never a target of the training and is not
  added to the totals of the region and of India. (The first attempt left these days empty, and the second stage of ridge stopped with an error before any result was made.)
- 26 December 2026, 09:48 IST, before any result of a transformer was known. Added as exploratory during the audit: a transformer trained from scratch on the Indian data with the same inputs, loss and training days as the
  recurrent network (`attention.py`, `explore.py choose` and `transformer`), because a study for Germany found such a model better than Chronos-2. Its setting is chosen among four on origins from July 2021 to
  December 2022 (one seed, lowest mean scaled error over the areas and the 14 horizons); the back-test then uses two seeds like the recurrent network. It is compared with the recurrent network, alone and as fourth
  member of the combination.
- 26 December 2026, 09:51 IST. Added as descriptive during the audit: the energy of a whole week forecast on the first working day of the week before, which is the deadline of the grid code for weekly
  estimates (`secondary.py weekly`), and the capacity that would have covered the under-forecast of the daily peak on 95 and 99 % of the days (`secondary.py reserve`). The figures for India's peak (95 %) had been seen before
  this line was written. Both use forecasts that were already made.
- 26 December 2026, 09:59 IST. Added as exploratory during the audit, before its result was known: ridge with one-day-ahead temperature forecasts in place of the measured temperatures of the last five days
  before the origin (`explore.py preliminary`), as an upper bound for the effect of preliminary weather values.
- 26 December 2026, 10:28 IST. Added as descriptive during the audit, from public documents found in the search for official errors of single states: the errors that seven north-eastern state centres reported for 35 days
  (`secondary.py official_states`), the share of days with an error below the 2 % that the regulator set in 2023 (`two_percent`), and eight days of 2022 that southern state centres named for their large errors
  (`named_days`; before the test period). All three compare forecasts that were already made.
- 26 December 2026, 10:50 IST. Longer history: the planned shortcut for the foundation models (their old forecasts of the adjusted series plus the effects from the longer stage 1) was wrong, because the adjusted series
  itself depends on the effects; it gave an error 68 % larger than the main run. It was removed. In the comparison the foundation models now stay as they are, and only ridge and LightGBM use the demand from 2013 on.
- 26 December 2026, 10:52 IST. The accuracy tables are stored with seven decimals instead of four, because a value of 0.56547 had been rounded twice and was printed as 0.566. No result changed.
- 26 December 2026, 12:32 IST. Transformer: of the four settings, week tokens with two layers and width 64 had the lowest mean scaled error on the development period (0.843; recurrent network with one seed 0.836) and
  was used in the back-test. It is less accurate than the recurrent network (day-ahead error 6.1 % higher), so the system with all additions keeps the recurrent network.
- 26 December 2026, 19:18 IST. The report for 25 December appeared in Grid-Sentinel in the evening and was added with `daily.py update` (no value repaired). The live forecast of commit 4ce541c
  (02:14 IST) was scored with `daily.py score`. India: energy +1.65 % (outside the 80 % range; value of the week before 1.38 %), peak +0.42 %. 34 areas: energy 3.20 %, peak 3.74 %. No new forecast
  was made on this day, because the weather service refused further requests (daily limit).
- 26 December 2026, 23:28 IST, before any forecast for a quarter hour of Delhi had been scored. Added as exploratory, to close a gap named in the audit: the method of the quarter-hour extension, unchanged, on the 15-minute
  demand of one state, Delhi, made from the public 5-minute load of its state centre (`quarter.py delhi_fm`, `quarter.py delhi`). Target days 1 May 2023 to 12 January 2026, where the public file ends. Cleaning, fixed before
  scoring: a quarter hour is the mean of its valid 5-minute values; a value more than 30 % away from the median of the two hours around it counts as missing; a day with more than six missing quarter hours is not scored.
  The two comparisons are with the same weekday of last week and with last week's shape and the same energy forecast.
- 26 December 2026, 23:28 IST. Added as descriptive, after the result was seen: the live errors that the website EnergyMap shows for nine states, next to our errors for the daily energy and peak on the last 28 days of the
  study (`secondary.py energymap_states`). The website does not say which 28 days it uses.
- 26 December 2026, 23:33 IST. The combination L2 has a name in the paper: BharatLoad. Nothing in it changed.
- 26 December 2026, 23:33 IST, before the first target day. Rules of a prospective test on the daily forecasts for January to June 2027 (`PROSPECTIVE_2027.md`, `prospective.py`). The daily job runs on GitHub since
  26 December 2026; its first forecast was made at 23:30 IST from the report of 25 December.
- 26 December 2026, 23:40 IST. Result for the quarter hours of Delhi on 955 days: 4.38 %, against 9.58 % for the same weekday of last week and 5.33 % for last week's shape with the same energy forecast. The check for
  display errors looks one hour ahead at the end of a day, but it removed no value at all, so no forecast depends on it.
- 27 December 2026, 00:49 IST, before the first target day. `PROSPECTIVE_2027.md` now says that ridge and LightGBM are fitted again on newer data by the fixed rules, as they always were in `daily.py`. Before, the sentence
  could be read as if all models were frozen. No rule and no program changed.
- 27 December 2026, 01:02 IST. The prospective test was registered on OSF at 01:01 IST (https://osf.io/ts653), before the first target day. `PROSPECTIVE_2027.md` and `prospective.py` are unchanged since the checksums in the registration.
- 27 December 2026, 01:24 IST. The daily job moves to the public repository https://github.com/Binay-verma/bharatload. The job in the private repository is skipped from now on. Program, settings and times are the same.
- 2 January 2027, 01:21 IST, before any forecast of these models had been scored. Added as exploratory, at the wish of the author: newer foundation models on the same days as the three members of the system
  (`more_models.py`): Toto 2.0 of Datadog with 4, 22 and 313 million weights, t0-gamma of The Forecasting Company, TiRex-2 of NX-AI and Timestral-209M of Mistral AI. Toto 2.0 with one billion weights runs only from every fourth
  origin, because of its computing time. Choice: weights that are open for research, near the top of the public comparison GIFT-Eval at the end of 2026, and small enough for two processor cores. All read the same input as the members:
  the last 730 days of the adjusted log demand of level L2, one pass, no training. Comparisons, fixed now: (1) each alone against each member; (2) each in place of the mean of the three members in the combination; (3) each as fourth
  member of this mean, with equal weights; (4) all new models and the three members together in this mean. Measures: mean scaled error of the 34 areas and percentage error of India, for energy and peak, two days ahead and as the mean
  over the 14 horizons; Diebold-Mariano test against the system for energy two days ahead, with Holm's correction over the comparisons (2) to (4). The system of the registered test stays as it is, whatever the result.
- 2 January 2027, 01:22 IST. Repair of the daily job, because forecasts came too late: GitHub started the three runs of a day 4 to 11 hours after the planned time, and on 30 December a run waited more than two hours for a computer. The
  forecasts two days ahead for 29 and 31 December were therefore made after midnight (01:36 and 00:56 IST). Both days lie before the test; the forecasts for 1 and 2 January were made in time (31 December 22:42, 1 January 22:57 IST). The
  job now has a planned start every 30 minutes and ends at once if there is no new report (`.github/workflows/daily_forecast.yml`). `daily.py`, the models and all settings are unchanged.
- 2 January 2027, 01:22 IST. Observation: the newest note of Grid-India on its forecast error in the source is that for 13 November 2026, although the source asks for new notes twice a day. Since October 2023 no gap had been longer than four
  days, but some notes were uploaded up to three months late. Test P1 needs these notes; if fewer than 120 valid days have one, P1 is only described, as the rules say.
- 2 January 2027, 01:35 IST. The daily job also writes a page with the newest forecast and the errors so far (`daily_page.py`). It only reads the files of `daily.py`.
- 2 January 2027, 01:35 IST. Added as descriptive, as a check of the demand data from outside: the energy of whole financial years in the demand panel against the yearly figures of the Ministry of Power for every state
  (`secondary.py official_years`). Nothing in the data was changed because of it. The forecasts for 25 to 31 December 2026 were compared with the published values (`live.py week`); these days lie before the registered test.
- 2 January 2027, 01:44 IST, when the results of Toto 2.0 with 4 and 22 million weights for the energy were known and nothing else. To save computing time the newer foundation models forecast the daily peak only from every second origin,
  and TiRex-2 also the energy. All comparisons use the same days for every model.
- 2 January 2027, 01:44 IST, after a comparison with a newly found open project had been seen: Gridalytics reports a day-ahead error of 3.74 % for the daily peak of 32 states from 3 January to 24 December 2026, BharatLoad has 3.79 % on the
  same states and days. Added as exploratory because of this: (1) the day-ahead forecast made in the evening before the target day and not in the morning, so that the temperature forecast is one day newer, as in that project
  (`explore.py evening`), for energy and peak; (2) all additions of the energy system for the daily peak as well, by the same steps and with equal weights (`explore.py together_peak`).
- 2 January 2027, 03:12 IST. Errors in the festival calendar. The dates of the calendar come from the library `holidays` and had been compared with a list made by hand only for five festivals. A comparison of all festivals with official holiday
  lists shows dates that are one day wrong: Muharram 2021 (20 August, not 19 August), Id-ul-Zuha 2026 (28 May, not 27 May), Onam 2026 (26 August, not 25 August), Makar Sankranti or Pongal 2023 and 2024 (15 January, not 14 January) and
  Chhath 2023 to 2026 (one day later than in the calendar). Some festivals also have another date in some states than in the calendar, which has one date for all states: Uttarayan in Gujarat (always 14 January), Pongal and Sankranti in the
  south in 2026 and in Andhra Pradesh and Telangana in 2022 (15 January), Holi in several states in 2020, 2021, 2023, 2024 and 2026, and Durga Puja in the east in 2020, 2024 and 2026. Nothing in the main study is changed: all its models
  used the same calendar, and its results stay as they are. The calendar of the registered test is not changed either. It has Holi 2027 on 22 March, while the lists of the central government and of most northern states have 23 March, and
  Mahavir Jayanti on 18 April in place of 19 April. The rules of the registration allow for such a difference, and the forecasts for these days may have larger errors.
- 2 January 2027, 03:12 IST, after the day-ahead errors of BharatLoad on festival days had been looked at by area (they are mostly too high, above all in the north at Holi and Diwali), and before any forecast with the changes below. Added as
  exploratory (`festival_check.py`): (1) the calendar with the corrected dates, by state; (2) festival effects that are pulled towards the mean of the region and not of India, with the two weights chosen with ridge on origins from July
  2021 to December 2022, the development period of the protocol, by the mean scaled error over the areas and all horizons; (3) LightGBM on the demand without the festival effects, which are put back afterwards, as for the foundation models, kept only if it lowers the same error of LightGBM in
  the same period. Comparisons: ridge and LightGBM with (1) alone; the system with all changes that are kept against BharatLoad, on all days, on festival days and on the corrected dates, for the areas and India.
- 2 January 2027, 03:27 IST, after the two weights had been tried on the development period (weights 8 and 2 are best, but the mean scaled error is only 0.1 % lower than with the mean of India) and before any forecast of the test period with a
  changed calendar or changed effects. The errors of the single members at Holi and Diwali show why the forecasts are too high on these days: in Himachal Pradesh, Uttarakhand, Haryana, Punjab and Gujarat LightGBM is 20 to 44 % too high,
  ridge and the foundation models 5 to 20 %. One more way to estimate the effects is therefore tried on the development period: every festival flag gets its own weight, the ratio of the error variance in the state to the variance of the
  effect between the states (empirical Bayes), times 0.5, 1 or 2. The choice among all ways follows the same rule as before.
- 2 January 2027, 03:42 IST, before any forecast of the test period with these changes. Choice on the development period (July 2021 to December 2022), mean scaled error over the areas and all horizons: ridge 0.8443 with the old calendar, 0.8439
  with the checked dates, 0.8432 with the mean of the region (weights 8 and 2), 0.8391 with a weight for every festival (factor 2). LightGBM 0.8015 with the checked flags only and 0.7910 when the festival effects are taken out first. Chosen:
  the weight for every festival with factor 2, and LightGBM with the effects taken out first (`data/ops_v1/festival_check_settings.json`).
- 2 January 2027, 04:10 IST. The author opened the page of Grid-India with the daily notes on its forecast error at 04:06 IST. The newest note there is that for 13 November 2026, dated 14 November. The notes have therefore stopped at Grid-India
  and not in our source. Nothing changes in the rules: P1 is tested only if at least 120 valid days have a note.
- 2 January 2027, 04:31 IST, when the energy results of Toto 2.0 with 4, 22 and 313 million weights were known (day-ahead scaled error over the areas 0.602, 0.586 and 0.574; the members of the system have 0.568 to 0.571) and before any forecast
  of t0-gamma, Timestral-209M and TiRex-2. To save computing time these models forecast the energy only from every second origin. Of the newer models only Toto 2.0 with 4 and 22 million weights forecasts the peak.
- 2 January 2027, 04:50 IST, when ridge and LightGBM with the changed festival part were known and the foundation models were not. One more comparison, to save several hours of computing: the change that the new festival part makes to the forecast of
  BharatLoad (difference of the logs) is added to the forecast of the system with all additions, with the weight 3/4 that the three members have in it. The weather part of these forecasts is not computed again. Same days and areas as in the
  table of the additions. The peak forecasts with both weather models are made from July 2024 on only, because the comparison starts there.
- 2 January 2027, 07:59 IST. Results of the checked calendar and the changed festival part (`x_festival_check*.csv`), day-ahead energy 2023 to 2026. Corrected dates alone: ridge -0.2 % over all days of the areas and -7.3 % on the days that they
  concern, LightGBM -0.2 and -4.2 %. All three changes: BharatLoad -0.7 % over all days (95 % interval -1.2 to -0.3), -4.5 % on festival days (-6.5 to -2.3), -13 to -15 % on the days of Pongal, Holi and Diwali, no clear change for India
  (-0.1 %). Put on top of the system with all additions: -0.5 % in the large areas. BharatLoad and the registered test stay as they are.
- 2 January 2027, 09:15 IST. Second repair of the start of the daily job. In the eight hours since the first one (01:22 IST) GitHub started only one of 16 planned runs (06:39 IST), while the three planned times of December had each given one start a
  day. GitHub seems to start every line of a schedule only once in several hours. The schedule now also has one line for every hour of the day, and a run that finds the report of the day before still missing between 11:30 and 23:40 IST looks for it
  again every ten minutes, for 50 minutes at most. `daily.py`, the models and all settings are unchanged, and no forecast of the test was missing because of this.
- 2 January 2027, 10:10 IST. Results of the newer foundation models for the energy (`n_*.csv`). Day-ahead scaled error over the areas against the three members on the same days: Toto 2.0 with 313 million weights +0.5 to +1.0 %, TiRex-2 +0.6 to
  +1.1 %, t0-gamma -0.2 to +0.4 %, Timestral-209M -0.8 to -0.3 %. In place of the mean of the three members they change the day-ahead error of BharatLoad by +0.24 (Toto 2.0, 313 million), +0.32, +0.05 and -0.09 %, as fourth member by +0.01,
  +0.02, -0.03 and -0.05 %. Only the last change is significant after Holm's correction (p = 0.001), and it is too small to matter. All new models and the members together: +0.12 %. BharatLoad and the registered test stay as they are.
- 2 January 2027, 10:56 IST. Result of all additions for the daily peak (`x_together_peak.csv`), target days from 15 July 2024: with both weather models, rain, humidity and sunshine the day-ahead error of the large areas changes by -5.7 %, with the
  recurrent network as fourth member by -7.0 % (95 % interval -8.0 to -6.1); India -7.0 %. The two small sizes of Toto 2.0 for the peak are also above the members. Toto 2.0 with one billion weights is computed now for the energy, from every
  fourth origin, as planned at 01:21 IST.
- 2 January 2027, 12:03 IST. Result of Toto 2.0 with one billion weights for the energy, from every fourth origin (`n_subset.csv`, 363 scored days): day-ahead error over the areas 0.4 % lower than with 313 million weights on the same days, equal to
  that of Chronos-2 and 0.7 % higher than those of TimesFM-3.0 and Chronos-3-small. In place of the mean of the three members it changes the error of BharatLoad by +0.13 % (-0.10 to 0.44), as fourth member by -0.02 % (-0.08 to 0.06).
- 2 January 2027, 12:12 IST. Third repair of the start of the daily job. Since 09:15 IST GitHub has started none of the planned runs. The job can now start its own next run: a second job waits one hour in an environment with a wait timer, which uses no
  computer, and then starts the next run. This works only after the owner of the repository has set the wait timer; until then the schedule and a start by hand remain. `daily.py`, the models and all settings are unchanged.
- 2 January 2027, 12:21 IST. The forecast with the demand up to 1 January was made at 12:10 IST by the same job, started by hand at 12:07 IST to test the start. The report had appeared a few minutes before. The chain was tested up to the wait timer: a
  run can start the next one, and without a timer the chain ends at once.

## 2 January 2027, 14:31 IST, exploratory daily forecast with all additions

A second daily program, `src/ops_v1/daily_plus.py`, runs from now on after the registered one. It uses the system with all additions (second weather model, rain, humidity, sunshine, recurrent network, corrected festival dates). It only reads the files of `daily.py`, writes to `data/ops_v1_daily_plus` and has its own workflow. The registered system, its program and its forecasts are unchanged, and the forecasts of the second program are no part of the registered test. Check on 16 October 2026 against the back-test: the energy forecasts differ by 0.5 % on average over all series and horizons, the day-ahead forecast of India by 0.2 %. The causes are the random row sample of LightGBM and the seasonal normal temperature of future days, which a live program must take from the year before.

## 2 January 2027, 15:58 IST, comparison with official forecasts of regions and for the coming week

The author loaded public files of Grid-India and of the southern and northern load despatch centres on 2 January 2027 (`download_official.py`). They allow two more comparisons with practice. Both are exploratory. The forecasts of BharatLoad are those of the main run and do not change. The rules were written into `src/ops_v1/official.py` before our forecasts were set against the official ones; only the files themselves had been looked at (the official errors and how the official demand agrees with the demand of the study).

Changes after the first results (16:05 IST). (1) The p-values of the first run were wrong, because the function for the standard error returns three values; corrected. (2) Four northern files (7 to 10 November 2026) hold a day-ahead forecast of more than three times the demand of the day. The comparison for the north is now given without days on which the official forecast is more than 1.5 times or less than two thirds of the demand, and in the table also with them. This change favours the official forecast. (3) A row was added with the forecast that BharatLoad makes one day later, when it knows the whole day before the target day. It shows how much of the southern result is explained by newer demand data. (4) For 80 southern days drawn at random (seed 20270102) the day-ahead column of the tables, which were written weeks later, was compared with the chart published for the day. A chart exists for 79 days and has the same curve as the table on 73. Of the 37 charts written on the day before, 33 have the same curve. The column is therefore in most cases the forecast of the day before (`data/ops_v1/source/official_south_charts.csv`).

Western region (16:29 IST). The files of the western load despatch centre arrived after the first results. They were treated by the same program and the same rules. Day-ahead forecasts exist for 564 days from 1 January 2025 to 29 July 2026; the later files hold only the forecast within the day. One file (13 February 2025) contains the table of the next day and is left out. One more northern day was added.

## 2 January 2027, 16:06 IST, four more weather models (exploratory)

Rules, written before any result of these models was computed. The author loaded archived temperature forecasts of ICON, GEM, JMA and the ECMWF model AIFS for the 23 places of the ECMWF test (Open-Meteo, Previous Runs, `download_official.py`). Program: `src/ops_v1/more_weather.py`. Every model is corrected with its own past errors in the same way as GFS and ECMWF. ICON has no forecast for the seventh day, so the anomaly of its sixth day is used, as it is done after day 7 for the other models. Where a model has no value, the mean is taken over the others.

1. Main comparison: the mean of five models (GFS, ECMWF, ICON, GEM, JMA) against the mean of GFS and ECMWF, day-ahead error of BharatLoad for the energy of the 23 areas, target days from 15 July 2024, the same days as in the test of the second weather model.
2. Also given: each model added alone to GFS and ECMWF; five models with weights from the inverse mean squared error of the last 180 known days; all six models, on target days from 1 August 2025, because AIFS begins on 18 February 2025 and needs the same five months for its correction; other horizons and India.
3. Ridge and the foundation models change only through the effect of the temperature on the target days. LightGBM is trained again with the same random numbers and gets the new temperatures only when it forecasts.
4. BharatLoad, the registered test and the daily forecasts do not change, whatever the result is.

Results and one addition (16:20 IST). The main comparison gives a small gain: the mean of five models lowers the day-ahead error over the 23 areas by 0.9 % (95 % interval 0.3 to 1.5 %) against the mean of GFS and ECMWF, and the change for India is not clear. With AIFS as sixth model the gain is 2.8 % (1.8 to 3.9 %) from August 2025 on. Because AIFS brings most of it, two sets were added after these results had been seen: GFS, ECMWF and AIFS, and six models with weights. They are marked as such in the paper.

Result of the added sets: GFS, ECMWF and AIFS lower the day-ahead error over the areas by 3.7 % (2.7 to 4.8 %) and that of India by 6.8 % (3.0 to 10.5 %) against GFS and ECMWF on the 510 target days from 1 August 2025; six models with weights give 3.5 %.

## 2 January 2027, 16:34 IST, festival dates of 2027 in the exploratory daily forecast

The list of corrected dates ended in 2026, so `daily_plus.py` used the uncorrected dates for 2027. It now also reads `data/ops_v1/festival_corrections_2027.csv`: Uttarayan on 14 January in Gujarat and in Dadra and Nagar Haveli and Daman and Diu, and Holi on 23 March in Delhi, Uttar Pradesh, Uttarakhand, Gujarat and Maharashtra, each with its source. Other states will be added when their lists have been checked. The registered program `daily.py`, its calendar and all results of the study are unchanged.

## 2 January 2027, 18:11 IST, AIFS in the system with all additions (exploratory)

The author asked for AIFS as third temperature model in the exploratory live forecast (`daily_plus.py`). So far it had been tested only in BharatLoad. Before the change, the whole system with all additions is run on past days with the mean of GFS, ECMWF and AIFS in place of the mean of GFS and ECMWF. Rules, written before this test:

1. Target days from 1 August 2025 to 24 December 2026, energy and daily peak, the 23 large areas and India. All members get the new temperatures: ridge and the foundation models through the effect of the temperature, LightGBM and the recurrent network through their inputs. LightGBM and the network are trained again for the periods from July 2025 on, and both temperature inputs are given to the same trained models, so that only the input differs.
2. AIFS goes into the live forecast unless the day-ahead error of the energy or of the peak over the 23 areas is higher with it. The weights of the members stay equal.
3. The registered forecast, its program and its test do not change. Forecasts already made stay as they are; the day of the change is written on the page of the forecasts.

Program: `src/ops_v1/aifs_full.py`.

## 2 January 2027, 18:53 IST, additional comparison with official forecasts for January to June 2027

The newest daily note of Grid-India is still from 13 November 2026, so the first registered test (P1) may have no days. Rules for an additional comparison with the forecasts that the load despatch centres of the regions and Grid-India (coming week) still publish were written today, before the first target day (4 January 2027): `OFFICIAL_2027.md`, program `src/ops_v1/official_2027.py`. The registered test and its files do not change. The public files of the centres are collected from now on by a job of their own (`official_files.yml`), which writes only to `data/ops_v1_official`.

Result of the test of AIFS in the system with all additions (19:02 IST). On the target days from 1 August 2025 to 24 December 2026 the mean of GFS, ECMWF and AIFS lowers the day-ahead error of the energy over the 23 large areas by 3.3 % (95 % interval 2.3 to 4.4 %) and that of India by 7.0 % (3.5 to 10.2 %), and the error of the daily peak by 2.3 % (1.6 to 3.2 %) and 4.2 % (1.9 to 6.3 %) (`x_aifs_full.csv`). Rule 2 is met, so AIFS goes into the exploratory live forecast with the next forecast that is made. If AIFS cannot be loaded, that forecast uses GFS and ECMWF, and the log of the run says so. The ranges of the live forecast now come from the errors of the back-test with AIFS.

Check of the live program (19:11 IST). With the archived weather of 16 October 2026 the changed program gives the forecasts of the back-test with a mean difference of 0.45 % for the energy and 0.27 % for the peak, as large as before the change. `daily_plus.py trial` makes the newest forecast once more with the changed program when it is changed, in a separate file (`trial_DAY.csv`) that is not used for any comparison.

## 2 January 2027, 19:02 IST, Holi 2027 in the exploratory daily forecast, corrected and completed

`festival_corrections_2027.csv` had Holi on 23 March for Maharashtra and Uttarakhand, taken from the lists of the central offices in these states. The lists of the states themselves have 22 March (Maharashtra: General Administration Department, notification of 21 December 2026), which is the date in the calendar of the study. Both entries are removed. Rajasthan, Haryana, Punjab, Himachal Pradesh, Bihar, Madhya Pradesh and Jharkhand are added with 23 March, after their lists for 2027. No forecast that has been made so far reaches these days. The registered program and its calendar are unchanged.

## 2 January 2027, 19:22 IST, official forecasts of the eastern region and of single states (exploratory)

The author loaded the daily files of the Eastern Regional Load Despatch Centre (1,193 files, 28 September 2023 to 1 January 2027) and the files with errors of single states in the minutes of the southern and western committees (`download_official.py east states`). When these rules were written, the files had been opened and the official errors had been seen, but nothing had been compared with forecasts of the study. Rules:

1. Eastern region: the same rules, program and tests as for the other three regions (entry of this day on the official forecasts). Nothing is changed for it.
2. Southern states with day-ahead forecast and demand of the state centre for every quarter hour or day: Karnataka and Kerala (March, June and August 2026), Andhra Pradesh (the same months; daily energy only in March and August), Tamil Nadu (June, August) and Telangana (August). Measures: error of the daily energy and, with quarter hours, of the highest value of the day. Each side is judged by its own record of the demand. Days on which the two records of the energy differ by more than 3 % are left out; the result with all days is given too. BharatLoad: horizon 2. Also described: the system with all additions, and BharatLoad one day later (horizon 1).
3. Their forecasts for the coming week, where the file has them: the grid code asks for them on the first working day of the week before, so BharatLoad starts from the demand up to the Sunday before that day (horizon 8 for Monday to 14 for Sunday).
4. States for which only the mean error over the quarter hours (MAPE) is given: Maharashtra, Gujarat, Madhya Pradesh and Chhattisgarh (September and November 2026, read from charts), Puducherry (March 2024, March, June and August 2026) and Telangana (March 2026). This error is as a rule larger than that of the daily energy. Our error of the energy is therefore given as it is and multiplied by a factor, the official error over the quarter hours divided by the official error of the energy on all days of rule 2 with quarter hours. These states are only described.
5. All states and months found are reported. The months were chosen by the committees and are few, so no test is made. For rule 2 the change of the mean error is given for each state and for the mean of the states with a 95 % interval from resampling weeks of days.

Program: `src/ops_v1/official_states.py`.

Results (19:33 IST). Eastern region, 947 days: mean error of the daily energy 2.53 % for BharatLoad and 4.25 % for the centre (change -40 %, 95 % interval -47 to -33 %), daily peak 2.56 and 4.04 %. Southern states, 332 state days, mean of the five states: energy 3.13 and 2.81 % (change 12 %, -1 to 24 %), peak 3.83 and 3.82 %; energy of the coming week 5.67 and 5.17 % (three states). States with an error over the quarter hours only: official 4.6 %, ours 3.0 % for the daily energy, 4.2 % with the factor of 1.4. Everything is in the tables `x_official_regions.csv`, `x_official_states.csv` and `x_official_states_blocks.csv`.

Correction in the same program: the comparison of the regions now ends with the last target day of the study (24 December 2026). In the row "one day later" four northern days after that date had the forecast of another day. This changes two numbers of the table (northern region, energy 1.79 to 1.75 %, peak 1.97 to 1.91 %) and no statement.

## 2 January 2027, 19:33 IST, collecting the files for the additional comparison of 2027

The first run of the automatic job (`official_files.yml`) got no answer from any of the four sites, which do not let the computers of GitHub in. As `OFFICIAL_2027.md` provides for this case, the author loads the files from his own computer at least once a month: `download_official.py 2027`, then `official_2027.py collect FOLDER`. The job now runs only when it is started by hand. The files from 25 December 2026 on that were loaded today are the first ones in `data/ops_v1_official`. The reader of the eastern files was extended for a second layout that appears since 16 December 2026, and the week of a chart is taken from its file name if the title still shows the week before (chart for 4 January 2027). The comparisons, their days and their tests are unchanged.
