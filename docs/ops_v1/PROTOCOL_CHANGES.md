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
