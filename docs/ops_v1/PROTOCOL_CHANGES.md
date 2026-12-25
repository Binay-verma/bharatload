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
