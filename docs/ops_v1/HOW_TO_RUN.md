# How the forecasting study is run, step by step

All commands start in the main folder of the repository. First set the search path once:

    export PYTHONPATH=src/ops_v1 OMP_NUM_THREADS=1 THREADS=1

The seven tests, the models and all settings are in `PROTOCOL.md` (not edited after it was committed). Later changes are in
`PROTOCOL_CHANGES.md`, everything tried before in `DEVELOPMENT.md`.

## 1. Data

| Command | What it does | Result |
|---|---|---|
| `python src/ops_v1/build_panel.py FILE` | reads the daily reports, compares three compilations, repairs and marks values. `FILE` is Robbie Andrew's compilation; it only decides between two values and is not part of this repository | `data/ops_v1/energy_*.csv`, `peak_*.csv`, `quality_log.csv` |
| `python src/ops_v1/festivals.py` | dates of 26 festivals and the 53 yes-or-no variables | `festival_*.csv` |
| `python src/ops_v1/weather_build.py` | measured temperature and corrected temperature forecasts | `weather_mean.npz` |
| `python src/ops_v1/test_no_future.py` | replaces everything after a forecast day by random numbers and checks that the forecast of that day does not change; also for rain, humidity, sunshine and the quarter hours | prints "ok" |

The results of these steps are already in the repository. Sources and licences: `data/ops_v1/source/SOURCES.json`.

## 2. Forecasts

| Command | Time on two processor cores |
|---|---|
| `python src/ops_v1/run_local.py ridge energy L2` (also `L0`, `L1`, and `peak`) | some minutes each |
| `python src/ops_v1/run_local.py gbm energy L2` (also `L0`, `L1`, and `peak`) | 20 to 60 minutes each |
| `python src/ops_v1/run_local.py ets energy L0` (also `peak`) | about 50 minutes each |
| `python src/ops_v1/run_local.py gru energy L2` (also `L0`, `L1`, and `peak L2`) | about 2 hours each |
| `python src/ops_v1/run_local.py naive energy L0` (also `peak`) | seconds |
| `python src/ops_v1/run_local.py vanilla energy L2` (also `peak`): benchmark regression without recent demand | seconds |
| Foundation models: run the notebook made by `build_kaggle_notebook.py` on Kaggle with two GPUs, with `fm_inputs.npz` from `make_fm_inputs.py` as input; then `python src/ops_v1/fm_effects.py FOLDER_WITH_THE_GPU_FILES` | some hours on Kaggle |

Every run writes `results/ops_v1/pred/TARGET_MODEL_LEVEL.npz` with log forecasts in the order origin, series, horizon. If the variable `KEEP_PARTS` names a folder,
the long runs (`gru`, `explore.py gbm` and `gbmfc`, `long_history.py gbm`, `level3.py fm_here`, `festival_check.py fm`) store every finished part there and go on from it after an interruption.

## 3. Results

| Command | What it writes |
|---|---|
| `python src/ops_v1/primary.py` | the seven tests and the accuracy tables |
| `python src/ops_v1/secondary.py` | all other tables (`s_*.csv`); one table alone: for example `secondary.py mcs`, `published`, `weekly` (energy of a week), `reserve`, `official_states` (errors reported by seven state centres), `energymap_states` (live errors of a website), `two_percent`, `official_years` (yearly energy of every state against the ministry's figures) |
| `python src/ops_v1/explore.py weather`, `shifts`, `gbm`, `gbmfc`, `analyse` | the exploratory comparisons (`x_*.csv`) |
| `python src/ops_v1/level3.py fetch`, `build`, `ridge`, `gbm`, `fm FOLDER`, `analyse` | rain, humidity and sunshine from 2024 |
| `python src/ops_v1/explore.py gru`, `together` | all additions in one system (after `level3.py`) |
| `python src/ops_v1/explore.py places` | ridge with one weather place per area and with up to three |
| `python src/ops_v1/explore.py preliminary` | ridge with one-day-ahead forecasts in place of the last five measured temperatures |
| `python src/ops_v1/explore.py choose`, `transformer` | a transformer trained on the Indian data: choice of the setting on 2021 to 2022, then the back-test |
| `python src/ops_v1/explore.py target` | share of days with an error below 2 % for the main system and with all additions |
| `python src/ops_v1/quarter.py fm MODEL` (three models), `run`, `analyse` | the 96 quarter hours of the next day for India; rules in `PROTOCOL_QUARTER_HOURS.md` |
| `python src/ops_v1/quarter.py extended` | the quarter hours with the daily energy of the system with all additions |
| `python src/ops_v1/quarter.py regions_fm MODEL`, `regions` | the same method on the hourly demand of the five regions, 2023 to April 2024 |
| `DELHI_FILE=FILE python src/ops_v1/quarter.py delhi_fm MODEL`, `delhi` | the same method on the quarter hours of Delhi, May 2023 to January 2026; `SOURCES.json` says where the file comes from |
| `python src/ops_v1/long_history.py fetch`, `build`, `check`, `ridge`, `gbm`, `analyse` | the same models with demand from 2013 on (exploratory) |
| `python src/ops_v1/check_numbers.py` | computes the main numbers a second time with separate code and compares. In a fresh copy of the repository it takes the small copies of the forecasts, so it runs at once (about one minute) without any model |
| `python src/ops_v1/live.py write` | the forecast for the next 14 days |
| `python src/ops_v1/live.py score ENERGY.csv PEAK.csv` | compares that forecast with values published later |
| `python src/ops_v1/live.py week` | the forecasts for 25 to 31 December 2026 against the published values |
| `python src/ops_v1/more_models.py inputs`, `run MODEL TARGET`, then `python src/ops_v1/new_model_tables.py` | newer foundation models on the same days (exploratory): Toto 2.0 in four sizes, t0-gamma, TiRex-2, Timestral-209M; packages `toto-models`, `tfc-t0[torch]`, `tirex-2` and https://github.com/mistralai/timestral |
| `python src/ops_v1/festival_check.py build`, `same`, `tune`, `tune_bayes`, `tune_gbm`, then `ridge`, `gbm` (each also with the word `dates`), `fm MODEL`, `analyse` | the festival calendar checked against official lists (`festival_corrections.csv`), separate weights for the festivals, LightGBM without festival effects (exploratory). About 20 minutes for each `gbm` and two hours for each foundation model on one processor core |
| `python src/ops_v1/official.py build FOLDER`, `analyse` | comparison with the official forecasts of Grid-India for the coming week and of the southern, western and northern load despatch centres (exploratory). FOLDER holds the files that `download_official.py` loads on a computer in India; `analyse` needs only the files in `data/ops_v1/source` |
| `python src/ops_v1/more_weather.py pack FOLDER`, `weather`, `shifts`, `gbm`, `analyse` | four more weather models (ICON, GEM, JMA, AIFS) as temperature input (exploratory) |
| `python src/ops_v1/daily_plus.py` | exploratory daily forecast with all additions, after `daily.py`; festival dates after 2026 in `data/ops_v1/festival_corrections_2027.csv` |
| `python src/ops_v1/explore.py evening` | the day-ahead forecast made in the evening before the target day |
| `python src/ops_v1/explore.py gru peak`, `level3.py ridge peak`, `gbm peak`, `fm_here MODEL peak`, then `explore.py together_peak` | all additions for the daily peak |
| `python src/ops_v1/daily.py` | loads the newest report and weather, makes a new 14-day forecast and scores all earlier ones; files in `data/ops_v1_daily`. Packages: `requirements-daily.txt`. `.github/workflows/daily_forecast.yml` runs it every day on GitHub; `daily_page.py` writes the page that GitHub shows with that folder |
| `python src/ops_v1/prospective.py run` | the three tests on the daily forecasts for January to June 2027, rules in `PROSPECTIVE_2027.md`; `power` applies the same tests to the back-test |
| `python src/ops_v1/pack_forecasts.py`, `pack_forecasts.py later` | small copies of the main forecasts and of those added in January 2027 in `results/ops_v1/forecasts/`; the file says how to read them |
| `OPS_FIGURES=figures python src/ops_v1/figures.py` | the figures of the paper |

## 4. Words used in the file names

- `L0` demand and calendar only, `L1` with festivals, `L2` with temperature forecasts, `L2star` with the measured temperature of the
  target day (not possible in real use), `L3` with rain, humidity and sunshine.
- `L3both`: L3 with the mean temperature forecast of two weather models; `gru-both`, `gbm-both`, `shift-both`: the same temperature at level L2.
- `ridge-typed`, `ridge-pooled`: the ridge model with only one way to code the festivals (one variable per festival, or one
  public-holiday variable). The plain `ridge` uses both.
- `L2dates`: level L2 with the corrected festival dates; `L2fest`: also with separate weights for the festivals (and, for LightGBM, without the festival effects in the series).
- `chronos2`, `timesfm3`, `chronos3s`, `chronos3b`, `chronos3l`: foundation models. `FM` in the tables is the mean of the first three.
- `origin`: the last day whose demand is known. Horizon 1 is the day after it, horizon 2 the day-ahead forecast.
