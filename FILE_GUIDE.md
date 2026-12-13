# Backend File Guide

## Backend files

### [backend/README.md](backend/README.md)
- Gives the Windows PowerShell command for starting the FastAPI server.
- Explains that sample mode is enabled by default and uses saved API.SH payloads.
- Describes how to switch to real API.SH data and configure its key.
- Notes the Groq requirement and optional LangSmith tracing settings.

### [backend/__init__.py](backend/__init__.py)
- Marks `backend` as an importable Python package.
- Allows modules to be imported with paths such as `backend.main`.
- Contains no additional runtime logic.
- Supports running backend modules with Python's `-m` option.

### [backend/analytics.py](backend/analytics.py)
- Reads historical match and delivery data from the analytics SQLite database.
- Calculates Full Member team comparisons, form, Elo-related summaries, and head-to-head records.
- Searches Full Member players and calculates their batting and bowling statistics.
- Provides venue lists and historical venue performance summaries.

### [backend/balls.py](backend/balls.py)
- Converts provider ball records into a consistent delivery-level response format.
- Safely extracts innings, over, ball, players, runs, extras, wickets, and commentary.
- Sorts normalized deliveries for display and replay.
- Builds compact innings summaries with overs and run rates.

### [backend/budget.py](backend/budget.py)
- Tracks external API calls in a persistent SQLite table.
- Reports monthly and daily usage for quota display.
- Reserves a call only when the configured monthly hard stop and daily cap allow it.
- Prevents concurrent requests from exceeding those limits through a database transaction.

### [backend/build_data.py](backend/build_data.py)
- Reads Cricsheet JSON files from `data/raw` and builds the analytics SQLite database.
- Keeps Men's T20I matches involving ICC Full Members and skips ineligible or malformed records.
- Stores match, delivery, player, and chronological Elo-history data with indexes.
- Provides dataset metadata and an `elo_before` lookup that excludes the match date.

### [backend/cache.py](backend/cache.py)
- Stores JSON payloads in SQLite with fetch timestamps and TTL values.
- Provides cache reads, writes, freshness checks, and cache status information.
- Implements single-flight locking so concurrent misses for one key share a refresh.
- Supports caching provider feeds, match details, and ball-by-ball responses.

### [backend/config.py](backend/config.py)
- Loads project environment variables from the root `.env` file.
- Defines API key, provider URL, sample-data, SQLite, sample, and static paths.
- Defaults to sample mode and the API.SH base URL when settings are omitted.
- Centralizes the monthly hard stop and daily provider-call cap defaults.

### [backend/main.py](backend/main.py)
- Creates the FastAPI application, CORS policy, settings, cache, budget, and providers.
- Serves the frontend and exposes match feeds, details, status, predictions, and ball data.
- Provides local analytics, replay, simulation, tracker, dashboard, and chat endpoints.
- Normalizes and verifies match data while routing provider calls through cache and budget controls.

### [backend/normalize.py](backend/normalize.py)
- Converts verified raw provider match objects into the frontend's clean match schema.
- Resolves teams, status, score, overs, run rate, venue, series, toss, and result fields.
- Converts start times to Asia/Karachi and prepares a readable local display time.
- Rejects unsupported states and missing or non-Full-Member team metadata.

### [backend/phase4.py](backend/phase4.py)
- Builds and reads the SQLite tables used by tournament simulations and prediction tracking.
- Creates pairwise team probabilities and simulates round-robin or best-of-series outcomes.
- Reconciles saved predictions against already-cached results without making provider requests.
- Computes and caches historical prediction backtests, accuracy trends, and calibration summaries.

### [backend/prediction.py](backend/prediction.py)
- Wraps the existing match predictor to produce team win probabilities.
- Averages four possible toss outcomes when toss information is not available.
- Returns the predicted winner, confidence label, and ordered feature explanations.
- Identifies whether each feature helps Team 1, helps Team 2, or is neutral.

### [backend/predictions.py](backend/predictions.py)
- Creates the SQLite table for upcoming-match predictions and their eventual outcomes.
- Saves predictions using `match_id` as the unique identifier.
- Updates an existing row when a prediction for the same match is saved again.
- Stores the teams, start time, probability, predicted winner, and result-tracking fields.

### [backend/provider.py](backend/provider.py)
- Implements a sample provider that reads saved JSON from `docs/api_samples`.
- Implements an API.SH provider for live, upcoming, recent, and detail requests.
- Reuses the existing cricket API client and its authentication configuration.
- Keeps sample and real provider access behind the same backend interface.

### [backend/replay.py](backend/replay.py)
- Lists historical dataset matches with optional team, text, and result filters.
- Reconstructs each delivery's score, wickets, run rate, and chase requirements.
- Loads trained innings models to calculate a win probability through the match.
- Returns replay data and final result for the Match Replay interface.

### [backend/teams.py](backend/teams.py)
- Defines the 12 canonical ICC Full Member men's teams and exact aliases.
- Resolves a supplied team name without fuzzy matching.
- Extracts team names from provider match fields or a match slug.
- Filters out unverified/non-Men's T20Is, non-Full Members, and domestic or variant matches.

### [backend/train_winprob.py](backend/train_winprob.py)
- Builds training examples from historical deliveries for both innings.
- Splits training, calibration, and test samples chronologically to avoid time leakage.
- Trains and calibrates logistic-regression win-probability models.
- Saves model artifacts and reports log loss and accuracy overall and by over bucket.

## Data files

### [data/analytics.sqlite](data/analytics.sqlite)
- Generated by `python -m backend.build_data` from the Cricsheet files in `data/raw`.
- Stores eligible matches and ball-by-ball deliveries for the historical analytics dataset.
- Also contains player records and chronological team Elo ratings.
- Used by the team, player, venue, historical replay, and win-probability features.

### [data/api_backend.sqlite](data/api_backend.sqlite)
- Stores the backend's persistent provider-call budget and cached response payloads.
- Contains saved upcoming-match predictions and their later result reconciliation fields.
- Also stores tournament simulation and historical backtest cache tables.
- The database path can be changed with `CRICKET_SQLITE_PATH`.

### [data/cricintelai_memory.sqlite](data/cricintelai_memory.sqlite)
- Stores LangGraph checkpoint data for AI Analyst conversation threads.
- Enables the agent to resume a conversation using its thread ID.
- Its `checkpoints` and `writes` tables are maintained by the LangGraph SQLite saver.
- This is runtime state, not the cricket analytics dataset.

### [data/cricintelai_memory.sqlite-shm](data/cricintelai_memory.sqlite-shm)
- SQLite shared-memory sidecar associated with the agent memory database.
- Supports coordination between SQLite connections while the database is in use.
- SQLite creates and manages this file automatically.
- It is runtime state and should not be edited manually.

### [data/cricintelai_memory.sqlite-wal](data/cricintelai_memory.sqlite-wal)
- SQLite write-ahead log sidecar for the agent memory database.
- Temporarily records database changes before they are checkpointed into the main file.
- SQLite manages its creation and cleanup.
- It is runtime state and should not be edited manually.

### [data/processed/](data/processed/)
- Holds CSV datasets produced by the legacy extraction, feature engineering, and model scripts.
- The files represent successive preparation stages and train/test splits.
- `data/processed/` is ignored by Git and may be regenerated from raw inputs.
- Individual files in this folder are described below.

### [data/processed/.gitkeep](data/processed/.gitkeep)
- Empty placeholder file used to keep the processed-data folder visible in a checkout.
- It contains no dataset or model information.
- Generated CSV files in this directory are ignored by Git.
- It can remain empty until the data preparation scripts are run.

### [data/processed/t20_matches.csv](data/processed/t20_matches.csv)
- Contains match-level records extracted from the raw JSON dataset.
- Includes fields such as date, teams, competition, venue, toss, and winner.
- Created by `src/extract_matches.py` after its T20I eligibility check.
- Serves as the input to the legacy data-preparation pipeline.

### [data/processed/t20_matches_prepared.csv](data/processed/t20_matches_prepared.csv)
- Contains prepared match records derived from `t20_matches.csv`.
- Adds a parsed date and the binary `team1_won` prediction target.
- Created by `src/prepare_data.py`.
- Read by the existing prediction service and feature-engineering script.

### [data/processed/t20_matches_features.csv](data/processed/t20_matches_features.csv)
- Adds historical team form and comparative match features to prepared records.
- Includes derived form, win-rate, head-to-head, venue, and toss statistics.
- Created by `src/feature_engineering.py`.
- Used as input to the model-ready dataset step.

### [data/processed/model_ready.csv](data/processed/model_ready.csv)
- Contains selected comparative features and the `team1_won` target for modeling.
- Includes match identifiers and context columns alongside the feature values.
- Created by `src/model_preparation.py`.
- Read by the chronological train/test split script.

### [data/processed/X_train.csv](data/processed/X_train.csv)
- Contains model feature columns for the training portion of the chronological split.
- Generated from matches dated before the split boundary.
- Created by `src/split_data.py`.
- Used by the legacy model-training scripts.

### [data/processed/X_test.csv](data/processed/X_test.csv)
- Contains model feature columns for the held-out test portion of the chronological split.
- Generated from matches on or after the split boundary.
- Created by `src/split_data.py`.
- Used to evaluate trained models on later matches.

### [data/processed/y_train.csv](data/processed/y_train.csv)
- Contains `team1_won` labels corresponding row-for-row with `X_train.csv`.
- Represents the outcomes used as training targets.
- Created by `src/split_data.py`.
- Loaded by the legacy model-training scripts.

### [data/processed/y_test.csv](data/processed/y_test.csv)
- Contains `team1_won` labels corresponding row-for-row with `X_test.csv`.
- Represents the held-out outcomes used to measure model performance.
- Created by `src/split_data.py`.
- Loaded by evaluation scripts alongside `X_test.csv`.

### [data/raw/](data/raw/)
- Contains thousands of numbered Cricsheet JSON match files.
- The files hold source match metadata, player registry information, innings, and deliveries.
- `backend.build_data` filters this source to Men's Full Member T20Is before building analytics data.
- This folder is ignored by Git; the local dataset must be present to rebuild the analytics database.

## Documentation and sample payloads

### [docs/api_samples/](docs/api_samples/)
- Contains saved API.SH response examples used by the backend's `SampleProvider`.
- Lets the app run and test feed/detail flows without spending real API quota.
- Includes separate live, upcoming, and results feed samples plus one detail sample.
- The sample files are raw provider-shaped JSON, not the frontend's normalized schema.

### [docs/api_samples/live.json](docs/api_samples/live.json)
- Provides a saved API.SH response for the live-match feed in sample mode.
- Contains the feed envelope and raw match entries, including teams and live state.
- Used by `SampleProvider.fetch_feed("live")`.
- Allows local live-feed development without making an API.SH request.

### [docs/api_samples/upcoming.json](docs/api_samples/upcoming.json)
- Provides a saved API.SH response for upcoming fixtures in sample mode.
- Contains the feed envelope and raw scheduled match entries.
- Used by `SampleProvider.fetch_feed("upcoming")`.
- Allows fixture and prediction UI flows to run without an API.SH request.

### [docs/api_samples/results.json](docs/api_samples/results.json)
- Provides a saved API.SH response for the recent-results feed in sample mode.
- Contains the feed envelope and raw completed-match entries.
- Used by `SampleProvider.fetch_feed("results")`.
- Supports local results and tracker workflows without an API.SH request.

### [docs/api_samples/match_detail.json](docs/api_samples/match_detail.json)
- Provides a saved API.SH match-detail response for sample mode.
- Includes detail metadata and provider sections such as scorecard and recent balls.
- Used by `SampleProvider.fetch_match` when a feed sample does not contain the match.
- Supports the match drawer and ball-data behavior without an API.SH request.

## Model files

### [models/logistic_regression.pkl](models/logistic_regression.pkl)
- Stores the existing logistic-regression match winner model.
- Created by `src/train_model.py` using the prepared training feature files.
- Loaded by `src/prediction_service.py` for the app's pre-match predictions.
- Used with historical Men's T20I features from `data/processed/t20_matches_prepared.csv`.

### [models/best_logistic_regression.pkl](models/best_logistic_regression.pkl)
- Stores a tuned logistic-regression candidate produced by `src/tune_logistic_regression.py`.
- The tuning script uses time-aware cross-validation and saves the best configuration.
- `src/evaluate_tuned_model.py` loads this file for evaluation.
- The main prediction service currently loads `logistic_regression.pkl` instead.

### [models/random_forest.pkl](models/random_forest.pkl)
- Stores a Random Forest match winner model trained by `src/train_random_forest.py`.
- Trained using the shared chronological `X_train.csv` and `y_train.csv` datasets.
- Evaluated as one of the model alternatives by `src/evaluate_models.py`.
- It is not the model currently loaded by the main prediction service.

### [models/xgboost.pkl](models/xgboost.pkl)
- Stores an XGBoost match winner model trained by `src/train_xgboost.py`.
- Trained using the shared chronological training datasets.
- Evaluated alongside logistic regression and Random Forest models.
- It is not the model currently loaded by the main prediction service.

### [models/win_prob.pkl](models/win_prob.pkl)
- Stores two calibrated models for estimating win probability during a match.
- One model handles first innings states; the other handles second innings chase states.
- Created by `python -m backend.train_winprob` from the local analytics database.
- Loaded by `backend.replay` to calculate ball-by-ball win probabilities.

### [models/win_prob_metrics.json](models/win_prob_metrics.json)
- Contains evaluation metrics and chronological split dates for the win-probability models.
- Reports overall and over-bucket log loss and accuracy for each innings model.
- Records feature names, sample counts, and dataset match count.
- Written alongside `win_prob.pkl` by `backend.train_winprob`.

## Reports

### [reports/model_comparison.csv](reports/model_comparison.csv)
- Tabulates held-out accuracy, precision, recall, F1 score, and ROC AUC by model.
- Compares logistic regression, tuned logistic regression, Random Forest, and XGBoost.
- Generated by `src/evaluate_models.py`.
- Provides numeric results for comparing the legacy match-winner models.

### [reports/feature_importance.csv](reports/feature_importance.csv)
- Lists each model's feature importance or absolute logistic-regression coefficient.
- Includes the model name, feature name, and importance value for each row.
- Generated by `src/evaluate_models.py`.
- Supplies the values visualized in `feature_importance.png`.

### [reports/logistic_regression_report.txt](reports/logistic_regression_report.txt)
- Contains a classification report for the logistic-regression match-winner model.
- Reports precision, recall, F1 score, and sample support for both outcome classes.
- Generated by `src/evaluate_models.py` using the held-out test data.
- Summarizes the model's classification performance in readable text.

### [reports/random_forest_report.txt](reports/random_forest_report.txt)
- Contains the Random Forest model's held-out classification report.
- Shows precision, recall, F1 score, and sample support for each outcome class.
- Generated by `src/evaluate_models.py`.
- Complements its row in `model_comparison.csv`.

### [reports/xgboost_report.txt](reports/xgboost_report.txt)
- Contains the XGBoost model's held-out classification report.
- Shows precision, recall, F1 score, and sample support for each outcome class.
- Generated by `src/evaluate_models.py`.
- Complements its row in `model_comparison.csv`.

### [reports/tuned_logistic_regression_report.txt](reports/tuned_logistic_regression_report.txt)
- Contains the tuned logistic-regression model's held-out classification report.
- Shows precision, recall, F1 score, and sample support for both outcome classes.
- Generated by `src/evaluate_models.py` after evaluating the tuned model artifact.
- Complements its row in `model_comparison.csv`.

### [reports/confusion_matrices.png](reports/confusion_matrices.png)
- Displays a confusion matrix for each of the four legacy match-winner models.
- Compares actual outcomes with the models' predicted outcomes.
- Generated by `src/evaluate_models.py`.
- Provides a visual view of correct and incorrect classifications by class.

### [reports/roc_curves.png](reports/roc_curves.png)
- Plots the receiver operating characteristic curve for each evaluated model.
- Visualizes true-positive rate against false-positive rate at different thresholds.
- Generated by `src/evaluate_models.py` from held-out predictions.
- Used to compare how well the models separate the two outcome classes.

### [reports/model_accuracy_comparison.png](reports/model_accuracy_comparison.png)
- Compares the evaluated models' accuracy as a chart.
- Uses the same held-out model evaluation results summarized in the CSV report.
- Generated by `src/evaluate_models.py`.
- Provides a visual alternative to the accuracy values in `model_comparison.csv`.

### [reports/feature_importance.png](reports/feature_importance.png)
- Charts feature importance or absolute coefficients for each evaluated model.
- Shows the relative contribution assigned to each model feature.
- Generated by `src/evaluate_models.py` from `feature_importance.csv`.
- Helps compare which historical inputs influence each model most.

## Source files

### [src/agent.py](src/agent.py)
- Configures and builds the LangChain AI Analyst with Groq and the registered tools.
- Saves conversation state in a SQLite LangGraph checkpointer using thread IDs.
- Applies middleware limits and optional LangSmith tracing configuration.
- Invokes the agent and extracts its reply and tool names for the chat endpoint.

### [src/agent_middleware.py](src/agent_middleware.py)
- Provides validation and safety rules for AI Analyst tool calls and responses.
- Restricts tools, validates Full Member team arguments, and caps tournament simulations.
- Trims older conversation messages and limits response length.
- Prevents unsupported factual answers from being presented as verified data.

### [src/analyze_data.py](src/analyze_data.py)
- Loads prepared T20I match data and filters it for men's records.
- Prints descriptive information about teams, venues, dates, and toss outcomes.
- Creates exploratory plots for wins, appearances, venues, and matches by year.
- Serves as a manual exploratory data analysis script.

### [src/cricket_api.py](src/cricket_api.py)
- Makes authenticated HTTP requests to the API.SH cricket API.
- Retrieves live, upcoming, recent, and match-detail payloads.
- Checks provider format, gender, and international classification metadata.
- Rejects unsupported or unverified matches before returning feed entries.

### [src/evaluate_models.py](src/evaluate_models.py)
- Loads the saved logistic-regression, tuned logistic-regression, Random Forest, and XGBoost models.
- Evaluates them on the held-out test data using classification and probability metrics.
- Writes text reports, comparison CSVs, and charts to the `reports` folder.
- Also creates feature-importance values and the related visualization.

### [src/evaluate_tuned_model.py](src/evaluate_tuned_model.py)
- Loads the tuned logistic-regression artifact and held-out test datasets.
- Generates predictions for the test examples.
- Prints accuracy, a confusion matrix, and a classification report.
- Provides a focused evaluation path for the tuned model.

### [src/extract_matches.py](src/extract_matches.py)
- Scans the raw Cricsheet JSON files and extracts match-level metadata.
- Applies the T20 International metadata check and skips matches without a valid winner.
- Writes accepted records to `data/processed/t20_matches.csv`.
- This legacy extraction step does not enforce the backend's Full Member-only filter by itself.

### [src/feature_engineering.py](src/feature_engineering.py)
- Builds historical form, win-rate, head-to-head, venue, and toss-performance features.
- Processes matches chronologically and uses results from earlier match dates for history.
- Keeps historical calculations separated by gender and team.
- Saves the engineered dataset to `data/processed/t20_matches_features.csv`.

### [src/inspect_data.py](src/inspect_data.py)
- Opens the first JSON file found in `data/raw`.
- Prints the available top-level keys and the match's `info` section.
- Helps inspect the raw Cricsheet structure before writing extraction logic.
- It is a manual investigation script and does not create processed data.

### [src/investigate_skipped.py](src/investigate_skipped.py)
- Scans raw match JSON files for records that may be skipped during extraction.
- Counts cases without exactly two teams or without a matching recorded winner.
- Prints example filenames for each skip reason.
- Helps diagnose raw-data quality issues during dataset preparation.

### [src/llm.py](src/llm.py)
- Loads the Groq API key from the environment and initializes a ChatGroq model.
- Sends a single sample cricket prompt when run as a script.
- Prints the model response for a basic connectivity check.
- It is separate from the threaded, tool-enabled AI Analyst in `src/agent.py`.

### [src/match_eligibility.py](src/match_eligibility.py)
- Defines the format, gender, and international-classification checks for T20Is.
- Validates historical Cricsheet records and filters T20I DataFrames.
- Validates API.SH metadata, including provider gender and international class IDs.
- Provides common eligibility logic used by extraction, prediction, and provider code.

### [src/model_preparation.py](src/model_preparation.py)
- Reads the feature-engineered dataset and keeps verified men's T20I rows.
- Converts team-specific statistics into differences and encodes toss information.
- Selects the seven model features and the `team1_won` target.
- Writes the result to `data/processed/model_ready.csv`.

### [src/predict_match.py](src/predict_match.py)
- Provides a legacy interactive command-line match prediction flow.
- Loads the existing logistic-regression model and prepared historical match data.
- Prompts for teams, venue, date, and toss details before calculating a prediction.
- Labels manually entered fixture classification as unverified.

### [src/prediction_service.py](src/prediction_service.py)
- Loads men's T20I history and the existing logistic-regression model for app predictions.
- Matches provider venue names to dataset venues using normalized tokens and similarity scoring.
- Builds historical features for a prediction date and returns probabilities and feature contributions.
- Exposes helpers reused by the FastAPI prediction and tournament-simulation services.

### [src/prepare_data.py](src/prepare_data.py)
- Loads extracted match records and filters them using T20I metadata.
- Converts dates and creates the binary `team1_won` target column.
- Prints a short view of the target distribution for inspection.
- Saves the prepared records to `data/processed/t20_matches_prepared.csv`.

### [src/split_data.py](src/split_data.py)
- Loads the model-ready dataset and orders records by date and match ID.
- Creates a chronological train/test split using unique dates.
- Keeps matches on the same date together to avoid splitting one day's fixtures.
- Writes the X and y training and test CSV files to `data/processed`.

### [src/tools.py](src/tools.py)
- Defines LangChain tools for match prediction, team/player/venue statistics, and comparisons.
- Provides cached-feed tools for live scores, fixtures, and recent results.
- Adds prediction explanation and tournament simulation tools for the AI Analyst.
- Formats tool results as short text and handles tool errors without exposing internals.

### [src/train_model.py](src/train_model.py)
- Trains a logistic-regression match-winner model from the prepared train/test CSVs.
- Adds mirrored training examples so swapping team order reverses the target.
- Evaluates the model and prints classification metrics.
- Saves the model artifact to `models/logistic_regression.pkl`.

### [src/train_random_forest.py](src/train_random_forest.py)
- Trains a Random Forest classifier using the shared chronological training split.
- Adds mirrored examples to make predictions consistent with team ordering.
- Evaluates the model and prints classification and feature-importance results.
- Saves the artifact to `models/random_forest.pkl`.

### [src/train_xgboost.py](src/train_xgboost.py)
- Trains an XGBoost match-winner classifier using the shared chronological split.
- Adds mirrored training examples before fitting the model.
- Evaluates the model and prints classification and feature-importance results.
- Saves the artifact to `models/xgboost.pkl`.

### [src/tune_logistic_regression.py](src/tune_logistic_regression.py)
- Searches logistic-regression hyperparameters using time-series cross-validation.
- Uses the training data only during parameter selection.
- Refits the best configuration with mirrored examples for team-order consistency.
- Saves the tuned artifact to `models/best_logistic_regression.pkl`.

## Static frontend

### [static/index.html](static/index.html)
- Contains the CricIntel AI browser interface and sidebar navigation for all app pages.
- Includes the page layout, dark theme styling, and plain JavaScript in one file.
- Calls the FastAPI endpoints to display match feeds, analytics, predictions, replay, and chat.
- Is served by the backend at `/`; it does not depend on frontend frameworks or a CDN.

## Test files

### [tests/test_agent_middleware.py](tests/test_agent_middleware.py)
- Tests conversation pruning and preservation of the latest user turn.
- Verifies disallowed tools, non-Full-Member teams, and excessive simulations are blocked.
- Checks that tool failures are safe and unverified factual answers are replaced.
- Confirms grounded answers remain and oversized responses are capped.

### [tests/test_backend_analytics.py](tests/test_backend_analytics.py)
- Builds a temporary analytics database from one Cricsheet sample match.
- Tests team comparison, player batting/bowling statistics, and Full Member player search.
- Checks venue statistics and reuse of the prediction service's venue matcher.
- Verifies analytics routes read from the local dataset.

### [tests/test_backend_balls.py](tests/test_backend_balls.py)
- Checks the saved detail sample's ball records and the normalized delivery schema.
- Tests innings summaries, commentary, extras, and wicket normalization.
- Verifies unavailable ball data is reported in sample mode without provider calls.
- Confirms explicit ball-data loads use one budgeted call and then use the cache.

### [tests/test_backend_data.py](tests/test_backend_data.py)
- Builds a temporary analytics database from raw Cricsheet JSON.
- Verifies Elo lookups exclude results on the match date and delivery counts match source data.
- Confirms the builder excludes women's and non-Full-Member matches.
- Checks metadata is served from the built local dataset.

### [tests/test_backend_match_center.py](tests/test_backend_match_center.py)
- Tests strict sample-feed filtering, exact team aliases, variant exclusions, and slug fallback.
- Verifies match normalization, Karachi time conversion, and placeholder removal.
- Checks quota persistence and single-flight locking for concurrent cache misses.
- Ensures sample feed/detail routes work without API.SH calls.

### [tests/test_backend_phase4.py](tests/test_backend_phase4.py)
- Checks pairwise prediction probabilities form a bounded, complementary matrix.
- Tests round-robin and best-of-series simulation output constraints.
- Verifies saved predictions reconcile against matching cached results.
- Uses local temporary databases and a deterministic fake predictor where applicable.

### [tests/test_backend_phase5.py](tests/test_backend_phase5.py)
- Tests new chat thread IDs, missing Groq configuration handling, and invalid input limits.
- Confirms cached agent feed tools do not call the feed loader or external provider.
- Checks that cached upcoming fixtures can be summarized by the agent tool.
- Uses local or mocked components rather than making provider requests.

### [tests/test_backend_prediction.py](tests/test_backend_prediction.py)
- Tests venue matching, unknown-venue fallback, and cached fixture venue coverage.
- Verifies unknown toss averaging produces complementary team probabilities.
- Checks predictions beyond the dataset end date and preserves the match's timezone date.
- Tests prediction upserts and fixture predictions using cached sample data without API calls.

### [tests/test_backend_replay.py](tests/test_backend_replay.py)
- Checks replay probabilities stay between zero and one and respond to wickets in hand.
- Verifies training, calibration, and test splits are chronological without shared dates.
- Tests replay listing and ball-by-ball output against the local analytics database.
- Confirms replay output includes delivery, score, and wicket details.

### [tests/test_cricket_api.py](tests/test_cricket_api.py)
- Mocks the API request layer to test feed request parameters without network access.
- Checks that only provider-verified T20I matches of the requested gender are returned.
- Verifies detail payloads without sufficient T20I metadata are rejected.
- Protects the API client from accepting domestic or unclassified T20 matches.

### [tests/test_match_eligibility.py](tests/test_match_eligibility.py)
- Tests historical T20I format, international classification, and gender checks.
- Verifies dataframe filtering and rejection of missing verification metadata.
- Tests API.SH format, gender, and international-classification validation.
- Covers accepted men's/women's T20Is and rejected domestic, wrong-format, or wrong-gender cases.
