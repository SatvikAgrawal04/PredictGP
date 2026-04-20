# F1 Prediction Model Beginner Tutorial

## What We Are Building

You are building a machine learning system that looks at old Formula 1 race weekends and learns patterns from them.

Later, when you give it information about a new race weekend, it will try to answer a question like:

`"Where is this driver likely to finish?"`

For the first version, we are not trying to build the smartest possible model. We are trying to build the first model that is:

- understandable
- correct in its setup
- easy to improve later

That is important because a simple model that is built properly is much more useful than a complicated model that mixes the wrong data together.

## What You Already Have

You have already completed the data ingestion layer. That is a big step.

In this repo, the main ingestion code lives in [src/data/ingestion.py](/c:/projects/PredictGP/src/data/ingestion.py).

You also already have season-level training datasets:

- [results_2023_2023.parquet](/c:/projects/PredictGP/data/processed/training/results_2023_2023.parquet)
- [results_2024_2024.parquet](/c:/projects/PredictGP/data/processed/training/results_2024_2024.parquet)
- [results_2025_2025.parquet](/c:/projects/PredictGP/data/processed/training/results_2025_2025.parquet)

You also have matching `events` and `race_context` datasets for those seasons.

### What these datasets mean

`events`
- One row per race event.
- Contains race-level identity information like season, round number, event name, country, location, and event format.

`results`
- One row per `driver x race`.
- This is the most important table for your first prediction model.
- It contains driver identity, team, grid position, qualifying information, finishing result, and race outcome flags.

`race_context`
- One row per event.
- Contains event-wide summary information like weather, safety car counts, virtual safety car counts, and red flag counts.

### Why this matters

Before this step, FastF1 data was raw and session-based.

Now, you have structured training tables that are much easier to use in ML:

- the rows are clear
- the columns are stable
- the prediction target can be defined cleanly

That means you are ready to move from `data collection` to `model building`.

## Core ML Ideas

Here are the basic terms you need to know.

### Dataset

A dataset is a table of information.

In your project, `results_2024_2024.parquet` is a dataset.

### Row

A row is one example.

In your project, one row in `results` means:

`one driver in one race`

Example:
- Charles Leclerc in the 2024 Italian Grand Prix
- Lando Norris in the 2025 Australian Grand Prix

### Column

A column is one piece of information about each row.

Examples:
- `driver_code`
- `team`
- `grid_position`
- `qualifying_position`
- `finish_position_model_target`

### Feature

A feature is an input you give to the model so it can make a prediction.

You can think of a feature as a clue.

Examples of possible features:
- team
- qualifying position
- grid position
- circuit
- recent driver form

### Target

A target is the answer you want the model to learn to predict.

In your project, the best first target is:

`finish_position_model_target`

That means:
- if the driver was officially classified, the target is a number like `1`, `5`, or `12`
- if the driver retired, was disqualified, or did not start, the target is empty

### Model

A model is the mathematical system that learns patterns from the features and tries to predict the target.

In your project, the first model family will be:

`XGBoost`

### Training

Training means showing the model old examples so it can learn relationships.

Example:
- input: qualifying position, grid position, team, circuit
- output: actual finishing position

The model learns from many such examples.

### Testing

Testing means evaluating the model on data it did not see during training.

This is how you check whether it learned real patterns instead of just memorizing old races.

### Prediction

Prediction means using the trained model on new race data to estimate an outcome.

Example:
- before the race starts, predict that a driver is likely to finish P4

## What The Model Should Predict First

For the first version, the model should predict:

`finish_position_model_target`

This is the cleanest beginner-friendly target.

### Why this target is a good first choice

It focuses on one clear question:

`"If a driver is classified, what finishing position do they get?"`

This is better than forcing every retirement, DNS, and DSQ into the same ranking system.

### Why DNFs, DNS, and DSQs should stay separate in v1

These outcomes are often caused by things like:
- crashes
- reliability failures
- penalties
- unusual race incidents

Those are harder to predict from a simple pre-race model.

If you force them into the same main target too early, the model becomes harder to understand and harder to debug.

So the v1 approach should be:

- main rank target: `finish_position_model_target`
- keep `is_dnf`, `is_dns`, and `is_dsq` as separate labels for later work

That lets you add a second model later if you want to predict classification risk.

## What Inputs The Model Should Use

This is one of the most important ideas in applied ML.

The model should only use information that would actually be known at the moment you want to make the prediction.

This avoids a major mistake called `data leakage`.

### What is data leakage?

Data leakage means giving the model information from the future.

That makes the model look better in testing, but it would fail in real use.

### Example of leakage

If you want to make a `pre-race` prediction, you should not use:
- actual pit stop count
- actual safety car count
- actual fastest lap in the race
- actual race time

Those happen during or after the race, so they are not fair inputs for a pre-race model.

### The best prediction moment for your first model

Use:

`post-qualifying, pre-race prediction`

That means the prediction is made:
- after qualifying is finished
- after the grid is known
- before the race starts

### Good v1 feature candidates

These are reasonable inputs for the first model:

- `driver_code`
- `team`
- `grid_position`
- `qualifying_position`
- `qualifying_best_time_seconds`
- `q1_seconds`
- `q2_seconds`
- `q3_seconds`
- event or circuit identity from the `events` table

Later, you can add stronger engineered features like:
- recent finishing form
- recent qualifying form
- team average pace over the last few races
- circuit-specific historical performance

### Not for the first pre-race model

Do not use these as input features in v1:

- `pit_stop_count`
- `stint_count`
- `fastest_lap_seconds`
- `fastest_lap_rank`
- `race_time_seconds`
- `finish_position_raw`
- `finish_position_model_target`
- `safety_car_count`
- `virtual_safety_car_count`
- `red_flag_count`

Those are either direct outcomes or race-time events that would not be known before the race.

## Why We Split Train And Test By Season

A common beginner mistake is mixing all seasons randomly and then testing on random rows from the same pool.

That usually gives unrealistically optimistic results.

For your first real evaluation, use:

- train on `2023 + 2024`
- test on `2025`

### Why this is the right split

Because it matches the real problem.

In real life:
- you train on the past
- then you predict the future

This split answers the honest question:

`"If I had trained this model on older races, how well would it have predicted a newer season?"`

## What A Baseline Model Is

A baseline model is the first simple version of the system.

It is not supposed to be final. It is supposed to give you:

- a reference point
- a working pipeline
- a way to measure improvement later

### Why the baseline matters

If you skip the baseline and jump straight into a complicated setup, you will not know:
- whether your data setup is correct
- whether your evaluation is fair
- whether a new feature actually helped

### Why XGBoost is a good baseline here

Your data is structured and tabular.

That is exactly the kind of problem where XGBoost is often strong.

It works well when:
- rows are independent examples
- columns are mostly numeric or encoded categories
- the dataset is medium-sized rather than huge

Your `results` tables fit that shape well.

## How We Judge If It Works

After training the model, you need to measure performance.

If you do not measure it carefully, you do not really know whether the model is useful.

### A simple metric: MAE

`MAE` means `Mean Absolute Error`.

In plain English:

`How many finishing positions away was the model on average?`

Example:
- predicted P4, actual P6 -> error = 2
- predicted P8, actual P7 -> error = 1

Then you average those errors over the test set.

Lower MAE is better.

### Other useful checks

You can also look at:

- exact match rate
  - how often the model predicts the exact finishing position
- top-3 hit quality
  - how well it identifies podium-level drivers
- top-10 hit quality
  - how well it identifies likely points finishers
- rank correlation
  - whether the general order is mostly right even if a few places are off

For a beginner, start with:

- MAE
- a few example predictions
- a small table of biggest mistakes

## How This Maps To Your Repo

Here is where you currently are in the project:

### Done

- FastF1 data ingestion
- normalized training outputs
- season-level training parquet files

This work is centered around [src/data/ingestion.py](/c:/projects/PredictGP/src/data/ingestion.py).

### Next

Feature engineering.

That means creating a clean list of columns the model is allowed to use, and transforming them into model-ready inputs.

### After that

Model training.

That means:
- loading the feature table
- splitting train and test by season
- fitting the first XGBoost model
- evaluating the predictions

### Later

After the baseline works, you can move on to:
- SHAP explainability
- commentary generation
- replay integration in `f1-race-replay`

But those should come later, not first.

## What We Will Build Next In Code

The next coding stage should be simple and focused.

### Step 1: Feature engineering

Create:

`src/data/features.py`

This module should:
- load the season-level results data
- merge in event-level information if needed
- choose valid pre-race features
- exclude leaked post-race fields
- return a training-ready table

### Step 2: Training script

Create a script that:
- trains on 2023 and 2024
- tests on 2025
- uses the chosen feature columns
- predicts `finish_position_model_target`

### Step 3: Evaluation script or output

This should:
- compute MAE
- show example predictions
- show which races or drivers were hardest to predict

### Step 4: Error review

Before adding complexity, review the mistakes.

That will tell you whether the next improvement should come from:
- better features
- better target framing
- a second DNF model

## Recommended Defaults For Version 1

To keep the first build clean, use these defaults:

- prediction moment: `post-qualifying, pre-race`
- target: `finish_position_model_target`
- train split: `2023 + 2024`
- test split: `2025`
- model family: `XGBoost`
- excluded from the main target: `DNF`, `DNS`, `DSQ`

## Practical Next-Step Checklist

Here is the exact order you should follow next:

1. Inspect the three `results` datasets you already created.
2. Mark which columns are valid pre-race features and which ones are leaked post-race outcomes.
3. Create `src/data/features.py`.
4. Create the first training script for the baseline model.
5. Train on 2023 and 2024, then evaluate on 2025.
6. Review the biggest errors before adding more complexity.

## Final Mental Model

If you remember only one thing, remember this:

You are not trying to build the perfect F1 predictor immediately.

You are building the first version of a learning system in the correct order:

1. clean data
2. clear target
3. valid features
4. honest train/test split
5. simple baseline model
6. improve step by step

That is the right way to build a serious prediction project.
