# Serverless flight delay prediction (KCLT)

Estimates the probability that a flight leaving Charlotte Douglas (KCLT) departs 15 or more minutes late, using only airport weather. It retrains itself monthly, only deploys a new model if it is better than the current one, and runs entirely on AWS serverless services.

This is the serverless port of `flight_delay_prediction.ipynb`. This document explains how each part works. Deployment steps are in [Deploy and run](#deploy-and-run).

## Contents

1. [Architecture](#architecture)
2. [Repository layout](#repository-layout)
3. [Data sources](#data-sources)
4. [The model](#the-model)
5. [How it works, step by step](#how-it-works-step-by-step)
6. [API reference](#api-reference)
7. [AWS resources](#aws-resources)
8. [Configuration](#configuration)
9. [Deploy and run](#deploy-and-run)
10. [Notebook workflow](#notebook-workflow)
11. [Changing things](#changing-things)
12. [Testing locally](#testing-locally)
13. [Cost](#cost)
14. [Troubleshooting](#troubleshooting)
15. [Limitations](#limitations)
16. [Relationship to the original notebook](#relationship-to-the-original-notebook)

## Architecture

There are three independent paths: an hourly weather archive, a monthly training pipeline, and an on-demand prediction API.

```
 HOURLY ARCHIVE
 EventBridge (hourly) ──> Lambda collect_weather ──> S3 raw/weather/live/

 MONTHLY TRAINING
 EventBridge (monthly) ─> Step Functions ─> SageMaker training job ─> Lambda promote_model
                                            (training/train.py)         │ compares new vs deployed model,
 S3 raw/bts/*.csv ─────────────────────────^                            │ publishes CloudWatch metrics,
 IEM weather archive (downloaded in the job)                            ▼ creates/updates the endpoint
                                                               SageMaker Serverless endpoint
                                                                        ▲
 ON-DEMAND PREDICTION                                                   │
 Client ──> API Gateway (HTTP API) ──> Lambda predict ─────────────────┘
                                          └─ fetches the latest METAR if you send no weather
```

Nothing is always on. Lambda, Step Functions, API Gateway and the serverless endpoint bill per use. The training machine exists only for the length of a job (about 5 minutes).

## Repository layout

```
template.yaml                   AWS SAM template: every AWS resource
deploy.sh                       Uploads training code to S3, then builds and deploys the stack
statemachine/
  pipeline.asl.json             Step Functions definition: train, then promote
training/                       Runs on SageMaker (and inside the endpoint)
  train.py                      Training job entry point
  features.py                   Feature engineering shared by training and serving
  inference.py                  Endpoint handlers (packaged inside each model)
functions/                      Lambda functions
  collect_weather/app.py        Hourly METAR archive
  promote_model/app.py          Compare, deploy, publish metrics
  predict/app.py                The prediction API
tests/smoke_test.py             Offline test of training and inference (no AWS needed)
flight_delay_control.ipynb      Notebook front end for the deployed stack
```

## Data sources

| Source | What | Access |
|---|---|---|
| BTS On-Time Performance | One row per flight: scheduled departure time, actual departure delay, origin. This is the only data you provide. | Monthly CSV files you upload to `s3://<bucket>/raw/bts/` |
| Iowa Environmental Mesonet (IEM) | Historical hourly airport weather (ASOS/METAR) | Public, no key. Downloaded by the training job for the dates in your flight data |
| aviationweather.gov | Current METAR observations | Public, no key. Used by the hourly archive and by the prediction API |

Columns used from the BTS files: `FL_DATE`, `ORIGIN`, `CRS_DEP_TIME` (scheduled departure, local time as HHMM) and `DEP_DELAY` (minutes).

## The model

**Label.** A flight is delayed (1) if `DEP_DELAY >= 15` minutes, the US DOT definition of a delay. Cancelled flights have no `DEP_DELAY` and are dropped.

**Features.** Eight inputs, all derived from one weather observation:

| Feature | Meaning |
|---|---|
| `temp_c` | Air temperature, °C |
| `dewpoint_c` | Dew point, °C |
| `wind_speed_kt` | Sustained wind, knots |
| `visibility_sm` | Visibility, statute miles |
| `altimeter_hpa` | Pressure, hPa |
| `low_visibility` | 1 if visibility is under 3 miles (a missing value counts as 10) |
| `has_gusts` | 1 if any wind gust is reported |
| `bad_weather_string` | 1 if the report includes any weather phenomenon (mist `BR`, rain `RA`, thunderstorm `TS`, and so on) |

`wind_gust_kt` and `weather_string` are inputs only to the last two flags. Values like `"10+"` are cleaned to numbers. If a derived flag is already present in the input, it is used as given.

**Algorithm.** A scikit-learn `RandomForestClassifier` with 200 trees and a depth limit of 6. The predicted probability is the share of trees that vote "delayed".

**Missing values.** The median of each feature, computed on the training data, is saved inside the model. The same medians fill gaps at training time and at prediction time (a feature with no data at all gets 0).

**Evaluation.** Flights are ordered by scheduled time. The model trains on the earliest 80% and is scored on the most recent 20%, which mimics predicting the future. Reported metrics are accuracy, precision, recall, ROC AUC, sample count and delay rate. ROC AUC is the metric that decides promotion. Most flights leave on time, so a model that always says "on time" would score high accuracy while being useless. AUC cannot be gamed that way.

## How it works, step by step

### 1. Hourly weather archive (`functions/collect_weather`)

EventBridge runs the Lambda every hour. It requests the last 2 hours of KCLT METARs from aviationweather.gov and writes the raw JSON to `raw/weather/live/YYYY/MM/DD/metar_<timestamp>.json`. The two-hour window overlaps between runs, so duplicate observations are possible and harmless. This archive is currently a record for future use. Training uses the IEM archive instead.

### 2. Monthly training pipeline

EventBridge starts the Step Functions state machine (`statemachine/pipeline.asl.json`) on the 10th of each month at 12:00 UTC. You can also start it by hand with an empty input `{}`.

**State `TrainModel`** launches a SageMaker training job named `flight-delay-<uuid>`:

- One instance, 10 GB volume, 30-minute limit. It retries twice if SageMaker rejects the request.
- Input: the `bts` channel, which is every file under `s3://<bucket>/raw/bts/`.
- Code: `code/sourcedir.tar.gz` (uploaded by `deploy.sh`), run in script mode inside the SageMaker scikit-learn container.
- Hyperparameters: `bucket`, `station` (`CLT`) and `delay_threshold` (`15`).
- Output: `models/jobs/<job>/output/model.tar.gz`.

**What `training/train.py` does inside the job:**

1. **`load_flights`** reads every CSV and removes duplicate rows. It keeps rows where `ORIGIN` is `CLT` and drops rows missing `DEP_DELAY`, `CRS_DEP_TIME` or `FL_DATE`. It builds the scheduled departure timestamp from `FL_DATE` plus `CRS_DEP_TIME` and then converts it from America/New_York local time to UTC, because BTS times are local and the weather archive is UTC. Then it sets `delayed`.
2. **`fetch_iem_weather`** downloads IEM observations for the date range of the flights (plus a day either side). **`iem_to_standard`** converts Fahrenheit to Celsius and inches of mercury to hPa.
3. **`build_dataset`** joins each flight to the latest weather observation at or before its scheduled departure, allowing up to 2 hours between them. Flights with no matching observation are dropped, then **`add_features`** (in `features.py`) builds the eight features.
4. **`fit_and_evaluate`** splits by time (earliest 80% train, latest 20% test), computes the training medians, fits the forest, and scores it on the test set with **`score`**.
5. **`load_current_model`** downloads `models/current/model.tar.gz` if a model has already been promoted, and the job scores that deployed model on the same test set. If none exists yet, this is skipped.
6. The job prints the metrics (SageMaker graphs them), writes `models/jobs/<job>/metrics.json` to S3 with `candidate` and `current` scores, and saves the model.

**What gets saved in `model.tar.gz`:**

```
model.joblib        bundle: the forest, training medians, feature list, trained_at, n_train
code/inference.py   endpoint handlers
code/features.py    the same feature code used in training
```

Putting the code inside the model means the endpoint always uses the exact feature logic the model was trained with.

### 3. Promotion (`functions/promote_model`)

**State `PromoteModel`** invokes this Lambda with the training job name. It:

1. Reads the job's model location from SageMaker and `metrics.json` from S3.
2. Publishes metrics to CloudWatch (see [Monitoring](#4-monitoring)).
3. Decides whether to promote. The new model is promoted if there is no deployed model yet, or if its ROC AUC is higher than the deployed model's by more than `MinAucImprovement` (default 0). If the new model's AUC cannot be computed, it is promoted only when nothing is deployed.
4. If promoting, it creates a SageMaker model and an endpoint config with serverless settings (2048 MB memory, up to 5 concurrent requests), then updates the endpoint named by `EndpointName`, or creates it on the first run. The model container runs `inference.py` from the code folder inside the archive.
5. Copies the archive to `models/current/model.tar.gz` and writes `models/current/metadata.json`, so the next training run can load and score the deployed model.
6. Returns a result such as `{"promoted": true, "endpoint_action": "created", "candidate_roc_auc": 0.7, ...}`. This is visible in the state's output in the Step Functions console.

If the new model is not better, nothing is deployed and the existing model keeps serving.

The first run always promotes, because no model is deployed yet. The endpoint takes a few more minutes to reach `InService` after that.

### 4. Monitoring

Every pipeline run publishes to CloudWatch, namespace `FlightDelayPrediction`:

| Metric | Meaning |
|---|---|
| `CandidateRocAuc`, `CandidateAccuracy` | The newly trained model on the latest 20% of flights |
| `DeployedModelRocAuc`, `DeployedModelAccuracy` | The model currently serving traffic, scored on the same flights. Only published when a model was already deployed |

The deployed-model metrics are the monitoring signal: they show how the live model performs on flights it never saw. If you set `AlertEmail` at deploy time, a CloudWatch alarm emails you when `DeployedModelRocAuc` falls below `AucAlarmThreshold` (default 0.60). You need to confirm the subscription email AWS sends.

### 5. Serving (`functions/predict` and `training/inference.py`)

1. A client calls the API Gateway URL (`GET` or `POST` on `/predict`).
2. The `predict` Lambda picks the weather. If the request body includes any recognised weather field, it uses those fields. Otherwise it fetches the newest KCLT METAR from aviationweather.gov.
3. It sends `{"instances": [<weather>]}` to the SageMaker endpoint.
4. Inside the endpoint, `inference.py` handles the call: `input_fn` parses the JSON, `predict_fn` runs `add_features`, fills missing values with the saved medians and calls `predict_proba`, and `output_fn` returns `{"probabilities": [...]}`.
5. The Lambda wraps the probability in the response described below.

The endpoint scales to zero when idle. The first request after a quiet period wakes it up and can take 10 to 20 seconds. Later requests are fast.

## API reference

The base URL is the `PredictUrl` stack output. The API has no authentication.

**`GET /predict`** uses the latest live KCLT observation.

**`POST /predict`** uses weather you supply. Send JSON with any of these fields (all optional, missing ones are filled with the training medians):

| Field | Unit |
|---|---|
| `temp_c`, `dewpoint_c` | °C |
| `wind_speed_kt`, `wind_gust_kt` | knots |
| `visibility_sm` | statute miles |
| `altimeter_hpa` | hPa |
| `weather_string` | METAR weather codes, such as `"BR"` |

You can also pass `low_visibility`, `has_gusts` or `bad_weather_string` directly. If the body has none of the recognised fields, the call behaves like a `GET`.

**Response (200):**

```json
{
  "delay_probability": 0.1977,
  "predicted_delayed": false,
  "weather_source": "live_metar",
  "observed_at": "2026-11-29T06:52:00+00:00",
  "weather": { "temp_c": 6.1, "wind_speed_kt": 0, "visibility_sm": "10+", "...": "..." }
}
```

`predicted_delayed` is `true` when the probability is 0.5 or higher. `weather_source` is `request` or `live_metar`, and `observed_at` is null for supplied weather.

| Status | Meaning |
|---|---|
| 400 | The body is not valid JSON |
| 502 | Live weather could not be fetched (no current report, or the source was unreachable) |
| 503 | No model deployed yet, or the endpoint is not in service. Run the pipeline and wait |

Example:

```bash
curl "<PredictUrl>"
curl -X POST "<PredictUrl>" -H "Content-Type: application/json" \
  -d '{"temp_c":8,"dewpoint_c":7.5,"wind_speed_kt":14,"wind_gust_kt":28,"visibility_sm":0.5,"weather_string":"BR"}'
```

## AWS resources

Everything is defined in `template.yaml`.

| Resource | Purpose |
|---|---|
| S3 bucket (existing, you provide it) | Stores flight data, weather archive, code and models (layout below) |
| `CollectWeatherFunction` | Hourly weather archive |
| `PromoteModelFunction` | Comparison, deployment and metrics (120 s timeout) |
| `PredictFunction` + HTTP API | The prediction endpoint (`GET` and `POST /predict`) |
| `PipelineStateMachine` | Train, then promote. Scheduled monthly |
| `SageMakerExecutionRole` | Role the training job and endpoint run as |
| `AlertTopic` + `DeployedModelDegradedAlarm` | Optional, only created when `AlertEmail` is set |
| SageMaker training jobs, models and endpoint config | Created at run time by the pipeline, not by the template |
| `flight-delay-endpoint` (SageMaker Serverless) | Created by `PromoteModelFunction` on first promotion |

**S3 layout** (under your bucket):

```
raw/bts/                          Your BTS CSVs (input)
raw/weather/live/YYYY/MM/DD/      Hourly METAR archive
code/sourcedir.tar.gz             Training code, uploaded by deploy.sh
models/jobs/<job>/output/         Each job's model.tar.gz
models/jobs/<job>/metrics.json    Each job's candidate and deployed-model scores
models/current/                   The promoted model (model.tar.gz, metadata.json)
```

**Permissions** follow least privilege. The prediction Lambda can only invoke this one endpoint. The weather Lambda can only write under `raw/weather/`. The promote Lambda can read and write `models/*`, manage SageMaker models and endpoints, and pass the SageMaker role. The training role can read and write the bucket and pull the container image. The state machine can start training jobs and invoke the promote Lambda.

## Configuration

Set at deploy time as SAM parameters.

| Parameter | Default | What it controls |
|---|---|---|
| `BucketName` | `uncc-dtsc-weatherapp-bucket` | Existing S3 bucket to use |
| `SklearnImageUri` | us-east-2 scikit-learn 1.2-1 image | Training and serving container. Change it for another region |
| `EndpointName` | `flight-delay-endpoint` | Name of the serverless endpoint (lowercase letters, digits, hyphens) |
| `RetrainSchedule` | `cron(0 12 10 * ? *)` | When the pipeline runs |
| `TrainingInstanceType` | `ml.m5.large` | Training machine. It must have a non-zero quota (see Troubleshooting) |
| `MinAucImprovement` | `0.0` | How much better a new model must be to replace the deployed one |
| `AlertEmail` | empty | Set to create the degradation alarm and email subscription |
| `AucAlarmThreshold` | `0.60` | AUC below which the alarm fires |

`deploy.sh` reads `BUCKET`, `TRAINING_INSTANCE_TYPE` and `ALERT_EMAIL` from the environment and passes only the ones you set.

## Deploy and run

Prerequisites: the AWS CLI and SAM CLI, configured for the region of your bucket (us-east-2). AWS CloudShell works with nothing to install. If `sam` is missing there, run `pip install aws-sam-cli --user`.

```bash
# From this folder:
BUCKET=your-bucket-name TRAINING_INSTANCE_TYPE=ml.m5.large ALERT_EMAIL=you@example.com ./deploy.sh

# Upload your flight data:
aws s3 cp data/ s3://$BUCKET/raw/bts/ --recursive --exclude '*' --include 'T_ONTIME_REPORTING*.csv'

# Run the pipeline (or choose Start execution in the Step Functions console, input {}):
aws stepfunctions start-execution --state-machine-arn <StateMachineArn output>
```

`ALERT_EMAIL` and `TRAINING_INSTANCE_TYPE` are optional. The first run trains, finds no deployed model, promotes, and creates the endpoint. Watch `TrainModel` and `PromoteModel` turn green in Step Functions (about 5 minutes), then wait for the endpoint to show `InService` under SageMaker. The stack outputs include `PredictUrl`, `StateMachineArn`, `SageMakerRoleArn` and `PromoteFunctionName`.

For a region other than us-east-2, override `SklearnImageUri`. Find the right value with `sagemaker.image_uris.retrieve("sklearn", "<region>", "1.2-1")`.

**Removing it:** delete the stack (`aws cloudformation delete-stack --stack-name flight-delay`), then delete the endpoint in the SageMaker console by hand, because the promote Lambda created it and the stack does not own it. Your S3 bucket is not touched.

## Notebook workflow

`flight_delay_control.ipynb` is the interactive front end for the deployed stack. Run it in SageMaker Studio (JupyterLab) or locally with AWS credentials, from this folder. It reads the bucket, role, endpoint and API URL from the CloudFormation stack, so deploy first.

| Section | What it does |
|---|---|
| 1 Setup | Reads settings from the stack |
| 2 Data | Uploads BTS CSVs, publishes the training code, downloads the data for local use |
| 3 Explore and experiment | Imports the real `training/` code so you can try features locally, in seconds, without AWS |
| 4 Train on SageMaker | Launches a training job by hand, shows candidate vs deployed scores, then promotes |
| 5 Full pipeline | Starts the Step Functions pipeline |
| 6 Predict | Calls the live API |
| 7 Monitor | Charts the CloudWatch metrics |

The notebook is the only part that is not serverless, so stop your Studio space when you finish. The pipeline and endpoint keep working without it.

## Changing things

| To change | Edit | Then |
|---|---|---|
| Add or change a feature | `training/features.py` (and `FEATURE_COLS` there) | Republish the training code (`./deploy.sh`, or the "publish code" notebook cell) and run the pipeline |
| Change the model or the split | `fit_and_evaluate` in `training/train.py` | Same as above |
| Change what counts as delayed | `delay_threshold` in `statemachine/pipeline.asl.json` | Redeploy |
| Use another airport | `station` in `statemachine/pipeline.asl.json`, `STATION_ID` for the Lambdas, and BTS data for that origin | Redeploy |
| Change the retrain schedule | `RetrainSchedule` | Redeploy |
| Make promotion stricter | `MinAucImprovement` | Redeploy |

After any change under `training/`, the new code only takes effect once `code/sourcedir.tar.gz` is re-uploaded. `deploy.sh` does this every time.

## Testing locally

```bash
python tests/smoke_test.py
```

This runs offline with synthetic data. It checks the local-to-UTC time conversion, the weather join, training and scoring, model packaging, and the endpoint handlers (including a request with no weather at all). It needs `pandas`, `scikit-learn` and `joblib`. It does not test AWS permissions, the state machine or the deployed endpoint.

## Cost

A near-idle system costs very little. A training run bills for a few minutes of one instance, and the Lambdas and API Gateway cost fractions of a cent per call. The serverless endpoint bills only while handling requests. Old SageMaker models and endpoint configs accumulate with each promotion but cost nothing by themselves.

## Troubleshooting

| Symptom | Cause and fix |
|---|---|
| Training fails with `ResourceLimitExceeded` | Your account has no quota for the training instance type. In Service Quotas, open Amazon SageMaker and search "for training job usage" to find a type with a quota of 1 or more, then redeploy with `TRAINING_INSTANCE_TYPE` set to it. New accounts often have quota only for some types |
| `deploy.sh` rejects `AlertEmail=` | Use the current `deploy.sh`, which passes `AlertEmail` only when `ALERT_EMAIL` is set |
| API returns 503 | The first pipeline run has not finished, or the endpoint is still creating. Wait for `InService` |
| API returns 502 | No current KCLT report was available. Try again, or POST your own weather |
| API returns 400 | The POST body is not valid JSON. Send the `Content-Type: application/json` header |
| First request takes 10 to 20 seconds | Normal serverless cold start |
| Step Functions, SageMaker or Lambda pages look empty | The console region is wrong. Switch to US East (Ohio), us-east-2 |
| `PromoteModel` shows `promoted: false` | The new model did not beat the deployed one. The old model keeps serving. This is expected behaviour |
| Training logs show very few matched flights | The BTS files and the weather dates do not overlap, or the files are missing required columns |

## Limitations

- **Weather only.** The model does not know the hour of day, day of week, airline or route, so two flights in identical weather get the same score. Adding those features is the most likely accuracy improvement.
- **Departure delays only.** The label is departure delay at CLT. Cancellations are dropped, and arrival delays are not modelled.
- **The API has no authentication.** Anyone with the URL can call it. Add an API key or authorizer before sharing it widely.
- **Flight data is a manual input.** New BTS months must be uploaded by hand. Nothing triggers training when a file arrives.
- **Model clutter.** Each promotion leaves its SageMaker model and endpoint config behind.
- **Serverless quotas.** New accounts may have a low limit on serverless endpoint concurrency. Request an increase in Service Quotas if promotion fails with a limit error.
- **Training instance.** The scikit-learn model does not use a GPU. If your account only has quota for GPU instance types, training works on them but costs more than a CPU type.

## Relationship to the original notebook

| Notebook | Serverless version |
|---|---|
| `collect_weather_data` / `store_data_s3` | `functions/collect_weather`, scheduled hourly |
| `load_flight_delay_data`, `preprocess_data`, `train_model` | `training/train.py` on SageMaker |
| `predict_delay` | `functions/predict` and the SageMaker endpoint |
| `monitor_model` / `retrain_model` | The training job scores the deployed model on the newest flights, and `functions/promote_model` publishes metrics and promotes |

Design choices that differ from the notebook:

- **Time zone alignment.** BTS scheduled times are local, and the IEM weather archive is UTC. `train.py` converts local times to UTC before joining. Misaligned by 4 to 5 hours, flights are matched to the wrong weather. In a synthetic test, this dropped the model's AUC from about 0.79 to about 0.54, which is nearly random.
- **Time-ordered test set** instead of a random split, so evaluation reflects real forecasting.
- **ROC AUC for promotion** instead of accuracy.
- **Monitoring measures the deployed model on new data**, not accuracy on the training set.
- **One shared `features.py`** for training and serving, with the training medians stored in the model, so prediction-time inputs are treated exactly like training inputs.
