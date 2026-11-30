# Serverless flight delay prediction (KCLT)

Serverless port of `flight_delay_prediction.ipynb`.

```
EventBridge (hourly) ──> Lambda collect_weather ──> S3 raw/weather/live/

EventBridge (monthly) ─> Step Functions ─> SageMaker training job ─> Lambda promote_model
                                            (train.py, ml.m5.large)    │ compares vs deployed model,
                                                                       │ publishes CloudWatch metrics,
S3 raw/bts/*.csv ──────────────────────────^                           ▼ creates/updates endpoint
                                                              SageMaker Serverless Inference
                                                                       ▲
Client ──> API Gateway (HTTP API) ──> Lambda predict ─────────────────┘
                                          └─ fetches live METAR if none supplied
```

Nothing is always-on: Lambdas, Step Functions and the serverless endpoint
bill per use; the training instance exists only for the duration of a job.

## Deploy

Prereqs: AWS CLI + SAM CLI configured for the region of your bucket (us-east-2).

```bash
BUCKET=uncc-dtsc-weatherapp-bucket ALERT_EMAIL=you@example.com ./deploy.sh
aws s3 cp data/ s3://$BUCKET/raw/bts/ --recursive --exclude '*' --include 'T_ONTIME_REPORTING*.csv'
aws stepfunctions start-execution --state-machine-arn <StateMachineArn output>
```

First run trains, finds no deployed model, promotes, and creates the endpoint
(a few minutes). After that:

```bash
curl "<PredictUrl>"                                   # uses live KCLT METAR
curl -X POST "<PredictUrl>" -d '{"temp_c":8,"dewpoint_c":7.5,"wind_speed_kt":14,"visibility_sm":0.5,"weather_string":"BR"}'
```

If you deploy to a region other than us-east-2, override `SklearnImageUri`.
Check the URI with `sagemaker.image_uris.retrieve("sklearn", "<region>", "1.2-1")`.

Retraining runs monthly (`RetrainSchedule`); drop in a new BTS CSV first.
Run it any time with `start-execution`.

## Mapping from the notebook

| Notebook | Serverless |
|---|---|
| `collect_weather_data` / `store_data_s3` | `functions/collect_weather` (EventBridge, hourly) |
| `load_data`, `preprocess_data`, `train_model` | `training/train.py` on SageMaker |
| `predict_delay` | `functions/predict` -> SageMaker serverless endpoint |
| `monitor_model` / `retrain_model` | training job scores the *deployed* model on the newest holdout; `functions/promote_model` publishes metrics and promotes |

## Behaviour changes (deliberate)

1. **Timezone fix.** BTS `CRS_DEP_TIME` is local time; the notebook joined it
   to UTC weather, misaligning every flight by 4-5 hours. `train.py` converts
   America/New_York -> UTC. The smoke test shows the model's AUC collapsing
   from ~0.79 to ~0.54 when this alignment is wrong.
2. **Time-ordered holdout** (train on the past, validate on the latest 20%)
   instead of a random split, so evaluation reflects real forecasting.
3. **Promotion uses ROC AUC**, not accuracy. Most flights are on time, so
   accuracy rewards predicting "never delayed".
4. **Monitoring measures the deployed model on new data**, rather than
   training accuracy on the training set. A CloudWatch alarm
   (`DeployedModelRocAuc` < `AucAlarmThreshold`) emails `AlertEmail`.
5. **One feature module** (`features.py`) shared by training and serving, and
   training medians are stored in the model, so missing inputs at prediction
   time are imputed the same way as in training.

## Notebook workflow

`flight_delay_control.ipynb` is the interactive front end for this stack. Run it in
SageMaker Studio (JupyterLab) or locally with AWS credentials, from the project root.
It reads everything from the deployed CloudFormation stack, so deploy first.

Typical loop: explore and tweak features locally (section 3, uses the real
`training/` code), re-run the "publish code" cell, launch a SageMaker training job
(section 4), promote, then test with the API (section 6).

The notebook is the only part that is not serverless: stop your Studio space when
you're done. The pipeline and endpoint keep working without it.

## Test locally (no AWS needed)

```bash
python tests/smoke_test.py
```

## Known gaps / next steps

- **Not deployed or tested against a live AWS account.** The smoke test covers
  the data join, training, model packaging and inference handlers. IAM,
  the state machine and the endpoint wiring are untested until you deploy.
- The API is **open** (throttled only by API Gateway defaults). Add an IAM or
  JWT authorizer or an API key before exposing it.
- Old SageMaker models and endpoint configs accumulate with each promotion.
  Add a cleanup step or lifecycle process if that matters.
- Model uses weather only. Scheduled hour, day of week and airline would
  likely help a lot, but need a flight-specific request.
- S3 -> state machine trigger on new BTS upload is not wired (would need
  EventBridge notifications enabled on the existing bucket).
