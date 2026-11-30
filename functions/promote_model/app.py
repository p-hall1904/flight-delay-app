"""After a training job: compare candidate vs deployed model, promote if better.

Replaces notebook steps monitor_model() + retrain_model():
  * publishes metrics to CloudWatch (namespace FlightDelayPrediction)
  * if the candidate beats the currently deployed model on the SAME holdout,
    creates a SageMaker Serverless Inference endpoint config and creates or
    updates the endpoint, and records the new model as `models/current/`.
"""
import json
import os
from datetime import datetime, timezone

import boto3
from botocore.exceptions import ClientError

BUCKET = os.environ["BUCKET"]
ENDPOINT_NAME = os.environ["ENDPOINT_NAME"]
SAGEMAKER_ROLE_ARN = os.environ["SAGEMAKER_ROLE_ARN"]
IMAGE_URI = os.environ["IMAGE_URI"]
MIN_IMPROVEMENT = float(os.environ.get("MIN_IMPROVEMENT", "0"))
SERVERLESS_MEMORY_MB = int(os.environ.get("SERVERLESS_MEMORY_MB", "2048"))
SERVERLESS_MAX_CONCURRENCY = int(os.environ.get("SERVERLESS_MAX_CONCURRENCY", "5"))

sm = boto3.client("sagemaker")
s3 = boto3.client("s3")
cw = boto3.client("cloudwatch")
NAMESPACE = "FlightDelayPrediction"


def _put_metrics(candidate, current):
    data = [
        {"MetricName": "CandidateRocAuc", "Value": candidate["roc_auc"], "Unit": "None"},
        {"MetricName": "CandidateAccuracy", "Value": candidate["accuracy"], "Unit": "None"},
    ]
    if current:  # how the model currently serving traffic does on the newest data
        data += [
            {"MetricName": "DeployedModelRocAuc", "Value": current["roc_auc"], "Unit": "None"},
            {"MetricName": "DeployedModelAccuracy", "Value": current["accuracy"], "Unit": "None"},
        ]
    cw.put_metric_data(Namespace=NAMESPACE, MetricData=data)


def _endpoint_exists():
    try:
        sm.describe_endpoint(EndpointName=ENDPOINT_NAME)
        return True
    except ClientError as e:
        if "Could not find endpoint" in str(e):
            return False
        raise


def _deploy(job_name, artifact_uri):
    # Names must be unique per version; train job names are already unique.
    name = f"fd-{job_name}"[:63]
    sm.create_model(
        ModelName=name,
        ExecutionRoleArn=SAGEMAKER_ROLE_ARN,
        PrimaryContainer={
            "Image": IMAGE_URI,
            "ModelDataUrl": artifact_uri,
            "Environment": {
                "SAGEMAKER_PROGRAM": "inference.py",
                "SAGEMAKER_SUBMIT_DIRECTORY": "/opt/ml/model/code",
            },
        },
    )
    sm.create_endpoint_config(
        EndpointConfigName=name,
        ProductionVariants=[{
            "VariantName": "AllTraffic",
            "ModelName": name,
            "ServerlessConfig": {
                "MemorySizeInMB": SERVERLESS_MEMORY_MB,
                "MaxConcurrency": SERVERLESS_MAX_CONCURRENCY,
            },
        }],
    )
    if _endpoint_exists():
        sm.update_endpoint(EndpointName=ENDPOINT_NAME, EndpointConfigName=name)
        return "updated"
    sm.create_endpoint(EndpointName=ENDPOINT_NAME, EndpointConfigName=name)
    return "created"


def lambda_handler(event, context):
    job = event["training_job_name"]
    artifact = sm.describe_training_job(TrainingJobName=job)["ModelArtifacts"]["S3ModelArtifacts"]
    metrics = json.loads(
        s3.get_object(Bucket=BUCKET, Key=f"models/jobs/{job}/metrics.json")["Body"].read()
    )
    candidate, current = metrics["candidate"], metrics.get("current")
    _put_metrics(candidate, current)

    cand_auc = candidate["roc_auc"]
    cur_auc = current["roc_auc"] if current else None
    promote = cur_auc is None or cand_auc != cand_auc or cand_auc > cur_auc + MIN_IMPROVEMENT
    if cand_auc != cand_auc:  # NaN (holdout had one class) -> can't judge, don't replace a live model
        promote = cur_auc is None

    result = {"training_job_name": job, "candidate_roc_auc": cand_auc,
              "deployed_roc_auc": cur_auc, "promoted": promote}
    if not promote:
        result["reason"] = "candidate did not beat deployed model on the same holdout"
        print(json.dumps(result))
        return result

    result["endpoint_action"] = _deploy(job, artifact)

    # Fixed location so the NEXT training run can load and score this model.
    bucket, key = artifact[len("s3://"):].split("/", 1)
    s3.copy_object(Bucket=BUCKET, Key="models/current/model.tar.gz",
                   CopySource={"Bucket": bucket, "Key": key})
    s3.put_object(
        Bucket=BUCKET, Key="models/current/metadata.json",
        Body=json.dumps({"training_job_name": job, "artifact": artifact, "metrics": candidate,
                         "promoted_at": datetime.now(timezone.utc).isoformat()}).encode(),
        ContentType="application/json")
    print(json.dumps(result))
    return result
