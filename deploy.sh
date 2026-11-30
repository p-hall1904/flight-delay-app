#!/usr/bin/env bash
# Usage: BUCKET=my-bucket [ALERT_EMAIL=me@example.com] ./deploy.sh
set -euo pipefail
BUCKET="${BUCKET:-uncc-dtsc-weatherapp-bucket}"
STACK="${STACK:-flight-delay}"

echo "==> Packaging training code"
rm -rf build && mkdir -p build
tar czf build/sourcedir.tar.gz -C training train.py features.py inference.py
aws s3 cp build/sourcedir.tar.gz "s3://${BUCKET}/code/sourcedir.tar.gz"

echo "==> Deploying stack ${STACK}"
sam build
OVERRIDES=("BucketName=${BUCKET}")
[ -n "${TRAINING_INSTANCE_TYPE:-}" ] && OVERRIDES+=("TrainingInstanceType=${TRAINING_INSTANCE_TYPE}")
# SAM rejects empty values, so only pass AlertEmail when one is set
if [ -n "${ALERT_EMAIL:-}" ]; then OVERRIDES+=("AlertEmail=${ALERT_EMAIL}"); fi
sam deploy --stack-name "${STACK}" --resolve-s3 --capabilities CAPABILITY_IAM \
  --no-confirm-changeset --no-fail-on-empty-changeset \
  --parameter-overrides "${OVERRIDES[@]}"

echo
echo "Next:"
echo "  1. Upload BTS CSVs:  aws s3 cp data/ s3://${BUCKET}/raw/bts/ --recursive --exclude '*' --include 'T_ONTIME_REPORTING*.csv'"
echo "  2. Train + deploy:   aws stepfunctions start-execution --state-machine-arn \$(aws cloudformation describe-stacks --stack-name ${STACK} --query \"Stacks[0].Outputs[?OutputKey=='StateMachineArn'].OutputValue\" --output text)"
echo "  3. Predict:          curl \$(aws cloudformation describe-stacks --stack-name ${STACK} --query \"Stacks[0].Outputs[?OutputKey=='PredictUrl'].OutputValue\" --output text)"
