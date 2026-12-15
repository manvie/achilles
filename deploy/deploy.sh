#!/usr/bin/env bash
# Deploy Achilles' daily discovery job to Cloud Run and schedule it.
# Run from the repo root in Cloud Shell:  bash deploy/deploy.sh
# Safe to re-run: it updates what already exists.
set -euo pipefail

INSTANCE="${INSTANCE:-gc-database-1}"
JOB="achilles-daily"
SCHEDULE="${SCHEDULE:-30 6 * * *}"          # 06:30 every day
TIMEZONE="${TIMEZONE:-Asia/Kolkata}"
ENABLE_ADZUNA="${ENABLE_ADZUNA:-0}"           # set to 1 once you're on a paid Adzuna plan

PROJECT="$(gcloud config get-value project 2>/dev/null)"
CONN="$(gcloud sql instances describe "$INSTANCE" --format='value(connectionName)')"
REGION="${REGION:-$(echo "$CONN" | cut -d: -f2)}"
SA="achilles-runner@${PROJECT}.iam.gserviceaccount.com"
echo "Project: $PROJECT | Region: $REGION | Cloud SQL: $CONN"

# 1. A dedicated service account with only what the job needs.
gcloud iam service-accounts describe "$SA" >/dev/null 2>&1 || \
  gcloud iam service-accounts create achilles-runner --display-name="Achilles daily job"
for ROLE in roles/secretmanager.secretAccessor roles/cloudsql.client roles/run.invoker; do
  gcloud projects add-iam-policy-binding "$PROJECT" --member="serviceAccount:$SA" \
    --role="$ROLE" --condition=None --quiet >/dev/null
done

# 2. Secrets: required ones, plus optional ones only if you've created them.
SECRETS="DB_PASSWORD=ACHILLES_DB_PASSWORD:latest,ADZUNA_APP_ID=ADZUNA_APP_ID:latest,ADZUNA_APP_KEY=ADZUNA_APP_KEY:latest,ANTHROPIC_API_KEY=ANTHROPIC_API_KEY:latest"
for OPT in GMAIL_USER GMAIL_APP_PASSWORD BRAVE_API_KEY; do
  if gcloud secrets describe "$OPT" >/dev/null 2>&1; then
    SECRETS="$SECRETS,$OPT=$OPT:latest"; echo "Optional secret found: $OPT"
  fi
done

# 3. Build from source and deploy the job.
gcloud run jobs deploy "$JOB" --source . --region "$REGION" --quiet \
  --service-account "$SA" \
  --set-cloudsql-instances "$CONN" \
  --set-env-vars "INSTANCE_CONNECTION_NAME=$CONN,DB_NAME=achilles,DB_USER=achilles,ACHILLES_ENABLE_ADZUNA=$ENABLE_ADZUNA" \
  --set-secrets "$SECRETS" \
  --task-timeout 30m --max-retries 1 --memory 1Gi

# 4. Run it every day.
URI="https://run.googleapis.com/v2/projects/${PROJECT}/locations/${REGION}/jobs/${JOB}:run"
if gcloud scheduler jobs describe "${JOB}-trigger" --location "$REGION" >/dev/null 2>&1; then
  ACTION=update
else
  ACTION=create
fi
gcloud scheduler jobs "$ACTION" http "${JOB}-trigger" --location "$REGION" \
  --schedule "$SCHEDULE" --time-zone "$TIMEZONE" --uri "$URI" --http-method POST \
  --oauth-service-account-email "$SA" --quiet

echo
echo "Deployed. Run it now with:"
echo "  gcloud run jobs execute $JOB --region $REGION --wait"
