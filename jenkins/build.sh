#!/usr/bin/env bash
# Jenkins "Execute shell" build step for FA23-BCS-075 (Food-101 retrain -> gate -> deploy).
# Secrets come from Jenkins Credentials (bound as environment variables):
#   KAGGLE_API_TOKEN                 (Kaggle API token, secret text)
#   DOCKERHUB_TOKEN                  (Docker Hub access token, secret text)
set -euo pipefail

ROLL=fa23-bcs-075
KUSER=saqlainzulfiqar625
BATCH_DS="$KUSER/$ROLL-batches"
CKPT_DS="$KUSER/$ROLL-checkpoint"
KERNEL="$KUSER/$ROLL-food101-train"
DOCKERHUB_USER=saqlainzulfiqar625
IMAGE="$DOCKERHUB_USER/$ROLL-food101"
APP_PORT=8000
APP_URL="${APP_URL:-http://localhost:$APP_PORT}"
CONTAINER=food101-app
export PATH="/opt/kaggle-venv/bin:$HOME/.local/bin:$PATH"
WORK="$WORKSPACE/.work"
rm -rf "$WORK" && mkdir -p "$WORK"/{batch,kernel,out,ckpt}

# ---------------------------------------------------------------- (1) new batch file?
BATCH_FILE=$(git diff --name-only --diff-filter=AM HEAD~1 HEAD -- data/ | grep -E '\.csv$' | tail -n 1 || true)
if [ -z "$BATCH_FILE" ]; then
  echo "No batch file added or changed under data/ in the latest commit - nothing to do."
  exit 0
fi
BATCH_NAME=$(basename "$BATCH_FILE" .csv)
echo "New batch: $BATCH_FILE ($(($(wc -l < "$BATCH_FILE") - 1)) rows) -> name $BATCH_NAME"

cp "$BATCH_FILE" "$WORK/batch/"
cat > "$WORK/batch/dataset-metadata.json" <<EOF
{"title": "$ROLL-batches", "id": "$BATCH_DS", "licenses": [{"name": "CC0-1.0"}]}
EOF
kaggle datasets version -p "$WORK/batch" -m "$BATCH_NAME (Jenkins build $BUILD_NUMBER)"
for i in $(seq 1 60); do
  S=$(kaggle datasets status "$BATCH_DS" 2>&1 | tail -n 1 || true)
  echo "dataset status: $S"
  echo "$S" | grep -qi "ready" && break
  sleep 10
done
echo "$S" | grep -qi "ready" || { echo "Batch dataset never became ready"; exit 1; }
sleep 20   # let the new version propagate before the kernel mounts it

# ---------------------------------------------------------------- (2) retrain on Kaggle (T4 x2)
cp kaggle/train.py kaggle/kernel-metadata.json "$WORK/kernel/"
sed -i "s/^MODEL_VERSION = .*/MODEL_VERSION = \"build-$BUILD_NUMBER\"/; s/^EXPECTED_BATCH = .*/EXPECTED_BATCH = \"$BATCH_NAME\"/" "$WORK/kernel/train.py"
sed -i "s#KAGGLE_USER#$KUSER#g" "$WORK/kernel/kernel-metadata.json"
kaggle kernels push -p "$WORK/kernel" --accelerator NvidiaTeslaT4

# ---------------------------------------------------------------- (3) poll (40 min timeout)
DEADLINE=$(( $(date +%s) + 40 * 60 ))
sleep 30
while true; do
  ST=$(kaggle kernels status "$KERNEL" 2>&1 | tail -n 2 | tr '\n' ' ' || true)
  echo "$(date +%T) kernel: $ST"
  case "${ST,,}" in
    *complete*) break ;;
    *error*|*cancel*|*fail*) echo "Kaggle run failed"; kaggle kernels output "$KERNEL" -p "$WORK/out" || true
                             tail -n 60 "$WORK"/out/*.log 2>/dev/null || true; exit 1 ;;
  esac
  [ "$(date +%s)" -lt "$DEADLINE" ] || { echo "Kaggle run timed out after 40 minutes"; exit 1; }
  sleep 30
done

# ---------------------------------------------------------------- (4) download model.pt + metrics.json
kaggle kernels output "$KERNEL" -p "$WORK/out"
ls -la "$WORK/out"
cat "$WORK/out/metrics.json"
python3 -c "import json,sys; [print(e['data'], end='') for e in json.load(open(sys.argv[1])) if any(k in e['data'] for k in ('GPU count', 'pre-resized', 'epoch ', 'TEST', 'finished'))]" "$WORK"/out/*.log || true

# ---------------------------------------------------------------- gate
NEW_ACC=$(python3 -c "import json;print(json.load(open('$WORK/out/metrics.json'))['accuracy'])")
OLD_ACC=$(curl -s --max-time 15 "$APP_URL/accuracy" | python3 -c "import sys,json;print(json.load(sys.stdin)['accuracy'])" 2>/dev/null || echo 0)
echo "new accuracy = $NEW_ACC | running app accuracy = $OLD_ACC"

if python3 -c "import sys; sys.exit(0 if float('$NEW_ACC') > float('$OLD_ACC') else 1)"; then
  # checkpoint dataset gets the new model
  cp "$WORK/out/model.pt" "$WORK/out/metrics.json" "$WORK/ckpt/"
  cat > "$WORK/ckpt/dataset-metadata.json" <<EOF
{"title": "$ROLL-checkpoint", "id": "$CKPT_DS", "licenses": [{"name": "CC0-1.0"}]}
EOF
  kaggle datasets version -p "$WORK/ckpt" -m "build-$BUILD_NUMBER acc=$NEW_ACC batch=$BATCH_NAME"

  # docker image with the new model
  mkdir -p model && cp "$WORK/out/model.pt" "$WORK/out/metrics.json" model/
  docker build -t "$IMAGE:latest" -t "$IMAGE:build-$BUILD_NUMBER" .
  export DOCKER_CONFIG="$WORK/docker"   # private login, separate from other jobs on this Jenkins
  echo "$DOCKERHUB_TOKEN" | docker login -u "$DOCKERHUB_USER" --password-stdin
  docker push "$IMAGE:build-$BUILD_NUMBER"
  docker push "$IMAGE:latest"
  docker logout

  docker rm -f "$CONTAINER" || true
  docker run -d --name "$CONTAINER" --restart always -p $APP_PORT:8000 "$IMAGE:latest"
  for i in $(seq 1 30); do curl -sf "$APP_URL/accuracy" && break; sleep 5; done
  echo
  echo "model deployed"
else
  echo "model rejected"
fi
