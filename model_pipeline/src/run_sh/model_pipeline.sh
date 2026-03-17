#!/usr/bin/env bash
set -e

# =====================
# Usage
# =====================
usage() {
  echo "Usage: $0 [options]"
  echo
  echo "Options:"
  echo "  --config PATH"
  echo "  --training-data-path PATH"
  echo "  --run-name NAME"
  echo "  --eval-data-path PATH"
  echo "  --output-path-prediction PATH"
  echo "  --model-name NAME"
  echo "  --description TEXT"
  echo "  --no-validate-thresholds"
  echo "  -h, --help"
  exit 1
}

# =====================
# Resolve paths
# =====================
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"

echo "SCRIPT_DIR: $SCRIPT_DIR"
echo "PROJECT_ROOT: $PROJECT_ROOT"

# =====================
# ===== TRAIN DEFAULTS
# =====================
PYTHON_SCRIPT="$PROJECT_ROOT/src/scripts/train.py"
CONFIG_PATH="$PROJECT_ROOT/src/config/logistic_regression.yaml"
TRAINING_DATA_PATH=/mnt/d/DHCN/2025-2026/HK2/CongNgheMoi/prj_lt/aio2025-mlops-project01/data-pipeline/churn_feature_store/churn_features/feature_repo/data/processed_churn_data.parquet
TIMESTAMP="$(date +"%Y%m%d_%H%M%S")"
RUN_NAME="baseline-logistic_regression_${TIMESTAMP}"

# =====================
# ===== EVAL DEFAULTS
# =====================
RUN_ID=""
VALIDATE_THRESHOLDS=true

EVAL_PYTHON_SCRIPT="$PROJECT_ROOT/src/scripts/eval.py"
EVAL_DATASET=/mnt/d/DHCN/2025-2026/HK2/CongNgheMoi/prj_lt/aio2025-mlops-project01/data-pipeline/churn_feature_store/churn_features/feature_repo/data/processed_churn_data.parquet
PREDICTION_FOLDER="$PROJECT_ROOT/prediction_folder/prediction11.csv"

# =====================
# ===== REGISTER DEFAULTS
# =====================
MODEL_NAME="test_logistic_regression_v1.1"
DESCRIPTION="Logistic Regression model for customer churn prediction"

REGISTER_PYTHON_SCRIPT="$PROJECT_ROOT/src/scripts/register_model.py"

# =====================
# Parse arguments
# =====================
while [[ $# -gt 0 ]]; do
  case "$1" in
    --config)
      CONFIG_PATH="$2"; shift 2 ;;
    --training-data-path)
      TRAINING_DATA_PATH="$2"; shift 2 ;;
    --run-name)
      RUN_NAME="$2"; shift 2 ;;
    --eval-data-path)
      EVAL_DATASET="$2"; shift 2 ;;
    --output-path-prediction)
      PREDICTION_FOLDER="$2"; shift 2 ;;
    --model-name)
      MODEL_NAME="$2"; shift 2 ;;
    --description)
      DESCRIPTION="$2"; shift 2 ;;
    --no-validate-thresholds)
      VALIDATE_THRESHOLDS=false; shift ;;
    -h|--help)
      usage ;;
    *)
      echo "Unknown argument: $1"
      usage ;;
  esac
done

# =====================
# Python path
# =====================
export PYTHONPATH="$PROJECT_ROOT"

# =====================
# ===== TRAIN
# =====================
echo "========== TRAIN =========="

TRAIN_OUTPUT=$(python3 "$PYTHON_SCRIPT" \
  --config "$CONFIG_PATH" \
  --training-data-path "$TRAINING_DATA_PATH" \
  --run-name "$RUN_NAME"
)

echo "$TRAIN_OUTPUT"

# =====================
# Extract RUN_ID (không đổi biến)
# =====================
RUN_ID=$(echo "$TRAIN_OUTPUT" | grep "RUN_ID=" | head -1 | cut -d '=' -f2)

if [[ -z "$RUN_ID" ]]; then
  echo "ERROR: Cannot extract RUN_ID"
  exit 1
fi

echo "RUN_ID: $RUN_ID"

# =====================
# ===== EVAL
# =====================
echo "========== EVAL =========="

echo "SCRIPT_DIR: $SCRIPT_DIR"
echo "PROJECT_ROOT: $PROJECT_ROOT"
echo "PYTHON_SCRIPT: $EVAL_PYTHON_SCRIPT"
echo "CONFIG_PATH: $CONFIG_PATH"
echo "EVAL_DATASET: $EVAL_DATASET"
echo "PREDICTION_FOLDER: $PREDICTION_FOLDER"
echo "RUN_ID: $RUN_ID"
echo "VALIDATE_THRESHOLDS: $VALIDATE_THRESHOLDS"

CMD=(
  python3 "$EVAL_PYTHON_SCRIPT"
  --config "$CONFIG_PATH"
  --run-id "96fc0f3ad63c453bbd4ae0bd9296379b"
  --eval-data-path "$EVAL_DATASET"
  --output-path-prediction "$PREDICTION_FOLDER"
)

if [[ "$VALIDATE_THRESHOLDS" == "true" ]]; then
  CMD+=(--validate-thresholds)
fi

"${CMD[@]}"

# =====================
# ===== REGISTER
# =====================
echo "========== REGISTER =========="

echo "PYTHON_SCRIPT: $REGISTER_PYTHON_SCRIPT"
echo "CONFIG_PATH: $CONFIG_PATH"
echo "RUN_ID: $RUN_ID"
echo "MODEL_NAME: $MODEL_NAME"
echo "DESCRIPTION: $DESCRIPTION"

echo "Registering model from run: $RUN_ID"

python3 "$REGISTER_PYTHON_SCRIPT" \
  --config "$CONFIG_PATH" \
  register \
  --run-id "$RUN_ID" \
  --model-name "$MODEL_NAME" \
  --description "$DESCRIPTION"

echo "✅ DONE PIPELINE - RUN_ID=$RUN_ID"