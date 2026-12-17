#!/usr/bin/env bash
# Push the Kaggle training kernel and monitor it until it finishes.
# Prerequisites (one-time, done by the account owner):
#   1. pip install kaggle
#   2. Put kaggle.json at ~/.kaggle/kaggle.json (from kaggle.com/settings
#      -> "Create New Token"), then: chmod 600 ~/.kaggle/kaggle.json
#   3. Replace YOUR_KAGGLE_USERNAME in kaggle/kernel-metadata.json.
set -euo pipefail

cd "$(dirname "$0")/.."
pip install -q kaggle six || true

KERNEL=$(python3 -c "import json;print(json.load(open('kaggle/kernel-metadata.json'))['id'])")
echo "Pushing kernel $KERNEL ..."
kaggle kernels push -p kaggle

echo "Monitoring (polling every 60s). Full logs: https://www.kaggle.com/code/$KERNEL"
while true; do
  STATUS=$(kaggle kernels status "$KERNEL")
  echo "$(date '+%H:%M:%S') $STATUS"
  case "$STATUS" in
    *COMPLETE*) break ;;
    *ERROR*|*FAILED*|*CANCELLED*) echo "Kernel ended without completing."; break ;;
  esac
  sleep 60
done

mkdir -p kaggle_output
kaggle kernels output "$KERNEL" -p kaggle_output || true
echo "--- downloaded outputs ---"
ls -lh kaggle_output || true
