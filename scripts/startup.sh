#!/bin/sh
# Generates data and trains only if artifacts are absent.
set -e
cd "$(dirname "$0")/.."
[ -f data/sample/observations.csv ] || python scripts/generate_data.py
[ -f models/trained/bundle.joblib ] || python scripts/train_model.py
