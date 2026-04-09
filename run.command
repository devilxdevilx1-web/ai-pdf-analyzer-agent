#!/bin/bash
cd "$(dirname "$0")"

echo "Starting AI PDF Analyzer..."
source venv/bin/activate
python run_app.py