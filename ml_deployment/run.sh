#!/usr/bin/env bash

cd "$(dirname "$0")" || exit 1 # makes relative file paths work

PYTHON=".venv/bin/python" # selects the project environment

cleanup() {
    kill "$API_PID" "$UI_PID" 2>/dev/null || true
    wait "$API_PID" "$UI_PID" 2>/dev/null || true 
}

"$PYTHON" -m uvicorn api:app & # & starts a service in the background.
API_PID=$! # captures its process identifier

"$PYTHON" -m streamlit run ui.py &
UI_PID=$!

trap cleanup EXIT # arranges cleanup
trap 'exit 130' INT
trap 'exit 143' TERM

wait # keeps the launcher running

# Ctrl+C exits the launcher and stops both services