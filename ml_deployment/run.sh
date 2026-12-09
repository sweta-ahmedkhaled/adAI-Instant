
#!/usr/bin/env bash

cd "$(dirname "$0")" || exit 1

PYTHON=".venv/bin/python"

# Start FastAPI in the background; save output to api.log
nohup "$PYTHON" -m uvicorn api:app > api.log 2>&1 &

# Start Streamlit in the background; save output to ui.log
nohup "$PYTHON" -m streamlit run ui.py > ui.log 2>&1 &

echo "FastAPI and Streamlit started in the background."


# # View logs
# tail -f api.log
# tail -f ui.log
# # Find running processes
# ps aux | grep -E 'uvicorn|streamlit'
# # Stop both services
# pkill -f 'uvicorn api:app'
# pkill -f 'streamlit run ui.py'


