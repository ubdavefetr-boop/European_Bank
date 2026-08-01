#!/bin/bash
set -euo pipefail

cd /workspaces/European_Bank

while true; do
  if curl -sf http://127.0.0.1:8502 >/dev/null 2>&1; then
    sleep 10
    continue
  fi

  echo "$(date): starting Streamlit app" >> /workspaces/European_Bank/streamlit.log
  /home/codespace/.python/current/bin/streamlit run app.py --server.headless true --server.port 8502 >> /workspaces/European_Bank/streamlit.log 2>&1
  sleep 5
done
