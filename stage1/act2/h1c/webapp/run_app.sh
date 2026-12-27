#!/bin/bash
# Keeps the H1c app running (restarts it if it exits). H1C_DATA: data directory (holds admin_key.txt); COMPLETION_CODE: the Prolific code.
cd "$(dirname "$0")"
D=${H1C_DATA:?set H1C_DATA}
while true; do
  python3 app.py --completion_code "${COMPLETION_CODE:?set COMPLETION_CODE}" --max_forms 60 --hold_minutes 15 --admin_key "$(cat "$D/admin_key.txt")" --port 8765 --data_dir "$D" >> "$D/app.log" 2>&1
  echo "app exited $(date -u), restarting" >> "$D/app.log"; sleep 3
done
