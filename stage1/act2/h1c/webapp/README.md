# H1c web app

`build_payload.py` builds `payload.json` (the 60 forms of `../assignment.json`: 4 pairs each, side order and the four questions,
plus two attention checks). `app.py` (standard library only) serves it: each new participant gets the lowest-numbered free form,
answers are appended to `<data_dir>/responses.jsonl` (default `data/`, git-ignored; it holds participant ids) and the participant is
redirected to the Prolific completion page. `run_app.sh` restarts the app if it exits.

    python3 app.py --completion_code <code> --max_forms 60 --admin_key <secret> --data_dir <dir>

Participant ids starting with `PREVIEW` never use up a form and are dropped by the analysis
(`python3 stage1/act2/h1c/analyze_h1c.py --app_data <dir>/responses.jsonl --out <json>`).
