import json
from datetime import datetime
from pathlib import Path

import pandas as pd

RESULTS_DIR = Path("results")


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")


def save_run(name, config, outputs, scores=None):
    """Save one experiment into its own timestamped folder."""
    run_dir = RESULTS_DIR / f"{datetime.now():%Y%m%d_%H%M%S}_{name}"
    run_dir.mkdir(parents=True)

    write_json(run_dir / "config.json", config)
    pd.DataFrame(outputs).to_json(
        run_dir / "outputs.jsonl", orient="records", lines=True, force_ascii=False
    )
    if scores is not None:
        write_json(run_dir / "scores.json", scores)

    return run_dir


def load_summary():
    """Collect the config and scores of all runs into one table."""
    rows = []
    for run_dir in sorted(RESULTS_DIR.glob("*")):
        if not run_dir.is_dir():
            continue
        row = {"run": run_dir.name}
        for filename in ["config.json", "scores.json"]:
            path = run_dir / filename
            if path.exists():
                row.update(json.loads(path.read_text(encoding="utf-8")))
        rows.append(row)
    return pd.DataFrame(rows)