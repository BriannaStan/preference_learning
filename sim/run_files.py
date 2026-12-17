import json
from dataclasses import asdict
from datetime import datetime
from pathlib import Path
from uuid import uuid4

from preferences.models import Feedback, Speech
from sim.conversation import SimulatedFeedback


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path, data):
    with path.open("x", encoding="utf-8") as file:
        json.dump(data, file, indent=2, ensure_ascii=False, default=asdict)


def start_run(source, raw):
    timestamp = datetime.now().strftime("%Y.%m.%d.%H.%M.%S.%f")[:-3]
    run_dir = Path("runs") / f"{source.stem}_{timestamp}_{uuid4().hex[:8]}"
    run_dir.mkdir(parents=True)

    (run_dir / "config.json").write_bytes(raw)
    return run_dir


def save_run(source, raw, events):
    run_dir = start_run(source, raw)
    write_json(run_dir / "events.json", events)
    return run_dir


def load_events(path):
    events = []

    for item in json.loads(path.read_text()):
        if "assistant_action" in item:
            events.append(SimulatedFeedback(**item))
        elif "positive" in item:
            events.append(Feedback(**item))
        else:
            events.append(Speech(**item))

    return events


def load_public_log(dataset_path, config):
    for settings in config["methods"].values():
        if "interaction_log" in settings["prompts"]:
            return json.loads(dataset_path.with_name("public_log.json").read_text())
