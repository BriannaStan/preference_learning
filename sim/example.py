import json
import sys
from pathlib import Path

from preferences.cache import CachedProvider
from preferences.models import Feedback
from preferences.seqtest import SeqTest
from preferences.zeroshot import ZeroShot
from preferences.one_call import OneCall
from preferences.three_calls import ThreeCalls

from sim.learning import Learner
from sim.providers import open_provider
from sim.run_files import load_events, load_public_log, save_run, write_json

METHODS = {
    "zeroshot": ZeroShot,
    "one_call": OneCall,
    "three_calls": ThreeCalls,
    "seqtest": SeqTest,
}


def run(config, events, run_dir=None, *, public_log=None):
    with open_provider(config) as provider:
        return replay(config, events, provider, run_dir, public_log=public_log)


def record_requests(provider, feedback_id, requests, folder):
    if not isinstance(provider, CachedProvider):
        return

    for request in provider.requests:
        if request["cache_hit"] or "duration_ms" in request:
            request["feedback_event_id"] = feedback_id
            requests.append(request)
    provider.requests.clear()

    if folder is not None and requests:
        folder.mkdir(parents=True, exist_ok=True)
        temp = folder / "requests.tmp"
        temp.write_text(json.dumps(requests, indent=2, ensure_ascii=False), encoding="utf-8")
        temp.replace(folder / "requests.json")


def replay(config, events, provider, run_dir=None, *, public_log=None):
    results = {}
    for name, settings in config["methods"].items():
        method = METHODS[name](provider, config["system_prompt"], **settings)

        learner = Learner(method, limit_to_rated_action=config.get("limit_to_rated_action", False))
        requests = []
        folder = run_dir / "methods" / name if run_dir is not None else None
        if isinstance(provider, CachedProvider):
            provider.stages = {text: stage for stage, text in settings["prompts"].items()}

        for end, event in enumerate(events, start=1):
            if not isinstance(event, Feedback):
                continue

            try:
                changes = learner.update(events[:end], public_log=public_log)
            finally:
                record_requests(provider, event.id, requests, folder)

            print(name, event.id, "changes:", len(changes), "accepted:", list(learner.accepted), flush=True)

        results[name] = {
            "snapshots": learner.snapshots,
            "decisions": learner.decisions,
            "requests": requests,
        }
    return results

def run_sample(config, events, run_dir, *, public_log=None):
    if public_log is not None:
        write_json(run_dir / "public_log.json", public_log)
    results = run(config, events, run_dir, public_log=public_log)
    save_results(config, results, run_dir)


def save_results(config, results, run_dir):
    for name, result in results.items():

        folder = run_dir / "methods" / name
        folder.mkdir(parents=True, exist_ok=True)

        settings = config["methods"][name]

        method_config = {
            "provider": config["provider"],
            "model": config["model"],
            "system_prompt": config["system_prompt"],
            "methods": {
                name: settings,
            },
        }

        if name == "seqtest" and "forecast_provider" in config:
            method_config["forecast_provider"] = config["forecast_provider"]
            method_config["sample_id"] = config.get("sample_id", 1)

        if "limit_to_rated_action" in config:
            method_config["limit_to_rated_action"] = config["limit_to_rated_action"]

        if config["provider"] == "openai":
            method_config["base_url"] = config["base_url"]
            method_config["api_key_env"] = config["api_key_env"]
        write_json(folder / "method_config.json", method_config)
        write_json(folder / "snapshots.json", result["snapshots"])
        if result["decisions"]:
            write_json(folder / "decisions.json", result["decisions"])


if __name__ == "__main__":
    source = Path(sys.argv[1])
    raw = source.read_bytes()
    config = json.loads(raw)

    repetitions = config.get("repetitions", 1)

    dataset = source.parent / config["dataset"]
    events = load_events(dataset)
    public_log = load_public_log(dataset, config)
    run_dir = save_run(source, raw, events)
    print("Run directory:", run_dir)

    if repetitions == 1:
        run_sample(config, events, run_dir, public_log=public_log)
    else:
        first = config.get("sample_id", 1)

        for sample_id in range(first, first + repetitions):
            print("Sample", sample_id)
            sample_dir = run_dir / f"sample_{sample_id}"
            sample_dir.mkdir()

            sample_config = config.copy()
            sample_config["sample_id"] = sample_id
            sample_config["repetitions"] = 1
            sample_config["dataset"] = "events.json"

            write_json(sample_dir / "config.json", sample_config)
            write_json(sample_dir / "events.json", events)
            run_sample(sample_config, events, sample_dir, public_log=public_log)
