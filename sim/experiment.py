import json
import sys
from pathlib import Path

from sim.behavior import evaluate, show_scores
from sim.closed_loop import run_method, run_recovery
from sim.example import run_sample
from sim.providers import open_provider
from sim.rollout import run_seed
from sim.run_files import load_events, load_public_log, start_run, write_json
from sim.scenario import select_targets
from sim.summary import write_summary


def training_settings(config, seed):
    training = config["training"].copy()
    training["cache_only"] = config.get("cache_only", training.get("cache_only", False))
    if seed is not None:
        training["seed"] = seed
        training["sample_id"] = f"{training.get('sample_id', 1)}:seed:{seed}"
    if "assignments" in config:
        assignment = config["assignments"][str(training["seed"])]
        training["target_ids"] = assignment["target_ids"]
        if training.get("actor_format") == "reference":
            names = assignment["names"]
            training["scenario"] = training["scenario"].copy()
            training["scenario"]["participants"] = [names["A"], names["B"]]
            training["turn_choices"] = [names[slot] for slot in assignment["turn_choices"]]
    return training


def train(training, folder, events, public_log=None):
    folder.mkdir()
    write_json(folder / "config.json", training)

    if events is not None:
        write_json(folder / "events.json", events)
        run_sample(training, events, folder, public_log=public_log)
        if "judge" not in training:
            return {}
        return run_recovery(training, folder, select_targets(training))

    recovery = {}
    for name, settings in training["methods"].items():
        method_dir = folder / name
        method_dir.mkdir()
        single = training.copy()
        single["methods"] = {name: settings}
        write_json(method_dir / "config.json", single)
        recovery.update(run_method(single, name, method_dir))
    return recovery


def run_trial(config, folder, seed=None, events=None, public_log=None):
    training = training_settings(config, seed)
    rollout = config["rollout"].copy()
    behavior = config["behavior"].copy()

    for stage in (rollout, behavior):
        stage["cache_only"] = training["cache_only"]

    if seed is not None:
        rollout["seed"] = seed
        rollout["sample_id"] = f"{rollout['sample_id']}:seed:{seed}"

    train_dir = folder / "training"
    recovery = train(training, train_dir, events, public_log)

    rollout_dir = folder / "rollout"
    rollout_dir.mkdir()
    rollout["replay_dir"] = "../training"
    rollout["methods"] = list(training["methods"])
    rollout["target_pool"] = select_targets(training)
    rollout["target_ids"] = list(rollout["target_pool"])
    write_json(rollout_dir / "config.json", rollout)
    run_seed(rollout, train_dir, rollout_dir)

    score_dir = folder / "behavior"
    score_dir.mkdir()
    behavior["rollout_dir"] = "../rollout"
    write_json(score_dir / "config.json", behavior)
    with open_provider(behavior) as judge:
        results = evaluate(behavior, rollout_dir, judge)
        write_json(score_dir / "judgments.json", results)
        write_json(score_dir / "requests.json", judge.requests)
    show_scores(results)

    return {"recovery": recovery, "behavior": results}


def main(source):
    raw = source.read_bytes()
    config = json.loads(raw)
    events = None
    public_log = None
    if "dataset" in config["training"]:
        dataset = source.parent / config["training"]["dataset"]
        events = load_events(dataset)
        public_log = load_public_log(dataset, config["training"])
        config["training"]["dataset"] = "events.json"
        raw = json.dumps(config, ensure_ascii=False, indent=2).encode()

    root = start_run(source, raw)
    if events is not None:
        write_json(root / "events.json", events)
        if public_log is not None:
            write_json(root / "public_log.json", public_log)
    print("Run directory:", root, flush=True)

    for seed in config.get("seeds", [None]):
        folder = root
        if seed is not None:
            print("Seed", seed, flush=True)
            folder = root / f"seed_{seed}"
            folder.mkdir()

        result = run_trial(config, folder, seed, events, public_log)
        write_json(folder / "results.json", result)

    write_summary(root)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
