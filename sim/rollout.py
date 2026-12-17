import argparse
import json
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from preferences.models import Preference
from sim.providers import open_provider
from sim.run_files import start_run, write_json
from sim.scenario import select_targets
from sim.session import role_config, run_session


def load_preferences(replay_dir, method):
    if (replay_dir / method / "methods").is_dir():
        replay_dir = replay_dir / method
    path = replay_dir / "methods" / method / "snapshots.json"
    snapshots = json.loads(path.read_text(encoding="utf-8"))
    if not snapshots:
        return ()

    final = snapshots[-1]
    return tuple(Preference(**item) for item in final["preferences"])


def run_seed(config, replay_dir, run_dir):
    targets = select_targets(config)
    write_json(run_dir / "targets.json", targets)

    conditions = {"empty": ()}
    if "methods" in config:
        for method in config["methods"]:
            conditions[method] = load_preferences(replay_dir, method)
    else:
        conditions["learned"] = load_preferences(replay_dir, config["method"])

    oracle = []
    for key, value in targets.items():
        oracle.append(Preference(key, value, "ground truth control"))
    conditions["oracle"] = tuple(oracle)

    robot = role_config(config, "robot")
    participant = role_config(config, "participant")

    with (
        open_provider(robot) as robot_provider,
        open_provider(participant) as participant_provider,
    ):
        for name, preferences in conditions.items():
            folder = run_dir / name
            folder.mkdir()
            write_json(folder / "preferences.json", preferences)
            print(name, "| preferences", len(preferences), flush=True)

            conversation, _ = run_session(
                config, robot_provider, participant_provider, accepted=preferences
            )
            write_json(folder / "events.json", conversation.events)
            write_json(folder / "robot_actions.json", conversation.robot_actions)
            print("Rounds", conversation.round_index, "| seconds", conversation.elapsed)

        write_json(run_dir / "robot_requests.json", getattr(robot_provider, "requests", []))
        write_json(run_dir / "participant_requests.json", getattr(participant_provider, "requests", []))


def main(source, cache_only=False):
    config = json.loads(source.read_text())
    if cache_only:
        config["cache_only"] = True
    run_dir = start_run(source, json.dumps(config, ensure_ascii=False, indent=2).encode())
    print("Run directory:", run_dir, flush=True)

    if "seeds" not in config:
        run_seed(config, source.parent / config["replay_dir"], run_dir)
        return

    def run_one(seed):
        folder = run_dir / f"seed_{seed}"
        folder.mkdir()
        sample = config.copy()
        del sample["seeds"]
        sample.pop("workers", None)
        sample["seed"] = seed
        sample["sample_id"] = f"{config.get('sample_id', 1)}:seed:{seed}"

        if "training_run" in sample:
            replay_dir = source.parent / sample.pop("training_run") / f"seed_{seed}" / "training"
            training = json.loads((replay_dir / "config.json").read_text())
            sample["scenario"] = training["scenario"]
            sample["turn_choices"] = training["turn_choices"]
            first_method = sample["methods"][0]
            targets = json.loads((replay_dir / first_method / "targets.json").read_text())
            sample["target_pool"] = targets
            sample["target_ids"] = list(targets)
        else:
            replay_dir = source.parent / config["replay_dir"]

        sample["replay_dir"] = os.path.relpath(replay_dir, folder)
        write_json(folder / "config.json", sample)
        run_seed(sample, replay_dir, folder)
        print(f"Seed {seed} complete", flush=True)

    with ThreadPoolExecutor(max_workers=config.get("workers", 1)) as pool:
        list(pool.map(run_one, config["seeds"]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("config", type=Path)
    parser.add_argument("--cache-only", action="store_true")
    args = parser.parse_args()
    main(args.config, args.cache_only)
