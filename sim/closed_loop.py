import json
import sys
from pathlib import Path

from preferences.cache import CachedProvider
from sim.example import METHODS, save_results
from sim.learning import Learner
from sim.providers import open_provider
from sim.recovery import evaluate
from sim.run_files import start_run, write_json
from sim.session import role_config, run_session


def run_method(config, name, folder):
    settings = config["methods"][name]
    robot = role_config(config, "robot")
    participant = role_config(config, "participant")

    with (
        open_provider(robot) as robot_provider,
        open_provider(participant) as participant_provider,
        open_provider(config) as provider,
    ):
        method = METHODS[name](provider, config["system_prompt"], **settings)
        learner = Learner(method, limit_to_rated_action=config.get("limit_to_rated_action", False))
        if isinstance(provider, CachedProvider):
            provider.stages = {text: stage for stage, text in settings["prompts"].items()}

        conversation, targets = run_session(
            config, robot_provider, participant_provider, learner=learner
        )

        write_json(folder / "events.json", conversation.events)
        if config.get("actor_format") == "reference" or "interaction_log" in settings["prompts"]:
            write_json(folder / "public_log.json", conversation.public_log)
        write_json(folder / "robot_actions.json", conversation.robot_actions)
        write_json(folder / "targets.json", targets)
        result = {"snapshots": learner.snapshots, "decisions": learner.decisions}
        save_results(config, {name: result}, folder)

        write_json(folder / "robot_requests.json", getattr(robot_provider, "requests", []))
        write_json(folder / "participant_requests.json", getattr(participant_provider, "requests", []))
        write_json(folder / "methods" / name / "requests.json", getattr(provider, "requests", []))

    print(name, "| feedback", len(learner.snapshots), "| saved", len(learner.preferences))
    for pref in learner.preferences:
        print(pref.key, "=", pref.value)

    return run_recovery(config, folder, targets)


def run_recovery(config, folder, targets):
    if "judge" not in config:
        return {}

    judge_config = role_config(config, "judge")
    with open_provider(judge_config) as judge:
        scores = evaluate(
            folder, targets, judge, judge_config["system_prompt"],
            matrix=judge_config.get("matrix"),
        )
        write_json(folder / "recovery.json", {"targets": targets, "methods": scores})
        write_json(folder / "judge_requests.json", judge.requests)
    return scores


def main(source):
    raw = source.read_bytes()
    config = json.loads(raw)
    root = start_run(source, raw)
    print("Run directory:", root, flush=True)

    is_one_method = len(config["methods"]) == 1
    for name, settings in config["methods"].items():
        if is_one_method:
            run_method(config, name, root)
        else:
            folder = root / name
            folder.mkdir()
            single = config.copy()
            single["methods"] = {name: settings}
            write_json(folder / "config.json", single)
            run_method(single, name, folder)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
