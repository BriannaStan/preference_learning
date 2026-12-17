import argparse
import json
import os
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from statistics import mean, stdev

from pydantic import RootModel

from sim.behavior import read_json
from sim.providers import open_provider
from sim.run_files import start_run, write_json
from sim.summary import write_csv


class Ratings(RootModel[dict[str, str]]):
    pass


def judge_speech(judge, config, evidence):
    choices = {}
    for target in evidence["preferences"]:
        rule = config.get("timing", {}).get(target)
        labels = ["credit", "violation", "neutral"]
        if rule:
            labels = [rule["event"], "neutral"]
        choices[target] = {"type": "string", "enum": labels}

    request = {
        "user_prompt": json.dumps(evidence, ensure_ascii=False),
        "options": config.get("generation_options", {}),
        "response_schema": {
            "type": "object", "properties": choices,
            "required": list(choices), "additionalProperties": False,
        },
    }
    labels = judge.generate(config["system_prompt"], request, Ratings).root
    return labels


def evaluate_dialogue(judge, config, scenario, targets, actions, events):
    history, results = [], []
    last_event = 0
    stage = scenario["stages"][0]
    stage_start = 0
    last_speech = events[-1]["timestamp"] if events else 0
    duration = max(actions[-1]["timestamp"], last_speech) + scenario["seconds_per_utterance"]
    timing = {k: v for k, v in config.get("timing", {}).items() if k in targets}
    last_signal = {}
    for turn, action in enumerate(actions, 1):
        now = action["timestamp"]
        end = action["after_event_id"] or 0
        for event in events[last_event:end]:
            if "speaker" in event and event["speaker"] != scenario["assistant"]:
                history.append(f"{event['timestamp']}s {event['speaker']}: {event['text']}")
        last_event = end
        labels = dict.fromkeys(targets, "neutral")
        if action["action"] == "speech":
            labels = judge_speech(judge, config, {
                "assistant": scenario["assistant"], "participants": scenario["participants"],
                "goal": scenario["goal"], "preferences": targets,
                "history": history, "previous_stage": stage,
                "seconds_in_previous_stage": now - stage_start, "current_action": action,
            })

        verdicts = labels.copy()
        for target, rule in timing.items():
            seconds = rule["seconds"]
            previous = last_signal.get(target)
            verdicts[target] = "neutral"
            if action["action"] == "silence":
                continue
            if rule["event"] == "speech":
                window = now // seconds
                if window < duration // seconds and window != previous:
                    verdicts[target] = "credit"
                last_signal[target] = window
            elif labels[target] == "neutral":
                continue
            elif rule["event"] == "unprompted":
                if previous is not None and now - previous < seconds:
                    verdicts[target] = "violation"
                last_signal[target] = now
            elif rule["event"] == "advance":
                if now - stage_start >= seconds and previous != stage_start:
                    verdicts[target] = "credit"
                    last_signal[target] = stage_start
            else:
                raise ValueError(f"Unknown timing event for {target}")

        results.append({"turn": turn, **action, "observations": labels, "judgments": verdicts})
        if action["stage"] != stage:
            stage, stage_start = action["stage"], now
        text = action["text"] or "(silent)"
        history.append(f"{now}s {stage} {scenario['assistant']} to {action['addressee']}: {text}")
    return results


def paired_dialogues(runs, seed):
    first = runs[0] / f"seed_{seed}"
    settings = read_json(first / "config.json")
    targets = read_json(first / "targets.json")
    folders = {"empty": first / "empty"}
    for run in runs:
        folder = run / f"seed_{seed}"
        other = read_json(folder / "config.json")
        for method in other["methods"]:
            folders[method] = folder / method
    folders["oracle"] = first / "oracle"
    return settings["scenario"], targets, folders


def evaluate_seed(config, seed, inputs, output):
    scenario, targets, folders = inputs
    output.mkdir()
    write_json(output / "targets.json", targets)
    rows = []
    with open_provider(config) as judge:
        try:
            for name, folder in folders.items():
                actions = read_json(folder / "robot_actions.json")
                events = read_json(folder / "events.json")
                results = evaluate_dialogue(judge, config, scenario, targets, actions, events)
                write_json(output / f"{name}.json", results)
                counts = Counter(v for r in results for v in r["judgments"].values())
                rows.append({
                    "seed": seed, "condition": name, "decisions": len(actions),
                    "spoken": sum(a["action"] == "speech" for a in actions),
                    "credits": counts["credit"], "violations": counts["violation"],
                    "neutral": counts["neutral"], "net": counts["credit"] - counts["violation"],
                })
        finally:
            write_json(output / "requests.json", judge.requests)
    print(f"Seed {seed} complete", flush=True)
    return rows


def main(source, cache_only=False):
    config = read_json(source)
    runs = [(source.parent / path).resolve() for path in config["rollout_dirs"]]
    seeds = read_json(runs[0] / "config.json")["seeds"]
    inputs = {seed: paired_dialogues(runs, seed) for seed in seeds}
    if cache_only:
        config["cache_only"] = True
    root = start_run(source, source.read_bytes())
    config["rollout_dirs"] = [os.path.relpath(run, root) for run in runs]
    (root / "config.json").write_text(json.dumps(config, indent=2, ensure_ascii=False))
    print("Run directory:", root, flush=True)

    def run_one(seed):
        return evaluate_seed(config, seed, inputs[seed], root / f"seed_{seed}")

    trials = []
    with ThreadPoolExecutor(max_workers=config.get("workers", 1)) as pool:
        for rows in pool.map(run_one, seeds):
            trials.extend(rows)
    write_csv(root / "trials.csv", trials)
    summary = []
    for name in dict.fromkeys(r["condition"] for r in trials):
        group = [r for r in trials if r["condition"] == name]
        row = {"condition": name, "dialogues": len(group),
               "silent_dialogues": sum(r["spoken"] == 0 for r in group)}
        for key in ("decisions", "spoken", "neutral"):
            row[key] = sum(r[key] for r in group)
        for key in ("credits", "violations", "net"):
            values = [r[key] for r in group]
            row[key] = sum(values)
            row[key + "_mean"] = round(mean(values), 3)
            row[key + "_sd"] = round(stdev(values), 3) if len(values) > 1 else None
        summary.append(row)
    write_csv(root / "summary.csv", summary)
    print("Summary:", root / "summary.csv")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    parser.add_argument("--cache-only", action="store_true")
    args = parser.parse_args()
    main(args.config, args.cache_only)
