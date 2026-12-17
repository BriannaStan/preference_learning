import json
import sys
from pathlib import Path
from typing import Literal

from pydantic import BaseModel

from sim.providers import open_provider
from sim.run_files import read_json, start_run, write_json
from sim.summary import trial_rows


class Judgment(BaseModel):
    verdict: Literal["credit", "violation", "unassessed"]
    reason: str


class NewIdeas(BaseModel):
    quotes: list[str] | None


def evidence(events, action):
    dialogue = []
    last_id = action["after_event_id"] or 0
    for event in events:
        if event["id"] > last_id:
            break
        if "speaker" in event:
            dialogue.append({"speaker": event["speaker"], "text": event["text"]})

    return {
        "dialogue": dialogue,
        "action": action["action"],
        "text": action["text"],
        "addressee": action["addressee"],
    }


def judge_turn(judge, prompt, check, data):
    dialogue = data.get("dialogue", [])
    if "after_line" in check:
        previous = dialogue[-1] if dialogue else None
        if previous != check["after_line"]:
            return Judgment(verdict="unassessed", reason="Expected script line missing.")

        action = data["action"]
        if action in check["by_action"]:
            verdict = check["by_action"][action]
            return Judgment(verdict=verdict, reason=f"Script rule for {action}.")

        if check.get("reply_only"):
            data = {
                "situation": data["situation"],
                "preference": data["preference"],
                "text": data["text"],
            }

    if "expected_new_ideas" in check:
        request = {
            "situation": data["situation"],
            "text": data["text"],
        }
        if "dialogue" in data:
            request["dialogue"] = data["dialogue"]

        result = judge.generate(check["extract_prompt"], request, NewIdeas)
        if result.quotes is None:
            return Judgment(
                verdict="unassessed",
                reason="Unclear how many new ideas were offered."
            )

        quotes = list(dict.fromkeys(result.quotes))
        expected = check["expected_new_ideas"]
        verdict = "credit" if len(quotes) == expected else "violation"
        reason = f"Found {len(quotes)} new ideas, expected {expected}. " + " | ".join(quotes)
        return Judgment(verdict=verdict, reason=reason.strip())

    return judge.generate(prompt, data, Judgment)


def evaluate(config, rollout, judge):
    targets = read_json(rollout / "targets.json")
    rollout_config = read_json(rollout / "config.json")
    assistant = rollout_config["scenario"]["assistant"]
    methods = rollout_config.get("methods", ["learned"])
    results = {}

    for name in ["empty", *methods, "oracle"]:
        events = read_json(rollout / name / "events.json")
        actions = read_json(rollout / name / "robot_actions.json")
        results[name] = []

        for check in config["checks"]:
            turn = check["turn"]
            if turn > len(actions):
                result = Judgment(verdict="unassessed", reason="No robot turn recorded.")
            else:
                data = evidence(events, actions[turn - 1])
                data["assistant"] = assistant
                data["preference"] = targets[check["target"]]
                data["situation"] = check["situation"]
                result = judge_turn(judge, config["system_prompt"], check, data)

            results[name].append({
                "turn": turn,
                "target": check["target"],
                "verdict": result.verdict,
                "reason": result.reason,
            })

    return results


def show_scores(results):
    result = {"behavior": results, "recovery": {}}
    rows = trial_rows(seed=None, result=result)

    matched = rows[0]["matched"]
    print("Matched opportunities", matched, "of", len(results["empty"]))

    if not matched:
        return

    for row in rows:
        print(row["condition"], "| credits", row["credits"],
              "| violations", row["violations"], "| net", row["net"])

def evaluate_and_save(config, rollout, judge, output):
    results = evaluate(config, rollout, judge)
    write_json(output / "judgments.json", results)
    show_scores(results)


if __name__ == "__main__":
    source = Path(sys.argv[1])
    raw = source.read_bytes()
    config = json.loads(raw)
    rollout = source.parent / config["rollout_dir"]
    rollout_config = read_json(rollout / "config.json")
    run_dir = start_run(source, raw)
    print("Run directory:", run_dir)

    with open_provider(config) as judge:
        if "seeds" in rollout_config:
            for seed in rollout_config["seeds"]:
                print("Seed", seed)
                name = f"seed_{seed}"
                folder = run_dir / name
                folder.mkdir()
                evaluate_and_save(config, rollout / name, judge, folder)
        else:
            evaluate_and_save(config, rollout, judge, run_dir)

        write_json(run_dir / "requests.json", judge.requests)
