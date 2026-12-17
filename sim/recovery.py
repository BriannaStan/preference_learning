import json
import sys
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, RootModel

from sim.providers import open_provider
from sim.run_files import start_run, write_json


class Match(BaseModel):
    learned_key: str
    target_key: str


class Assessment(BaseModel):
    matches: list[Match]
    reason: str


class Recovery(RootModel[dict[str, Literal["YES", "NO"]]]):
    pass


def judge_preference(judge, prompt, matrix, preference, targets):
    ordered = dict(sorted(targets.items()))
    text = matrix["template"].format(
        accepted_preference=json.dumps(preference, ensure_ascii=False),
        ground_truth=json.dumps(ordered, ensure_ascii=False, indent=2),
    )
    data = {
        "user_prompt": text,
        "options": {"temperature": matrix["temperature"]},
        "response_schema": {
            "type": "object",
            "properties": {key: matrix["response_schema"] for key in ordered},
            "required": list(ordered),
            "additionalProperties": False,
        },
    }
    row = judge.generate(prompt, data, Recovery).root
    return row


def assign_matches(verdicts, targets):
    from scipy.optimize import linear_sum_assignment

    keys = list(verdicts)
    target_ids = sorted(targets)
    scores = [[row[target] == "YES" for target in target_ids] for row in verdicts.values()]
    rows, columns = linear_sum_assignment(scores, maximize=True)
    matches = []
    for i, j in zip(rows, columns):
        if scores[i][j]:
            matches.append(Match(learned_key=keys[i], target_key=target_ids[j]))
    return matches


def ratio(a, b):
    if b == 0:
        return None
    return a / b


def score(learned, targets, judge, prompt, *, matrix=None):
    verdicts = {}
    if not learned or not targets:
        assessment = Assessment(matches=[], reason="One or both lists are empty.")
    elif matrix:
        for key, preference in learned.items():
            verdicts[key] = judge_preference(judge, prompt, matrix, preference, targets)
        assessment = Assessment(
            matches=assign_matches(verdicts, targets),
            reason="Maximum one-to-one assignment of YES verdicts.",
        )
    else:
        data = {"learned": learned, "targets": targets}
        assessment = judge.generate(prompt, data, Assessment)

    recovered = len(assessment.matches)
    saved = len(learned)
    total = len(targets)
    result = {
        "saved": saved,
        "recovered": recovered,
        "target_count": total,
        "precision": ratio(recovered, saved),
        "recall": ratio(recovered, total),
        "f1": ratio(2 * recovered, saved + total),
        "learned": learned,
        "matches": assessment.model_dump()["matches"],
        "reason": assessment.reason,
    }
    if matrix:
        result["verdicts"] = verdicts
    return result


def evaluate(replay, targets, judge, prompt, *, matrix=None):
    config = json.loads((replay / "config.json").read_text())
    results = {}

    for name in config["methods"]:
        path = replay / "methods" / name / "snapshots.json"
        snapshots = json.loads(path.read_text())

        learned = {}
        if snapshots:
            for pref in snapshots[-1]["preferences"]:
                learned[pref["key"]] = pref["value"]

        result = score(learned, targets, judge, prompt, matrix=matrix)
        results[name] = result
        print(name, "| saved", result["saved"], "| recovered", result["recovered"], "of", len(targets),
              "| precision", result["precision"], "| recall", result["recall"], "| F1", result["f1"])

    return results


if __name__ == "__main__":
    source = Path(sys.argv[1])
    raw = source.read_bytes()
    config = json.loads(raw)
    replay = source.parent / config["replay_dir"]
    targets = json.loads((source.parent / config["targets_file"]).read_text())
    run_dir = start_run(source, raw)
    print("Run directory:", run_dir)

    with open_provider(config) as judge:
        results = evaluate(replay, targets, judge, config["system_prompt"], matrix=config.get("matrix"))
        write_json(run_dir / "recovery.json", {"targets": targets, "methods": results})
        write_json(run_dir / "requests.json", judge.requests)
