import json
import sys
from pathlib import Path
from sim.run_files import read_json
from sim.summary import matched_checks, trial_rows


def by_feedback(path):
    rows = {}
    if path.exists():
        for row in read_json(path):
            rows[row["feedback_event_id"]] = row
    return rows


def describe(label, folder, config):
    endpoint = config.get("base_url", config["provider"])
    print(f"{label}  {config['model']}  |  {endpoint}  |  sample {config.get('sample_id', 1)}")
    print(f"   {folder.name}  |  {config['dataset']}")


def show_requests(label, folder):
    path = folder / "requests.json"
    if not path.exists():
        print(f"  {label}  No request log")
        return

    requests = read_json(path)
    hits = 0
    stages = {}
    for request in requests:
        if request["cache_hit"]:
            hits += 1
        else:
            stages.setdefault(request["stage"], []).append(request)

    print(f"  {label}  API calls {len(requests) - hits}  |  cache hits {hits}")
    for stage, calls in stages.items():
        seconds = sum(call["duration_ms"] for call in calls) / 1000
        totals = []
        for call in calls:
            usage = call.get("usage", {})
            totals.append(usage.get("total_tokens", usage.get("total_token_count")))

        tokens = "unavailable" if None in totals else sum(totals)
        print(f"     {stage}  |  calls {len(calls)}  |  {seconds:.2f}s total"
              f"  |  {seconds / len(calls):.2f}s average  |  tokens {tokens}")


def show_settings(a, b):
    if a == b:
        print("  Method settings and prompts match.")
        return

    for stage in a["prompts"] | b["prompts"]:
        if a["prompts"].get(stage) != b["prompts"].get(stage):
            print(f"  Prompt differs for {stage}.")

    for key in a.keys() | b.keys():
        if key != "prompts" and a.get(key) != b.get(key):
            print(f"  {key} differs  |  A = {a.get(key)}  |  B = {b.get(key)}")


def show_result(label, snapshot, decision):
    if snapshot is None:
        print(f"  {label}  Missing snapshot")
        return

    accepted = snapshot["preferences"]
    action = "decision unrecorded"
    pending = []
    if decision is not None:
        saved = decision["saved_preferences"]
        action = "abstained"
        if saved:
            action = "saved " + ", ".join(p["key"] for p in saved)

        pending = decision.get("unresolved_hypotheses", [])
        action += f"  |  {len(pending)} pending"

    print(f"  {label}  {len(accepted)} accepted  |  {action}")
    for pref in accepted:
        print(f"     accepted  {pref['key']} = {pref['value']}")
    for pref in pending:
        print(f"     pending   {pref['key']} = {pref['value']}")

def compare_trial(left, right, seed):
    a = read_json(left / "results.json")
    b = read_json(right / "results.json")

    common = matched_checks(a) & matched_checks(b)

    print("Seed", seed, "| matched", len(common), "of", len(a["behavior"]["empty"]))

    scores = {}

    for label, result in [("A", a), ("B", b)]:
        for row in trial_rows(seed, result, common):
            name = row["condition"]
            scores.setdefault(name, {})[label] = row["net"]
            for check in result["behavior"][name]:
                if check["verdict"] == "unassessed":
                    print("Excluded turn", check["turn"], label, name, check["reason"])

    if common:
        for name, net in scores.items():
            print(name, "| net A", net.get("A", "-"), "| net B", net.get("B", "-"))


def compare_experiments(left, right, a, b):
    first = a["training"]
    second = b["training"]

    for key in sorted(first.keys() | second.keys()):
        if first.get(key) != second.get(key):
            print("Training differs for", key)

    seeds_a = set(a.get("seeds", [None]))
    seeds_b = set(b.get("seeds", [None]))

    for seed in seeds_a ^ seeds_b:
        print("Skipping unpaired seed", seed)

    for seed in sorted(seeds_a & seeds_b):
        folder = "" if seed is None else f"seed_{seed}"
        compare_trial(left / folder, right / folder, seed)


def compare(left, right):
    a = read_json(left / "config.json")
    b = read_json(right / "config.json")

    if "training" in a:
        return compare_experiments(left, right, a, b)

    describe("A", left, a)
    describe("B", right, b)

    events = read_json(left / "events.json")
    if a.get("sample_id", 1) != b.get("sample_id", 1):
        print("Different sample IDs. These are separate repetitions.")
    if a["system_prompt"] != b["system_prompt"]:
        print("System prompts differ.")
    else:
        print("System prompts match.")

    for name in a["methods"] | b["methods"]:
        print(f"\n{name.upper()}")
        if name not in a["methods"] or name not in b["methods"]:
            missing = "A" if name not in a["methods"] else "B"
            print(f"  Method missing from {missing}.")
            continue

        show_settings(a["methods"][name], b["methods"][name])
        first = left / "methods" / name
        second = right / "methods" / name
        show_requests("A", first)
        show_requests("B", second)
        snapshots_a = by_feedback(first / "snapshots.json")
        snapshots_b = by_feedback(second / "snapshots.json")
        decisions_a = by_feedback(first / "decisions.json")
        decisions_b = by_feedback(second / "decisions.json")

        for event in events:
            if "positive" not in event:
                continue
            event_id = event["id"]
            feedback = "positive" if event["positive"] else "negative"
            print(f"\n  Feedback {event_id} ({feedback})")
            show_result("A", snapshots_a.get(event_id), decisions_a.get(event_id))
            show_result("B", snapshots_b.get(event_id), decisions_b.get(event_id))


if __name__ == "__main__":
    if len(sys.argv) != 3:
        raise SystemExit("Usage  python -m sim.compare RUN_A RUN_B")
    compare(Path(sys.argv[1]), Path(sys.argv[2]))
