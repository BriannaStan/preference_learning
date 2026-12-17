import json
from collections import Counter

from sim.summary import write_csv


def training_counts(folder, method, score):
    if (folder / method).is_dir():
        folder = folder / method
    events = json.loads((folder / "events.json").read_text())
    buttons = [event["positive"] for event in events if "positive" in event]
    results = folder / "methods" / method
    path = results / "decisions.json"
    candidates = set()
    if path.exists():
        for decision in json.loads(path.read_text()):
            for item in decision.get("evidence", []):
                candidates.add(item["candidate_id"])
    counts = {
        "presses": len(buttons),
        "positive": buttons.count(True),
        "negative": buttons.count(False),
        "admitted": len(candidates),
    }
    if score is not None:
        counts.update(saved=score["saved"], recovered=score["recovered"], targets=score["target_count"])
    else:
        snapshots = json.loads((results / "snapshots.json").read_text())
        counts["saved"] = len(snapshots[-1]["preferences"]) if snapshots else 0
    return counts


def write_training_summary(root, config, seeds):
    rows = []
    methods = config["training"]["methods"]
    judge = config["training"].get("judge", {}).get("model")
    reference_judge = config.get("reference_recovery_model")
    totals = {method: Counter() for method in methods}
    reference = Counter()
    for seed in seeds:
        folder = root / f"seed_{seed}"
        scores = json.loads((folder / "training_result.json").read_text())
        assignment = config.get("assignments", {}).get(str(seed), {})
        baseline = assignment.get("reference", {})
        reference.update(baseline)
        for method in methods:
            counts = training_counts(folder / "training", method, scores.get(method))
            totals[method].update(counts)
            row = {"seed": seed}
            if len(methods) > 1:
                row["method"] = method
            if "reference_seed" in assignment:
                row["reference_seed"] = assignment["reference_seed"]
            row.update(counts)
            for name, value in baseline.items():
                row[f"reference_{name}"] = value
            if judge:
                row["recovery_model"] = judge
            if reference_judge:
                row["reference_recovery_model"] = reference_judge
            rows.append(row)
    write_csv(root / "training_seeds.csv", rows)

    summary = []
    for method, counts in totals.items():
        group = method if len(methods) > 1 else "training"
        summary.append({"group": group, **counts, "recovery_model": judge})
    if reference:
        summary.append({"group": "reference", **reference, "recovery_model": reference_judge})
    write_csv(root / "training_summary.csv", summary)
    for row in summary:
        message = f"{row['group']} | presses {row['presses']} | saved {row['saved']}"
        if "recovered" in row:
            message += f" | recovered {row['recovered']} of {row['targets']}"
        print(message)
    print("Training summary:", root / "training_summary.csv")
