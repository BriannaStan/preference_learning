import csv
import json
import sys
from pathlib import Path
from statistics import mean


def matched_checks(result):
    behavior = result["behavior"]
    matched = set()

    for i in range(len(behavior["empty"])):
        if all(rows[i]["verdict"] != "unassessed" for rows in behavior.values()):
            matched.add(i)

    return matched


def trial_rows(seed, result, matched=None):
    behavior = result["behavior"]

    if matched is None:
        matched = matched_checks(result)

    rows = []
    for name, judgments in behavior.items():
        recovery = result["recovery"].get(name, {})
        credits = sum(judgments[i]["verdict"] == "credit" for i in matched)
        violations = len(matched) - credits
        rows.append({
            "seed": seed,
            "condition": name,
            "saved": recovery.get("saved"),
            "recovered": recovery.get("recovered"),
            "targets": recovery.get("target_count"),
            "precision": recovery.get("precision"),
            "recall": recovery.get("recall"),
            "f1": recovery.get("f1"),
            "matched": len(matched),
            "credits": credits if matched else None,
            "violations": violations if matched else None,
            "net": credits - violations if matched else None,
        })
    return rows


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def write_summary(root):
    config = json.loads((root / "config.json").read_text())
    rows = []
    for seed in config.get("seeds", [None]):
        folder = root if seed is None else root / f"seed_{seed}"
        result = json.loads((folder / "results.json").read_text())
        rows.extend(trial_rows(seed, result))

    write_csv(root / "trials.csv", rows)

    averages = []
    for name in ["empty", *config["training"]["methods"], "oracle"]:
        trials = [row for row in rows if row["condition"] == name]
        summary = {"condition": name, "trials": len(trials)}
        summary["scored_trials"] = sum(row["matched"] > 0 for row in trials)
        for key in ("saved", "recovered", "precision", "recall", "f1",
                    "matched", "credits", "violations", "net"):
            values = [row[key] for row in trials if row[key] is not None]
            summary["mean_" + key] = mean(values) if values else None
        averages.append(summary)

    write_csv(root / "summary.csv", averages)
    print("Summary:", root / "summary.csv")


if __name__ == "__main__":
    write_summary(Path(sys.argv[1]))
