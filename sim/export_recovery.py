"""Export paired training runs for the preference recovery charts."""
import argparse
import json
from pathlib import Path
from statistics import mean

from sim.scenario import select_targets
from sim.summary import write_csv


LABELS = {
    "zeroshot": "Zero-shot",
    "one_call": "One-call",
    "three_calls": "Three-call",
    "seqtest": "SeqTest",
}


def collect(runs):
    summary, details = [], []
    for run in runs:
        config = json.loads((run / "config.json").read_text())
        training = config["training"]
        seeds = config.get("seeds", [training.get("seed", 1)])

        scores = {name: [] for name in training["methods"]}
        for seed in seeds:
            folder = run / f"seed_{seed}"
            results = json.loads((folder / "training_result.json").read_text())
            for name, rows in scores.items():
                result = results[name]
                saved = result["saved"]
                matches = result["recovered"]
                targets = result["target_count"]
                rows.append({
                    "Method": LABELS.get(name, name),
                    "Seed": seed,
                    "Saved": saved,
                    "Matches": matches,
                    "Targets": targets,
                    "F1 (%)": 100 * result["f1"],
                    "Precision (%)": 100 * matches / saved if saved else 0,
                    "Recall (%)": 100 * matches / targets,
                    "Run": run.name,
                })

        for rows in scores.values():
            details.extend(rows)
            summary.append({
                "Method": rows[0]["Method"],
                "Saved": sum(r["Saved"] for r in rows),
                "Matches": sum(r["Matches"] for r in rows),
                "Targets": sum(r["Targets"] for r in rows),
                "Mean F1 (%)": round(mean(r["F1 (%)"] for r in rows), 6),
                "Mean precision (%)": round(mean(r["Precision (%)"] for r in rows), 6),
                "Mean recall (%)": round(mean(r["Recall (%)"] for r in rows), 6),
                "Dialogues": len(rows),
                "Time limit (s)": training["scenario"]["time_limit_seconds"],
                "Run": run.name,
            })
    return summary, details


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", nargs="+", type=Path, help="Completed sim.train directories")
    parser.add_argument("-o", "--output", type=Path, default=Path("output/recovery.csv"),
                        help="Summary CSV path (default: output/recovery.csv)")
    args = parser.parse_args()
    summary, details = collect(args.runs)

    output = args.output.with_suffix(".csv")
    output.parent.mkdir(parents=True, exist_ok=True)
    by_seed = output.with_name(output.stem + "_by_seed.csv")
    write_csv(output, summary)
    write_csv(by_seed, details)
    print(output, "and", by_seed)


if __name__ == "__main__":
    main()
