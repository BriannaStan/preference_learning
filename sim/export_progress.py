"""Reconstruct preference recovery after each button press from saved runs."""
import argparse
import json
from collections import defaultdict
from pathlib import Path
from statistics import mean

from sim.export_recovery import LABELS
from sim.providers import open_provider
from sim.recovery import assign_matches, judge_preference
from sim.run_files import read_json as read
from sim.session import role_config
from sim.summary import write_csv


def judge_missing(folder, name, seed, texts, targets, path):
    settings = role_config(read(folder / "config.json"), "judge")
    path.parent.mkdir(parents=True, exist_ok=True)
    with open_provider(settings) as judge, path.open("a", encoding="utf-8") as file:
        for text in texts:
            row = judge_preference(judge, settings["system_prompt"], settings["matrix"], text, targets)
            record = {
                "run": folder.parents[2].name, "method": name, "seed": seed,
                "preference": text, "verdicts": row, "model": settings["model"],
                "request": judge.requests[-1],
            }
            print(json.dumps(record, ensure_ascii=False), file=file, flush=True)
            yield text, row


def history(folder, name, seed, extra, judge_path=None):
    events = read(folder / "events.json")
    times = {event["id"]: event["timestamp"] for event in events if "positive" in event}
    snapshots = read(folder / "methods" / name / "snapshots.json")
    recovery = read(folder / "recovery.json")
    targets = recovery["targets"]
    final = recovery["methods"][name]

    known = dict(extra)
    known.update({text: final["verdicts"][key] for key, text in final["learned"].items()})
    texts = {p["value"] for s in snapshots for p in s["preferences"]}
    pending = sorted(texts - known.keys())
    if pending and judge_path:
        known.update(judge_missing(folder, name, seed, pending, targets, judge_path))
    steps = []
    for press, snapshot in enumerate(snapshots, 1):
        rules = snapshot["preferences"]
        verdicts = {p["key"]: known[p["value"]] for p in rules if p["value"] in known}
        matches = assign_matches(verdicts, targets) if verdicts else []
        matched = {match.target_key for match in matches}
        missing = len(rules) - len(verdicts)
        upper = min(len(targets), len(matched) + missing)
        steps.append({
            "press": press, "seconds": times[snapshot["feedback_event_id"]],
            "saved": len(rules), "targets": len(targets), "matched": matched,
            "missing": missing, "upper": upper,
        })
    return targets, steps


def progress_by_press(sessions):
    groups = defaultdict(list)
    for steps in sessions:
        for step in steps:
            groups[step["press"]].append(step)
    for press, group in sorted(groups.items()):
        row = {"press": press, "sessions": len(group),
               "incomplete": sum(bool(step["missing"]) for step in group)}
        for metric in ("f1", "precision", "recall"):
            low, high = [], []
            for step in group:
                saved, targets = step["saved"], step["targets"]
                denom = {"precision": saved, "recall": targets, "f1": (saved + targets) / 2}
                scale = 100 / denom[metric] if denom[metric] else 0
                recovered = len(step["matched"])
                low.append(scale * recovered)
                high.append(scale * step["upper"])
            row[metric] = mean(low)
            row[metric + "_max"] = mean(high)
        yield row


def progress_by_time(sessions, timestamps):
    for time in timestamps:
        current = []
        for steps in sessions:
            for step in reversed(steps):
                if step["seconds"] <= time:
                    current.append(step)
                    break
        yield {
            "seconds": time,
            "saved": sum(s["saved"] for s in current),
            "recovered": sum(len(s["matched"]) for s in current),
            "recovered_max": sum(s["upper"] for s in current),
            "incomplete": sum(bool(s["missing"]) for s in current),
        }


def target_events(targets, steps):
    for target, description in targets.items():
        active = seen = uncertain = False
        for step in steps:
            if target not in step["matched"] and step["missing"]:
                uncertain = True
                continue
            now = target in step["matched"]
            if now != active:
                event = "first"
                if active:
                    event = "loss"
                elif seen:
                    event = "regained"
                yield dict(target=target, description=description, event=event,
                           press=step["press"], seconds=step["seconds"], uncertain=uncertain)
                uncertain = False
                seen = True
            active = now
        if not seen:
            yield dict(target=target, description=description, event="unobserved",
                       press="", seconds="", uncertain=any(s["missing"] for s in steps))


def export(runs, output, judgments, *, fill_missing=False):
    extra = defaultdict(dict)
    if judgments.exists():
        for line in judgments.read_text().splitlines():
            item = json.loads(line)
            key = item["run"], item["method"], item["seed"]
            extra[key][item["preference"]] = item["verdicts"]

    methods = {}
    events = []
    timestamps = {0}
    for run in runs:
        config = read(run / "config.json")
        training = config["training"]
        timestamps.add(training["scenario"]["time_limit_seconds"])
        for name in training["methods"]:
            label = LABELS.get(name, name)
            methods[label] = []
            for seed in config.get("seeds", [training.get("seed", 1)]):
                folder = run / f"seed_{seed}" / "training" / name
                targets, steps = history(folder, name, seed, extra[run.name, name, seed],
                                         judgments if fill_missing else None)
                methods[label].append(steps)
                timestamps.update(step["seconds"] for step in steps)
                for event in target_events(targets, steps):
                    events.append(dict(method=label, seed=seed, **event))

    press_rows, time_rows = [], []
    for label, sessions in methods.items():
        for row in progress_by_press(sessions):
            press_rows.append(dict(method=label, **row))
        for row in progress_by_time(sessions, sorted(timestamps)):
            time_rows.append(dict(method=label, **row))
        missing = sum(bool(s["missing"]) for steps in sessions for s in steps)
        print(label, "| snapshots", sum(map(len, sessions)), "| incomplete", missing)
    output.mkdir(exist_ok=True, parents=True)
    write_csv(output / "by_press.csv", press_rows)
    write_csv(output / "by_time.csv", time_rows)
    write_csv(output / "targets.csv", events)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", type=Path, nargs="+")
    parser.add_argument("-o", "--output", type=Path, default=Path("output/progress"))
    parser.add_argument("--judgments", type=Path, default=Path("output/recovery_extra_verdicts.jsonl"))
    parser.add_argument("--judge-missing", action="store_true",
                        help="Use the run's judge for missing preference texts. May incur API charges.")
    args = parser.parse_args()
    export(args.runs, args.output, args.judgments, fill_missing=args.judge_missing)
