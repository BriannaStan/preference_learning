import argparse
import json
import traceback
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from uuid import uuid4

from sim.experiment import train, training_settings
from sim.run_files import load_events, load_public_log, start_run, write_json
from sim.training_summary import write_training_summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    parser.add_argument("--cache-only", action="store_true", help="Fail on a cache miss without calling a model")
    parser.add_argument("--resume", type=Path, help="Retry incomplete seeds in an existing run directory")
    args = parser.parse_args()
    config = json.loads(args.config.read_text())
    if args.cache_only:
        config["cache_only"] = True
    training = config["training"]
    seeds = config.get("seeds", [training.get("seed", 1)])

    root = args.resume
    events = public_log = None
    if "dataset" in training:
        dataset = root / "events.json" if root else args.config.parent / training["dataset"]
        events = load_events(dataset)
        public_log = load_public_log(dataset, training)
        training["dataset"] = "events.json"
    if root is None:
        root = start_run(args.config, json.dumps(config, ensure_ascii=False, indent=2).encode())
        if events is not None:
            write_json(root / "events.json", events)
        if public_log is not None:
            write_json(root / "public_log.json", public_log)
    print("Run directory:", root, flush=True)

    def run_one(seed):
        folder = root / f"seed_{seed}"
        result = folder / "training_result.json"
        if result.exists():
            return True
        if folder.exists():
            attempts = root / "attempts"
            attempts.mkdir(exist_ok=True)
            folder.rename(attempts / f"seed_{seed}_{uuid4().hex[:8]}")
        folder.mkdir()
        try:
            settings = training_settings(config, seed if "seeds" in config else None)
            scores = train(settings, folder / "training", events, public_log)
            temp = folder / "training_result.tmp"
            write_json(temp, scores)
            temp.replace(result)
            print(f"Seed {seed} trained", flush=True)
            return True
        except Exception:
            (folder / "error.log").write_text(traceback.format_exc())
            print(f"Seed {seed} failed", flush=True)
            return False

    with ThreadPoolExecutor(max_workers=config.get("workers", 1)) as pool:
        complete = list(pool.map(run_one, seeds))
    if not all(complete):
        raise SystemExit("Some trials need a retry. See seed folders for details.")
    write_training_summary(root, config, seeds)


if __name__ == "__main__":
    main()
