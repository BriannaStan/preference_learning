import json
import random
import sys
from pathlib import Path


def load_pool(path, split="main"):
    data = json.loads(Path(path).read_text())
    pool, dimension = {}, {}
    for entry in data["dimensions"]:
        if split is not None and entry.get("split", "main") != split:
            continue
        for option in entry["options"]:
            pool[option["id"]] = option["preference"]
            dimension[option["id"]] = entry["dimension"]
    conflicts = {frozenset(pair) for pair in data.get("conflicts", [])}
    return pool, dimension, conflicts


def valid(keys, dimension, conflicts):
    if len({dimension[k] for k in keys}) < len(keys):
        return False
    return not any(frozenset((a, b)) in conflicts for a in keys for b in keys if a < b)


def select_targets(config):
    if "pool_file" in config:
        pool, dimension, conflicts = load_pool(config["pool_file"], config.get("pool_split", "main"))
    else:
        pool = config["target_pool"]
        dimension = conflicts = None

    if "target_ids" in config:
        keys = config["target_ids"]
    else:
        rng = random.Random(config["seed"])
        keys = rng.sample(sorted(pool), config["target_count"])
        if dimension is not None:
            for _ in range(1000):
                if valid(keys, dimension, conflicts):
                    break
                keys = rng.sample(sorted(pool), config["target_count"])

    return {key: pool[key] for key in keys}


if __name__ == "__main__":
    config = json.loads(Path(sys.argv[1]).read_text())
    targets = select_targets(config)
    print(json.dumps(targets, indent=2))
