import json
import sys
from pathlib import Path

from sim.conversation import describe_action
from sim.run_files import save_run


def add_feedback(story, ratings):
    events = json.loads((story / "events.json").read_text())
    actions = json.loads((story / "robot_actions.json").read_text())
    scenario = json.loads((story / "config.json").read_text())["scenario"]

    rated = []
    start = 0
    for index, action in enumerate(actions):
        if index + 1 < len(actions):
            following = actions[index + 1]
            end = following["after_event_id"] or 0
            timestamp = following["timestamp"]
        else:
            end = len(events)
            timestamp = action["timestamp"]
            if events:
                speech_end = events[-1]["timestamp"] + scenario["seconds_per_utterance"]
                timestamp = max(timestamp, speech_end)
            timestamp = min(timestamp, scenario["time_limit_seconds"])

        first_event_id = len(rated) + 1
        rated.extend(events[start:end])
        start = end

        if ratings[index] is not None:
            rated.append({
                "timestamp": timestamp,
                "positive": ratings[index],
                "assistant_action": describe_action(action["action"], first_event_id),
            })

    for event_id, event in enumerate(rated, start=1):
        event["id"] = event_id
    return rated


if __name__ == "__main__":
    source = Path(sys.argv[1])
    raw = source.read_bytes()
    config = json.loads(raw)
    story = source.parent / config["story_dir"]
    events = add_feedback(story, config["ratings"])
    run_dir = save_run(source, raw, events)
    print("Rated events:", run_dir / "events.json")
