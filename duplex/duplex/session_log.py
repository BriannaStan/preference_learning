import json
from pathlib import Path


class SessionLog:
    def __init__(self, path):
        self.path = Path(path).expanduser().resolve()
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.touch(exist_ok=True)
        self._events = [
            json.loads(line)
            for line in self.path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]

    def append(self, event_type, *, timestamp, **data):
        event = {
            "id": len(self._events) + 1,
            "timestamp": timestamp,
            "type": event_type,
            "data": data,
        }
        with self.path.open("a", encoding="utf-8") as output:
            output.write(json.dumps(event, ensure_ascii=False) + "\n")
        self._events.append(event)
        return event["id"]

    def events(self, through=None):
        return self._events[:through]
