import json
import sqlite3
import time
from contextlib import closing, contextmanager
from hashlib import sha256
from pathlib import Path

from pydantic import BaseModel

from .provider import Provider


class FeedbackForecast(BaseModel):
    positive: float


@contextmanager
def open_cache():
    path = Path("cache/responses.sqlite")
    path.parent.mkdir(exist_ok=True)

    with closing(sqlite3.connect(path, timeout=5, autocommit=True)) as db:
        db.execute("""
            CREATE TABLE IF NOT EXISTS responses (
                key TEXT PRIMARY KEY,
                response TEXT NOT NULL
            )
        """)

        for attempt in range(3):
            try:
                db.execute("PRAGMA journal_mode=WAL").fetchone()
                break
            except sqlite3.OperationalError as exc:
                if exc.sqlite_errorcode != sqlite3.SQLITE_BUSY or attempt == 2:
                    raise
                time.sleep(0.05)

        yield db


class CachedProvider(Provider):
    def __init__(self, provider, db, config):
        self.provider = provider
        self.db = db
        self.requests = []
        self.stages = {}
        self.forecast_provider = None
        self.scope = [
            "v1", config["provider"], config["model"],
            config.get("sample_id", 1),
        ]
        self.forecast_format = "first-token-0-1-top20-v1"
        if config["provider"] == "ollama":
            self.forecast_format = "raw-first-token-pair-top20-v1"
            self.scope.extend([config["template"], config["labels"]])
        if config["provider"] == "transformers":
            self.forecast_format = "first-token-0-1-fp32-v1"
            self.scope.extend([config["revision"], config["device"], "gemma4-chat-bf16-v1"])
            if "template" in config or "labels" in config:
                self.forecast_format = "first-token-pair-fp32-v1"
                self.scope.extend([config.get("template"), config.get("labels")])
        if "base_url" in config:
            self.scope.append(config["base_url"])
        if "options" in config:
            self.scope.append([config.get("digest"), config["options"]])

    def forecast(self, instructions, data):
        if self.forecast_provider is not None:
            return self.forecast_provider.forecast(instructions, data)
        return self._request(instructions, data, FeedbackForecast).positive

    def generate(self, instructions, data, response_type):
        return self._request(instructions, data, response_type)

    def _request(self, instructions, data, response_type):
        request = [self.scope, instructions, data, response_type.model_json_schema()]
        if response_type is FeedbackForecast:
            request.append(self.forecast_format)
        raw = json.dumps(request, ensure_ascii=False, allow_nan=False)
        key = sha256(raw.encode()).hexdigest()

        select = "SELECT response FROM responses WHERE key = ?"
        row = self.db.execute(select, (key,)).fetchone()

        stage = self.stages.get(data.get("task"), response_type.__name__)
        request_info = {
            "key": key,
            "stage": stage,
            "cache_hit": row is not None,
        }
        self.requests.append(request_info)

        if row is not None:
            print("Cache hit", key[:12], flush=True)
            return response_type.model_validate_json(row[0])

        if self.provider is None:
            raise LookupError(f"Cache miss for {key[:12]} in cache-only mode")

        print("Requesting", stage, key[:12], flush=True)
        start = time.perf_counter()
        if response_type is FeedbackForecast:
            probability = self.provider.forecast(instructions, data)
            result = FeedbackForecast(positive=probability)
        else:
            result = self.provider.generate(instructions, data, response_type)
        elapsed = time.perf_counter() - start
        request_info["duration_ms"] = round(elapsed * 1000)
        usage = getattr(self.provider, "last_usage", None)
        if usage is not None:
            request_info["usage"] = usage.model_dump(mode="json", exclude_none=True)
        print(f"Received {key[:12]} in {elapsed:.2f}s", flush=True)

        self.db.execute(
            "INSERT INTO responses(key, response) VALUES (?, ?) ON CONFLICT(key) DO NOTHING",
            (key, result.model_dump_json()),
        )
        row = self.db.execute(select, (key,)).fetchone()
        return response_type.model_validate_json(row[0])
