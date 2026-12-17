import asyncio
import json
from datetime import datetime
from contextlib import asynccontextmanager

from google import genai
from .task import single_call_feedback_config


def prepare_preferences_request(events):
    lines = []
    in_transcript = False

    for event in events:
        data = event["data"]
        kind = event["type"]
        timestamp_text = datetime.fromtimestamp(event["timestamp"]).strftime("%H:%M:%S.%f")[:-3]

        if kind == "transcript":
            text = data["text"]
            if text:
                if not in_transcript:
                    lines.append(f"{timestamp_text} Participant: ")
                lines[-1] += text
                in_transcript = True
            if data.get("finished"):
                in_transcript = False
        elif kind == "decision":
            in_transcript = False
            if data["action"] == "SPEAK":
                lines.append(f"{timestamp_text} Shutter (queued): {data['speech']}")
        elif kind == "feedback":
            in_transcript = False
            feedback_type = "positive" if data["positive"] else "negative"
            lines.append(f"{timestamp_text} Feedback button: {feedback_type}")
        elif kind == "session_start":
            in_transcript = False
            lines.append(f"{timestamp_text} Session started.")

    return "\n".join(lines)


class GeminiClient:

    def __init__(self, api_key, model):
        self._api_key = api_key
        self._model = model
        self._client = None

    async def infer_preferences(self, events, accepted, unresolved, *, timeout=15.0):
        contents = json.dumps({
            "dialogue": prepare_preferences_request(events),
            "accepted_preferences": accepted,
            "unresolved_hypotheses": unresolved,
        }, ensure_ascii=False)

        calls = await self.decide(single_call_feedback_config(), contents, timeout=timeout)
        return (calls[0].args.get("hypotheses") or []) if calls and calls[0].args else []

    async def decide(self, config, contents, *, timeout=15.0):
        if self._client is None:
            self._client = genai.Client(api_key=self._api_key)
        response = await asyncio.wait_for(
            self._client.aio.models.generate_content(
                model=self._model,
                contents=contents,
                config=config,
            ),
            timeout=timeout,
        )
        return list(response.function_calls or [])

    @asynccontextmanager
    async def connect_live(self, model, config):
        client = genai.Client(api_key=self._api_key)
        try:
            async with client.aio.live.connect(model=model, config=config) as session:
                yield session
        finally:
            await client.aio.aclose()
            client.close()

    async def close(self):
        client, self._client = self._client, None
        if client is not None:
            await client.aio.aclose()
            client.close()
