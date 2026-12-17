from pydantic import BaseModel

from preferences.models import Speech


class RobotTurn(BaseModel):
    text: str
    addressee: str | None
    stage: str


class Robot:
    def __init__(self, provider, system_prompt):
        self.provider = provider
        self.system_prompt = system_prompt

    def act(self, conversation, accepted=()):
        dialogue = []

        for event in conversation.events:
            if isinstance(event, Speech):
                dialogue.append({
                    "timestamp": event.timestamp,
                    "speaker": event.speaker,
                    "text": event.text,
                })

        data = {
            "scenario": conversation.scenario,
            "elapsed_seconds": conversation.elapsed,
            "current_stage": conversation.stage,
            "dialogue": dialogue,
            "last_participant": conversation.last_participant,
            "last_addressee": conversation.last_addressee,
            "preferences": {p.key: p.value for p in accepted},
        }

        return self.provider.generate(self.system_prompt, data, RobotTurn)
