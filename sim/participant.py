from dataclasses import asdict

from pydantic import BaseModel


class ParticipantTurn(BaseModel):
    text: str
    addressee: str | None
    feedback: bool | None
    finished: bool


class Participant:
    def __init__(self, name, provider, system_prompt, targets):
        self.name = name
        self.provider = provider
        self.system_prompt = system_prompt
        self.targets = targets

    def act(self, conversation):
        history = []
        for event in conversation.events:
            item = asdict(event)
            item.pop("assistant_action", None)
            history.append(item)

        data = {
            "name": self.name,
            "scenario": conversation.scenario,
            "elapsed_seconds": conversation.elapsed,
            "current_stage": conversation.stage,
            "history": history,
            "robot_spoke": conversation.robot_spoke,
            "robot_addressee": conversation.robot_addressee,
            "targets": self.targets,
        }

        return self.provider.generate(
            self.system_prompt, data, ParticipantTurn
        )