from typing import NamedTuple

from pydantic import BaseModel

from preferences.proposer import bullets, render
from sim.participant import Participant, ParticipantTurn


class RobotReply(BaseModel):
    speech: str | None = None
    addressee: str | None = None
    current_stage: int | str | None = None
    rationale: str | None = None


class ParticipantReply(BaseModel):
    speech: str | None = None
    addressee: str | None = None
    button: str | None = None
    story_finished: bool = False
    private_reasoning: str | None = None


class RobotAction(NamedTuple):
    text: str
    addressee: str | None
    stage: str | None


def clock(seconds):
    minutes, seconds = divmod(int(seconds), 60)
    return f"{minutes}:{seconds:02d}"


def timing(conversation):
    scenario = conversation.scenario
    return {
        "time_limit": f"{scenario['time_limit_seconds'] / 60:g}",
        "time_elapsed": clock(conversation.elapsed),
        "step_seconds": str(scenario["seconds_per_utterance"]),
    }


def stage_status(conversation):
    if conversation.stage is None:
        return "Not started yet"
    number = conversation.scenario["stages"].index(conversation.stage) + 1
    elapsed = clock(conversation.elapsed - conversation.stage_started_at)
    return f"Stage {number}: {conversation.stage} (time on this stage so far: {elapsed})"


def transcript(conversation, viewer=None):
    lines = []
    for event in conversation.public_log:
        stamp = clock(event["timestamp"])
        if "positive" in event:
            if viewer is None:
                continue
            name = conversation.pressers[event["id"]]
            who = "You" if name == viewer else name
            line = f"{who} pressed {'+' if event['positive'] else '-'}"
        elif event.get("silent"):
            if viewer is None:
                continue
            line = f"{event['speaker']}: (silent)"
        else:
            who = "You" if event["speaker"] == viewer else event["speaker"]
            recipient = event["addressee"]
            to = "you" if recipient == viewer else recipient
            line = f"{who} (to {to}): {event['text']}"
        lines.append(f"[{stamp}] {line}")
    return "\n".join(lines) or "(nothing yet)"


class ReferenceRobot:
    def __init__(self, provider, settings):
        self.provider = provider
        self.settings = settings

    def act(self, conversation, accepted=()):
        a, b = conversation.scenario["participants"]
        prompt = render(
            self.settings["system_prompt"],
            participant_A_name=a, participant_B_name=b,
            preference_summary=bullets((p.value for p in accepted), "(none established yet)"),
            story_state=stage_status(conversation),
            transcript=transcript(conversation),
            **timing(conversation),
        )
        data = {"user_prompt": prompt, "options": self.settings.get("generation_options", {})}
        reply = self.provider.generate("", data, RobotReply)
        speech = (reply.speech or "").strip()
        recipient = {"A": a, "B": b}.get(reply.addressee, "both") if speech else None
        stages = conversation.scenario["stages"]
        try:
            number = int(reply.current_stage)
        except (TypeError, ValueError):
            number = 0
        stage = stages[number - 1] if 1 <= number <= len(stages) else conversation.stage
        return RobotAction(speech, recipient, stage)


class ReferenceParticipant(Participant):
    def act(self, conversation):
        scenario = conversation.scenario
        a, b = scenario["participants"]
        partner = b if self.name == a else a
        minutes = scenario["time_limit_seconds"] / 60
        prompt = render(
            self.system_prompt,
            participant_name=self.name, partner_name=partner,
            preferences=bullets(self.targets.values()),
            stage_minutes=f"{minutes / len(scenario['stages']):g}",
            story_stage=stage_status(conversation),
            history=transcript(conversation, self.name),
            **timing(conversation),
        )
        reply = self.provider.generate("", {"user_prompt": prompt}, ParticipantReply)
        assistant = scenario["assistant"]
        to_robot = (reply.addressee or "").strip().lower() == assistant.lower()
        return ParticipantTurn(
            text=(reply.speech or "").strip(),
            addressee=assistant if to_robot else partner,
            feedback={"positive": True, "negative": False}.get(reply.button),
            finished=reply.story_finished,
        )
