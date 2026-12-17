from dataclasses import dataclass

from preferences.models import Feedback, Speech


@dataclass(frozen=True, slots=True)
class SimulatedFeedback(Feedback):
    assistant_action: str


def describe_action(action, first_event_id):
    if action == "speech":
        return f"speech at event {first_event_id}"
    return f"silence before event {first_event_id}"


class Conversation:
    def __init__(self, scenario, min_duration_seconds=None, *, stage_clock=False):
        self.scenario = scenario
        self.min_duration_seconds = min_duration_seconds
        self.stage = None if stage_clock else scenario["stages"][0]
        self.stage_started_at = 0
        self.elapsed = 0
        self.round_start = 0
        self.round_index = 0
        self.finished = {name: False for name in scenario["participants"]}
        self.events = []
        self.robot_actions = []
        self.public_log = []
        self.pressers = {}

        self.robot_spoke = False
        self.robot_addressee = None
        self.last_participant = None
        self.last_addressee = None
        self.asked_robot = False

    def is_over(self):
        time_up = self.elapsed >= self.scenario["time_limit_seconds"]
        if self.min_duration_seconds is None:
            return time_up or all(self.finished.values())

        if len(self.robot_actions) > self.round_index:
            return False
        if time_up:
            return True
        return (
            self.elapsed >= self.min_duration_seconds
            and self.stage == self.scenario["stages"][-1]
            and all(self.finished.values())
        )

    def advance_time(self):
        self.elapsed += self.scenario["seconds_per_utterance"]
        if self.min_duration_seconds is None:
            self.elapsed = min(self.elapsed, self.scenario["time_limit_seconds"])

    def speak(self, speaker, text, addressee=None):
        if not text or self.is_over():
            return

        event_id = len(self.events) + 1
        self.events.append(Speech(event_id, self.elapsed, speaker, text))
        self.public_log.append({
            "timestamp": self.elapsed, "speaker": speaker,
            "addressee": addressee, "text": text,
        })
        self.advance_time()

    def robot_turn(self, text, addressee=None, stage=None):
        if self.is_over():
            return

        if stage is not None and stage != self.stage:
            self.stage = stage
            self.stage_started_at = self.elapsed

        self.robot_spoke = bool(text)
        self.robot_addressee = addressee if text else None
        self.robot_actions.append({
            "timestamp": self.elapsed,
            "after_event_id": self.events[-1].id if self.events else None,
            "stage": self.stage,
            "action": "speech" if self.robot_spoke else "silence",
            "text": text,
            "addressee": self.robot_addressee,
        })
        if self.robot_spoke:
            self.speak(self.scenario["assistant"], text, addressee)
        else:
            self.public_log.append({
                "timestamp": self.elapsed, "speaker": self.scenario["assistant"], "silent": True,
            })

    def participant_turn(self, name, text, feedback=None, finished=False, addressee=None):
        if self.is_over():
            return

        turn_start = self.elapsed
        self.speak(name, text, addressee)
        self.last_participant = name
        self.last_addressee = addressee if text else None
        self.asked_robot = (
            self.last_addressee == self.scenario["assistant"]
            and text.rstrip().endswith("?")
        )

        if self.elapsed == self.round_start:
            self.advance_time()

        if feedback is not None:
            event_id = len(self.events) + 1
            last = self.robot_actions[-1]
            first_event_id = (last["after_event_id"] or 0) + 1
            action = describe_action(last["action"], first_event_id)
            self.events.append(SimulatedFeedback(event_id, self.elapsed, feedback, action))
            self.pressers[event_id] = name
            self.public_log.append({"id": event_id, "timestamp": turn_start, "positive": feedback})

        self.finished[name] = finished
        self.round_index += 1
        self.round_start = self.elapsed
