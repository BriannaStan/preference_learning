from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class Preference:
    key: str
    value: str
    reason: str


@dataclass(frozen=True, slots=True)
class Speech:
    id: int
    timestamp: float
    speaker: str
    text: str


@dataclass(frozen=True, slots=True)
class Feedback:
    id: int
    timestamp: float
    positive: bool

type Event = Speech | Feedback

