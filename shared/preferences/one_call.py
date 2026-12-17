from dataclasses import asdict, dataclass

from pydantic import BaseModel

from .method import PreferenceMethod
from .models import Preference


@dataclass(frozen=True, slots=True)
class ScoredPreference(Preference):
    score: float

    def as_preference(self):
        return Preference(self.key, self.value, self.reason)

class OneCallResponse(BaseModel):
    hypotheses: list[ScoredPreference]


class OneCallDecision(OneCallResponse):
    abstain: bool


class OneCall(PreferenceMethod):
    def __init__(self, provider, system_prompt, prompts, hypothesis_count=5,
                 explicit_abstention=None):
        super().__init__(provider, system_prompt, prompts)
        self.hypothesis_count = hypothesis_count
        if explicit_abstention is None:
            explicit_abstention = "interaction_log" in prompts
        self.explicit_abstention = explicit_abstention
        self.abstain = None
        self.pending = []
        self.scored = []

    def infer(self, events, accepted, *, forecast_dialogue=None):
        response_type = OneCallDecision if self.explicit_abstention else OneCallResponse
        response = self.ask(
            "infer", response_type,
            hypothesis_count=self.hypothesis_count,
            dialogue=self.dialogue(events, forecast_dialogue),
            accepted_preferences=[asdict(p) for p in accepted],
            unresolved_hypotheses=[asdict(p) for p in self.pending],
        )
        self.scored = response.hypotheses
        if self.explicit_abstention:
            self.abstain = response.abstain
        elif not self.scored:
            return []

        self.pending = [p.as_preference() for p in self.scored]
        if self.abstain or not self.scored:
            return []

        winner = max(self.scored, key=lambda p: p.score)
        self.winner_index = self.scored.index(winner)
        return [self.pending[self.winner_index]]

    def on_saved(self):
        self.pending.pop(self.winner_index)

    def diagnostics(self):
        details = {
            "scored_hypotheses": self.scored,
            "unresolved_hypotheses": self.pending.copy(),
        }
        if self.explicit_abstention:
            details["abstain"] = self.abstain
        return details
