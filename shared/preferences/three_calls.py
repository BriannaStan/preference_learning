from dataclasses import asdict

from pydantic import BaseModel

from .method import PreferenceMethod
from .models import Preference


class HypothesesResponse(BaseModel):
    hypotheses: list[Preference]


class ScoresResponse(BaseModel):
    scores: list[float]


class ThreeCallDecision(ScoresResponse):
    abstain: bool


class ThreeCalls(PreferenceMethod):

    def __init__(self, provider, system_prompt, prompts, hypothesis_count=5,
                 require_positive_score=False, explicit_abstention=False):
        super().__init__(provider, system_prompt, prompts)

        self.hypothesis_count = hypothesis_count
        self.require_positive_score = require_positive_score
        self.explicit_abstention = explicit_abstention
        self.abstain = None
        self.pending = []
        self.proposed = []
        self.scored = []

    def propose(self, dialogue, accepted):
        response = self.ask(
            "propose", HypothesesResponse,
            hypothesis_count=self.hypothesis_count,
            dialogue=dialogue,
            accepted_preferences=accepted,
            unresolved_hypotheses=[
                {"key": p.key, "value": p.value}
                for p in self.pending
            ],
        )
        return response.hypotheses

    def deduplicate(self, dialogue, accepted, candidates):
        fields = {
            "accepted_preferences": accepted,
            "unresolved_hypotheses": [asdict(p) for p in candidates],
        }
        if "interaction_log" in self.prompts:
            fields["dialogue"] = dialogue

        response = self.ask("deduplicate", HypothesesResponse, **fields)
        return response.hypotheses

    def score(self, dialogue, accepted):
        response_type = ThreeCallDecision if self.explicit_abstention else ScoresResponse
        return self.ask(
            "score", response_type,
            dialogue=dialogue,
            accepted_preferences=accepted,
            candidates=[asdict(p) for p in self.pending],
        )

    def infer(self, events, accepted, *, forecast_dialogue=None):
        dialogue = self.dialogue(events, forecast_dialogue)
        accepted = [{"key": p.key, "value": p.value} for p in accepted]

        self.proposed = self.propose(dialogue, accepted)

        candidates = self.pending + self.proposed
        self.pending = self.deduplicate(dialogue, accepted, candidates)
        self.scored = []
        self.abstain = None

        if not self.pending:
            return []

        response = self.score(dialogue, accepted)
        scores = response.scores
        if self.explicit_abstention:
            self.abstain = response.abstain
        elif not scores:
            return []

        for preference, score in zip(self.pending, scores, strict=True):
            candidate = asdict(preference)
            candidate["score"] = score
            self.scored.append(candidate)

        if self.abstain:
            return []

        best_score = max(scores)
        if self.require_positive_score and best_score <= 0:
            return []

        self.winner_index = scores.index(best_score)

        return [self.pending[self.winner_index]]

    def on_saved(self):
        self.pending.pop(self.winner_index)

    def diagnostics(self):
        details = {
            "proposed_hypotheses": self.proposed,
            "scored_hypotheses": self.scored,
            "unresolved_hypotheses": self.pending.copy(),
        }
        if self.explicit_abstention:
            details["abstain"] = self.abstain
        return details
