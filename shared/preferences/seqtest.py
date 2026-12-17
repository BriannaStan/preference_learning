from dataclasses import asdict, dataclass
from math import log, log1p

from pydantic import BaseModel

from .interaction_log import interaction_log
from .method import PreferenceMethod
from .models import Preference
from .proposer import ReferenceProposer


class LikelihoodRatio:
    def __init__(self, candidate_number, alpha, beta):
        k = candidate_number
        alpha_k = alpha / (k * (k + 1))

        self.accept_at = -log(alpha_k)
        self.reject_at = log(beta)
        self.log_ratio = 0.0

    def update(self, positive, baseline, with_candidate):
        if positive:
            self.log_ratio += log(with_candidate) - log(baseline)
        else:
            self.log_ratio += log1p(-with_candidate) - log1p(-baseline)

        if self.log_ratio >= self.accept_at:
            return "ready"
        if self.log_ratio <= self.reject_at:
            return "rejected"
        return "pending"


@dataclass(frozen=True, slots=True)
class Proposal(Preference):
    duplicate_of: int | None = None
    conflicts_with: tuple[int, ...] = ()

class SeqTestResponse(BaseModel):
    hypotheses: list[Proposal]

@dataclass
class Candidate:
    number: int
    proposed_at: int
    preference: Preference
    test: LikelihoodRatio
    conflicts: set[int]
    status: str = "pending"
    forecast: float | None = None


def rated_action(history):
    action = history["assistant_action"]
    if action.startswith("silence"):
        return "silence"

    event_id = int(action.removeprefix("speech at event "))
    for event in reversed(history["dialogue"]):
        if event["id"] == event_id and "text" in event:
            return event
    return None


class SeqTest(PreferenceMethod):
    def __init__(self, provider, system_prompt, prompts, alpha, beta, hypothesis_count=5,
                 proposal_format="structured"):
        super().__init__(provider, system_prompt, prompts)
        self.proposer = ReferenceProposer(provider, prompts) if proposal_format == "reference" else None
        self.alpha = alpha
        self.beta = beta
        self.hypothesis_count = hypothesis_count
        self.press = 0
        self.candidates = []

    def forecast(self, history, preferences):
        if "interaction_log" in self.prompts:
            text = interaction_log(self.prompts, history["dialogue"], preferences)
            return self.provider.forecast(text, {})

        data = {
            "task": self.prompts["forecast"],
            **history,
            "preferences": [{"key": p.key, "value": p.value} for p in preferences],
        }
        if "forecast_system" not in self.prompts:
            return self.provider.forecast(self.system_prompt, data)

        if "assistant_action" in history:
            data["rated_action"] = rated_action(history)
        return self.provider.forecast(self.prompts["forecast_system"], data)

    def test_pending(self, history, accepted, positive):
        self.this_press = [c for c in self.candidates if c.status == "pending"]
        self.baseline = None
        self.winners = []
        if not self.this_press:
            return []

        self.baseline = self.forecast(history, accepted)
        for c in self.this_press:
            c.forecast = self.forecast(history, accepted + [c.preference])
            c.status = c.test.update(positive, self.baseline, c.forecast)

        ready = [c for c in self.this_press if c.status == "ready"]
        ready.sort(key=lambda c: c.test.log_ratio, reverse=True)

        if self.proposer:
            self.winners = self.proposer.select(ready, self.this_press, accepted)
            return [c.preference for c in self.winners]

        taken = {p.key for p in accepted}
        blocked = set()

        for c in ready:
            if c.preference.key in taken or c.number in blocked:
                c.status = "discarded"
            else:
                self.winners.append(c)
                taken.add(c.preference.key)
                blocked.update(c.conflicts)

        for c in self.this_press:
            if c.status == "pending" and (
                c.preference.key in taken or c.number in blocked
            ):
                c.status = "discarded"

        return [c.preference for c in self.winners]

    def admit(self, preference):
        number = len(self.candidates) + 1
        test = LikelihoodRatio(number, self.alpha, self.beta)
        candidate = Candidate(number, self.press, preference, test, conflicts=set())
        self.candidates.append(candidate)
        self.this_press.append(candidate)
        return candidate

    def propose(self, dialogue, accepted):
        previous = []
        seen = set()

        for candidate in self.candidates:
            pref = candidate.preference
            item = asdict(pref)
            item["candidate_id"] = candidate.number
            item["status"] = "accepted" if candidate.status == "ready" else candidate.status
            previous.append(item)
            seen.add((pref.key, pref.value))

        data = {
            "task": self.prompts["propose"],
            "hypothesis_count": self.hypothesis_count,
            "dialogue": dialogue,
            "accepted_preferences": [asdict(p) for p in accepted],
            "previous_hypotheses": previous,
        }
        response = self.provider.generate(self.system_prompt, data, SeqTestResponse)
        self.proposed = response.hypotheses
        taken = {p.key for p in accepted}

        by_id = {c.number: c for c in self.candidates}

        for p in self.proposed:
            if p.duplicate_of in by_id:
                continue

            if p.key in taken or (p.key, p.value) in seen:
                continue

            conflicts = [by_id[i] for i in p.conflicts_with if i in by_id]

            if any(other.preference in accepted for other in conflicts):
                continue

            seen.add((p.key, p.value))
            candidate = self.admit(Preference(p.key, p.value, p.reason))
            for other in conflicts:
                candidate.conflicts.add(other.number)
                other.conflicts.add(candidate.number)

    def infer(self, events, accepted, *, forecast_dialogue=None):
        self.press += 1
        dialogue = [asdict(event) for event in events]
        history = {"dialogue": dialogue[:-1]}
        if forecast_dialogue is not None:
            history["dialogue"] = forecast_dialogue
        if "assistant_action" in dialogue[-1]:
            history["assistant_action"] = dialogue[-1]["assistant_action"]

        accepted = list(accepted)
        changes = self.test_pending(history, accepted, events[-1].positive)
        if self.proposer:
            self.proposed, fresh = self.proposer.propose(
                history["dialogue"], events[-1].positive, self.hypothesis_count,
                accepted + changes, self.candidates,
            )
            for preference in fresh:
                self.admit(preference)
        else:
            self.propose(dialogue, accepted + changes)
        return changes

    def on_saved(self):
        winner = self.winners.pop(0)
        winner.status = "accepted"

    def diagnostics(self):
        evidence = []
        for c in self.this_press:
            evidence.append({
                "candidate_id": c.number,
                "conflicts_with": sorted(c.conflicts),
                "proposed_at": c.proposed_at,
                "preference": c.preference,
                "forecast": c.forecast,
                "log_ratio": c.test.log_ratio,
                "status": c.status,
            })

        return {
            "press": self.press,
            "baseline": self.baseline,
            "proposed_hypotheses": self.proposed,
            "evidence": evidence,
            "unresolved_hypotheses": [
                c.preference for c in self.candidates if c.status == "pending"
            ],
        }
