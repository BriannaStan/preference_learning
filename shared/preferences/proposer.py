import re
from hashlib import sha256

from pydantic import BaseModel

from .interaction_log import public_context
from .models import Preference


class Suggestion(BaseModel):
    text: str
    motivation: str


class Suggestions(BaseModel):
    candidates: list[Suggestion]


class Conflict(BaseModel):
    id: int
    relation: str
    reason: str


class Conflicts(BaseModel):
    conflicts: list[Conflict]


def render(template, **fields):
    return re.sub(r"{{(\w+)}}", lambda match: fields[match[1]], template)


def bullets(sentences, empty="(none)"):
    return "\n".join("- " + text for text in sentences) or empty


def button_press(action, positive):
    sign = "positive (+)" if positive else "negative (-)"
    return f"A {sign} press, made right after this robot action: {action}"


def render_proposal(template, context, action, positive, count,
                    accepted, rejected, pending, superseded):
    return render(
        template,
        context=context,
        accepted=bullets(accepted, "(none established yet)"),
        rejected=bullets(rejected),
        pending=bullets(sorted(set(pending))),
        superseded=bullets(superseded),
        button_press=button_press(action, positive),
        count=str(count),
    )


class ReferenceProposer:
    def __init__(self, provider, prompts):
        self.provider = provider
        self.prompts = prompts
        self.rejected = []
        self.superseded = []

    def ask(self, stage, prompt, response_type):
        data = {"task": self.prompts[stage], "user_prompt": prompt}
        return self.provider.generate("", data, response_type)

    def conflicts(self, rule, others):
        if not others:
            return set()
        numbered = "\n".join(f"{i}. {text}" for i, text in enumerate(others, 1))
        prompt = render(self.prompts["conflicts"], accepted=rule, candidates=numbered)
        result = self.ask("conflicts", prompt, Conflicts)
        return {others[c.id - 1] for c in result.conflicts if 1 <= c.id <= len(others)}

    def select(self, ready, tested, accepted):
        rules = [p.value for p in accepted]
        winners = []
        for candidate in tested:
            if candidate.status == "rejected":
                self.rejected.append(candidate.preference.value)

        for candidate in ready:
            rule = candidate.preference.value
            if self.conflicts(rule, rules):
                candidate.status = "discarded"
                self.superseded.append(rule)
                continue

            winners.append(candidate)
            rules.append(rule)
            pending = [c for c in tested if c.status == "pending"]
            blocked = self.conflicts(rule, [c.preference.value for c in pending])
            for other in pending:
                if other.preference.value in blocked:
                    other.status = "discarded"
                    self.superseded.append(other.preference.value)
        return winners

    def propose(self, dialogue, positive, count, accepted, candidates):
        context, action = public_context(self.prompts, dialogue)
        rules = [p.value for p in accepted]
        pending = [c.preference.value for c in candidates if c.status == "pending"]
        prompt = render_proposal(
            self.prompts["propose"], context, action, positive, count,
            rules, self.rejected, pending, self.superseded,
        )
        response = self.ask("propose", prompt, Suggestions)
        proposed = []
        fresh = {}
        seen = set(rules + pending + self.rejected + self.superseded)
        for suggestion in response.candidates[:count]:
            text = suggestion.text.strip()
            key = "pref_" + sha256(text.encode()).hexdigest()[:12]
            preference = Preference(key, text, suggestion.motivation)
            proposed.append(preference)
            if text not in seen:
                fresh.setdefault(text, preference)

        for rule in rules:
            blocked = self.conflicts(rule, list(fresh))
            for text in list(fresh):
                if text in blocked:
                    self.superseded.append(text)
                    del fresh[text]
        return proposed, list(fresh.values())
