import json
from abc import ABC, abstractmethod
from dataclasses import asdict

from .interaction_log import transcript
from .models import Event, Preference
from .proposer import bullets, button_press, render
from .provider import Provider


class PreferenceMethod(ABC):

    def __init__(self, provider: Provider, system_prompt: str, prompts: dict[str, str]):
        self.provider = provider
        self.system_prompt = system_prompt
        self.prompts = prompts

    @abstractmethod
    def infer(self, events: tuple[Event, ...], accepted: tuple[Preference, ...],
              *, forecast_dialogue=None) -> list[Preference]:
        pass

    def dialogue(self, events, forecast_dialogue):
        if "interaction_log" not in self.prompts:
            return [asdict(event) for event in events]

        history, action = transcript(forecast_dialogue)
        return render(
            self.prompts["interaction_log"],
            context=history,
            button_press=button_press(action, events[-1].positive),
        )

    def ask(self, stage, response_type, **fields):
        template = self.prompts[stage]
        if "interaction_log" in self.prompts:
            dialogue = fields.pop("dialogue")
            accepted = fields.pop("accepted_preferences")
            rules = [f'{p["key"]}: {p["value"]}' for p in accepted]
            inputs = {key: json.dumps(value, ensure_ascii=False) for key, value in fields.items()}
            prompt = render(
                template, dialogue=dialogue,
                accepted_preferences=bullets(rules, "(none established yet)"),
                **inputs,
            )
            data = {"task": template, "user_prompt": prompt}
        else:
            data = {"task": template, **fields}
        return self.provider.generate(self.system_prompt, data, response_type)

    def on_saved(self):
        pass

    def diagnostics(self):
        return None
