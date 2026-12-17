from dataclasses import asdict
from pydantic import BaseModel, Field

from .method import PreferenceMethod
from .models import Preference


class ZeroShotResponse(BaseModel):
    hypotheses: list[Preference] = Field(max_length=1)


class ZeroShot(PreferenceMethod):

    def infer(self, events, accepted, *, forecast_dialogue=None) -> list[Preference]:

        response = self.ask(
            "infer", ZeroShotResponse,
            dialogue=self.dialogue(events, forecast_dialogue),
            accepted_preferences=[asdict(pref) for pref in accepted],
        )
        return response.hypotheses
