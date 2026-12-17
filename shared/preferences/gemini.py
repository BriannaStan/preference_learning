import json

from google import genai

from .provider import Provider, positive_probability


class GeminiProvider(Provider):

    def __init__(self, client: genai.Client, model: str):
        self.client = client
        self.model = model

    def generate(self, instructions, data, response_type):
        if "user_prompt" in data:
            config = {"response_mime_type": "application/json", **data.get("options", {})}
            if instructions:
                config["system_instruction"] = instructions
            if "response_schema" in data:
                config["response_json_schema"] = data["response_schema"]
            response = self.client.models.generate_content(
                model=self.model,
                contents=data["user_prompt"],
                config=config,
            )
            self.last_usage = response.usage_metadata
            return response_type.model_validate_json(response.text)

        response = self.client.models.generate_content(
            model=self.model,
            contents=json.dumps(data, ensure_ascii=False),
            config={
                "system_instruction": instructions,
                "response_mime_type": "application/json",
                "response_json_schema": response_type.model_json_schema(),
            },
        )

        self.last_usage = response.usage_metadata
        return response_type.model_validate(response.parsed)


    def forecast(self, instructions, data):
        response = self.client.models.generate_content(
            model=self.model,
            contents=json.dumps(data, ensure_ascii=False),
            config={
                "system_instruction": instructions,
                "max_output_tokens": 1,
                "response_logprobs": True,
                "logprobs": 20,
            },
        )
        self.last_usage = response.usage_metadata
        scores = response.candidates[0].logprobs_result if response.candidates else None
        if not scores or not scores.top_candidates:
            raise ValueError("SeqTest received no token probabilities")

        tokens = scores.top_candidates[0].candidates or []
        return positive_probability({t.token: t.log_probability for t in tokens})
