import json

from .provider import Provider, positive_probability


class OpenAIProvider(Provider):

    def __init__(self, client, model, forecast_options=None):
        self.client = client
        self.model = model
        self.forecast_options = forecast_options or {
            "max_completion_tokens": 1, "logprobs": True, "top_logprobs": 20,
        }

    def messages(self, instructions, data):
        return [
            {"role": "system", "content": instructions},
            {"role": "user", "content": json.dumps(data, ensure_ascii=False)},
        ]

    def generate(self, instructions, data, response_type):
        if "user_prompt" in data:
            messages = []
            if instructions:
                messages.append({"role": "system", "content": instructions})
            messages.append({"role": "user", "content": data["user_prompt"]})
            response_format = {"type": "json_object"}
            if "response_schema" in data:
                response_format = {
                    "type": "json_schema",
                    "json_schema": {
                        "name": response_type.__name__,
                        "strict": True,
                        "schema": data["response_schema"],
                    },
                }
            completion = self.client.chat.completions.create(
                model=self.model,
                messages=messages,
                response_format=response_format,
                **data.get("options", {}),
            )
            self.last_usage = completion.usage
            return response_type.model_validate_json(completion.choices[0].message.content)

        completion = self.client.chat.completions.parse(
            model=self.model,
            messages=self.messages(instructions, data),
            response_format=response_type,
        )

        self.last_usage = completion.usage
        message = completion.choices[0].message

        if message.parsed is None:
            raise ValueError(message.refusal or "No structured response")

        return message.parsed

    def forecast(self, instructions, data):
        completion = self.client.chat.completions.create(
            model=self.model,
            messages=self.messages(instructions, data),
            **self.forecast_options,
        )
        self.last_usage = completion.usage
        scores = completion.choices[0].logprobs
        if not scores or not scores.content:
            raise ValueError("SeqTest received no token probabilities")

        tokens = scores.content[0].top_logprobs
        return positive_probability({t.token: t.logprob for t in tokens})
