import json

from .provider import positive_probability


class OllamaScorer:
    def __init__(self, client, config):
        self.client = client
        self.config = config

    def forecast(self, instructions, data):
        prompt = self.config["template"].format(
            instructions=instructions, content=json.dumps(data, ensure_ascii=False)
        )
        response = self.client.post("/api/generate", json={
            "model": self.config["model"], "prompt": prompt,
            "raw": True, "stream": False, "think": False,
            "logprobs": True, "top_logprobs": 20,
            "options": {**self.config["options"], "num_predict": 1},
        })
        tokens = response.raise_for_status().json()["logprobs"][0]["top_logprobs"]
        scores = {t["token"]: t["logprob"] for t in tokens}
        negative, positive = self.config["labels"]
        if negative not in scores or positive not in scores:
            raise ValueError(f"Ollama did not return both {negative!r} and {positive!r} in the top 20")
        return positive_probability({"0": scores[negative], "1": scores[positive]})
