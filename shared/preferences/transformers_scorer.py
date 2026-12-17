import json
from functools import lru_cache
from threading import Lock

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from .provider import positive_probability


device_lock = Lock()


@lru_cache(maxsize=1)
def load_model(name, revision, device, label_text=("0", "1")):
    settings = dict(revision=revision, local_files_only=True)
    tokenizer = AutoTokenizer.from_pretrained(name, **settings)
    model = AutoModelForCausalLM.from_pretrained(name, dtype=torch.bfloat16, **settings)
    model.to(device).eval()
    labels = [tokenizer.encode(label, add_special_tokens=False) for label in label_text]
    weights = model.get_output_embeddings().weight[[label[0] for label in labels]].float()
    return tokenizer, model, weights


def render(instructions, data, template=None):
    content = json.dumps(data, ensure_ascii=False)
    if template:
        return template.format(instructions=instructions, content=content)
    return (
        f"<bos><|turn>system\n{instructions.strip()}<turn|>\n"
        f"<|turn>user\n{content}<turn|>\n<|turn>model\n"
    )


class TransformersScorer:
    def __init__(self, config):
        self.model = config["model"]
        self.revision = config["revision"]
        self.device = config["device"]
        self.template = config.get("template")
        self.labels = tuple(config.get("labels", ["0", "1"]))

    @torch.inference_mode()
    def forecast(self, instructions, data):
        with device_lock:
            tokenizer, model, weights = load_model(self.model, self.revision, self.device, self.labels)
            if self.device == "mps":
                torch.mps.empty_cache()
            prompt = render(instructions, data, self.template)
            inputs = tokenizer.encode(prompt, add_special_tokens=False, return_tensors="pt")
            hidden = model.model(input_ids=inputs.to(self.device), use_cache=False).last_hidden_state
            logits = weights @ hidden[0, -1].float()
            cap = model.config.get_text_config().final_logit_softcapping
            if cap:
                logits = cap * torch.tanh(logits / cap)
            negative, positive = logits.tolist()
            return positive_probability({"0": negative, "1": positive})
