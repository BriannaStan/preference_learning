import os
from contextlib import contextmanager

from google import genai
from openai import OpenAI

from preferences.cache import CachedProvider, open_cache
from preferences.gemini import GeminiProvider
from preferences.openai import OpenAIProvider


@contextmanager
def open_provider(config):
    with open_single_provider(config) as provider:
        if "forecast_provider" not in config or "seqtest" not in config.get("methods", {}):
            yield provider
            return

        settings = config["forecast_provider"].copy()
        settings["sample_id"] = config.get("sample_id", 1)
        settings["cache_only"] = config.get("cache_only", False)
        with open_single_provider(settings) as scorer:
            if isinstance(provider, CachedProvider):
                scorer.requests = provider.requests
            forecast = config["methods"]["seqtest"]["prompts"]["forecast"]
            scorer.stages = {forecast: "forecast", None: "forecast"}
            provider.forecast_provider = scorer
            yield provider


@contextmanager
def open_single_provider(config):
    name = config["provider"]

    with open_cache() as db:
        if config.get("cache_only", False):
            yield CachedProvider(None, db, config)
            return

        if name == "transformers":
            from preferences.transformers_scorer import TransformersScorer

            yield CachedProvider(TransformersScorer(config), db, config)
            return

        if name == "ollama":
            import httpx
            from preferences.ollama_scorer import OllamaScorer

            with httpx.Client(base_url=config["base_url"], timeout=120, trust_env=False) as client:
                yield CachedProvider(OllamaScorer(client, config), db, config)
            return

        model = config["model"]
        if name == "gemini":
            client = genai.Client()
            provider = GeminiProvider(client, model)
        elif name == "openai":
            key = os.environ[config["api_key_env"]] if "api_key_env" in config else "local"
            client = OpenAI(base_url=config["base_url"], api_key=key)
            provider = OpenAIProvider(client, model, config.get("options"))
        else:
            raise ValueError(f"Unknown provider: {name}")

        with client:
            yield CachedProvider(provider, db, config)
