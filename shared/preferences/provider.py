from abc import ABC, abstractmethod
from math import exp

from pydantic import BaseModel

class Provider(ABC):

    @abstractmethod
    def generate[T: BaseModel](self, instructions: str, data: dict, response_type: type[T]) -> T:
        pass

    def forecast(self, instructions: str, data: dict) -> float:
        raise NotImplementedError("SeqTest needs feedback token probabilities")


def positive_probability(logprobs):
    largest = max(logprobs["0"], logprobs["1"])
    negative = exp(logprobs["0"] - largest)
    positive = exp(logprobs["1"] - largest)
    probability = positive / (positive + negative)
    return min(max(probability, 1e-6), 1 - 1e-6)
