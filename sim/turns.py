import random


class TurnSelector:
    def __init__(self, policy, seed, *, turn_choices=None):
        self.policy = policy
        self.rng = random.Random(f"turns:{seed}")
        self.turn_choices = iter(turn_choices) if turn_choices is not None else None

    def choose(self, conversation):
        if conversation.is_over():
            return None

        names = conversation.scenario["participants"]
        active = names
        if conversation.min_duration_seconds is None:
            active = [name for name in names if not conversation.finished[name]]
        last = conversation.last_participant

        if self.policy == "random":
            return self.rng.choice(active)

        if self.policy == "hybrid" and (conversation.robot_spoke or last is None):
            if self.turn_choices is not None:
                return next(self.turn_choices)
            return self.rng.choice(active)

        if self.policy in ("alternating", "hybrid"):
            if last is None:
                return active[0]

            start = names.index(last) + 1
            for name in names[start:] + names[:start]:
                if name in active:
                    return name

        if self.policy == "contextual":
            if conversation.robot_addressee in active:
                return conversation.robot_addressee

            if not conversation.robot_spoke and conversation.last_addressee in active:
                return conversation.last_addressee

            if conversation.robot_addressee is None and conversation.asked_robot:
                if last in active:
                    return last

            return self.rng.choice(active)

        raise ValueError(f"Unknown turn policy: {self.policy}")
