from sim.conversation import SimulatedFeedback, describe_action


def rated_context(events):
    events = tuple(events)
    feedback = events[-1]
    if not isinstance(feedback, SimulatedFeedback):
        return events

    for index, event in enumerate(events[:-1]):
        if feedback.assistant_action == describe_action("speech", event.id):
            return events[:index + 1] + (feedback,)
        if feedback.assistant_action == describe_action("silence", event.id):
            return events[:index] + (feedback,)
    return events


def before_press(public_log, feedback_id, limit_to_rated_action):
    assistant = public_log[0]["speaker"]
    for index, entry in enumerate(public_log):
        if "positive" in entry and entry["id"] == feedback_id:
            if limit_to_rated_action:
                while index and public_log[index - 1].get("speaker") != assistant:
                    index -= 1
            return public_log[:index]
    return public_log


class Learner:
    def __init__(self, method, limit_to_rated_action=False):
        self.limit_to_rated_action = limit_to_rated_action
        self.method = method
        self.accepted = {}
        self.snapshots = []
        self.decisions = []

    @property
    def preferences(self):
        return tuple(self.accepted.values())

    def update(self, events, *, public_log=None):
        feedback = events[-1]
        context = rated_context(events) if self.limit_to_rated_action else tuple(events)
        if "interaction_log" in self.method.prompts:
            dialogue = before_press(public_log, feedback.id, self.limit_to_rated_action)
            changes = self.method.infer(context, self.preferences, forecast_dialogue=dialogue)
        else:
            changes = self.method.infer(context, self.preferences)

        for preference in changes:
            self.accepted[preference.key] = preference
            self.method.on_saved()

        self.snapshots.append({
            "feedback_event_id": feedback.id,
            "preferences": self.preferences,
        })

        details = self.method.diagnostics()

        if details is not None:
            self.decisions.append({
                "feedback_event_id": feedback.id,
                "saved_preferences": changes,
                **details,
            })

        return changes
