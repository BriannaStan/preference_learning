import threading
from py_trees.behaviour import Behaviour
from py_trees.blackboard import Blackboard
from py_trees.common import Status
from py_trees.decorators import Decorator
from std_msgs.msg import Bool


class BargeInMonitor(Behaviour):

    def __init__(self, topic="/voice_active", key="/turn/barge_in", hold_ticks=3):
        super().__init__(name="BargeInMonitor")
        self._topic = topic
        self._key = key
        self._hold_ticks = hold_ticks
        self._voice_active = False
        self._active_ticks = 0
        self._guard = threading.Lock()
        Blackboard.set(self._key, False)

    def setup(self, **kwargs):
        node = kwargs.get("node")
        self._sub = node.create_subscription(Bool, self._topic, self._on_voice, 10)

    def _on_voice(self, msg):
        with self._guard:
            self._voice_active = bool(msg.data)

    def update(self):
        with self._guard:
            is_speaking = self._voice_active
        self._active_ticks = (self._active_ticks + 1) if is_speaking else 0
        Blackboard.set(self._key, self._active_ticks == self._hold_ticks)
        return Status.RUNNING


class ResetWhenFlagged(Decorator):

    def __init__(self, child, flag_key="/turn/event"):
        super().__init__(name="ResetWhenFlagged", child=child)
        self._flag_key = flag_key

    def update(self):
        return self.decorated.status

    def tick(self):
        if self.status == Status.RUNNING and bool(Blackboard.get(self._flag_key)):
            self.decorated.stop(Status.INVALID)
        for node in super().tick():
            yield node


class AbortWhenFlagged(Decorator):

    def __init__(self, child, flag_key="/turn/barge_in"):
        super().__init__(name="AbortWhenFlagged", child=child)
        self._flag_key = flag_key

    def update(self):
        return self.decorated.status

    def tick(self):
        if self.status == Status.RUNNING and bool(Blackboard.get(self._flag_key)):
            self.stop(Status.SUCCESS)
            yield self
        else:
            for node in super().tick():
                yield node
