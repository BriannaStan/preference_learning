from collections import deque
import threading
from py_trees.behaviour import Behaviour
from py_trees.blackboard import Blackboard
from py_trees.common import Status
from interfaces.msg import Turn


class TurnSubscriber(Behaviour):

    def __init__(self, topic="/turn", busy_check=None):
        super().__init__(name="TurnSubscriber")
        self._topic = topic
        self._busy_check = busy_check
        self._inbox = deque()
        self._guard = threading.Lock()
        Blackboard.set("/turn/event", False)
        Blackboard.set("/turn/speech", "")
        Blackboard.set("/turn/cancel_speech", False)

    def setup(self, **kwargs):
        node = kwargs.get("node")
        self._sub = node.create_subscription(Turn, self._topic, self._on_turn, 10)

    def _on_turn(self, msg):
        if not msg.speech and not msg.cancel_speech:
            return
        with self._guard:
            if msg.cancel_speech:
                self._inbox.clear()
            self._inbox.append(msg)

    def update(self):
        with self._guard:
            if not self._inbox:
                Blackboard.set("/turn/event", False)
                return Status.RUNNING
            head = self._inbox[0]
            if not head.cancel_speech and self._busy_check is not None and self._busy_check():
                Blackboard.set("/turn/event", False)
                return Status.RUNNING
            msg = self._inbox.popleft()

        Blackboard.set("/turn/speech", msg.speech)
        Blackboard.set("/turn/cancel_speech", bool(msg.cancel_speech))
        Blackboard.set("/turn/event", True)
        return Status.SUCCESS


class FlagCondition(Behaviour):

    def __init__(self, label, key, expected):
        super().__init__(name=label)
        self._key = key
        self._expected = expected

    def update(self):
        current = Blackboard.get(self._key)
        return Status.SUCCESS if current == self._expected else Status.FAILURE
