from py_trees.behaviour import Behaviour
from py_trees.blackboard import Blackboard
from py_trees.common import Status
from rclpy.action import ActionClient
from interfaces.action import Speak


class SpeakActionClient(Behaviour):

    def __init__(self, text_key="/turn/speech", action_topic="/speech"):
        super().__init__(name="SpeakActionClient")
        self._text_key = text_key
        self._action_topic = action_topic
        self._client = None
        self._goal_future = None
        self._result_future = None
        self._goal_handle = None

    def setup(self, **kwargs):
        node = kwargs.get("node")
        self._client = ActionClient(node, Speak, self._action_topic)
        self._client.wait_for_server(timeout_sec=15.0)

    def initialise(self):
        self._goal_handle = None
        self._result_future = None
        text = (Blackboard.get(self._text_key) or "").strip()
        goal = Speak.Goal(text=text)
        self._goal_future = self._client.send_goal_async(goal)
        self._goal_future.add_done_callback(self._on_goal_response)

    def _on_goal_response(self, future):
        handle = future.result()
        if future is not self._goal_future:
            if handle is not None and handle.accepted:
                handle.cancel_goal_async()
            return
        if handle is None or not handle.accepted:
            self._goal_future = None
            return
        self._goal_handle = handle
        self._result_future = handle.get_result_async()

    def update(self):
        if self._goal_future is None:
            return Status.FAILURE
        if self._result_future is not None and self._result_future.done():
            return Status.SUCCESS
        return Status.RUNNING

    def terminate(self, new_status):
        if new_status == Status.INVALID and self._goal_handle is not None:
            self._goal_handle.cancel_goal_async()
        self._goal_future = None
        self._result_future = None
        self._goal_handle = None
