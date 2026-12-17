from interfaces.action import Speak
import rclpy
from rclpy.action import ActionServer, CancelResponse, GoalResponse
from rclpy.node import Node
from rclpy.callback_groups import ReentrantCallbackGroup
from rclpy.executors import MultiThreadedExecutor
from std_msgs.msg import Bool
import threading
from .speaker import PocketStreamPlayer


class SpeechSynthesisNode(Node):

    def __init__(self):
        super().__init__("tts")
        voice = self.declare_parameter("voice", "alba").value
        device = self.declare_parameter("output_device", "default").value
        rate = self.declare_parameter("output_sample_rate", 0).value

        self.get_logger().info("loading pocket tts")
        self._player = PocketStreamPlayer(
            voice_name=voice, target_device=device, target_rate=rate
        )
        self._active_pub = self.create_publisher(Bool, "/tts_speaking", 10)
        self._serial_lock = threading.Lock()
        self._closing = threading.Event()
        self._action_srv = ActionServer(
            self,
            Speak,
            "/speech",
            execute_callback=self._on_goal,
            goal_callback=self._check_goal,
            cancel_callback=self._check_cancel,
            callback_group=ReentrantCallbackGroup(),
        )
        self.get_logger().info(
            f"tts ready ({self._player.model_rate:g}hz -> {self._player.output_rate:g}hz)"
        )

    @staticmethod
    def _check_goal(req):
        return GoalResponse.ACCEPT if req.text.strip() else GoalResponse.REJECT

    @staticmethod
    def _check_cancel(_handle):
        return CancelResponse.ACCEPT

    def _on_goal(self, handle):
        with self._serial_lock:
            self._active_pub.publish(Bool(data=True))
            try:
                completed = self._player.play_utterance(
                    handle.request.text,
                    should_abort=lambda: handle.is_cancel_requested or self._closing.is_set(),
                )
            except Exception as err:
                self.get_logger().error(f"speech error: {err}")
                handle.abort()
                return Speak.Result(success=False)
            finally:
                self._active_pub.publish(Bool(data=False))

        if completed:
            handle.succeed()
            return Speak.Result(success=True)
        if handle.is_cancel_requested:
            handle.canceled()
        else:
            handle.abort()
        return Speak.Result(success=False)

    def destroy_node(self):
        self._closing.set()
        self._action_srv.destroy()
        self._player.shutdown()
        return super().destroy_node()


def main(args=None):
    rclpy.init(args=args)
    srv_node = SpeechSynthesisNode()
    pool = MultiThreadedExecutor()
    pool.add_node(srv_node)
    try:
        pool.spin()
    except KeyboardInterrupt:
        pass
    finally:
        pool.shutdown()
        srv_node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
