from functools import partial
from interfaces.msg import ButtonFeedback
import rclpy
from rclpy.node import Node
from std_msgs.msg import Bool


class ButtonFeedbackNode(Node):

    def __init__(self):
        super().__init__('button_feedback')

        self.button_positive = {1: True, 3: False}
        self.button_pressed = {1: False, 3: False}
        self.subscriptions_list = [
            self.create_subscription(
                Bool, f'/button{button_id}/state',
                partial(self.on_button_state, button_id), 10,
            )
            for button_id in self.button_positive
        ]
        self.button_feedback_pub = self.create_publisher(ButtonFeedback, '/button_feedback', 10)

    def on_button_state(self, button_id, msg):
        was_pressed = self.button_pressed[button_id]
        self.button_pressed[button_id] = msg.data
        if msg.data and not was_pressed:
            self.report_feedback(button_id)

    def report_feedback(self, button_id):
        feedback = ButtonFeedback()
        feedback.header.stamp = self.get_clock().now().to_msg()
        feedback.button_id = button_id
        feedback.positive = self.button_positive[button_id]
        self.button_feedback_pub.publish(feedback)

        rating = 'positive' if feedback.positive else 'negative'
        self.get_logger().info(f'button {button_id}: {rating}')


def main(args=None):
    rclpy.init(args=args)
    node = ButtonFeedbackNode()

    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
