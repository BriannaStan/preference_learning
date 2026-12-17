import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Image


class VideoCaptureNode(Node):

    def __init__(self):
        super().__init__('video_capture')
        self.declare_parameter('input_topic', '/zed/zed_node/rgb/image_rect_color')
        self.declare_parameter('output_topic', '/video/rgb')
        self.declare_parameter('fps', 5.0)

        input_topic = self.get_parameter('input_topic').value
        output_topic = self.get_parameter('output_topic').value
        self._min_interval = 1.0 / self.get_parameter('fps').value
        self._last_sent = 0.0

        self.publisher = self.create_publisher(Image, output_topic, 10)
        self.subscription = self.create_subscription(
            Image, input_topic, self.image_callback, 10
        )

    def image_callback(self, msg):
        now = self.get_clock().now().nanoseconds / 1e9
        if now - self._last_sent < self._min_interval:
            return
        self._last_sent = now
        self.publisher.publish(msg)


def main(args=None):
    rclpy.init(args=args)
    node = None
    try:
        node = VideoCaptureNode()
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        if node is not None:
            node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
