import rclpy
from rclpy.node import Node
import sounddevice as sd
from std_msgs.msg import UInt8MultiArray

from .high_pass_filter import HighPassFilter


class CaptureNode(Node):

    def __init__(self):
        super().__init__('capture_node')

        self.declare_parameter('device', '')
        self.declare_parameter('sample_rate', 48000)
        self.declare_parameter('input_channels', 2)
        self.declare_parameter('selected_channels', [0, 1])
        self.declare_parameter('chunk_ms', 20)
        self.declare_parameter('output_topic', '/audio/participants')
        self.declare_parameter('high_pass_hz', 80.0)

        self.device = self.get_parameter('device').value
        self.sample_rate = self.get_parameter('sample_rate').value
        self.input_channels = self.get_parameter('input_channels').value
        self.selected_channels = list(self.get_parameter('selected_channels').value)
        chunk_ms = self.get_parameter('chunk_ms').value
        self.output_topic = self.get_parameter('output_topic').value
        self.frames_per_chunk = self.sample_rate * chunk_ms // 1000
        cutoff_hz = self.get_parameter('high_pass_hz').value
        self.high_pass = HighPassFilter(self.sample_rate, len(self.selected_channels), cutoff_hz)
        self.get_logger().info(f'microphone high-pass: {cutoff_hz:g} Hz' if cutoff_hz
                               else 'microphone high-pass: disabled')

        self.publisher = self.create_publisher(UInt8MultiArray, self.output_topic, 10)
        self.stream = None

    def audio_callback(self, raw, frames, time_info, status):
        samples = raw[:, self.selected_channels]
        samples = self.high_pass.process(samples)
        msg = UInt8MultiArray()
        msg.data = list(samples.astype('int16', copy=False).tobytes())
        self.publisher.publish(msg)

    def start_capture(self):
        self.high_pass.reset()
        self.stream = sd.InputStream(
            device=self.device,
            samplerate=self.sample_rate,
            channels=self.input_channels,
            dtype='int16',
            blocksize=self.frames_per_chunk,
            callback=self.audio_callback
        )
        self.stream.start()

    def stop_capture(self):
        stream = self.stream
        self.stream = None
        if stream is not None:
            stream.stop()
            stream.close()


def main(args=None):
    rclpy.init(args=args)
    node = None
    try:
        node = CaptureNode()
        node.start_capture()
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        if node is not None:
            node.stop_capture()
            node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
