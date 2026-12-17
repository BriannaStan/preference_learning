import numpy as np
import rclpy
from rclpy.node import Node
from std_msgs.msg import Bool, UInt8MultiArray

from interfaces.msg import ParticipationAll, ParticipationIndividual
from .individual_channel_data import IndividualChannelData


class AudioProcessingNode(Node):
    def __init__(self):
        super().__init__('audio_processing')
        self.declare_parameter('output_topic', '/voice_activity/channels')
        self.declare_parameter('vad_critic', 3)
        self.declare_parameter('audio_in', '/audio')
        self.declare_parameter('sample_rate', 16000)
        self.declare_parameter('channel_count', 1)
        self.declare_parameter('vad_frame_ms', 20)
        self.declare_parameter('tts_min_db', -40.0)

        self._output_topic = self.get_parameter('output_topic').value
        self._vad_criticality_level = self.get_parameter('vad_critic').value
        self._audio_in = self.get_parameter('audio_in').value
        self.RATE = self.get_parameter('sample_rate').value
        self._channel_count = self.get_parameter('channel_count').value
        self._vad_frame_ms = self.get_parameter('vad_frame_ms').value
        self._tts_min_db = self.get_parameter('tts_min_db').value
        self.CHUNK_SIZE = self.RATE * self._vad_frame_ms // 1000
        self._tts_speaking = False
        self._tts_stopped_at = 0.0

        self._publisher = self.create_publisher(ParticipationAll, self._output_topic, 1)
        self._pending_audio = np.empty((0, self._channel_count), dtype=np.int16)

        self.channel_audio_processing = [
            IndividualChannelData(
                self._vad_criticality_level,
                i,
                sample_rate=self.RATE,
                vad_frame_ms=self._vad_frame_ms,
            )
            for i in range(self._channel_count)
        ]
        self._audio_sub = self.create_subscription(UInt8MultiArray, self._audio_in, self._audio_recv, 10)
        self._tts_sub = self.create_subscription(Bool, '/tts_speaking', self._tts_recv, 10)

    def _tts_recv(self, msg):
        self._tts_speaking = msg.data
        if not msg.data:
            self._tts_stopped_at = self.get_clock().now().nanoseconds / 1e9

    def _audio_recv(self, msg):
        data = bytes(msg.data)
        if not data:
            return

        time_received = self.get_clock().now().nanoseconds / 1e9
        samples = np.frombuffer(data, dtype='int16').reshape(-1, self._channel_count)
        self._pending_audio = np.concatenate((self._pending_audio, samples), axis=0)
        frame_count = self._pending_audio.shape[0] // self.CHUNK_SIZE
        if frame_count == 0:
            return
        in_tts = self._tts_speaking or (time_received - self._tts_stopped_at < 0.3)
        threshold = self._tts_min_db if in_tts else None
        for frame_index in range(frame_count):
            start = frame_index * self.CHUNK_SIZE
            frame = self._pending_audio[start:start + self.CHUNK_SIZE]
            for i, channel in enumerate(self.channel_audio_processing):
                chunk = frame[:, i].astype('int16', copy=False).tobytes()
                channel._compute_vad(chunk, min_db=threshold)
                channel.compute_vad_second()
            self._publish_participation()
        self._pending_audio = self._pending_audio[frame_count * self.CHUNK_SIZE:].copy()

    def _publish_participation(self):
        stamp = self.get_clock().now().to_msg()
        msg = ParticipationAll()
        msg.header.stamp = stamp
        for channel in self.channel_audio_processing:
            individual = ParticipationIndividual()
            individual.header.stamp = stamp
            individual.id = channel.channel
            individual.is_active = channel.triggered
            msg.data.append(individual)
        self._publisher.publish(msg)


def main(args=None):
    rclpy.init(args=args)
    node = None
    try:
        node = AudioProcessingNode()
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
