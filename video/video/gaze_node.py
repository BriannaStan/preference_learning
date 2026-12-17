import math
import time
import numpy as np
import rclpy
from rclpy.node import Node
from std_msgs.msg import String


NOSE = 5
LEFT_EAR = 8
RIGHT_EAR = 9


def _cos_angle_2d(vx, vy, tx, ty):
    denom = math.hypot(vx, vy) * math.hypot(tx, ty)
    return (vx * tx + vy * ty) / denom if denom else -1.0


def _head_pose(obj):
    kps = obj.skeleton_3d.keypoints
    nose = np.asarray(kps[NOSE].kp, dtype=float)
    l_ear = np.asarray(kps[LEFT_EAR].kp, dtype=float)
    r_ear = np.asarray(kps[RIGHT_EAR].kp, dtype=float)
    if not np.all(np.isfinite([nose, l_ear, r_ear])) or not np.any(nose):
        return None
    return nose, nose - 0.5 * (l_ear + r_ear)


def _target_for(pos, forward, other_pos, threshold=0.75):
    to_robot = _cos_angle_2d(forward[0], forward[1], -pos[0], -pos[1])
    to_other = _cos_angle_2d(
        forward[0], forward[1], other_pos[0] - pos[0], other_pos[1] - pos[1]
    )
    if to_robot >= threshold and to_robot >= to_other:
        return 'robot'
    if to_other >= threshold:
        return 'other'
    return None


class GazeNode(Node):

    def __init__(self):
        super().__init__('gaze_node')
        from zed_msgs.msg import ObjectsStamped

        self.declare_parameter('skeletons_topic', '/zed/zed_node/body_trk/skeletons')
        self.declare_parameter('output_topic', '/gaze')
        self.declare_parameter('hold_ms', 700)
        self.declare_parameter('speaker_labels', ['Speaker 1', 'Speaker 2'])

        skeletons_topic = self.get_parameter('skeletons_topic').value
        output_topic = self.get_parameter('output_topic').value
        self.hold_s = self.get_parameter('hold_ms').value / 1000.0
        labels = list(self.get_parameter('speaker_labels').value)
        self.label_a, self.label_b = labels[0], labels[1]

        self._candidate = None
        self._candidate_since = 0.0
        self._active_state = None

        self.publisher = self.create_publisher(String, output_topic, 10)
        self.subscription = self.create_subscription(
            ObjectsStamped, skeletons_topic, self.skeletons_callback, 10
        )

    def _classify(self, msg):
        heads = []
        for obj in msg.objects:
            if not obj.skeleton_available:
                continue
            pose = _head_pose(obj)
            if pose is not None:
                heads.append(pose)
        if len(heads) < 2:
            return None

        heads.sort(key=lambda item: np.linalg.norm(item[0][:2]))
        (pos_a, fwd_a), (pos_b, fwd_b) = sorted(
            heads[:2], key=lambda item: item[0][1], reverse=True
        )

        look_a = _target_for(pos_a, fwd_a, pos_b)
        look_b = _target_for(pos_b, fwd_b, pos_a)

        if look_a == 'robot' and look_b == 'robot':
            return f'{self.label_a} and {self.label_b} looking at robot'
        if look_a == 'other' and look_b == 'other':
            return f'{self.label_a} and {self.label_b} looking at each other'
        if look_a == 'other':
            return f'{self.label_a} looking at {self.label_b}'
        if look_b == 'other':
            return f'{self.label_b} looking at {self.label_a}'
        return None

    def skeletons_callback(self, msg):
        now = time.monotonic()
        state = self._classify(msg)

        if state != self._candidate:
            self._candidate = state
            self._candidate_since = now

        if state == self._active_state:
            return

        if state is None or now - self._candidate_since >= self.hold_s:
            if self._active_state is not None:
                self._publish(f'[Gaze stopped: {self._active_state}]')
            self._active_state = state
            if state is not None:
                self._publish(f'[Gaze started: {state}]')

    def _publish(self, event_text):
        self.get_logger().info(event_text)
        self.publisher.publish(String(data=event_text))


def main(args=None):
    rclpy.init(args=args)
    node = None
    try:
        node = GazeNode()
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
