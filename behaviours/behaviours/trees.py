import rclpy
from py_trees_ros.trees import BehaviourTree


class TreeRunner:

    def __init__(self, root):
        self._tree = BehaviourTree(root=root)

    def spin(self, timeout_s=15.0, tick_ms=50):
        rclpy.init()
        try:
            self._tree.setup(timeout=timeout_s)
            self._tree.tick_tock(period_ms=tick_ms)
            rclpy.spin(self._tree.node)
        except KeyboardInterrupt:
            pass
        finally:
            self._tree.shutdown()
            if rclpy.ok():
                rclpy.shutdown()
