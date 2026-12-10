import rootutils
import rclpy

from rclpy.node import Node
from rclpy.time import Time


class ScratchNode(Node):
    def __init__(self):
        super().__init__("scratch_node")

        proj_root = rootutils.find_root(search_from=__file__, indicator=".project-root")
        self.get_logger().info(f"proj_root: {proj_root}")

        self.create_timer(5.0, self.timer_callback)
        # print(f"proj_root: {proj_root}")

        self.t0 = self.get_clock().now()

    def timer_callback(self):
        d = self.get_clock().now() - self.t0
        self.get_logger().info(f"current duration: {d.nanoseconds / 1e9}")

        


def main(args=None):
    rclpy.init(args=args)
    node = ScratchNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()
