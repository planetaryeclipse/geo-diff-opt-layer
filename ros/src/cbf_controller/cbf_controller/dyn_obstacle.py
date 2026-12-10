from enum import Enum
from typing import Optional

import numpy as np
import rclpy

from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy
from geometry_msgs.msg import PoseStamped, Twist, Pose

from scipy.spatial.transform import Rotation

from dyn_unicycle_msgs.msg import DynObstacleState

from cbf_controller.trajectory import get_stationary_traj, get_circ_traj

OBSTACLE_ROBOT_NUM = 1

ROBOT_POSE_TOPIC = "/vrpn_mocap/dji_robot_{robot_num}/pose"
ROBOT_CMD_VEL_TOPIC = "/robot{robot_num}/cmd_vel"

DYN_OBSTACLE_STATE_TOPIC = "/dyn_obstacle_state"

CMD_UPDATE_HZ = 30.0

TRAJ_CENTER_X = 0.0
TRAJ_CENTER_Y = 0.0

TRAJ_CIRCULAR_PERIOD = 20.0
TRAJ_CIRCULAR_RADIUS = 0.5

KP_GAIN = 0.5
KD_GAIN = 1.0


class ObstacleMode(Enum):
    STATIONARY = "STATIONARY"
    CIRCULAR = "CIRCULAR"


class DynObstacleNode(Node):
    def __init__(self):
        super().__init__("dyn_obstacle_node")

        # declare parameters
        self.declare_parameter("robot_num", OBSTACLE_ROBOT_NUM)
        self.declare_parameter("obstacle_mode", ObstacleMode.STATIONARY.value)

        self.declare_parameter("traj_center_x", TRAJ_CENTER_X)
        self.declare_parameter("traj_center_y", TRAJ_CENTER_Y)
        self.declare_parameter("traj_circular_period", TRAJ_CIRCULAR_PERIOD)
        self.declare_parameter("traj_circular_radius", TRAJ_CIRCULAR_RADIUS)

        self.declare_parameter("kp_gain", KP_GAIN)
        self.declare_parameter("kd_gain", KD_GAIN)

        # reads parameters
        self.robot_num = self.get_parameter("robot_num").value
        mode_str = self.get_parameter("obstacle_mode").value
        try:
            self.obstacle_mode = ObstacleMode(mode_str)
        except ValueError:
            raise ValueError(f"unrecognized obstacle mode: {mode_str}")
        self.get_logger().info(f"configured obstacle mode: {mode_str}")

        self.traj_center_x = self.get_parameter("traj_center_x").value
        self.traj_center_y = self.get_parameter("traj_center_y").value
        self.traj_circular_period = self.get_parameter("traj_circular_period").value
        self.traj_circular_radius = self.get_parameter("traj_circular_radius").value

        self.kp_gain = self.get_parameter("kp_gain").value
        self.kd_gain = self.get_parameter("kd_gain").value

        # sets up communication
        qos_profile = QoSProfile(reliability=ReliabilityPolicy.BEST_EFFORT, depth=1)
        self.robot_pose_subscription = self.create_subscription(
            PoseStamped,
            ROBOT_POSE_TOPIC.format(robot_num=self.robot_num),
            self.robot_pose_callback,
            qos_profile,
        )
        self.robot_vel_cmd_publisher = self.create_publisher(
            Twist,
            ROBOT_CMD_VEL_TOPIC.format(robot_num=self.robot_num),
            qos_profile,
        )

        self.cmd_timer = self.create_timer(1.0 / CMD_UPDATE_HZ, self.cmd_timer_callback)
        self.dyn_obstacle_state_publisher = self.create_publisher(
            DynObstacleState,
            DYN_OBSTACLE_STATE_TOPIC.format(robot_num=self.robot_num),
            qos_profile,
        )

        if self.obstacle_mode == ObstacleMode.STATIONARY:
            self.traj_x, self.traj_y = get_stationary_traj(
                self.traj_center_x,
                self.traj_center_y,
            )
        elif self.obstacle_mode == ObstacleMode.CIRCULAR:
            self.traj_x, self.traj_y = get_circ_traj(
                self.traj_circular_period,
                self.traj_circular_radius,
                self.traj_center_x,
                self.traj_center_y,
            )

        self.pos: Optional[np.ndarray] = None
        self.vel: Optional[np.ndarray] = None

        # reference point for trajectory generation
        self.t0 = self.get_clock().now()

    def cmd_timer_callback(self):
        if self.pos is None or self.vel is None:
            return

        t_secs = (self.get_clock().now() - self.t0).nanoseconds / 1e9

        # computes the desired acceleration along principal axes
        pos_ref = np.array([self.traj_x(t_secs), self.traj_y(t_secs)])
        vel_ref = np.array(
            [
                self.traj_x.derivative()(t_secs),
                self.traj_y.derivative()(t_secs),
            ]
        )
        acc_ref = np.array(
            [
                self.traj_x.derivative(2)(t_secs),
                self.traj_y.derivative(2)(t_secs),
            ]
        )

        acc = (
            -self.kd_gain * (self.vel - vel_ref)
            - self.kp_gain * (self.pos - pos_ref)
            + acc_ref
        )

        # integrates the acceleration in the global sense
        self.vel += acc * (1.0 / CMD_UPDATE_HZ)

        # computes the updated velocity in the robot frame
        rot_mat = np.array(
            [
                [np.cos(self.ang), -np.sin(self.ang)],
                [np.sin(self.ang), np.cos(self.ang)],
            ]
        )
        vec_aligned = rot_mat.T @ self.vel

        cmd_msg = Twist()
        cmd_msg.linear.x = vec_aligned[0]
        cmd_msg.linear.y = vec_aligned[1]
        self.robot_vel_cmd_publisher.publish(cmd_msg)

        state_msg = DynObstacleState()
        state_msg.x = self.pos[0]
        state_msg.y = self.pos[1]
        state_msg.vx = self.vel[0]
        state_msg.vy = self.vel[1]
        state_msg.ax = acc[0]
        state_msg.ay = acc[1]
        self.dyn_obstacle_state_publisher.publish(state_msg)

    def robot_pose_callback(self, msg: PoseStamped):
        self.pos = np.array([msg.pose.position.x, msg.pose.position.y])
        self.ang = Rotation.from_quat(
            [
                msg.pose.orientation.w,
                msg.pose.orientation.x,
                msg.pose.orientation.y,
                msg.pose.orientation.z,
            ],
            scalar_first=True,
        ).as_euler("xyz", degrees=False,)[2]

        if self.vel is None:
            self.vel = np.zeros_like(self.pos)


def main(args=None):
    rclpy.init()
    node = DynObstacleNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
