import rclpy
import numpy as np
import torch

import rootutils

from enum import Enum
from dataclasses import dataclass
from typing import Optional

from scipy.interpolate import CubicSpline

from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy
from rclpy.time import Time

from dyn_unicycle_msgs.msg import DynUnicycleCmd, DynUnicycleState

from geo_dyn_unicycle.controller import Controller

from cbf_controller.trajectory import get_circ_traj, get_spiral_traj, get_squircle_traj

ROBOT_DU_CMD_TOPIC = "/du_accel_cmd"
ROBOT_DU_STATE_TOPIC = "/du_state"

CMD_UPDATE_HZ = 30.0

NID_OFFSET = 0.1
NID_KP_GAIN = 0.5
NID_KD_GAIN = 1.0

NUM_HIDDEN_1 = 60
NUM_HIDDEN_2 = 60
PROJ_MODEL_PATH = "models/model.pth"

TRAJ_PERIOD = 20.0
TRAJ_RADIUS = 1.0
TRAJ_SPIRAL_MAG = 0.1
TRAJ_SPIRAL_REPS = 3
TRAJ_SMOOTHING = 0.95
TRAJ_CENTER_X = 0.0
TRAJ_CENTER_Y = 0.0


class ControllerMode(Enum):
    NID = "NID"
    MODEL = "MODEL"


class TrajectoryMode(Enum):
    CIRCLE = "CIRCLE"
    SPIRAL = "SPIRAL"
    SQUIRCLE = "SQUIRCLE"


@dataclass
class TrajectoryInstance:
    pos: np.ndarray
    vel: np.ndarray
    acc: np.ndarray


class DynUnicycleController(Node):
    def __init__(self):
        super().__init__("dyn_unicycle_controller_node")

        # declare parameters

        # behavioral parameters
        self.declare_parameter("ctrl_mode", ControllerMode.NID.value)
        self.declare_parameter("traj_mode", TrajectoryMode.CIRCLE.value)

        # controller parameters
        self.declare_parameter("nid_offset", NID_OFFSET)
        self.declare_parameter("nid_kp_gain", NID_KP_GAIN)
        self.declare_parameter("nid_kd_gain", NID_KD_GAIN)
        self.declare_parameter("proj_model_path", PROJ_MODEL_PATH)

        # trajectory parameters
        self.declare_parameter("traj_period", TRAJ_PERIOD)
        self.declare_parameter("traj_radius", TRAJ_RADIUS)
        self.declare_parameter("traj_spiral_mag", TRAJ_SPIRAL_MAG)
        self.declare_parameter("traj_spiral_reps", TRAJ_SPIRAL_REPS)
        self.declare_parameter("traj_smoothing", TRAJ_SMOOTHING)
        self.declare_parameter("traj_center_x", TRAJ_CENTER_X)
        self.declare_parameter("traj_center_y", TRAJ_CENTER_Y)

        # reads parameters
        self.nid_offset = self.get_parameter("nid_offset").value
        self.nid_kp_gain = self.get_parameter("nid_kp_gain").value
        self.nid_kd_gain = self.get_parameter("nid_kd_gain").value
        self.proj_model_path = self.get_parameter("proj_model_path").value

        self.traj_period = self.get_parameter("traj_period").value
        self.traj_radius = self.get_parameter("traj_radius").value
        self.traj_spiral_mag = self.get_parameter("traj_spiral_mag").value
        self.traj_spiral_reps = self.get_parameter("traj_spiral_reps").value
        self.traj_smoothing = self.get_parameter("traj_smoothing").value
        self.traj_center_x = self.get_parameter("traj_center_x").value
        self.traj_center_y = self.get_parameter("traj_center_y").value

        ctrl_mode_str = self.get_parameter("ctrl_mode").value
        try:
            self.ctrl_mode = ControllerMode(ctrl_mode_str)
        except ValueError:
            raise ValueError(f"unrecognized controller mode: {ctrl_mode_str}")
        self.get_logger().info(f"configured controller mode: {ctrl_mode_str}")

        traj_mode_str = self.get_parameter("traj_mode").value
        try:
            self.traj_mode = TrajectoryMode(traj_mode_str)
        except ValueError:
            raise ValueError(f"unrecognized trajectory mode: {traj_mode_str}")
        self.get_logger().info(f"configured trajectory mode: {traj_mode_str}")

        # sets up communication
        qos_profile = QoSProfile(reliability=ReliabilityPolicy.BEST_EFFORT, depth=1)
        self.robot_du_cmd_publisher = self.create_publisher(
            DynUnicycleCmd,
            ROBOT_DU_CMD_TOPIC,
            qos_profile,
        )
        self.robot_du_state_subscription = self.create_subscription(
            DynUnicycleState,
            ROBOT_DU_STATE_TOPIC,
            self.robot_du_state_callback,
            qos_profile,
        )
        self.accel_cmd_timer = self.create_timer(
            1.0 / CMD_UPDATE_HZ,
            self.accel_cmd_timer_callback,
        )

        # configures controller parameters
        self.state: Optional[DynUnicycleState] = None

        if self.ctrl_mode == ControllerMode.NID:
            self.ctrl_callback = self.nid_ctrl_callback
        elif self.ctrl_mode == ControllerMode.MODEL:
            self.ctrl_model = Controller(
                num_hidden_1=NUM_HIDDEN_1,
                num_hidden_2=NUM_HIDDEN_2,
            )

            # gets the true path on disk
            proj_root = rootutils.find_root(
                search_from=__file__, indicator=".project-root"
            )
            self.model_path = proj_root / self.proj_model_path

            saved_chkpt = torch.load(self.model_path)
            self.ctrl_model.load_state_dict(saved_chkpt["model"])
            self.ctrl_callback = self.model_ctrl_callback
        else:
            raise NotImplementedError()

        if self.traj_mode == TrajectoryMode.CIRCLE:
            self.traj_x, self.traj_y = get_circ_traj(
                self.traj_period,
                self.traj_radius,
                self.traj_center_x,
                self.traj_center_y,
            )
        elif self.traj_mode == TrajectoryMode.SPIRAL:
            self.traj_x, self.traj_y = get_spiral_traj(
                self.traj_period,
                self.traj_radius,
                self.traj_spiral_mag,
                self.traj_spiral_reps,
                self.traj_center_x,
                self.traj_center_y,
            )
        elif self.traj_mode == TrajectoryMode.SQUIRCLE:
            self.traj_x, self.traj_y = get_squircle_traj(
                self.traj_period,
                self.traj_radius,
                self.traj_smoothing,
                self.traj_center_x,
                self.traj_center_y,
            )
        else:
            raise NotImplementedError()

        # reference point for trajectory generation
        self.t0 = self.get_clock().now()

    def robot_du_state_callback(self, msg: DynUnicycleState):
        self.state = msg

    def accel_cmd_timer_callback(self):
        if self.state is None:
            return

        t_secs = (self.get_clock().now() - self.t0).nanoseconds / 1e9
        inst = TrajectoryInstance(
            pos=np.array(
                [
                    self.traj_x(t_secs),
                    self.traj_y(t_secs),
                ]
            ),
            vel=np.array(
                [
                    self.traj_x.derivative()(t_secs),
                    self.traj_y.derivative()(t_secs),
                ]
            ),
            acc=np.array(
                [
                    self.traj_x.derivative(2)(t_secs),
                    self.traj_y.derivative(2)(t_secs),
                ]
            ),
        )

        # generate controls
        u_controls = self.ctrl_callback(self.state, inst)
        controls_msg = DynUnicycleCmd()
        controls_msg.lin_accel = u_controls[0]
        controls_msg.ang_accel = u_controls[1]
        self.robot_du_cmd_publisher.publish(controls_msg)

    def nid_ctrl_callback(
        self,
        state: DynUnicycleState,
        traj: TrajectoryInstance,
    ) -> np.ndarray:
        transf_mat = np.array(
            [
                [np.cos(state.ang), -self.nid_offset * np.sin(state.ang)],
                [np.sin(state.ang), self.nid_offset * np.cos(state.ang)],
            ]
        )

        point_pos = np.array(
            [
                state.x,
                state.y,
            ]
        ) + self.nid_offset * np.array([np.cos(state.ang), np.sin(state.ang)])
        point_vel = transf_mat @ np.array([state.lin_vel, state.ang_vel])

        nl_dyn_term = np.array(
            [
                -state.lin_vel * np.sin(state.ang) * state.ang_vel
                - self.nid_offset * np.cos(state.ang) * state.ang_vel**2,
                state.lin_vel * np.cos(state.ang) * state.ang_vel
                - self.nid_offset * np.sin(state.ang) * state.ang_vel**2,
            ]
        )

        err_vel = traj.vel - point_vel
        err_pos = traj.pos - point_pos

        u_controls = np.linalg.inv(transf_mat) @ (
            -nl_dyn_term
            + traj.acc
            + (self.nid_kd_gain * np.eye(2)) @ err_vel
            + (self.nid_kp_gain * np.eye(2)) @ err_pos
        )
        return u_controls

    def model_ctrl_callback(
        self,
        state: DynUnicycleState,
        traj: TrajectoryInstance,
    ):
        du_state = np.array(
            [
                state.x,
                state.y,
                state.ang,
                state.lin_vel,
                state.ang_vel,
            ]
        )

        # only need a single input not a full batch
        u_controls = self.ctrl_model(
            torch.from_numpy(du_state[np.newaxis, :]),
            torch.from_numpy(traj.pos[np.newaxis, :]),
            torch.from_numpy(traj.vel[np.newaxis, :]),
            torch.from_numpy(traj.acc[np.newaxis, :]),
        )[0, :]

        return u_controls.detach().numpy()


def main(args=None):
    rclpy.init()
    node = DynUnicycleController()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()
