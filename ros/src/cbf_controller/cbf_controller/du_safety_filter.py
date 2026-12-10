from dmol.diff_mfld.connection.methods.geod_log_diff import LogMapCovarMethod
from dmol.diff_mfld.connection.methods.methods import (
    DistanceMethod,
    ExpMapMethod,
    GeodParlTranspMethod,
    LogMapMethod,
)
from dmol.diff_mfld.mfld import Manifold, Point
from dmol.optim.unconstr.rgd import rgd
from dmol.torch.dmol import DiffMfldOptimProblem
from geo_dyn_unicycle.euclid_cbf import batched_cbf_ko_coeffs

import rclpy
import torch

import numpy as np
import offline_training.metrics as metrics

from enum import Enum
from typing import Optional

from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy
from dyn_unicycle_msgs.msg import DynUnicycleCmd, DynUnicycleState, DynObstacleState

import offline_training.metrics as metrics

import cvxpy as cp
import cvxpylayers.torch.cvxpylayer as cvxpylayer

from dmol.optim.constr.ralm import ralm
from dmol.optim.unconstr.rtr import rtr

from dmol.diff_mfld.riemann import MetricField, MetricLambdaField

from geo_dyn_unicycle.gcbf import gcbf_cost, gcbf_constr

UNSAFE_DU_CMD_TOPIC = "/unsafe_accel_cmd"
SAFE_DU_CMD_TOPIC = "/safe_accel_cmd"

ROBOT_DU_STATE_TOPIC = "/du_state"
DYN_OBSTACLE_STATE_TOPIC = "/dyn_obstacle_state"

TIMEOUT_PERIOD = 0.5

CBF_K1 = 1.0
CBF_K2 = 1.0

KO_RADIUS = 0.5
KO_RADIUS_VEL = 0.0
KO_RADIUS_ACC = 0.0

NUM_HIDDEN_1 = 60
NUM_HIDDEN_2 = 60

# dmol optimization parameters

OPTIM_TOL = 1e-2
OPTIM_MAX_ITERS = 500

OPTIM_PENALTY_START = 0.5
OPTIM_PENALTY_GROWTH = 1.1
OPTIM_INEQ_MULT_START = 0.0
OPTIM_INEQ_MULTS_MIN = -torch.inf
OPTIM_INEQ_MULTS_MAX = torch.inf
OPTIM_EQ_MULT_START = 0.0
OPTIM_EQ_MULTS_MIN = -torch.inf
OPTIM_EQ_MULTS_MAX = torch.inf
OPTIM_SUBSOLVER_TOL_START = 1e-1
OPTIM_SUBSOLVER_TOL_MIN = 1e-3
OPTIM_SUBSOLVER_TOL_DECAY = 0.5
OPTIM_SUBSOLVER_MAX_ITERS = 500
OPTIM_RATIO = 0.8

OPTIM_RGD_DAMP = 0.3


class LayerOption(Enum):
    CVXPY = "CVXPY"
    DMOL = "DMOL"


class MetricOption(Enum):
    EUCLID = "EUCLID"
    GROWTH = "GROWTH"
    COUPLED = "COUPLED"


class DynUnicycleSafetyFilter(Node):
    def __init__(self):
        super().__init__("dyn_unicycle_safety_filter_node")

        # declare parameters
        self.declare_parameter("layer_option", LayerOption.CVXPY.value)
        self.declare_parameter("metric_option", MetricOption.EUCLID.value)

        # reads parameters
        layer_option_str = self.get_parameter("layer_option").value
        try:
            self.layer_option = LayerOption(layer_option_str)
        except ValueError:
            raise ValueError(f"unrecognized layer option: {layer_option_str}")
        self.get_logger().info(f"configured layer option: {layer_option_str}")

        metric_option_str = self.get_parameter("metric_option").value
        try:
            self.metric_option = MetricOption(metric_option_str)
        except ValueError:
            raise ValueError(f"unrecognized metric option: {metric_option_str}")
        self.get_logger().info(f"configured metric option: {metric_option_str}")

        # sets up communication
        qos_profile = QoSProfile(reliability=ReliabilityPolicy.BEST_EFFORT, depth=1)
        self.dyn_unicycle_state_subscription = self.create_subscription(
            DynUnicycleState,
            ROBOT_DU_STATE_TOPIC,
            self.dyn_unicycle_state_callback,
            qos_profile,
        )
        self.unsafe_cmd_subscription = self.create_subscription(
            DynUnicycleCmd,
            UNSAFE_DU_CMD_TOPIC,
            self.unsafe_cmd_callback,
            qos_profile,
        )
        self.safe_cmd_publisher = self.create_publisher(
            DynUnicycleCmd,
            SAFE_DU_CMD_TOPIC,
            qos_profile,
        )
        self.dyn_obstacle_state_subscription = self.create_subscription(
            DynObstacleState,
            DYN_OBSTACLE_STATE_TOPIC,
            self.dyn_obstacle_state_callback,
            qos_profile,
        )

        self.dyn_unicycle_state: Optional[np.ndarray] = None
        self.dyn_obstacle_state: Optional[np.ndarray] = None

        if self.layer_option == LayerOption.CVXPY:
            self.setup_cvxpy()
            self.filter_callback = self.filter_cvxpy
        elif self.layer_option == LayerOption.DMOL:
            self.setup_dmol()
            self.filter_callback = self.filter_dmol

    def setup_cvxpy(self):
        # setup the cvxpy optimization problem
        self.cp_u = cp.Variable(2)
        self.cp_a_hocbf = cp.Parameter((1, 2))
        self.cp_b_hocbf = cp.Parameter(1)
        self.cp_u_nom = cp.Parameter(2)

        cbf_cost = 0.5 * cp.norm2(self.cp_u - self.cp_u_nom) ** 2
        cbf_constr = self.cp_a_hocbf @ self.cp_u + self.cp_b_hocbf <= 0

        self.cp_problem = cp.Problem(cp.Minimize(cbf_cost), [cbf_constr])
        self.cp_cbf_layer = cvxpylayer.CvxpyLayer(
            self.cp_problem,
            parameters=[self.cp_a_hocbf, self.cp_b_hocbf, self.cp_u_nom],
            variables=[self.cp_u],
        )

    def filter_cvxpy(self, u_unsafe: np.ndarray) -> np.ndarray:
        # original training was dependent upon using pytorch so must be interoperable

        batched_cbf_a, batched_cbf_b = batched_cbf_ko_coeffs(
            torch.from_numpy(self.dyn_unicycle_state[np.newaxis, :]),
            torch.from_numpy(self.dyn_obstacle_state[:2][np.newaxis, :]),
            torch.from_numpy(self.dyn_obstacle_state[2:4][np.newaxis, :]),
            torch.from_numpy(self.dyn_obstacle_state[4:][np.newaxis, :]),
            torch.from_numpy(np.array([KO_RADIUS])[np.newaxis, :]),
            torch.from_numpy(np.array([KO_RADIUS_VEL])[np.newaxis, :]),
            torch.from_numpy(np.array([KO_RADIUS_ACC])[np.newaxis, :]),
            CBF_K1,
            CBF_K2,
        )

        batched_u_unsafe = torch.from_numpy(u_unsafe[np.newaxis, :])
        (u_safe,) = self.cp_cbf_layer(
            batched_cbf_a,
            batched_cbf_b,
            batched_u_unsafe,
        )

        return u_safe.numpy()[0, :]

    def setup_dmol(self):
        U = Manifold[2]  # the input space
        metric_option_fn = metrics.MetricOption[self.metric_option.value]
        self.metric = MetricLambdaField[U](metric_option_fn)  # type: ignore

    def filter_dmol(self, u_unsafe: np.ndarray) -> np.ndarray:
        cost = gcbf_cost(
            Point[self.metric.bundle.base](torch.from_numpy(u_unsafe)),
            self.metric,
            LogMapMethod.APPROX_O2,
            LogMapCovarMethod.APPROX_O2,
        )
        constr = gcbf_constr(
            self.metric.bundle.base,
            torch.from_numpy(self.dyn_unicycle_state),
            torch.from_numpy(self.dyn_obstacle_state[:2]),
            torch.from_numpy(self.dyn_obstacle_state[2:4]),
            torch.from_numpy(self.dyn_obstacle_state[4:]),
            KO_RADIUS,
            KO_RADIUS_VEL,
            KO_RADIUS_ACC,
            CBF_K1,
            CBF_K2,
        )

        u_safe: torch.Tensor = DiffMfldOptimProblem.apply(
            torch.from_numpy(u_unsafe),
            cost,
            (constr,),
            (),
            self.metric,
            ralm,  # solver method
            {
                "subsolver_method": rgd,
                "subsolver_args": {
                    "damp": OPTIM_RGD_DAMP,
                },
                "penalty_start": OPTIM_PENALTY_START,
                "penalty_growth": OPTIM_PENALTY_GROWTH,
                "ineq_mult_start": OPTIM_INEQ_MULT_START,
                "ineq_mults_min": OPTIM_INEQ_MULTS_MIN,
                "ineq_mults_max": OPTIM_INEQ_MULTS_MAX,
                "eq_mult_start": OPTIM_EQ_MULT_START,
                "eq_mults_min": OPTIM_EQ_MULTS_MIN,
                "eq_mults_max": OPTIM_EQ_MULTS_MAX,
                "subsolver_tol_start": OPTIM_SUBSOLVER_TOL_START,
                "subsolver_tol_min": OPTIM_SUBSOLVER_TOL_MIN,
                "subsolver_tol_decay": OPTIM_SUBSOLVER_TOL_DECAY,
                "subsolver_max_iters": OPTIM_SUBSOLVER_MAX_ITERS,
                "ratio": OPTIM_RATIO,
            },  # additional solver arguments
            None,  # use default levi-civita connection
            ExpMapMethod.APPROX_O2,
            DistanceMethod.APPROX_O2,
            LogMapMethod.APPROX_O2,
            GeodParlTranspMethod.APPROX_O2,
            OPTIM_TOL,
            OPTIM_MAX_ITERS,
        )
        u_safe = u_safe.numpy()

        return u_safe

    def dyn_unicycle_state_callback(self, msg: DynUnicycleState):
        self.dyn_unicycle_state = np.array(
            [
                msg.x,
                msg.y,
                msg.ang,
                msg.lin_vel,
                msg.ang_vel,
            ]
        )

    def unsafe_cmd_callback(self, msg: DynUnicycleCmd):
        if self.dyn_unicycle_state is None or self.dyn_obstacle_state is None:
            return

        u_unsafe = np.array([msg.lin_accel, msg.ang_accel])
        u_safe = self.filter_callback(u_unsafe)

        safe_cmd_msg = DynUnicycleCmd()
        safe_cmd_msg.lin_accel = u_safe[0]
        safe_cmd_msg.ang_accel = u_safe[1]
        self.safe_cmd_publisher.publish(safe_cmd_msg)

    def dyn_obstacle_state_callback(self, msg: DynObstacleState):
        self.dyn_obstacle_state = np.array(
            [
                msg.x,
                msg.y,
                msg.vx,
                msg.vy,
                msg.ax,
                msg.ay,
            ]
        )


def main(args=None):
    rclpy.init()
    node = DynUnicycleSafetyFilter()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
