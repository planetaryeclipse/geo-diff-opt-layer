from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description():
    return LaunchDescription(
        [
            Node(
                package="cbf_controller",
                executable="dyn_unicycle_node",
                parameters=[
                    {
                        "robot_num": 1,
                    }
                ],
                remappings=[("/du_accel_cmd", "/safe_accel_cmd")],
            ),
            Node(
                package="cbf_controller",
                executable="du_controller_node",
                parameters=[
                    {
                        "ctrl_mode": "MODEL",
                        "traj_mode": "CIRCLE",
                        "traj_period": 30.0,
                        "proj_model_path": "models/growth_model.pt",
                    }
                ],
                remappings=[
                    ("/du_accel_cmd", "/unsafe_accel_cmd"),
                ],
            ),
            Node(
                package="cbf_controller",
                executable="dyn_obstacle_node",
                parameters=[
                    {
                        "robot_num": 2,
                        "obstacle_mode": "STATIONARY",
                        "traj_center_x": 1.0,
                        "traj_center_y": 0.0,
                    }
                ],
            ),
            Node(
                package="cbf_controller",
                executable="du_safety_filter_node",
                parameters=[
                    {
                        "layer_option": "CVXPY",
                        "metric_option": "COUPLED",
                    }
                ],
            ),
        ]
    )
