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
            ),
            Node(
                package="cbf_controller",
                executable="du_controller_node",
                parameters=[
                    {
                        "ctrl_mode": "NID",
                        "traj_mode": "CIRCLE",
                    }
                ],
            ),
            Node(
                package="cbf_controller",
                executable="dyn_obstacle_node",
                parameters=[
                    {
                        "robot_num": 2,
                        "obstacle_mode": "STATIONARY",
                    }
                ],
            ),
        ]
    )
