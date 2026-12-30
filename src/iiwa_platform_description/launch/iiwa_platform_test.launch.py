from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration, PathJoinSubstitution
from launch_ros.substitutions import FindPackageShare


def generate_launch_description():
    course_description = FindPackageShare("iiwa_description")
    platform_package = FindPackageShare("iiwa_platform_description")
    bringup = PathJoinSubstitution(
        [FindPackageShare("iiwa_bringup"), "launch", "iiwa.launch.py"]
    )

    default_world = PathJoinSubstitution(
        [platform_package, "worlds", "two_level_test.sdf"]
    )

    return LaunchDescription([
        DeclareLaunchArgument(
            "world",
            default_value=default_world,
            description="Gazebo world file. Use empty.sdf for the standalone iiwa test.",
        ),
        DeclareLaunchArgument(
            "initial_positions_file",
            default_value=PathJoinSubstitution(
                [course_description, "config", "initial_positions.yaml"]
            ),
            description="Initial iiwa joint positions. Use iiwa_initial_optimized.yaml for the optimized P0.",
        ),
        DeclareLaunchArgument(
            "command_interface",
            default_value="position",
            description="iiwa ros2_control command interface: position or effort.",
        ),
        DeclareLaunchArgument(
            "robot_controller",
            default_value="iiwa_arm_trajectory_controller",
            description="iiwa ros2_control controller: iiwa_arm_trajectory_controller or effort_controller.",
        ),
        IncludeLaunchDescription(
            PythonLaunchDescriptionSource(bringup),
            launch_arguments={
                "use_sim": "true",
                "gz_args": ['-r -v 1 "', LaunchConfiguration("world"), '"'],
                "start_rviz": "false",
                "command_interface": LaunchConfiguration("command_interface"),
                "robot_controller": LaunchConfiguration("robot_controller"),
                # The course launch accepts an absolute Xacro filename.
                "description_file": PathJoinSubstitution(
                    [platform_package, "urdf", "iiwa_with_platform.urdf.xacro"]
                ),
                "base_frame_file": PathJoinSubstitution(
                    [course_description, "config", "base_frame.yaml"]
                ),
                "initial_positions_file": LaunchConfiguration("initial_positions_file"),
            }.items(),
        )
    ])
