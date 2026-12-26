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
        IncludeLaunchDescription(
            PythonLaunchDescriptionSource(bringup),
            launch_arguments={
                "use_sim": "true",
                "gz_args": ['-r -v 1 "', LaunchConfiguration("world"), '"'],
                "start_rviz": "false",
                "robot_controller": "iiwa_arm_trajectory_controller",
                # The course launch accepts an absolute Xacro filename.
                "description_file": PathJoinSubstitution(
                    [platform_package, "urdf", "iiwa_with_platform.urdf.xacro"]
                ),
                "base_frame_file": PathJoinSubstitution(
                    [course_description, "config", "base_frame.yaml"]
                ),
                "initial_positions_file": PathJoinSubstitution(
                    [course_description, "config", "initial_positions.yaml"]
                ),
            }.items(),
        )
    ])
