from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription
from launch.conditions import LaunchConfigurationEquals
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration, PathJoinSubstitution
from launch_ros.actions import Node
from launch_ros.substitutions import FindPackageShare


def generate_launch_description():
    project = FindPackageShare("iiwa_platform_description")
    return LaunchDescription([
        DeclareLaunchArgument("mode", default_value="mapping", choices=["mapping", "inspection"]),
        DeclareLaunchArgument("map", default_value=PathJoinSubstitution([project, "maps", "p1.yaml"])),
        Node(
            package="ros_gz_bridge", executable="parameter_bridge", name="p1_clock_bridge",
            arguments=["/world/two_level_test/clock@rosgraph_msgs/msg/Clock[ignition.msgs.Clock"],
            remappings=[("/world/two_level_test/clock", "/clock")],
        ),
        Node(
            package="ros2_fra2mo", executable="dynamic_tf_publisher", name="p1_odom_tf",
            parameters=[{"use_sim_time": True}],
            remappings=[("/model/fra2mo/odometry", "/fra2mo/odom")],
        ),
        Node(
            package="slam_toolbox", executable="async_slam_toolbox_node", name="slam",
            condition=LaunchConfigurationEquals("mode", "mapping"),
            parameters=[PathJoinSubstitution([project, "config", "p1_slam.yaml"]),
                        {"use_sim_time": True}],
        ),
        IncludeLaunchDescription(
            PythonLaunchDescriptionSource(PathJoinSubstitution(
                [FindPackageShare("nav2_bringup"), "launch", "bringup_launch.py"])),
            condition=LaunchConfigurationEquals("mode", "inspection"),
            launch_arguments={
                "map": LaunchConfiguration("map"), "use_sim_time": "true", "autostart": "true",
                "use_composition": "False",
                "params_file": PathJoinSubstitution([project, "config", "p1_navigation.yaml"]),
            }.items(),
        ),
    ])
