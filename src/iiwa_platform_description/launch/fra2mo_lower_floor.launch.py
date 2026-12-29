from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, GroupAction, IncludeLaunchDescription
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration, PathJoinSubstitution
from launch_ros.actions import Node, SetRemap
from launch_ros.substitutions import FindPackageShare


def generate_launch_description():
    project = FindPackageShare("iiwa_platform_description")
    keepout_mask = PathJoinSubstitution([project, "maps", "p0_keepout.yaml"])
    return LaunchDescription([
        DeclareLaunchArgument("map", default_value=PathJoinSubstitution([project, "maps", "p0.yaml"])),
        Node(
            package="ros_gz_bridge", executable="parameter_bridge", name="p0_clock_bridge",
            arguments=["/world/two_level_test/clock@rosgraph_msgs/msg/Clock[ignition.msgs.Clock"],
            remappings=[("/world/two_level_test/clock", "/clock")],
        ),
        Node(
            package="ros2_fra2mo", executable="dynamic_tf_publisher", name="p0_odom_tf",
            parameters=[{"use_sim_time": True}],
            remappings=[("/model/fra2mo/odometry", "/fra2mo/odom")],
        ),
        Node(
            package="nav2_map_server", executable="map_server", name="p0_filter_mask_server",
            parameters=[{"use_sim_time": True, "yaml_filename": keepout_mask, "topic_name": "/keepout_filter_mask"}],
        ),
        Node(
            package="nav2_map_server", executable="costmap_filter_info_server", name="p0_costmap_filter_info_server",
            parameters=[{"use_sim_time": True, "type": 0, "filter_info_topic": "/costmap_filter_info",
                         "mask_topic": "/keepout_filter_mask", "base": 0.0, "multiplier": 1.0}],
        ),
        Node(
            package="nav2_lifecycle_manager", executable="lifecycle_manager", name="lifecycle_manager_p0_costmap_filters",
            parameters=[{"use_sim_time": True, "autostart": True, "bond_timeout": 0.0,
                         "node_names": ["p0_filter_mask_server", "p0_costmap_filter_info_server"]}],
        ),
        GroupAction([
            SetRemap(src="/cmd_vel", dst="/fra2mo/cmd_vel"),
            IncludeLaunchDescription(
                PythonLaunchDescriptionSource(PathJoinSubstitution(
                    [FindPackageShare("nav2_bringup"), "launch", "bringup_launch.py"])),
                launch_arguments={
                    "map": LaunchConfiguration("map"),
                    "use_sim_time": "true",
                    "autostart": "true",
                    "use_composition": "False",
                    "params_file": PathJoinSubstitution([project, "config", "p0_navigation.yaml"]),
                }.items(),
            ),
        ]),
    ])
