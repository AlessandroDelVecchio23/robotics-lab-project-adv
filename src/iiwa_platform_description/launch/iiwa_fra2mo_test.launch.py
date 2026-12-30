from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription
from launch.conditions import IfCondition
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import Command, LaunchConfiguration, PathJoinSubstitution, PythonExpression
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue
from launch_ros.substitutions import FindPackageShare


def generate_launch_description():
    pkg = FindPackageShare("iiwa_platform_description")
    course_description = FindPackageShare("iiwa_description")
    iiwa_launch = PathJoinSubstitution([pkg, "launch", "iiwa_platform_test.launch.py"])
    rover_xacro = PathJoinSubstitution([FindPackageShare("ros2_fra2mo"), "urdf", "fra2mo.urdf.xacro"])

    # two_level_test already provides the Sensors system for both devices.
    rover_description = ParameterValue(
        Command(["xacro ", rover_xacro, " load_lidar_sensors_system:=false"]),
        value_type=str,
    )

    return LaunchDescription([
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
        DeclareLaunchArgument(
            "initial_positions_file",
            default_value=PathJoinSubstitution([course_description, "config", "initial_positions.yaml"]),
            description="Initial iiwa joint positions YAML.",
        ),
        IncludeLaunchDescription(
            PythonLaunchDescriptionSource(iiwa_launch),
            launch_arguments={
                "command_interface": LaunchConfiguration("command_interface"),
                "robot_controller": LaunchConfiguration("robot_controller"),
                "initial_positions_file": LaunchConfiguration("initial_positions_file"),
            }.items(),
        ),
        # When launched in effort mode, immediately hold the raised idle pose to prevent droop during Gazebo startup.
        Node(
            package="iiwa_platform_description",
            executable="iiwa_effort_controller.py",
            name="iiwa_effort_controller",
            condition=IfCondition(
                PythonExpression(["'", LaunchConfiguration("command_interface"), "' == 'effort'"])
            ),
            parameters=[{
                "control_law": "adaptive_3p",
                "transfer_rho_init": 7.0,
                "initial_hold_positions": [0.5, -0.7854, 0.0, 1.3962, 0.0, 0.6109, 0.0],
                "log_file": "/tmp/mission_effort_last.csv",
            }],
            output="screen",
        ),
        Node(
            package="robot_state_publisher",
            executable="robot_state_publisher",
            namespace="fra2mo",
            parameters=[{"robot_description": rover_description}],
        ),
        Node(
            package="ros_gz_sim",
            executable="create",
            name="spawn_fra2mo",
            arguments=[
                "-world", "two_level_test",
                "-name", "fra2mo",
                "-topic", "/fra2mo/robot_description",
                # Single centered charging station along South wall: room (-1.825, -1.01), facing -x toward operational area.
                "-x", "1.27111", "-y", "-2.49495", "-z", "0.04", "-Y", "-2.541593",
            ],
            output="screen",
        ),
        Node(
            package="ros_gz_bridge",
            executable="parameter_bridge",
            name="fra2mo_drive_bridge",
            arguments=[
                "/cmd_vel@geometry_msgs/msg/Twist]ignition.msgs.Twist",
                "/model/fra2mo/odometry@nav_msgs/msg/Odometry[ignition.msgs.Odometry",
                "/lidar@sensor_msgs/msg/LaserScan[ignition.msgs.LaserScan",
                "/fra2mo/camera/image@sensor_msgs/msg/Image[ignition.msgs.Image",
                "/fra2mo/camera/camera_info@sensor_msgs/msg/CameraInfo[ignition.msgs.CameraInfo",
            ],
            remappings=[
                ("/cmd_vel", "/fra2mo/cmd_vel"),
                ("/model/fra2mo/odometry", "/fra2mo/odom"),
                ("/lidar", "/fra2mo/scan"),
                ("/fra2mo/camera/image", "/fra2mo/camera/image_raw"),
            ],
            output="screen",
        ),
    ])
