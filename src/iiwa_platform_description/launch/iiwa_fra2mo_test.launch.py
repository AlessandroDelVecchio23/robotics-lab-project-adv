from launch import LaunchDescription
from launch.actions import IncludeLaunchDescription
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import Command, PathJoinSubstitution
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue
from launch_ros.substitutions import FindPackageShare


def generate_launch_description():
    iiwa_launch = PathJoinSubstitution([
        FindPackageShare("iiwa_platform_description"),
        "launch",
        "iiwa_platform_test.launch.py",
    ])
    rover_xacro = PathJoinSubstitution([
        FindPackageShare("ros2_fra2mo"), "urdf", "fra2mo.urdf.xacro",
    ])
    # two_level_test already provides the Sensors system for both devices.
    rover_description = ParameterValue(
        Command(["xacro ", rover_xacro, " load_lidar_sensors_system:=false"]),
        value_type=str,
    )

    return LaunchDescription([
        IncludeLaunchDescription(PythonLaunchDescriptionSource(iiwa_launch)),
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
                # At P0, centered on the entry axis and clear of the deck.
                "-x", "-0.30", "-y", "-0.03", "-z", "0.04", "-Y", "-0.970796",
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
