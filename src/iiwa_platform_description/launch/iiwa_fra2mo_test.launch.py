from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription
from launch.conditions import IfCondition
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import Command, LaunchConfiguration, PathJoinSubstitution
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue
from launch_ros.substitutions import FindPackageShare


def generate_launch_description():
    pkg = FindPackageShare("iiwa_platform_description")
    iiwa_launch = PathJoinSubstitution([pkg, "launch", "iiwa_platform_test.launch.py"])
    rover_xacro = PathJoinSubstitution([FindPackageShare("ros2_fra2mo"), "urdf", "fra2mo.urdf.xacro"])
    agv1_sdf = PathJoinSubstitution([pkg, "urdf", "aux_agv_1.sdf"])
    agv2_sdf = PathJoinSubstitution([pkg, "urdf", "aux_agv_2.sdf"])

    enable_dynamic_obstacles = LaunchConfiguration("enable_dynamic_obstacles")

    # two_level_test already provides the Sensors system for both devices.
    rover_description = ParameterValue(
        Command(["xacro ", rover_xacro, " load_lidar_sensors_system:=false"]),
        value_type=str,
    )

    return LaunchDescription([
        DeclareLaunchArgument(
            "enable_dynamic_obstacles",
            default_value="true",
            description="Spawn and move the two auxiliary warehouse AGVs on P0.",
        ),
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
                # Charging Station 1 (green, top-right bay beside p1_landing): room (-0.62, -1.01), facing -x toward operational area.
                "-x", "2.26564", "-y", "-1.81456", "-z", "0.04", "-Y", "-2.541593",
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
        # Auxiliary AGV 1 (amber): L-shaped patrol from yellow station (-1.85, -1.01) to p1_landing (-1.25, -0.15)
        Node(
            package="ros_gz_sim",
            executable="create",
            name="spawn_aux_agv_1",
            condition=IfCondition(enable_dynamic_obstacles),
            arguments=[
                "-world", "two_level_test",
                "-name", "aux_agv_1",
                "-file", agv1_sdf,
                "-x", "1.25048", "-y", "-2.50907", "-z", "0.005", "-Y", "2.170796",
            ],
            output="screen",
        ),
        # Auxiliary AGV 2 (blue): back-and-forth along bottom wall x=-3.00 from blue station (-3.00, -1.01) facing +y
        Node(
            package="ros_gz_sim",
            executable="create",
            name="spawn_aux_agv_2",
            condition=IfCondition(enable_dynamic_obstacles),
            arguments=[
                "-world", "two_level_test",
                "-name", "aux_agv_2",
                "-file", agv2_sdf,
                "-x", "0.30134", "-y", "-3.15841", "-z", "0.005", "-Y", "2.170796",
            ],
            output="screen",
        ),
        Node(
            package="ros_gz_bridge",
            executable="parameter_bridge",
            name="aux_agv_bridge",
            condition=IfCondition(enable_dynamic_obstacles),
            arguments=[
                "/model/aux_agv_1/cmd_vel@geometry_msgs/msg/Twist]ignition.msgs.Twist",
                "/model/aux_agv_2/cmd_vel@geometry_msgs/msg/Twist]ignition.msgs.Twist",
                "/world/two_level_test/clock@rosgraph_msgs/msg/Clock[ignition.msgs.Clock",
            ],
            remappings=[
                ("/model/aux_agv_1/cmd_vel", "/aux_agv_1/cmd_vel"),
                ("/model/aux_agv_2/cmd_vel", "/aux_agv_2/cmd_vel"),
                ("/world/two_level_test/clock", "/aux_agv/clock"),
            ],
            output="screen",
        ),
        Node(
            package="iiwa_platform_description",
            executable="aux_agv_patrol.py",
            name="aux_agv_patrol",
            condition=IfCondition(enable_dynamic_obstacles),
            output="screen",
        ),
    ])
