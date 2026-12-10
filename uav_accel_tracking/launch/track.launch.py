from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue


def generate_launch_description():
    args = [
        DeclareLaunchArgument('trajectory', default_value='a', description='a or b'),
        DeclareLaunchArgument('log_file', default_value='/tmp/log_a.csv'),
        DeclareLaunchArgument('ff_lead', default_value='0.0', description='feed-forward look-ahead [sim s]'),
        DeclareLaunchArgument('wn', default_value='1.4'),
        DeclareLaunchArgument('thrust_max', default_value='40.0'),
        DeclareLaunchArgument('duration', default_value='300.0'),
        DeclareLaunchArgument('takeoff_height', default_value='2.0'),
    ]
    f = lambda n: ParameterValue(LaunchConfiguration(n), value_type=float)
    node = Node(
        package='uav_accel_tracking', executable='accel_tracker', name='accel_tracker',
        output='screen',
        parameters=[{
            'trajectory': ParameterValue(LaunchConfiguration('trajectory'), value_type=str),
            'log_file': ParameterValue(LaunchConfiguration('log_file'), value_type=str),
            'ff_lead': f('ff_lead'), 'wn': f('wn'), 'thrust_max': f('thrust_max'),
            'duration': f('duration'), 'takeoff_height': f('takeoff_height'),
        }])
    return LaunchDescription(args + [node])