import json
from typing import List

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription, OpaqueFunction
from launch.conditions import IfCondition
from launch.substitutions import LaunchConfiguration, PathJoinSubstitution
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue
from launch_ros.substitutions import FindPackageShare


def _launch_setup(context):
    def value(name):
        return LaunchConfiguration(name).perform(context)

    sample_rate = int(value('sample_rate'))
    output_sample_rate = int(value('output_sample_rate'))
    input_channels = int(value('input_channels'))
    time_limit_minutes = float(value('time_limit_minutes'))
    reasoning_timeout_s = float(value('reasoning_timeout_s'))
    selected_channels = json.loads(value('selected_channels'))
    channel_count = len(selected_channels)
    high_pass_hz = float(value('high_pass_hz'))

    labels = value('speaker_labels').strip()
    if labels:
        speaker_labels = json.loads(labels)
    else:
        speaker_labels = [f'Speaker {index + 1}' for index in range(channel_count)]

    log_level = value('log_level')

    process_options = {
        'output': 'screen',
        'arguments': ['--ros-args', '--log-level', log_level],
    }

    button_options = dict(process_options)

    if value('buttons') == 'virtual':
        button_package = 'shutter_buttons'
        button_executable = 'button_board'
    else:
        button_package = 'micro_ros_agent'
        button_executable = 'micro_ros_agent'
        port = value('button_port').strip()
        button_options['arguments'] = [
            'serial', '--dev', port, '-b', '115200',
        ]

    button_backend = Node(
        package=button_package,
        executable=button_executable,
        **button_options,
    )

    actions = [
        Node(
            package='tts', executable='tts',
            additional_env={'HF_HUB_OFFLINE': context.environment.get('HF_HUB_OFFLINE', '1')},
            parameters=[{
                'voice': value('voice'),
                'output_device': value('output_device'),
                'output_sample_rate': output_sample_rate,
            }],
            **process_options,
        ),
        Node(package='behaviours', executable='speech_tree', **process_options),
        Node(
            package='audio', executable='audio_processing',
            parameters=[{
                'audio_in': '/audio/participants',
                'sample_rate': sample_rate,
                'channel_count': channel_count,
            }],
            **process_options,
        ),
        Node(
            package='duplex', executable='duplex_node',
            parameters=[{
                'sample_rate': sample_rate,
                'channel_count': channel_count,
                'speaker_labels': ParameterValue(speaker_labels, value_type=List[str]),
                'pipeline': value('pipeline'),
                'asr_url': value('asr_url'),
                'reasoning_model': value('reasoning_model'),
                'reasoning_timeout_s': reasoning_timeout_s,
                'model': value('model'),
                'preferences_input': value('preferences_input'),
                'preferences_output': value('preferences_output'),
                'session_log_output': value('session_log_output'),
                'session_state_input': value('session_state_input'),
                'session_state_output': value('session_state_output'),
                'time_limit_minutes': time_limit_minutes,
            }],
            **process_options,
        ),
        Node(
            package='audio', executable='capture_node',
            condition=IfCondition(LaunchConfiguration('capture_microphone')),
            parameters=[{
                'device': value('device'),
                'sample_rate': sample_rate,
                'input_channels': input_channels,
                'selected_channels': selected_channels,
                'high_pass_hz': high_pass_hz
            }],
            **process_options,
        ),
        Node(
            package='feedback',
            executable='buttons_node',
            **process_options,
        ),
        button_backend,
    ]

    if value('gaze_tracking') == 'true':
        actions.extend([
            IncludeLaunchDescription(
                PathJoinSubstitution([
                    FindPackageShare('shutter_zed'), 'launch', 'shutter_zed.launch.py'
                ]),
            ),
            Node(
                package='video',
                executable='video_capture',
                **process_options,
            ),
            Node(
                package='video',
                executable='gaze_node',
                parameters=[{
                    'speaker_labels': ParameterValue(speaker_labels, value_type=List[str]),
                }],
                **process_options,
            ),
        ])

    return actions


def generate_launch_description():
    return LaunchDescription([
        DeclareLaunchArgument('device', default_value='Aggregate Device',
                              description='input device name'),
        DeclareLaunchArgument('capture_microphone', default_value='true', choices=['true', 'false'],
                              description='start microphone capture'),
        DeclareLaunchArgument('sample_rate', default_value='16000',
                              description='capture sample rate'),
        DeclareLaunchArgument('input_channels', default_value='2',
                              description='number of input channels'),
        DeclareLaunchArgument('selected_channels', default_value='[0,1]',
                              description='selected input channels'),
        DeclareLaunchArgument('high_pass_hz', default_value='80.0'),
        DeclareLaunchArgument('speaker_labels', default_value='',
                              description='speaker labels list'),
        DeclareLaunchArgument('voice', default_value='alba', description='tts voice'),
        DeclareLaunchArgument('output_device', default_value='default',
                              description='output device name'),
        DeclareLaunchArgument('output_sample_rate', default_value='0',
                              description='playback sample rate'),
        DeclareLaunchArgument('model', default_value='gemini-3.8-live',
                              description='gemini live model'),
        DeclareLaunchArgument('pipeline', default_value='live',
                              choices=['live', 'asr_reasoning'],
                              description='Gemini Live or NeMo ASR with Gemini text reasoning'),
        DeclareLaunchArgument('asr_url',
                              default_value='ws://127.0.0.1:8083/v1/audio/transcriptions/realtime',
                              description='nemo websocket url'),
        DeclareLaunchArgument('reasoning_model', default_value='gemini-3.8-flash',
                              description='gemini text model'),
        DeclareLaunchArgument('reasoning_timeout_s', default_value='45',
                              description='reasoning timeout seconds'),
        DeclareLaunchArgument('preferences_input', default_value='',
                              description='preferences input file'),
        DeclareLaunchArgument('preferences_output', default_value='',
                              description='preferences output file'),
        DeclareLaunchArgument('session_log_output', default_value='',
                              description='session log output file'),
        DeclareLaunchArgument('session_state_input', default_value='',
                              description='session state input file'),
        DeclareLaunchArgument('session_state_output', default_value='',
                              description='session state output file'),
        DeclareLaunchArgument('time_limit_minutes', default_value='0',
                              description='session time limit minutes'),
        DeclareLaunchArgument('log_level', default_value='info',
                              choices=['debug', 'info', 'warn', 'error', 'fatal']),
        DeclareLaunchArgument('buttons', default_value='virtual', choices=['virtual', 'hardware'],
                              description='virtual or hardware buttons'),
        DeclareLaunchArgument('button_port', default_value='',
                              description='serial port for hardware buttons'),
        DeclareLaunchArgument('gaze_tracking', default_value='false', choices=['true', 'false'],
                              description='enable ZED RGB capture and gaze tracking'),
        OpaqueFunction(function=_launch_setup),
    ])
