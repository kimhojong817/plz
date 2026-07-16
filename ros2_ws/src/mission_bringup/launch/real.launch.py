"""Real mission using crazyflies.yaml as the single source.

For every enabled robot, ``initial_position`` supplies:
    - physical placement coordinates,
    - onboard Kalman initialX/Y/Z,
    - SCoPP allocation seed,
    - RETURN_HOME destination.

Physically place each enabled Crazyflie at its configured initial_position
before starting this launch file.
"""

import json
import math
import os
import tempfile

import yaml
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import IncludeLaunchDescription, OpaqueFunction
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch_ros.actions import Node


def _enabled_drone_ids(crazyflies_cfg):
    return [
        drone_id
        for drone_id, robot_cfg
        in crazyflies_cfg.get('robots', {}).items()
        if robot_cfg.get('enabled', True)
    ]


def _read_start_positions(crazyflies_cfg, drone_ids):
    starts = {}

    for drone_id in drone_ids:
        robot_cfg = crazyflies_cfg['robots'][drone_id]
        position = robot_cfg.get('initial_position')

        if (
                not isinstance(position, (list, tuple))
                or len(position) != 3):
            raise RuntimeError(
                f'robots.{drone_id}.initial_position must be [x, y, z], '
                f'got: {position}'
            )

        x = float(position[0])
        y = float(position[1])
        z = float(position[2])

        if not all(
                math.isfinite(value)
                for value in (x, y, z)):
            raise RuntimeError(
                f'non-finite initial_position for {drone_id}: '
                f'{position}'
            )

        starts[drone_id] = [x, y, z]

    return starts


def _generate_real_crazyflies_yaml(
        crazyflies_cfg,
        start_positions):
    """Inject onboard Kalman initial states for enabled drones."""
    for drone_id, position in start_positions.items():
        x, y, z = position
        robot_cfg = crazyflies_cfg['robots'][drone_id]

        robot_cfg['initial_position'] = [x, y, z]

        firmware_params = robot_cfg.setdefault(
            'firmware_params',
            {},
        )
        kalman_params = firmware_params.setdefault(
            'kalman',
            {},
        )

        kalman_params['initialX'] = x
        kalman_params['initialY'] = y
        kalman_params['initialZ'] = z
        kalman_params['resetEstimation'] = 1

    file_descriptor, generated_path = tempfile.mkstemp(
        prefix='crazyflies_real_generated_',
        suffix='.yaml',
    )

    with os.fdopen(
            file_descriptor,
            'w',
            encoding='utf-8') as generated_file:
        yaml.safe_dump(
            crazyflies_cfg,
            generated_file,
            sort_keys=False,
        )

    return generated_path


def _build(_context, *args, **kwargs):
    del args
    del kwargs

    bringup_share = get_package_share_directory(
        'mission_bringup'
    )
    mission_map_path = os.path.join(
        bringup_share,
        'config',
        'mission_map.yaml',
    )
    true_markers_path = os.path.join(
        bringup_share,
        'config',
        'true_markers.yaml',
    )
    crazyflies_path = os.path.join(
        bringup_share,
        'config',
        'crazyflies.yaml',
    )
    with open(
            crazyflies_path,
            'r',
            encoding='utf-8') as config_file:
        crazyflies_cfg = yaml.safe_load(config_file)

    drone_ids = _enabled_drone_ids(
        crazyflies_cfg
    )

    if not drone_ids:
        raise RuntimeError(
            'no enabled drones found in crazyflies.yaml'
        )

    start_positions = _read_start_positions(
        crazyflies_cfg,
        drone_ids,
    )

    generated_crazyflies_path = (
        _generate_real_crazyflies_yaml(
            crazyflies_cfg,
            start_positions,
        )
    )

    print(
        '[real.launch] enabled drones: '
        f'{drone_ids}'
    )
    print(
        '[real.launch] starts from crazyflies.yaml: '
        f'{start_positions}'
    )

    crazyswarm2_launch = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(
            os.path.join(
                get_package_share_directory('crazyflie'),
                'launch',
                'launch.py',
            )
        ),
        launch_arguments={
            'backend': 'cflib',
            'crazyflies_yaml_file': generated_crazyflies_path,
            'mocap': 'False',
            'gui': 'False',
            'teleop': 'False',
            'rviz': 'False',
        }.items(),
    )

    control_node = Node(
        package='mission_control',
        executable='control_node',
        name='control_node',
        output='screen',
        parameters=[{
            'mission_map_path': mission_map_path,
            'drone_ids': drone_ids,
            'command_mode': 'high_level',
            # Reach the 0.60 m cruise altitude directly without overshoot.
            'takeoff_height': 0.60,
            'takeoff_duration': 2.0,
            'takeoff_settle_time': 3.0,
            'takeoff_stagger_time': 0.7,
            'takeoff_max_attempts': 3,
            'min_leg_duration': 2.0,
            'leg_settle_margin': 0.35,
            'start_immediately': False,
            'start_positions_json': json.dumps(
                start_positions
            ),
        }],
    )

    perception_node = Node(
        package='cf_perception',
        executable='sim_perception_node',
        name='virtual_marker_perception_node',
        output='screen',
        parameters=[{
            'drone_ids': drone_ids,
            'mission_map_path': mission_map_path,
            'true_markers_path': true_markers_path,
        }],
    )

    gcs_node = Node(
        package='gcs_dashboard',
        executable='gcs_node',
        name='gcs_node',
        output='screen',
        parameters=[{
            'drone_ids': drone_ids,
            'mission_map_path': mission_map_path,
            'true_markers_path': true_markers_path,
            'port': 5000,
            'ugv_map_origin_x': 0.5,
            'ugv_map_origin_y': 0.0,
            'ugv_map_origin_yaw_deg': 0.0,
        }],
    )

    return [
        crazyswarm2_launch,
        control_node,
        perception_node,
        gcs_node,
    ]


def generate_launch_description():
    return LaunchDescription([
        OpaqueFunction(function=_build),
    ])
