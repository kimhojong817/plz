"""Simulated mission using crazyflies.yaml as the single source.

For every enabled robot, crazyflies.yaml supplies:
    - robot ID
    - simulator initial_position
    - SCoPP allocation seed
    - RETURN_HOME position

Disabled robots are ignored by all mission nodes.
"""

import json
import math
import os

import yaml
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import IncludeLaunchDescription, OpaqueFunction
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch_ros.actions import Node


def _enabled_drone_ids(crazyflies_cfg):
    """Return enabled robots in YAML insertion order."""
    return [
        drone_id
        for drone_id, robot_cfg
        in crazyflies_cfg.get('robots', {}).items()
        if robot_cfg.get('enabled', True)
    ]


def _read_start_positions(crazyflies_cfg, drone_ids):
    """Read and validate enabled robots' initial_position."""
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

    print(
        '[sim.launch] enabled drones: '
        f'{drone_ids}'
    )
    print(
        '[sim.launch] starts from crazyflies.yaml: '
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
            'backend': 'sim',
            'crazyflies_yaml_file': crazyflies_path,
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
            'start_immediately': False,
            'start_positions_json': json.dumps(
                start_positions
            ),
        }],
    )

    perception_node = Node(
        package='cf_perception',
        executable='sim_perception_node',
        name='sim_perception_node',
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
