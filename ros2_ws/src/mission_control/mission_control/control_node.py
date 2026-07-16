#!/usr/bin/env python3
"""Central SCoPP mission controller.

Key behavior:
    - crazyflies.yaml starts are supplied by sim/real launch as JSON.
    - The starts seed SCoPP and remain the physical RETURN_HOME positions.
    - After takeoff, each drone streams straight into its mission path (real
      start -> home -> coverage -> home, from mission_planner) as one
      continuous cmd_full_state trajectory -- no separate go_to transit hop.
    - Detections are accumulated throughout coverage without rover dispatch.
    - /mission/markers is published once after return home and landing.
"""

import json
import math
import time

import rclpy
import yaml
from builtin_interfaces.msg import Duration as DurationMsg
from crazyflie_interfaces.msg import FullState
from crazyflie_interfaces.srv import (
    GoTo,
    Land,
    NotifySetpointsStop,
    Takeoff,
)
from geometry_msgs.msg import Point, Point32
from geometry_msgs.msg import Polygon as PolygonMsg
from geometry_msgs.msg import PoseStamped
from mission_interfaces.msg import (
    CoveragePath,
    CoveragePathArray,
    DroneProgress,
    DroneProgressArray,
    DroneState,
    MarkerDetection,
    MarkerRecord,
    MarkerRecordArray,
    ZoneAssignment,
    ZoneAssignmentArray,
)
from nav_msgs.msg import Path
from rclpy.node import Node
from rclpy.qos import (
    QoSDurabilityPolicy,
    QoSHistoryPolicy,
    QoSProfile,
    QoSReliabilityPolicy,
)
from std_msgs.msg import String
from std_srvs.srv import Trigger

from mission_control.mission_planner import plan_mission


LATCHED_QOS = QoSProfile(
    depth=1,
    reliability=QoSReliabilityPolicy.RELIABLE,
    durability=QoSDurabilityPolicy.TRANSIENT_LOCAL,
    history=QoSHistoryPolicy.KEEP_LAST,
)


def seconds_to_duration_msg(seconds):
    safe_seconds = max(0.0, float(seconds))

    duration = DurationMsg()
    duration.sec = int(safe_seconds)
    duration.nanosec = int(
        (safe_seconds - float(duration.sec)) * 1.0e9
    )
    return duration


def dist2d(first, second):
    return math.hypot(
        first[0] - second[0],
        first[1] - second[1],
    )


class DroneHandle:
    """ROS interfaces and mission state owned by one Crazyflie."""

    def __init__(self, node, drone_id, home_position):
        self.node = node
        self.drone_id = str(drone_id)
        self.home_position = tuple(home_position)

        prefix = '/' + self.drone_id

        self.takeoff_client = node.create_client(
            Takeoff,
            prefix + '/takeoff',
        )
        self.land_client = node.create_client(
            Land,
            prefix + '/land',
        )
        self.go_to_client = node.create_client(
            GoTo,
            prefix + '/go_to',
        )
        self.notify_setpoints_stop_client = node.create_client(
            NotifySetpointsStop,
            prefix + '/notify_setpoints_stop',
        )
        self.cmd_full_state_pub = node.create_publisher(
            FullState,
            prefix + '/cmd_full_state',
            1,
        )

        self.waypoints = []
        self.cum_dist = [0.0]
        self.covering_start_time = None
        self.visited_mask = set()
        self.arrived_index = 0
        self.done = False
        self.landing_sent = False
        self.landing_deadline = 0.0
        self.landed = False
        self.path_waypoint_index = 0
        self.active_waypoint_index = 0
        self.leg_deadline = 0.0
        self.takeoff_attempts = 0
        self.takeoff_command_time = 0.0
        self.takeoff_confirmed = False
        self.takeoff_failed = False

        self.last_target_xy = (
            float(home_position[0]),
            float(home_position[1]),
        )

    def wait_for_services(self, timeout_sec):
        clients = (
            (self.takeoff_client, 'takeoff'),
            (self.land_client, 'land'),
            (self.go_to_client, 'go_to'),
            (
                self.notify_setpoints_stop_client,
                'notify_setpoints_stop',
            ),
        )

        for client, service_name in clients:
            if not client.wait_for_service(
                    timeout_sec=timeout_sec):
                self.node.get_logger().warn(
                    f'{self.drone_id}/{service_name} unavailable '
                    f'after {timeout_sec:.1f}s'
                )

    def send_takeoff(self, height, duration):
        request = Takeoff.Request()
        request.group_mask = 0
        request.height = float(height)
        request.duration = seconds_to_duration_msg(
            duration
        )
        self.takeoff_client.call_async(request)

    def send_land(self, height, duration):
        request = Land.Request()
        request.group_mask = 0
        request.height = float(height)
        request.duration = seconds_to_duration_msg(
            duration
        )
        self.land_client.call_async(request)

    def send_go_to(self, xyz, yaw_deg, duration):
        request = GoTo.Request()
        request.group_mask = 0
        request.relative = False
        request.goal = Point(
            x=float(xyz[0]),
            y=float(xyz[1]),
            z=float(xyz[2]),
        )
        request.yaw = float(yaw_deg)
        request.duration = seconds_to_duration_msg(
            duration
        )

        self.go_to_client.call_async(request)

        self.last_target_xy = (
            float(xyz[0]),
            float(xyz[1]),
        )

    def send_cmd_full_state(self, xy, z):
        message = FullState()
        message.header.stamp = (
            self.node.get_clock().now().to_msg()
        )
        message.header.frame_id = 'map'

        message.pose.position.x = float(xy[0])
        message.pose.position.y = float(xy[1])
        message.pose.position.z = float(z)
        message.pose.orientation.w = 1.0

        self.cmd_full_state_pub.publish(message)

        self.last_target_xy = (
            float(xy[0]),
            float(xy[1]),
        )

    def send_notify_setpoints_stop(
            self,
            remain_valid_millisecs=100):
        request = NotifySetpointsStop.Request()
        request.group_mask = 0
        request.remain_valid_millisecs = int(
            remain_valid_millisecs
        )
        self.notify_setpoints_stop_client.call_async(
            request
        )


class ControlNode(Node):
    """Timer-driven non-blocking UAV mission controller."""

    def __init__(self):
        super().__init__('control_node')

        self.declare_parameter('mission_map_path', '')
        self.declare_parameter('drone_ids', ['cf6'])
        self.declare_parameter(
            'start_positions_json',
            '{}',
        )
        self.declare_parameter(
            'command_mode',
            'full_state',
        )

        self.declare_parameter(
            'min_leg_duration',
            1.5,
        )
        self.declare_parameter(
            'leg_settle_margin',
            0.5,
        )
        self.declare_parameter(
            'takeoff_duration',
            2.0,
        )
        self.declare_parameter(
            'takeoff_height',
            0.0,
        )
        self.declare_parameter(
            'takeoff_settle_time',
            2.5,
        )
        self.declare_parameter(
            'takeoff_stagger_time',
            0.0,
        )
        self.declare_parameter(
            'takeoff_min_altitude_ratio',
            0.75,
        )
        self.declare_parameter(
            'takeoff_max_attempts',
            2,
        )
        self.declare_parameter(
            'land_duration',
            2.5,
        )
        self.declare_parameter(
            'land_settle_time',
            3.0,
        )
        self.declare_parameter(
            'start_immediately',
            False,
        )
        self.declare_parameter(
            'dead_zone_margin',
            0.15,
        )
        self.declare_parameter(
            'arrival_radius',
            0.25,
        )

        self.drone_ids = list(
            self.get_parameter('drone_ids').value
        )

        self.start_positions = (
            self._parse_start_positions()
        )

        self.command_mode = str(
            self.get_parameter(
                'command_mode'
            ).value
        )
        if self.command_mode not in (
                'full_state',
                'high_level'):
            raise RuntimeError(
                'command_mode must be full_state or high_level'
            )

        self.min_leg_duration = float(
            self.get_parameter(
                'min_leg_duration'
            ).value
        )
        self.leg_settle_margin = float(
            self.get_parameter(
                'leg_settle_margin'
            ).value
        )
        self.takeoff_duration = float(
            self.get_parameter(
                'takeoff_duration'
            ).value
        )
        configured_takeoff_height = float(
            self.get_parameter(
                'takeoff_height'
            ).value
        )
        self.takeoff_settle_time = float(
            self.get_parameter(
                'takeoff_settle_time'
            ).value
        )
        self.takeoff_stagger_time = max(
            0.0,
            float(
                self.get_parameter(
                    'takeoff_stagger_time'
                ).value
            ),
        )
        self.takeoff_min_altitude_ratio = max(
            0.5,
            min(
                0.95,
                float(self.get_parameter(
                    'takeoff_min_altitude_ratio').value),
            ),
        )
        self.takeoff_max_attempts = max(
            1,
            int(self.get_parameter(
                'takeoff_max_attempts').value),
        )
        self.land_duration = float(
            self.get_parameter(
                'land_duration'
            ).value
        )
        self.land_settle_time = float(
            self.get_parameter(
                'land_settle_time'
            ).value
        )
        self.dead_zone_margin = float(
            self.get_parameter(
                'dead_zone_margin'
            ).value
        )
        self.arrival_radius = float(
            self.get_parameter(
                'arrival_radius'
            ).value
        )

        mission_map_path = str(
            self.get_parameter(
                'mission_map_path'
            ).value
        )

        if not mission_map_path:
            raise RuntimeError(
                'mission_map_path is required'
            )

        self.mission_map = self._load_mission_map(
            mission_map_path
        )

        self.cruise_altitude = float(
            self.mission_map[
                'uav_cruise_altitude'
            ]
        )
        self.takeoff_height = (
            configured_takeoff_height
            if configured_takeoff_height > 0.0
            else self.cruise_altitude
        )
        self.coverage_line_spacing = float(
            self.mission_map[
                'coverage_line_spacing'
            ]
        )
        self.cruise_speed = float(
            self.mission_map.get(
                'cruise_speed',
                0.3,
            )
        )
        self.coverage_profile = str(
            self.mission_map.get(
                'coverage_profile',
                'paper_nn',
            )
        )

        if self.cruise_speed <= 0.0:
            raise RuntimeError(
                'cruise_speed must be positive'
            )

        self.drones = {}

        for drone_id in self.drone_ids:
            home_position = self.start_positions[
                drone_id
            ]

            handle = DroneHandle(
                self,
                drone_id,
                home_position,
            )
            handle.wait_for_services(
                timeout_sec=5.0
            )

            self.drones[drone_id] = handle

        self.zones_pub = self.create_publisher(
            ZoneAssignmentArray,
            '/mission/zones',
            LATCHED_QOS,
        )
        self.paths_pub = self.create_publisher(
            CoveragePathArray,
            '/mission/coverage_paths',
            LATCHED_QOS,
        )
        self.markers_pub = self.create_publisher(
            MarkerRecordArray,
            '/mission/markers',
            LATCHED_QOS,
        )
        self.state_pub = self.create_publisher(
            String,
            '/mission/state',
            LATCHED_QOS,
        )
        self.progress_pub = self.create_publisher(
            DroneProgressArray,
            '/mission/progress',
            10,
        )

        self.detections_sub = self.create_subscription(
            MarkerDetection,
            '/detections',
            self._on_detection,
            10,
        )
        self.states_sub = self.create_subscription(
            DroneState,
            '/states',
            self._on_drone_state,
            20,
        )

        self.detected_markers = {}
        self.live_xy = {}
        self.live_z = {}

        self._start_requested = bool(
            self.get_parameter(
                'start_immediately'
            ).value
        )

        self.start_srv = self.create_service(
            Trigger,
            '/mission/start',
            self._on_start_request,
        )

        self.state = 'DECOMPOSE'
        self._phase_deadline = None
        self._takeoff_sent = False
        self._takeoff_index = 0
        self._next_takeoff_time = 0.0
        self._returning_sent = False
        self._land_sent = False
        self._return_home_not_before = 0.0

        self.mission_plans = {}
        self.zone_cells = {}

        self.timer = self.create_timer(
            0.1,
            self._tick,
        )

        self.get_logger().info(
            'control_node started, state=DECOMPOSE'
        )
        self.get_logger().info(
            'configured physical starts: '
            f'{self.start_positions}'
        )

    def _parse_start_positions(self):
        raw_value = str(
            self.get_parameter(
                'start_positions_json'
            ).value
        ).strip()

        if not raw_value or raw_value == '{}':
            raise RuntimeError(
                'start_positions_json is required; '
                'sim.launch.py and real.launch.py must '
                'pass crazyflies.yaml initial_position'
            )

        try:
            decoded = json.loads(raw_value)
        except json.JSONDecodeError as exception:
            raise RuntimeError(
                'invalid start_positions_json: '
                f'{exception}'
            ) from exception

        if not isinstance(decoded, dict):
            raise RuntimeError(
                'start_positions_json must be a dictionary'
            )

        normalized = {}

        for drone_id in self.drone_ids:
            if drone_id not in decoded:
                raise RuntimeError(
                    f'start position missing for {drone_id}'
                )

            position = decoded[drone_id]

            if (
                    not isinstance(position, (list, tuple))
                    or len(position) != 3):
                raise RuntimeError(
                    f'start position for {drone_id} '
                    f'must be [x, y, z]: {position}'
                )

            x = float(position[0])
            y = float(position[1])
            z = float(position[2])

            if not all(
                    math.isfinite(value)
                    for value in (x, y, z)):
                raise RuntimeError(
                    f'non-finite start for {drone_id}: '
                    f'{position}'
                )

            normalized[drone_id] = (
                x,
                y,
                z,
            )

        return normalized

    @staticmethod
    def _load_mission_map(path):
        with open(
                path,
                'r',
                encoding='utf-8') as map_file:
            data = yaml.safe_load(map_file)

        if not isinstance(data, dict):
            raise RuntimeError(
                f'invalid mission map: {path}'
            )

        return data

    def _set_state(self, new_state):
        self.get_logger().info(
            f'mission state: '
            f'{self.state} -> {new_state}'
        )

        self.state = str(new_state)
        self.state_pub.publish(
            String(data=self.state)
        )

    def _on_drone_state(self, message):
        self.live_xy[message.drone_id] = (
            float(message.position.x),
            float(message.position.y),
        )
        self.live_z[message.drone_id] = float(
            message.position.z
        )

    def _on_detection(self, message):
        marker_id = int(
            message.marker_id
        )

        if marker_id in self.detected_markers:
            return

        self.detected_markers[marker_id] = (
            float(message.position.x),
            float(message.position.y),
            float(message.position.z),
        )

        self.get_logger().info(
            f'marker {marker_id} detected by '
            f'{message.drone_id} at '
            f'({message.position.x:.2f}, '
            f'{message.position.y:.2f}); '
            'queued until mission completion'
        )

    def _on_start_request(
            self,
            _request,
            response):
        self._start_requested = True
        response.success = True
        response.message = (
            'mission start requested'
        )
        return response

    def _tick(self):
        now = time.monotonic()

        if self.state == 'DECOMPOSE':
            self._do_decompose()
            self._set_state('PLAN')

        elif self.state == 'PLAN':
            self._do_plan()
            self._set_state(
                'PUBLISH_PLAN'
            )

        elif self.state == 'PUBLISH_PLAN':
            self._publish_plan()
            self._set_state(
                'AWAITING_START'
            )

        elif self.state == 'AWAITING_START':
            if self._start_requested:
                self._set_state(
                    'TAKEOFF'
                )

        elif self.state == 'TAKEOFF':
            self._step_takeoff(now)

        elif self.state == 'COVERING':
            self._step_covering(now)

        elif self.state == 'RETURN_HOME':
            self._step_return_home(now)

        elif self.state == 'LAND':
            self._step_land(now)

        elif self.state == 'PUBLISH_MARKERS':
            self._publish_markers(
                final=True
            )
            self._set_state('DONE')

        elif self.state == 'DONE':
            return

        else:
            raise RuntimeError(
                f'unknown mission state: '
                f'{self.state}'
            )

    def _do_decompose(self):
        boundary = [
            tuple(point)
            for point
            in self.mission_map['boundary']
        ]

        dead_zones = [
            [
                tuple(point)
                for point
                in dead_zone['points']
            ]
            for dead_zone
            in (
                self.mission_map.get(
                    'dead_zones'
                ) or []
            )
        ]

        planner_starts = [
            (
                self.start_positions[
                    drone_id
                ][0],
                self.start_positions[
                    drone_id
                ][1],
            )
            for drone_id in self.drone_ids
        ]

        self.mission_plans = plan_mission(
            boundary,
            dead_zones,
            self.coverage_line_spacing,
            self.drone_ids,
            dead_zone_margin=(
                self.dead_zone_margin
            ),
            profile=self.coverage_profile,
            start_positions=planner_starts,
        )

        self.zone_cells = {
            drone_id: plan.cells
            for drone_id, plan
            in self.mission_plans.items()
        }

    @staticmethod
    def _build_cum_dist(waypoints):
        cumulative = [0.0]

        for index in range(
                1,
                len(waypoints)):
            cumulative.append(
                cumulative[-1]
                + dist2d(
                    waypoints[index - 1],
                    waypoints[index],
                )
            )

        return cumulative

    def _do_plan(self):
        for drone_id, handle in self.drones.items():
            plan = self.mission_plans[
                drone_id
            ]

            # transit_waypoints goes real-start -> home over the WHOLE grid
            # (see path_planning._transit_path); plan.waypoints goes
            # home -> coverage -> home within the owned zone. Chain
            # transit-in, the coverage round trip, and transit-in reversed
            # (home -> real start, same grid legality) into one continuous
            # streamed path (see _step_covering) -- real start -> home ->
            # coverage -> home -> real start -- dropping the duplicate depot
            # point at each seam.
            handle.waypoints = (
                list(plan.transit_waypoints[:-1])
                + list(plan.waypoints)
                + list(reversed(plan.transit_waypoints))[1:]
            )

            configured_home = (
                self.start_positions[
                    drone_id
                ]
            )
            handle.home_position = (
                configured_home[0],
                configured_home[1],
                configured_home[2],
            )

            handle.cum_dist = (
                self._build_cum_dist(
                    handle.waypoints
                )
            )

            handle.arrived_index = 0
            handle.visited_mask = set()
            handle.done = (
                len(handle.waypoints) <= 1
            )
            handle.landing_sent = False
            handle.landing_deadline = 0.0
            handle.landed = False
            handle.path_waypoint_index = 0
            handle.active_waypoint_index = 0
            handle.leg_deadline = 0.0
            handle.takeoff_attempts = 0
            handle.takeoff_command_time = 0.0
            handle.takeoff_confirmed = False
            handle.takeoff_failed = False

            self.get_logger().info(
                f'{drone_id}: home='
                f'({configured_home[0]:.2f}, '
                f'{configured_home[1]:.2f}), '
                f'total waypoints (transit-in + coverage)='
                f'{len(handle.waypoints)}'
            )

    def _publish_plan(self):
        half_width = (
            self.coverage_line_spacing
            / 2.0
        )

        zone_array = ZoneAssignmentArray()

        for drone_id, cells \
                in self.zone_cells.items():
            assignment = ZoneAssignment(
                drone_id=drone_id
            )

            for cell in cells:
                center_x, center_y = (
                    cell.center
                )

                polygon = PolygonMsg()
                polygon.points = [
                    Point32(
                        x=float(
                            center_x
                            - half_width
                        ),
                        y=float(
                            center_y
                            - half_width
                        ),
                        z=0.0,
                    ),
                    Point32(
                        x=float(
                            center_x
                            + half_width
                        ),
                        y=float(
                            center_y
                            - half_width
                        ),
                        z=0.0,
                    ),
                    Point32(
                        x=float(
                            center_x
                            + half_width
                        ),
                        y=float(
                            center_y
                            + half_width
                        ),
                        z=0.0,
                    ),
                    Point32(
                        x=float(
                            center_x
                            - half_width
                        ),
                        y=float(
                            center_y
                            + half_width
                        ),
                        z=0.0,
                    ),
                ]

                assignment.polygons.append(
                    polygon
                )

            zone_array.zones.append(
                assignment
            )

        self.zones_pub.publish(
            zone_array
        )

        path_array = CoveragePathArray()
        frame_id = str(
            self.mission_map.get(
                'frame_id',
                'map',
            )
        )

        for drone_id, handle \
                in self.drones.items():
            coverage_path = CoveragePath(
                drone_id=drone_id
            )

            path_message = Path()
            path_message.header.frame_id = (
                frame_id
            )
            path_message.header.stamp = (
                self.get_clock()
                .now()
                .to_msg()
            )

            for x, y in handle.waypoints:
                pose = PoseStamped()
                pose.header = (
                    path_message.header
                )
                pose.pose.position.x = (
                    float(x)
                )
                pose.pose.position.y = (
                    float(y)
                )
                pose.pose.position.z = (
                    self.cruise_altitude
                )
                pose.pose.orientation.w = 1.0

                path_message.poses.append(
                    pose
                )

            coverage_path.path = (
                path_message
            )
            path_array.paths.append(
                coverage_path
            )

        self.paths_pub.publish(
            path_array
        )

        self.get_logger().info(
            'published zone assignment '
            'and coverage paths'
        )

        self._publish_progress()

    def _step_takeoff(self, now):
        handles = list(self.drones.values())

        # Simulation keeps the original simultaneous, time-based takeoff.
        if self.takeoff_stagger_time <= 0.0:
            if not self._takeoff_sent:
                for handle in handles:
                    handle.send_takeoff(
                        self.takeoff_height,
                        self.takeoff_duration,
                    )
                self._takeoff_index = len(handles)
                self._takeoff_sent = True
                self._phase_deadline = (
                    now
                    + self.takeoff_duration
                    + self.takeoff_settle_time
                )
                self.get_logger().info(
                    'takeoff sent to all drones'
                )
                return

            if now >= self._phase_deadline:
                self._init_covering()
                self._set_state('COVERING')
            return

        # Real hardware: command and confirm each vehicle independently.
        if self._takeoff_sent:
            if now < self._phase_deadline:
                return
            self._init_covering()
            self._set_state('COVERING')
            return

        if self._takeoff_index >= len(handles):
            self._takeoff_sent = True
            self._phase_deadline = (
                now + self.takeoff_settle_time
            )
            self.get_logger().info(
                'all drone takeoffs confirmed; settling'
            )
            return

        handle = handles[self._takeoff_index]
        altitude = self.live_z.get(handle.drone_id)
        minimum_altitude = (
            self.takeoff_height
            * self.takeoff_min_altitude_ratio
        )

        if (
                handle.takeoff_attempts > 0
                and altitude is not None
                and altitude >= minimum_altitude):
            handle.takeoff_confirmed = True
            self.get_logger().info(
                f'{handle.drone_id} takeoff confirmed: '
                f'z={altitude:.2f} m'
            )
            self._takeoff_index += 1
            self._next_takeoff_time = (
                now + self.takeoff_stagger_time
            )
            return

        if handle.takeoff_attempts == 0:
            if now < self._next_takeoff_time:
                return
            handle.send_takeoff(
                self.takeoff_height,
                self.takeoff_duration,
            )
            handle.takeoff_attempts = 1
            handle.takeoff_command_time = now
            self.get_logger().info(
                f'takeoff sent to {handle.drone_id}, attempt=1'
            )
            return

        confirmation_timeout = (
            self.takeoff_duration
            + self.takeoff_settle_time
        )
        if now - handle.takeoff_command_time < confirmation_timeout:
            return

        if handle.takeoff_attempts < self.takeoff_max_attempts:
            handle.send_takeoff(
                self.takeoff_height,
                self.takeoff_duration,
            )
            handle.takeoff_attempts += 1
            handle.takeoff_command_time = now
            self.get_logger().warn(
                f'{handle.drone_id} takeoff not confirmed; '
                f'retrying attempt={handle.takeoff_attempts}'
            )
            return

        self.get_logger().error(
            f'{handle.drone_id} failed to reach '
            f'{minimum_altitude:.2f} m after '
            f'{handle.takeoff_attempts} attempts; skipping only this drone'
        )
        handle.takeoff_failed = True
        handle.send_land(0.02, self.land_duration)
        self._takeoff_index += 1
        self._next_takeoff_time = (
            now + self.takeoff_stagger_time
        )

    def _init_covering(self):
        now = time.monotonic()

        for handle \
                in self.drones.values():
            handle.covering_start_time = now
            handle.arrived_index = 0
            handle.visited_mask = set()
            handle.done = (
                handle.takeoff_failed
                or len(handle.waypoints) <= 1
            )
            handle.landed = handle.takeoff_failed
            handle.path_waypoint_index = 0
            handle.active_waypoint_index = 0
            handle.leg_deadline = 0.0

            if handle.waypoints:
                handle.last_target_xy = (
                    float(
                        handle.waypoints[0][0]
                    ),
                    float(
                        handle.waypoints[0][1]
                    ),
                )

        self._publish_progress()

    def _step_high_level_path(
            self,
            handle,
            now):
        """Advance one firmware-generated go_to leg without command jumps."""
        if handle.leg_deadline > 0.0:
            if now < handle.leg_deadline:
                return

            handle.path_waypoint_index = (
                handle.active_waypoint_index
            )
            handle.leg_deadline = 0.0

        next_index = (
            handle.path_waypoint_index + 1
        )
        if next_index >= len(handle.waypoints):
            handle.done = True
            return

        start_xy = handle.waypoints[
            handle.path_waypoint_index
        ]
        target_xy = handle.waypoints[next_index]
        distance = dist2d(start_xy, target_xy)
        duration = max(
            self.min_leg_duration,
            distance / self.cruise_speed,
        )

        handle.send_go_to(
            (
                target_xy[0],
                target_xy[1],
                self.cruise_altitude,
            ),
            0.0,
            duration,
        )
        handle.active_waypoint_index = next_index
        handle.leg_deadline = (
            now + duration + self.leg_settle_margin
        )

    @staticmethod
    def _interpolate_path(
            waypoints,
            cumulative_distance,
            target_distance):
        if target_distance <= 0.0:
            return waypoints[0]

        if target_distance \
                >= cumulative_distance[-1]:
            return waypoints[-1]

        for index in range(
                1,
                len(cumulative_distance)):
            if cumulative_distance[index] \
                    < target_distance:
                continue

            segment_length = (
                cumulative_distance[index]
                - cumulative_distance[
                    index - 1
                ]
            )

            ratio = (
                0.0
                if segment_length <= 1.0e-9
                else (
                    target_distance
                    - cumulative_distance[
                        index - 1
                    ]
                ) / segment_length
            )

            x0, y0 = waypoints[
                index - 1
            ]
            x1, y1 = waypoints[index]

            return (
                x0
                + ((x1 - x0) * ratio),
                y0
                + ((y1 - y0) * ratio),
            )

        return waypoints[-1]

    def _publish_progress(self):
        progress_array = (
            DroneProgressArray()
        )

        for handle \
                in self.drones.values():
            progress_array.progress.append(
                DroneProgress(
                    drone_id=(
                        handle.drone_id
                    ),
                    waypoint_index=(
                        handle.arrived_index
                    ),
                    total_waypoints=(
                        len(handle.waypoints)
                    ),
                    visited_indices=sorted(
                        handle.visited_mask
                    ),
                )
            )

        self.progress_pub.publish(
            progress_array
        )

    def _update_visited_cells(
            self,
            handle):
        live_xy = self.live_xy.get(
            handle.drone_id
        )

        if live_xy is None:
            return False

        changed = False

        for index, waypoint \
                in enumerate(
                    handle.waypoints):
            if index in handle.visited_mask:
                continue

            if dist2d(
                    live_xy,
                    waypoint) <= self.arrival_radius:
                handle.visited_mask.add(
                    index
                )
                handle.arrived_index = max(
                    handle.arrived_index,
                    index,
                )
                changed = True

        return changed

    def _step_covering(self, now):
        progress_changed = False

        for handle \
                in self.drones.values():
            if handle.landed:
                if self._update_visited_cells(
                        handle):
                    progress_changed = True
                continue

            if handle.landing_sent:
                if now >= handle.landing_deadline:
                    handle.landed = True
                    self.get_logger().info(
                        f'{handle.drone_id} landing complete'
                    )
                continue

            if handle.done:
                if self.command_mode == 'full_state':
                    handle.send_notify_setpoints_stop()
                handle.send_land(0.02, self.land_duration)
                handle.landing_sent = True
                handle.landing_deadline = (
                    now + self.land_duration + self.land_settle_time
                )
                self.get_logger().info(
                    f'{handle.drone_id} coverage complete; landing now'
                )
                continue

            if self.command_mode == 'high_level':
                self._step_high_level_path(
                    handle,
                    now,
                )
                if self._update_visited_cells(
                        handle):
                    progress_changed = True
                continue

            elapsed = (
                now
                - handle.covering_start_time
            )
            target_distance = (
                elapsed
                * self.cruise_speed
            )
            total_distance = (
                handle.cum_dist[-1]
            )

            if target_distance \
                    >= total_distance:
                target_distance = (
                    total_distance
                )
                handle.done = True
                handle.send_notify_setpoints_stop()
                handle.send_land(0.02, self.land_duration)
                handle.landing_sent = True
                handle.landing_deadline = (
                    now + self.land_duration + self.land_settle_time
                )
                self.get_logger().info(
                    f'{handle.drone_id} coverage complete; landing now'
                )
                continue

            reference_xy = (
                self._interpolate_path(
                    handle.waypoints,
                    handle.cum_dist,
                    target_distance,
                )
            )

            handle.send_cmd_full_state(
                reference_xy,
                self.cruise_altitude,
            )

            if self._update_visited_cells(
                    handle):
                progress_changed = True

        if progress_changed:
            self._publish_progress()

        if all(
                handle.landed
                for handle
                in self.drones.values()):
            self._set_state(
                'PUBLISH_MARKERS'
            )

    def _step_return_home(self, now):
        if now \
                < self._return_home_not_before:
            return

        if not self._returning_sent:
            maximum_duration = 0.0

            for handle \
                    in self.drones.values():
                home_xy = (
                    float(
                        handle.home_position[0]
                    ),
                    float(
                        handle.home_position[1]
                    ),
                )

                current_xy = self.live_xy.get(
                    handle.drone_id,
                    handle.last_target_xy,
                )

                distance = dist2d(
                    current_xy,
                    home_xy,
                )
                duration = max(
                    self.min_leg_duration,
                    distance
                    / self.cruise_speed,
                )

                handle.send_go_to(
                    (
                        home_xy[0],
                        home_xy[1],
                        self.cruise_altitude,
                    ),
                    0.0,
                    duration,
                )

                maximum_duration = max(
                    maximum_duration,
                    duration,
                )

            self._returning_sent = True
            self._phase_deadline = (
                now
                + maximum_duration
                + self.leg_settle_margin
            )

            self.get_logger().info(
                'returning to crazyflies.yaml '
                'initial positions'
            )
            return

        if now >= self._phase_deadline:
            self._land_sent = False
            self._set_state('LAND')

    def _step_land(self, now):
        if not self._land_sent:
            for handle \
                    in self.drones.values():
                handle.send_land(
                    0.02,
                    self.land_duration,
                )

            self._land_sent = True
            self._phase_deadline = (
                now
                + self.land_duration
                + self.land_settle_time
            )

            self.get_logger().info(
                'land sent to all drones'
            )
            return

        if now >= self._phase_deadline:
            self._set_state(
                'PUBLISH_MARKERS'
            )

    def _publish_markers(
            self,
            final):
        marker_array = MarkerRecordArray()

        for marker_id in sorted(
                self.detected_markers):
            x, y, z = (
                self.detected_markers[
                    marker_id
                ]
            )

            marker_array.markers.append(
                MarkerRecord(
                    marker_id=marker_id,
                    position=Point(
                        x=float(x),
                        y=float(y),
                        z=float(z),
                    ),
                )
            )

        self.markers_pub.publish(
            marker_array
        )

        marker_ids = sorted(
            self.detected_markers.keys()
        )

        if final:
            self.get_logger().info(
                f'mission complete, '
                f'{len(marker_ids)} markers: '
                f'{marker_ids}'
            )
        else:
            self.get_logger().info(
                'published immediate '
                'cumulative marker update: '
                f'{marker_ids}'
            )


def main(args=None):
    rclpy.init(args=args)
    node = ControlNode()

    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
