"""SCoPP mission-planning facade.

The optional ``start_positions`` argument lets sim.launch.py and real.launch.py
use crazyflies.yaml's ``initial_position`` values as the allocation seeds.
Without that argument, the original deterministic automatic seed generation is
kept for backward compatibility.
"""

from mission_control.area_allocation import AUCTION_BIAS, allocate
from mission_control.grid import build_grid, seed_positions
from mission_control.path_planning import plan_node_path


class MissionPlan:
    """Planning result owned by one drone."""

    def __init__(self, cells, waypoints, home, transit_waypoints):
        self.cells = cells
        self.waypoints = waypoints
        self.home = home
        self.transit_waypoints = transit_waypoints


def _normalize_start_positions(start_positions, drone_ids):
    if start_positions is None:
        return None

    if len(start_positions) != len(drone_ids):
        raise ValueError(
            'start_positions count must match drone_ids count: '
            f'{len(start_positions)} != {len(drone_ids)}'
        )

    normalized = []

    for index, position in enumerate(start_positions):
        if position is None or len(position) < 2:
            raise ValueError(
                f'invalid start position at index {index}: {position}'
            )

        normalized.append((
            float(position[0]),
            float(position[1]),
        ))

    return normalized


def plan_mission(
        boundary_points,
        dead_zone_point_lists,
        cell_width,
        drone_ids,
        dead_zone_margin=0.0,
        bias=AUCTION_BIAS,
        profile='paper_nn',
        start_positions=None):
    """Return ``{drone_id: MissionPlan}``.

    ``start_positions`` must follow ``drone_ids`` order and is expressed in
    mission-map coordinates in metres.
    """
    grid = build_grid(
        boundary_points,
        dead_zone_point_lists,
        cell_width,
        dead_zone_margin,
    )

    configured_seeds = _normalize_start_positions(
        start_positions,
        drone_ids,
    )

    seeds = (
        configured_seeds
        if configured_seeds is not None
        else seed_positions(grid, len(drone_ids))
    )

    if len(seeds) != len(drone_ids):
        raise RuntimeError(
            'not enough valid SCoPP seeds: '
            f'{len(seeds)} seeds for {len(drone_ids)} drones'
        )

    allocation = allocate(
        grid,
        seeds,
        bias,
    )

    plans = {}

    for index, drone_id in enumerate(drone_ids):
        owned_cells = allocation.cells_by_node.get(
            index,
            [],
        )
        seed = seeds[index]

        node_path = plan_node_path(
            grid,
            owned_cells,
            seed,
            profile=profile,
        )

        home = (
            node_path.home
            if node_path.coverage_waypoints
            else seed
        )
        transit_waypoints = (
            node_path.transit_waypoints
            if node_path.coverage_waypoints
            else []
        )

        plans[drone_id] = MissionPlan(
            cells=owned_cells,
            waypoints=node_path.coverage_waypoints,
            home=home,
            transit_waypoints=transit_waypoints,
        )

    return plans