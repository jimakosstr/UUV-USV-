import heapq
import math
from dataclasses import dataclass

@dataclass
class ShipParams:
    vs: float              # speed through water (m/s)
    p_max: float           # max engine power (kW)
    h_max: float           # max allowable wave height (m)
    sfoc: float            # g/kWh
    eta: float             # propulsion efficiency
    rho_air: float
    c_d: float
    a_l: float
    kwave: float
    alpha_wave: float
    r_calm: float          # calm-water resistance (N), simplified constant or function

@dataclass
class Node:
    i: int
    j: int
    t: float

def heuristic(i, j, goal_i, goal_j, min_cost_per_meter):
    d = math.hypot(goal_i - i, goal_j - j)
    return d * min_cost_per_meter

def wind_resistance(ship, v_rel):
    return 0.5 * ship.rho_air * ship.c_d * ship.a_l * (v_rel ** 2)

def wave_resistance(ship, hs, rel_angle):
    return ship.kwave * (hs ** 2) * (1.0 + ship.alpha_wave * math.cos(rel_angle))

def required_power_kw(r_total, vs, eta):
    # N * m/s = W
    return (r_total * vs / eta) / 1000.0

def fuel_rate_kg_per_h(ship, p_req_kw):
    return (ship.sfoc * p_req_kw) / 1000.0

def transition_cost(ship, distance_m, current_along, hs, wind_rel_speed, rel_wave_angle, lambda_time):
    vg = ship.vs + current_along
    if vg <= 0:
        return None

    dt_hours = (distance_m / vg) / 3600.0

    r_total = (
        ship.r_calm
        + wind_resistance(ship, wind_rel_speed)
        + wave_resistance(ship, hs, rel_wave_angle)
    )

    p_req = required_power_kw(r_total, ship.vs, ship.eta)

    if hs > ship.h_max or p_req > ship.p_max:
        return None

    fuel_rate = fuel_rate_kg_per_h(ship, p_req)
    cost = fuel_rate * dt_hours + lambda_time * dt_hours

    return cost, dt_hours, p_req, vg

def astar_route(grid, start, goal, ship, weather_fn, lambda_time, min_cost_per_meter):
    open_heap = []
    heapq.heappush(open_heap, (0.0, start))

    g_cost = {(start.i, start.j, start.t): 0.0}
    parent = {}
    visited = set()

    directions = [(-1,0),(1,0),(0,-1),(0,1),(-1,-1),(-1,1),(1,-1),(1,1)]

    while open_heap:
        _, current = heapq.heappop(open_heap)
        key = (current.i, current.j, current.t)

        if (current.i, current.j) == (goal.i, goal.j):
            path = []
            while key in parent:
                path.append(key)
                key = parent[key]
            path.append((start.i, start.j, start.t))
            path.reverse()
            return path

        if key in visited:
            continue
        visited.add(key)

        for di, dj in directions:
            ni, nj = current.i + di, current.j + dj

            if not grid.is_valid_sea_cell(ni, nj):
                continue

            distance_m = grid.distance(current.i, current.j, ni, nj)

            env = weather_fn(ni, nj, current.t)
            current_along = env["current_along"]
            hs = env["wave_height"]
            wind_rel_speed = env["wind_rel_speed"]
            rel_wave_angle = env["rel_wave_angle"]

            result = transition_cost(
                ship, distance_m, current_along, hs,
                wind_rel_speed, rel_wave_angle, lambda_time
            )

            if result is None:
                continue

            edge_cost, dt_hours, p_req, vg = result
            new_t = current.t + dt_hours
            neighbor = Node(ni, nj, new_t)
            nkey = (neighbor.i, neighbor.j, neighbor.t)

            tentative_g = g_cost[key] + edge_cost

            prev_best = min(
                [v for k, v in g_cost.items() if k[0] == ni and k[1] == nj],
                default=float("inf")
            )

            if tentative_g < prev_best:
                g_cost[nkey] = tentative_g
                parent[nkey] = key
                h = heuristic(ni, nj, goal.i, goal.j, min_cost_per_meter)
                f = tentative_g + h
                heapq.heappush(open_heap, (f, neighbor))

    return None
