"""
Mini-Courier Planner
Design & Analysis of Algorithms (ETCCDA302)

Algorithms:
1. Merge Sort: prioritizes parcels by deadline and priority.
2. 0/1 Knapsack (Dynamic Programming): chooses parcels within vehicle capacity.
3. Dijkstra's Algorithm: finds shortest paths between delivery points.
4. Nearest Neighbor TSP approximation: creates an approximate delivery tour.
5. Runtime benchmark: measures the main algorithmic components.

Run:
    python mini_courier_planner.py
Optional:
    python mini_courier_planner.py --benchmark
"""

from dataclasses import dataclass
from typing import Dict, List, Tuple
import argparse
import random
import time


@dataclass
class Parcel:
    parcel_id: str
    destination: str
    weight: int
    priority: int
    deadline: int
    value: int


def merge_sort_parcels(parcels: List[Parcel]) -> List[Parcel]:
    """Sort by higher priority first, then earlier deadline."""
    if len(parcels) <= 1:
        return parcels[:]
    mid = len(parcels) // 2
    left = merge_sort_parcels(parcels[:mid])
    right = merge_sort_parcels(parcels[mid:])
    result = []
    i = j = 0
    while i < len(left) and j < len(right):
        key_left = (-left[i].priority, left[i].deadline)
        key_right = (-right[j].priority, right[j].deadline)
        if key_left <= key_right:
            result.append(left[i]); i += 1
        else:
            result.append(right[j]); j += 1
    result.extend(left[i:])
    result.extend(right[j:])
    return result


def knapsack_select(parcels: List[Parcel], capacity: int):
    """
    0/1 Knapsack DP. Each parcel can be selected at most once.
    Maximizes total value without exceeding vehicle capacity.
    Returns selected parcels and the DP table.
    """
    n = len(parcels)
    dp = [[0] * (capacity + 1) for _ in range(n + 1)]
    for i in range(1, n + 1):
        wt = parcels[i - 1].weight
        val = parcels[i - 1].value
        for cap in range(capacity + 1):
            dp[i][cap] = dp[i - 1][cap]
            if wt <= cap:
                dp[i][cap] = max(dp[i][cap], val + dp[i - 1][cap - wt])

    selected = []
    cap = capacity
    for i in range(n, 0, -1):
        if dp[i][cap] != dp[i - 1][cap]:
            selected.append(parcels[i - 1])
            cap -= parcels[i - 1].weight
    selected.reverse()
    return selected, dp


def build_graph():
    """Undirected road network: edge weights represent travel distance in km."""
    edges = [
        ("Warehouse", "Sector 14", 4),
        ("Warehouse", "Cyber City", 8),
        ("Warehouse", "Sohna Road", 7),
        ("Sector 14", "Cyber City", 3),
        ("Sector 14", "Golf Course", 6),
        ("Cyber City", "Golf Course", 2),
        ("Cyber City", "Sohna Road", 5),
        ("Golf Course", "Sohna Road", 4),
        ("Golf Course", "Palam Vihar", 7),
        ("Sohna Road", "Palam Vihar", 6),
    ]
    graph = {}
    for u, v, w in edges:
        graph.setdefault(u, []).append((v, w))
        graph.setdefault(v, []).append((u, w))
    return graph


def dijkstra(graph: Dict[str, List[Tuple[str, int]]], source: str):
    """Returns shortest distances and predecessor map from source."""
    unvisited = set(graph)
    dist = {node: float("inf") for node in graph}
    previous = {node: None for node in graph}
    dist[source] = 0
    while unvisited:
        current = min(unvisited, key=lambda node: dist[node])
        if dist[current] == float("inf"):
            break
        unvisited.remove(current)
        for neighbor, weight in graph[current]:
            if neighbor in unvisited and dist[current] + weight < dist[neighbor]:
                dist[neighbor] = dist[current] + weight
                previous[neighbor] = current
    return dist, previous


def reconstruct_path(previous, destination):
    path = []
    current = destination
    while current is not None:
        path.append(current)
        current = previous[current]
    return list(reversed(path))


def nearest_neighbor_tour(graph, start, destinations):
    """
    Approximate TSP route. At each step, visit the unvisited destination
    with the smallest Dijkstra shortest-path distance from the current node.
    Returns tour, total distance, and expanded shortest-path segments.
    """
    remaining = set(destinations)
    remaining.discard(start)
    current = start
    tour = [start]
    total = 0
    segments = []

    while remaining:
        distances, previous = dijkstra(graph, current)
        next_stop = min(remaining, key=lambda node: distances.get(node, float("inf")))
        if distances.get(next_stop, float("inf")) == float("inf"):
            raise ValueError(f"No road path from {current} to {next_stop}")
        segment = reconstruct_path(previous, next_stop)
        segments.append((segment, distances[next_stop]))
        total += distances[next_stop]
        tour.extend(segment[1:])
        current = next_stop
        remaining.remove(next_stop)

    distances, previous = dijkstra(graph, current)
    if start != current:
        if distances.get(start, float("inf")) == float("inf"):
            raise ValueError(f"No return path from {current} to {start}")
        segment = reconstruct_path(previous, start)
        segments.append((segment, distances[start]))
        total += distances[start]
        tour.extend(segment[1:])
    return tour, total, segments


def sample_parcels():
    return [
        Parcel("P101", "Sector 14", 4, 5, 2, 40),
        Parcel("P102", "Cyber City", 6, 4, 1, 50),
        Parcel("P103", "Sohna Road", 5, 3, 3, 35),
        Parcel("P104", "Golf Course", 3, 5, 1, 45),
        Parcel("P105", "Palam Vihar", 7, 2, 4, 30),
        Parcel("P106", "Sector 14", 2, 4, 2, 25),
    ]


def run_demo():
    capacity = 15
    parcels = sample_parcels()
    print("=" * 64)
    print("                 MINI-COURIER PLANNER")
    print("=" * 64)

    start = time.perf_counter()
    sorted_parcels = merge_sort_parcels(parcels)
    sort_time = time.perf_counter() - start

    print("\n1) PARCEL PRIORITIZATION (Merge Sort)")
    for p in sorted_parcels:
        print(f"{p.parcel_id}: destination={p.destination}, weight={p.weight}kg, "
              f"priority={p.priority}, deadline={p.deadline}, value={p.value}")

    start = time.perf_counter()
    selected, dp = knapsack_select(sorted_parcels, capacity)
    knapsack_time = time.perf_counter() - start
    print(f"\n2) PACKING PLAN (0/1 Knapsack; capacity={capacity}kg)")
    for p in selected:
        print(f"{p.parcel_id} -> {p.destination} ({p.weight}kg, value={p.value})")
    print("Total packed weight:", sum(p.weight for p in selected), "kg")
    print("Total parcel value:", sum(p.value for p in selected))

    graph = build_graph()
    destinations = sorted({p.destination for p in selected})
    start = time.perf_counter()
    tour, distance, segments = nearest_neighbor_tour(graph, "Warehouse", destinations)
    route_time = time.perf_counter() - start

    print("\n3) DELIVERY ROUTE (Dijkstra + Nearest Neighbor TSP)")
    print("Visit order:", " -> ".join(tour))
    print("Total round-trip distance:", distance, "km")
    for segment, length in segments:
        print(f"  {' -> '.join(segment)} : {length} km")

    print("\n4) RUNTIME SUMMARY")
    print(f"Merge Sort:       {sort_time:.8f} seconds")
    print(f"Knapsack DP:      {knapsack_time:.8f} seconds")
    print(f"Route planning:   {route_time:.8f} seconds")
    print("\nNote: runtimes depend on computer, Python version and input size.")


def benchmark():
    """Simple repeatable benchmark over increasing parcel counts."""
    graph = build_graph()
    rows = []
    for n in (10, 25, 50, 100, 200):
        rng = random.Random(42 + n)
        parcels = [
            Parcel(f"P{i}", rng.choice(["Sector 14", "Cyber City", "Sohna Road",
                                       "Golf Course", "Palam Vihar"]),
                   rng.randint(1, 8), rng.randint(1, 5),
                   rng.randint(1, 10), rng.randint(10, 100))
            for i in range(n)
        ]
        t0 = time.perf_counter()
        ordered = merge_sort_parcels(parcels)
        sort_s = time.perf_counter() - t0

        t0 = time.perf_counter()
        knapsack_select(ordered, 50)
        dp_s = time.perf_counter() - t0

        destinations = ["Sector 14", "Cyber City", "Sohna Road",
                        "Golf Course", "Palam Vihar"]
        t0 = time.perf_counter()
        nearest_neighbor_tour(graph, "Warehouse", destinations)
        route_s = time.perf_counter() - t0
        rows.append((n, sort_s, dp_s, route_s))

    print("\nBENCHMARK (seconds)")
    print("Parcels | Merge Sort | Knapsack DP | Route Planning")
    for row in rows:
        print(f"{row[0]:7d} | {row[1]:10.8f} | {row[2]:11.8f} | {row[3]:14.8f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Mini-Courier Planner")
    parser.add_argument("--benchmark", action="store_true",
                        help="run runtime tests for multiple input sizes")
    args = parser.parse_args()
    if args.benchmark:
        benchmark()
    else:
        run_demo()
