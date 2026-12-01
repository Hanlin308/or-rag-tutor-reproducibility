"""Deterministic checks for seven explicitly bounded operations research tasks."""
from fractions import Fraction
from heapq import heappop, heappush
from math import sqrt
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field

Number = Annotated[float, Field(ge=-1_000_000, le=1_000_000, allow_inf_nan=False)]
Positive = Annotated[float, Field(ge=0.000001, le=1_000_000, allow_inf_nan=False)]
Count = Annotated[int, Field(strict=True, ge=0, le=200)]
Weight = Annotated[int, Field(strict=True, ge=1, le=200)]
Vertex = Annotated[int, Field(strict=True, ge=0, le=39)]


class Input(BaseModel):
    model_config = ConfigDict(extra="forbid")


class Constraint(Input):
    coefficients: list[Number] = Field(min_length=1, max_length=20)
    sense: Literal["<=", ">=", "="]
    rhs: Number


class Linear(Input):
    task: Literal["lp", "ip"]
    candidate: list[Number] = Field(min_length=1, max_length=20)
    constraints: list[Constraint] = Field(min_length=1, max_length=30)


class Quadratic(Input):
    task: Literal["nlp"]
    a: Number
    b: Number
    c: Number


class Item(Input):
    weight: Weight
    value: Count


class Knapsack(Input):
    task: Literal["dp"]
    capacity: Count
    items: list[Item] = Field(min_length=1, max_length=25)


class Edge(Input):
    start: Vertex
    end: Vertex
    weight: Number


class Network(Input):
    task: Literal["network"]
    nodes: Annotated[int, Field(strict=True, ge=1, le=40)]
    source: Vertex
    target: Vertex
    edges: list[Edge] = Field(max_length=160)


class Queue(Input):
    task: Literal["queue"]
    arrival: Annotated[float, Field(ge=0, le=1_000_000, allow_inf_nan=False)]
    service: Positive


class Inventory(Input):
    task: Literal["inventory"]
    demand: Positive
    order_cost: Positive
    holding_cost: Positive


Diagnosis = Annotated[
    Linear | Quadratic | Knapsack | Network | Queue | Inventory,
    Field(discriminator="task"),
]


def decimal(value: float) -> Fraction:
    """Use exact arithmetic on the JSON number's decimal representation."""
    return Fraction(str(value))


def check_linear(problem: Linear) -> dict:
    size = len(problem.candidate)
    if any(len(row.coefficients) != size for row in problem.constraints):
        raise ValueError("每条约束的系数个数必须和候选向量长度一致")
    candidate = list(map(decimal, problem.candidate))
    domain_errors = [
        i + 1 for i, value in enumerate(candidate)
        if value < 0 or (problem.task == "ip" and value.denominator != 1)
    ]
    violations = []
    for index, row in enumerate(problem.constraints, 1):
        lhs = sum(decimal(a) * x for a, x in zip(row.coefficients, candidate))
        rhs = decimal(row.rhs)
        holds = {"<=": lhs <= rhs, ">=": lhs >= rhs, "=": lhs == rhs}
        if not holds[row.sense]:
            violations.append({"row": index, "lhs": str(lhs), "rhs": str(rhs), "sense": row.sense})
    return {
        "status": "ok",
        "result": {"feasible": not (domain_errors or violations),
                   "domain_errors": domain_errors, "violations": violations},
        "hint": "逐项检查变量域和约束。可行性检验只验证候选解是否满足条件。",
    }


def check_network(problem: Network) -> dict:
    if max(problem.source, problem.target) >= problem.nodes or any(
        max(edge.start, edge.end) >= problem.nodes for edge in problem.edges
    ):
        raise ValueError("顶点编号必须在 0 到节点数减 1 之间")
    if any(edge.weight < 0 for edge in problem.edges):
        return {"status": "out_of_scope", "hint": "检测到负边权，Dijkstra 的适用条件不成立。"}
    adjacency = [[] for _ in range(problem.nodes)]
    for edge in problem.edges:
        adjacency[edge.start].append((edge.end, decimal(edge.weight)))
    best = {problem.source: Fraction(0)}
    parents = {}
    frontier = [(Fraction(0), problem.source)]
    while frontier:
        distance, node = heappop(frontier)
        if distance != best[node]:
            continue
        if node == problem.target:
            path = [node]
            while node != problem.source:
                node = parents[node]
                path.append(node)
            return {"status": "ok", "result": {"distance": float(distance), "path": path[::-1]},
                    "hint": "当前有向图边权非负，逐步扩展暂定距离最小的节点。"}
        for end, weight in adjacency[node]:
            alternative = distance + weight
            if end not in best or alternative < best[end]:
                best[end] = alternative
                parents[end] = node
                heappush(frontier, (alternative, end))
    return {"status": "unreachable", "hint": "在给定有向图中，起点无法到达终点。"}


def check_knapsack(problem: Knapsack) -> dict:
    values = [0] * (problem.capacity + 1)
    for item in problem.items:
        for capacity in range(problem.capacity, item.weight - 1, -1):
            values[capacity] = max(values[capacity], values[capacity - item.weight] + item.value)
    return {"status": "ok", "result": {"max_value": values[-1]},
            "hint": "处理每件物品时按容量降序更新，保证每件物品至多使用一次。"}


def diagnose(problem: Diagnosis) -> dict:
    if isinstance(problem, Linear):
        return check_linear(problem)
    if isinstance(problem, Network):
        return check_network(problem)
    if isinstance(problem, Knapsack):
        return check_knapsack(problem)
    if isinstance(problem, Quadratic):
        if problem.a <= 0:
            return {"status": "out_of_scope", "hint": "本规则只适用于 a > 0 的无约束凸二次函数。"}
        a, b, c = map(decimal, (problem.a, problem.b, problem.c))
        point = -b / (2 * a)
        value = a * point**2 + b * point + c
        return {"status": "ok", "result": {"minimizer": str(point), "minimum": str(value)},
                "hint": "a > 0 时二阶导数为正，令一阶导数为零得到唯一极小点。"}
    if isinstance(problem, Queue):
        if problem.arrival >= problem.service:
            return {"status": "unstable", "hint": "到达率 λ ≥ 服务率 μ，拒绝使用稳态平均逗留时间公式。"}
        if problem.arrival == 0:
            return {"status": "out_of_scope", "hint": "λ = 0 时没有到达者，本诊断仅解释 0 < λ < μ 的逗留时间。"}
        arrival, service = map(decimal, (problem.arrival, problem.service))
        return {"status": "ok", "result": {"utilization": str(arrival / service),
                                         "mean_time_in_system": str(1 / (service - arrival))},
                "hint": "先确认同一时间单位和 M/M/1 稳态条件，再计算系统内平均逗留时间。"}
    quantity = sqrt(2 * problem.demand * problem.order_cost / problem.holding_cost)
    return {"status": "ok", "result": {"economic_order_quantity": quantity},
            "hint": "基本 EOQ 假定需求率恒定、瞬时补货且不允许缺货，结果是连续批量。"}

