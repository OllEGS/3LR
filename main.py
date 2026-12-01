"""ЛР № 3. Арбитраж заявок на ячейку в МАС курьерской доставки."""

from __future__ import annotations

import argparse
import csv
from collections.abc import Callable
from dataclasses import asdict, dataclass
from functools import partial
from heapq import heappop, heappush
from itertools import combinations, count
from pathlib import Path
from statistics import mean


# Дорожная сеть и маршрутизация сохранены из ЛР № 1–2. Веса в минутах.
ROADS = {
    ("W", "H"): 4, ("H", "D"): 5, ("W", "D"): 12,
    ("B", "W"): 6, ("B", "H"): 3, ("W", "J"): 6, ("J", "D"): 7,
}
MODES = ("fifo", "deadline", "arbitration")
DEFAULT_AGING = 8


def shortest_path(start: str, goal: str) -> tuple[int, tuple[str, ...]]:
    """Дейкстра по двусторонней сети с положительными весами."""
    frontier = [(0, (start,))]
    settled = set()
    while frontier:
        minutes, path = heappop(frontier)
        vertex = path[-1]
        if vertex in settled:
            continue
        if vertex == goal:
            return minutes, path
        settled.add(vertex)
        for (left, right), cost in ROADS.items():
            neighbor = {left: right, right: left}.get(vertex)
            if neighbor is not None and neighbor not in settled:
                heappush(frontier, (minutes + cost, path + (neighbor,)))
    raise ValueError(f"Нет маршрута из {start} в {goal}")


@dataclass(frozen=True)
class Request:
    released: int
    destination: str
    storage: int
    allowance: int


SCENARIOS = {
    "no-conflict": (
        Request(0, "D", 3, 18), Request(7, "B", 2, 16), Request(14, "J", 4, 24),
    ),
    "two-requests": (Request(0, "D", 8, 32), Request(0, "D", 2, 14)),
    "burst": (
        Request(0, "J", 5, 32), Request(0, "D", 5, 17), Request(0, "B", 2, 13),
        Request(0, "D", 3, 24), Request(2, "J", 2, 26), Request(3, "B", 4, 21),
        Request(6, "D", 3, 28),
    ),
    "aging": (
        Request(0, "D", 4, 40), Request(0, "D", 4, 13), Request(1, "D", 4, 16),
        Request(5, "D", 4, 16), Request(9, "D", 4, 18), Request(13, "D", 4, 20),
        Request(17, "D", 4, 20),
    ),
}


@dataclass
class Order:
    number: int
    request: Request
    holder: str = "W"
    version: int = 0
    state: str = "NEW"
    requested_at: int | None = None
    granted_at: int | None = None
    picked_up_at: int | None = None
    delivered_at: int | None = None

    @property
    def id(self) -> str:
        return f"O{self.number}"

    @property
    def client(self) -> str:
        return f"C{self.number}"

    @property
    def primary(self) -> str:
        return f"K{self.number}"

    @property
    def reserve(self) -> str:
        return f"R{self.number}"

    @property
    def deadline(self) -> int:
        return self.request.released + self.request.allowance

    @property
    def queue_key(self) -> tuple[int, int]:
        return self.requested_at, self.number

    @property
    def wait(self) -> int:
        return self.granted_at - self.requested_at

    @property
    def tardiness(self) -> int:
        return max(0, self.delivered_at - self.deadline)


@dataclass(frozen=True)
class Lease:
    order_id: str
    ready_at: int
    version: int


class Hub:
    def __init__(self) -> None:
        self.waiting: list[Order] = []
        self.cell: Lease | None = None
        self.contentions = 0
        self.guard_overrides = 0

    @staticmethod
    def slack(order: Order, now: int) -> int:
        travel, _ = shortest_path("H", order.request.destination)
        return order.deadline - now - order.request.storage - travel

    def request(self, model: Simulation, order: Order, courier: str, version: int) -> None:
        if order.state != "TO_HUB" or (order.holder, order.version) != (courier, version):
            raise RuntimeError(f"Заявка на {order.id} отклонена по состоянию или полномочиям")
        model.send(courier, "H", "REQUEST_SLOT",
                   f"{order.id}, v{version}, адрес {order.request.destination}, "
                   f"срок t={order.deadline}, ячейка на {order.request.storage} мин")
        order.requested_at = model.time
        order.state = "WAITING"
        self.waiting.append(order)
        model.send("H", courier, "QUEUED", order.id)
        model.schedule(0, self.allocate, model, arbitration=True)

    def allocate(self, model: Simulation) -> None:
        if self.cell is not None or not self.waiting:
            return
        winner, reason = self.choose(model.mode, model.time, model.aging)
        if len(self.waiting) > 1:
            self.contentions += 1
            if model.trace:
                candidates = ", ".join(
                    f"{order.id} (ожидание {model.time - order.requested_at}, "
                    f"запас {self.slack(order, model.time)})" for order in self.waiting
                )
                model.log(f"H: конфликт [{candidates}] → {winner.id}, {reason}")
        self.waiting.remove(winner)
        model.send("H", winner.primary, "GRANT_SLOT",
                   f"{winner.id}, v{winner.version}, {reason}")
        self.handoff(model, winner, winner.primary, winner.version)

    def choose(self, mode: str, now: int, aging: int) -> tuple[Order, str]:
        if mode == "fifo":
            return min(self.waiting, key=lambda order: order.queue_key), "порядок поступления"
        urgent = min(self.waiting, key=lambda order: (self.slack(order, now), order.queue_key))
        if mode == "arbitration":
            protected = [order for order in self.waiting if now - order.requested_at >= aging]
            if protected:
                oldest = min(protected, key=lambda order: order.queue_key)
                self.guard_overrides += int(oldest is not urgent)
                return oldest, "защита от долгого ожидания"
        return urgent, "минимальный запас времени"

    def handoff(self, model: Simulation, order: Order, courier: str, version: int) -> None:
        if (self.cell is not None or order.state != "WAITING"
                or (order.holder, order.version) != (courier, version)):
            raise RuntimeError(f"Нельзя поместить {order.id} в ячейку")
        model.send(courier, "H", "HANDOFF", f"{order.id}, v{version}")
        order.granted_at = model.time
        order.holder = "H"
        order.state = "STORED"
        order.version += 1
        self.cell = Lease(order.id, model.time + order.request.storage, order.version)
        model.send("H", "DSP", "AT_HUB", f"{order.id}, v{version}")
        model.send("DSP", order.reserve, "ASSIGN_RESERVE", f"{order.id}, v{order.version}")
        model.send(order.reserve, "DSP", "ACCEPT", f"{order.id}, v{order.version}")
        model.schedule(order.request.storage, self.pickup, model, order, order.reserve, order.version)

    def pickup(self, model: Simulation, order: Order, courier: str, version: int) -> None:
        if (self.cell is None or self.cell.order_id != order.id or model.time < self.cell.ready_at
                or self.cell.version != version or order.version != version
                or order.state != "STORED" or order.holder != "H" or courier != order.reserve):
            raise RuntimeError(f"Нельзя выдать {order.id} курьеру {courier} по версии {version}")
        model.send(courier, "H", "PICKUP_HUB", f"{order.id}, v{version}")
        self.cell = None
        order.holder = courier
        order.state = "TO_CLIENT"
        order.picked_up_at = model.time
        model.send("H", "DSP", "PICKED_UP", f"{order.id}, v{version}")
        model.schedule(0, self.allocate, model, arbitration=True)
        model.travel(courier, "H", order.request.destination, model.deliver, order, courier, version)


class Simulation:
    def __init__(self, requests: tuple[Request, ...], mode: str, aging: int, trace: bool = False):
        self.mode = mode
        self.aging = aging
        self.trace = trace
        self.time = 0
        self.messages = 0
        self.peak_occupancy = 0
        self.hub = Hub()
        self.orders = [Order(i, request) for i, request in enumerate(requests, 1)]
        self.sequence = count()
        self.events: list[tuple[int, int, int, Callable[[], None]]] = []

    def schedule(self, delay: int, callback: Callable, *args, arbitration: bool = False) -> None:
        # Перед выбором обрабатываем все поступления и освобождения в ту же минуту.
        heappush(self.events, (self.time + delay, int(arbitration), next(self.sequence),
                               partial(callback, *args)))

    def log(self, detail: str) -> None:
        if self.trace:
            print(f"[{self.time:03} мин] {detail}")

    def send(self, sender: str, receiver: str, verb: str, detail: str) -> None:
        self.messages += 1
        self.log(f"{sender} → {receiver} | {verb} | {detail}")

    def travel(self, courier: str, start: str, goal: str, callback: Callable, *args) -> None:
        minutes, path = shortest_path(start, goal)
        self.log(f"{courier}: {' → '.join(path)} ({minutes} мин)")
        self.schedule(minutes, callback, *args)

    def release(self, order: Order) -> None:
        self.send(order.client, "DSP", "REQUEST", f"{order.id}, адрес {order.request.destination}")
        order.version = 1
        self.send("DSP", order.primary, "ASSIGN", f"{order.id}, v{order.version}")
        self.send(order.primary, "W", "PICKUP_W", f"{order.id}, v{order.version}")
        order.holder = order.primary
        order.state = "TO_HUB"
        self.travel(order.primary, "W", "H", self.hub.request, self, order, order.primary, order.version)

    def deliver(self, order: Order, courier: str, version: int) -> None:
        if (order.state != "TO_CLIENT" or (order.holder, order.version) != (courier, version)
                or courier != order.reserve):
            raise RuntimeError(f"Нельзя подтвердить доставку {order.id}")
        order.state = "DELIVERED"
        order.holder = order.client
        order.delivered_at = self.time
        self.send(courier, "DSP", "DELIVERED", f"{order.id}, v{version}")
        self.send("DSP", order.client, "INFORM", f"{order.id}, DELIVERED")

    def verify_state(self) -> None:
        stored = [order.id for order in self.orders if order.holder == "H"]
        expected = [self.hub.cell.order_id] if self.hub.cell else []
        if stored != expected:
            raise RuntimeError(f"Учет грузов не совпадает с состоянием ячейки: {stored}")
        self.peak_occupancy = max(self.peak_occupancy, len(stored))

    def run(self) -> None:
        for order in self.orders:
            self.schedule(order.request.released, self.release, order)
        while self.events:
            self.time, _, _, callback = heappop(self.events)
            callback()
            self.verify_state()
        if self.hub.waiting or self.hub.cell or any(o.delivered_at is None for o in self.orders):
            raise RuntimeError("После завершения симуляции остались необслуженные заявки")


@dataclass(frozen=True)
class Result:
    scenario: str
    mode: str
    aging_threshold_min: int | None
    orders: int
    delivered: int
    on_time: int
    on_time_pct: float
    total_tardiness_min: int
    mean_delivery_min: float
    last_delivery_min: int
    mean_wait_min: float
    max_wait_min: int
    wait_jain: float
    overtakes: int
    contentions: int
    guard_overrides: int
    messages: int
    peak_occupancy: int
    slot_overlap_pairs: int


def measures(name: str, model: Simulation) -> Result:
    orders = model.orders
    waits = [order.wait for order in orders]
    utilities = [1 / (1 + wait) for wait in waits]
    jain = sum(utilities) ** 2 / (len(utilities) * sum(u * u for u in utilities))
    on_time = sum(order.tardiness == 0 for order in orders)
    in_queue_order = sorted(orders, key=lambda order: order.queue_key)
    overtakes = sum(a.granted_at > b.granted_at for a, b in combinations(in_queue_order, 2))
    slot_overlaps = sum(max(a.granted_at, b.granted_at) < min(a.picked_up_at, b.picked_up_at)
                        for a, b in combinations(orders, 2))
    return Result(
        name, model.mode, model.aging if model.mode == "arbitration" else None,
        len(orders), len(orders), on_time, 100 * on_time / len(orders),
        sum(order.tardiness for order in orders),
        mean(order.delivered_at - order.request.released for order in orders),
        max(order.delivered_at for order in orders),
        mean(waits), max(waits), jain, overtakes, model.hub.contentions, model.hub.guard_overrides,
        model.messages, model.peak_occupancy, slot_overlaps,
    )


def order_result(name: str, model: Simulation, order: Order) -> dict:
    return {"scenario": name, "mode": model.mode,
            "aging_threshold_min": model.aging if model.mode == "arbitration" else None,
            "order": order.id, "released": order.request.released,
            "destination": order.request.destination, "storage": order.request.storage,
            "deadline": order.deadline, "requested_at": order.requested_at, "granted_at": order.granted_at,
            "picked_up_at": order.picked_up_at, "delivered_at": order.delivered_at,
            "wait_min": order.wait, "tardiness_min": order.tardiness, "on_time": int(order.tardiness == 0),
            "version": order.version, "holder": order.holder}


def show_summary(results: list[Result]) -> None:
    print("Сценарий      Режим         В срок  Опозд.  Tср     Ож.ср   Ож.макс   J      Обгоны  Пик  Пересеч.")
    for row in results:
        fraction = f"{row.on_time}/{row.orders}"
        print(f"{row.scenario:<14}{row.mode:<14}{fraction:<8}{row.total_tardiness_min:<8}"
              f"{row.mean_delivery_min:<8.2f}{row.mean_wait_min:<8.2f}{row.max_wait_min:<9}"
              f"{row.wait_jain:<7.3f}{row.overtakes:<8}{row.peak_occupancy:<5}{row.slot_overlap_pairs}")
    print("Время в модельных минутах. Опозд. — сумма опозданий, Tср — среднее время доставки, "
          "Ож. — ожидание ячейки, J — индекс справедливости Джейна.")


def write_csv(path: Path, rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scenario", choices=("all", *SCENARIOS), default="all")
    parser.add_argument("--mode", choices=("compare", *MODES), default="compare")
    parser.add_argument("--aging", type=int, default=DEFAULT_AGING,
                        help="порог защиты от долгого ожидания, мин (по умолчанию 8)")
    parser.add_argument("--trace", action="store_true", help="показать ход симуляции")
    parser.add_argument("--csv", type=Path, help="записать сводные метрики")
    parser.add_argument("--orders-csv", type=Path, help="записать результаты по заказам")
    args = parser.parse_args()
    if args.aging < 0:
        parser.error("--aging должен быть неотрицательным")
    modes = MODES if args.mode == "compare" else (args.mode,)
    names = SCENARIOS if args.scenario == "all" else (args.scenario,)
    results = []
    order_rows = []
    for name in names:
        for mode in modes:
            if args.trace:
                threshold = f" | порог={args.aging} мин" if mode == "arbitration" else ""
                print(f"\n=== {name} | {mode}{threshold} ===")
            model = Simulation(SCENARIOS[name], mode, args.aging, trace=args.trace)
            model.run()
            results.append(measures(name, model))
            if args.orders_csv:
                order_rows.extend(order_result(name, model, order) for order in model.orders)
    if args.trace:
        print()
    show_summary(results)
    if args.csv:
        write_csv(args.csv, [asdict(result) for result in results])
    if args.orders_csv:
        write_csv(args.orders_csv, order_rows)


if __name__ == "__main__":
    main()
