import math
import random
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Tuple


@dataclass
class Place:
    name: str
    tokens: int = 0

    def add_tokens(self, count: int) -> None:
        self.tokens += count

    def remove_tokens(self, count: int) -> None:
        if self.tokens < count:
            raise ValueError(
                f"Недостатньо маркерів у позиції '{self.name}': є {self.tokens}, потрібно {count}"
            )
        self.tokens -= count


@dataclass
class Transition:
    name: str
    delay_fn: Callable[[], float]
    priority: int = 0
    prob: float = 1.0
    input_arcs: List[Tuple[Place, int]] = field(default_factory=list)
    output_arcs: List[Tuple[Place, int]] = field(default_factory=list)
    exit_times: List[float] = field(default_factory=list)

    def is_enabled(self) -> bool:
        return all(place.tokens >= weight for place, weight in self.input_arcs)

    def fire_in(self, current_time: float) -> float:
        for place, weight in self.input_arcs:
            place.remove_tokens(weight)
        delay = max(0.0, float(self.delay_fn()))
        exit_time = current_time + delay
        self.exit_times.append(exit_time)
        return exit_time

    def fire_out(self, current_time: float) -> int:
        completed = [
            t for t in self.exit_times
            if math.isclose(t, current_time, rel_tol=1e-12, abs_tol=1e-9)
        ]
        if not completed:
            return 0

        self.exit_times = [
            t for t in self.exit_times
            if not math.isclose(t, current_time, rel_tol=1e-12, abs_tol=1e-9)
        ]

        for _ in completed:
            for place, weight in self.output_arcs:
                place.add_tokens(weight)

        return len(completed)

    def min_exit_time(self) -> float:
        return min(self.exit_times) if self.exit_times else math.inf


class StochasticPetriNet:
    def __init__(self) -> None:
        self.places: Dict[str, Place] = {}
        self.transitions: List[Transition] = []
        self.current_time: float = 0.0
        self.event_log: List[Tuple[float, str, str]] = []

    def add_place(self, name: str, tokens: int = 0) -> Place:
        place = Place(name=name, tokens=tokens)
        self.places[name] = place
        return place

    def add_transition(
        self,
        name: str,
        delay_fn: Callable[[], float],
        input_arcs: List[Tuple[str, int]],
        output_arcs: List[Tuple[str, int]],
        priority: int = 0,
        prob: float = 1.0,
    ) -> Transition:
        tr = Transition(
            name=name,
            delay_fn=delay_fn,
            priority=priority,
            prob=prob,
            input_arcs=[(self.places[p_name], w) for p_name, w in input_arcs],
            output_arcs=[(self.places[p_name], w) for p_name, w in output_arcs],
        )
        self.transitions.append(tr)
        return tr

    @staticmethod
    def _has_shared_inputs(tr_a: Transition, tr_b: Transition) -> bool:
        places_a = {p.name for p, _ in tr_a.input_arcs}
        places_b = {p.name for p, _ in tr_b.input_arcs}
        return bool(places_a & places_b)

    def _activate_enabled_transitions(self) -> None:
        while True:
            enabled = [tr for tr in self.transitions if tr.is_enabled()]
            if not enabled:
                break

            max_prio = max(tr.priority for tr in enabled)
            candidates = [tr for tr in enabled if tr.priority == max_prio]

            first = candidates[0]
            conflict_group = [
                tr for tr in candidates
                if tr is first or self._has_shared_inputs(first, tr)
            ]

            if len(conflict_group) > 1:
                weights = [max(0.0, tr.prob) for tr in conflict_group]
                if sum(weights) <= 0:
                    selected = random.choice(conflict_group)
                else:
                    selected = random.choices(conflict_group, weights=weights, k=1)[0]
            else:
                selected = first
                if random.random() > selected.prob:
                    break

            exit_t = selected.fire_in(self.current_time)
            self.event_log.append((self.current_time, "fire_in", f"{selected.name} -> {exit_t:.4f}"))

    def run(
        self,
        stop_place: str = "p7",
        worker_place: str = "p3",
        total_workers: int = 1,
        pool_start_tr: str = "t2",
        pool_end_tr: str = "t4",
        max_steps: int = 200_000,
    ) -> Dict[str, float]:
        self.current_time = 0.0
        self.event_log.clear()

        pool_start_time: Optional[float] = None
        pool_end_time: Optional[float] = None
        busy_worker_time: float = 0.0

        self._activate_enabled_transitions()

        steps = 0
        while self.places[stop_place].tokens == 0 and steps < max_steps:
            steps += 1
            next_time = min((tr.min_exit_time() for tr in self.transitions), default=math.inf)
            if math.isinf(next_time):
                break

            dt = next_time - self.current_time
            if pool_start_time is not None and pool_end_time is None and dt > 0:
                free_workers = self.places[worker_place].tokens
                busy_workers = max(0, total_workers - free_workers)
                busy_worker_time += busy_workers * dt

            self.current_time = next_time

            for tr in sorted(self.transitions, key=lambda item: item.priority, reverse=True):
                fired_count = tr.fire_out(self.current_time)
                if fired_count > 0:
                    self.event_log.append((self.current_time, "fire_out", f"{tr.name} x{fired_count}"))
                    if tr.name == pool_start_tr and pool_start_time is None:
                        pool_start_time = self.current_time
                    if tr.name == pool_end_tr and pool_end_time is None:
                        pool_end_time = self.current_time

            self._activate_enabled_transitions()

        if (
            pool_start_time is not None
            and pool_end_time is not None
            and pool_end_time > pool_start_time
            and total_workers > 0
        ):
            active_duration = pool_end_time - pool_start_time
            rho_worker = busy_worker_time / (total_workers * active_duration)
        else:
            rho_worker = 0.0

        return {
            "t_end_ms": self.current_time,
            "T_par_s": self.current_time / 1000.0,
            "rho_worker": rho_worker,
        }


class ParallelPlagiarismPetriModel:
   
    def __init__(
        self,
        N: int,
        P: int,
        params_ms: Dict[str, Tuple[float, float]],
        C: Optional[int] = None,
        scale_t3_by_chunk: bool = True,
    ) -> None:
        if N <= 0 or P <= 0:
            raise ValueError("N та P мають бути додатними цілими числами")
        self.N = N
        self.P = P
        self.C = C if C is not None else max(1, N // (4 * P))
        self.M = math.ceil(N / self.C)
        self.params_ms = params_ms
        self.scale_t3_by_chunk = scale_t3_by_chunk

    @staticmethod
    def _normal_delay(mu: float, sigma: float, multiplier: int = 1) -> Callable[[], float]:
        eff_mu = mu * multiplier
        eff_sigma = sigma * multiplier
        if eff_sigma <= 0.0:
            return lambda: eff_mu
        return lambda: max(0.0, random.gauss(eff_mu, eff_sigma))

    def build_network(self) -> StochasticPetriNet:
        net = StochasticPetriNet()

        net.add_place("p1", tokens=1)
        net.add_place("p2", tokens=0)
        net.add_place("p3", tokens=0)
        net.add_place("p4", tokens=0)
        net.add_place("p5", tokens=0)
        net.add_place("p6", tokens=0)
        net.add_place("p7", tokens=0)

        t3_mult = self.C if self.scale_t3_by_chunk else 1

        net.add_transition(
            name="t1",
            delay_fn=self._normal_delay(*self.params_ms["t1"]),
            input_arcs=[("p1", 1)],
            output_arcs=[("p2", 1)],
        )
        net.add_transition(
            name="t2",
            delay_fn=self._normal_delay(*self.params_ms["t2"]),
            input_arcs=[("p2", 1)],
            output_arcs=[("p3", self.P), ("p4", self.M)],
        )
        net.add_transition(
            name="t3",
            delay_fn=self._normal_delay(*self.params_ms["t3"], multiplier=t3_mult),
            input_arcs=[("p3", 1), ("p4", 1)],
            output_arcs=[("p3", 1), ("p5", 1)],
        )
        net.add_transition(
            name="t4",
            delay_fn=self._normal_delay(*self.params_ms["t4"]),
            input_arcs=[("p5", self.M)],
            output_arcs=[("p6", 1)],
        )
        net.add_transition(
            name="t5",
            delay_fn=self._normal_delay(*self.params_ms["t5"]),
            input_arcs=[("p6", 1)],
            output_arcs=[("p7", 1)],
        )

        return net

    def simulate_many(self, runs: int = 100) -> Dict[str, float]:
        times: List[float] = []
        utils: List[float] = []

        for _ in range(runs):
            net = self.build_network()
            res = net.run(
                stop_place="p7",
                worker_place="p3",
                total_workers=self.P,
                pool_start_tr="t2",
                pool_end_tr="t4",
            )
            times.append(res["T_par_s"])
            utils.append(res["rho_worker"])

        return {
            "T_mean_s": sum(times) / len(times),
            "rho_mean": sum(utils) / len(utils),
        }