import math
import random
import statistics
from typing import Callable, Dict, List, Optional, Tuple


class Place:

    def __init__(self, name: str, tokens: int = 0) -> None:
        self.name = name
        self.tokens = tokens

    def add_tokens(self, count: int) -> None:
        self.tokens += count

    def remove_tokens(self, count: int) -> None:
        if self.tokens < count:
            raise ValueError(f"Недостатньо маркерів у позиції '{self.name}': {self.tokens} < {count}")
        self.tokens -= count


class Transition:
    def __init__(
        self,
        name: str,
        delay_fn: Callable[[], float],
        priority: int = 0,
        prob: float = 1.0,
    ) -> None:
        self.name = name
        self.delay_fn = delay_fn
        self.priority = priority
        self.prob = prob
        self.input_arcs: Dict[Place, int] = {}
        self.output_arcs: Dict[Place, int] = {}
        self.exit_times: List[float] = []

    def add_input(self, place: Place, weight: int = 1) -> None:
        self.input_arcs[place] = weight

    def add_output(self, place: Place, weight: int = 1) -> None:
        self.output_arcs[place] = weight

    def is_enabled(self) -> bool:
        return all(place.tokens >= weight for place, weight in self.input_arcs.items())

    def fire_in(self, current_time: float) -> None:
        for place, weight in self.input_arcs.items():
            place.remove_tokens(weight)
        delay = max(0.0, float(self.delay_fn()))
        self.exit_times.append(current_time + delay)

    def fire_out(self, current_time: float, eps: float = 1e-9) -> int:
        due = [t for t in self.exit_times if abs(t - current_time) <= eps]
        if not due:
            return 0
        self.exit_times = [t for t in self.exit_times if abs(t - current_time) > eps]
        for _ in due:
            for place, weight in self.output_arcs.items():
                place.add_tokens(weight)
        return len(due)

    def min_exit_time(self) -> float:
        return min(self.exit_times) if self.exit_times else math.inf


class StochasticPetriNet:
    def __init__(self, log_events: bool = False) -> None:
        self.places: Dict[str, Place] = {}
        self.transitions: List[Transition] = []
        self.current_time: float = 0.0
        self.log_events = log_events
        self.event_log: List[str] = []

    def add_place(self, name: str, tokens: int = 0) -> Place:
        place = Place(name, tokens)
        self.places[name] = place
        return place

    def add_transition(self, transition: Transition) -> Transition:
        self.transitions.append(transition)
        return transition

    def _activate_enabled_transitions(self) -> None:
        while True:
            enabled = [tr for tr in self.transitions if tr.is_enabled()]
            if not enabled:
                break
            max_priority = max(tr.priority for tr in enabled)
            candidates = [tr for tr in enabled if tr.priority == max_priority]
            random.shuffle(candidates)

            started_any = False
            for tr in candidates:
                if tr.is_enabled() and random.random() <= tr.prob:
                    tr.fire_in(self.current_time)
                    started_any = True
                    if self.log_events:
                        self.event_log.append(f"t={self.current_time:8.3f} мс | ВХІД  -> {tr.name}")
            if not started_any:
                break

    def run(self, worker_place: str = "p3", total_workers: int = 1) -> Dict[str, float]:
        self.current_time = 0.0
        self.event_log.clear()

        busy_worker_time = 0.0
        pool_start_time: Optional[float] = None
        pool_end_time: Optional[float] = None

        self._activate_enabled_transitions()

        while True:
            next_time = min((tr.min_exit_time() for tr in self.transitions), default=math.inf)
            if math.isinf(next_time):
                break

            dt = next_time - self.current_time
            if pool_start_time is not None and pool_end_time is None and worker_place in self.places:
                free_workers = self.places[worker_place].tokens
                busy_workers = max(0, total_workers - free_workers)
                busy_worker_time += busy_workers * dt

            self.current_time = next_time

            for tr in sorted(self.transitions, key=lambda item: item.priority, reverse=True):
                fired_count = tr.fire_out(self.current_time)
                if fired_count > 0:
                    if self.log_events:
                        self.event_log.append(
                            f"t={self.current_time:8.3f} мс | ВИХІД <- {tr.name} (x{fired_count})"
                        )
                    if tr.name == "t2":
                        pool_start_time = self.current_time
                    if tr.name == "t6":
                        pool_end_time = self.current_time

            self._activate_enabled_transitions()

        utilization = 1.0
        if pool_start_time is not None and pool_end_time is not None and pool_end_time > pool_start_time:
            utilization = busy_worker_time / (total_workers * (pool_end_time - pool_start_time))

        return {
            "time_sec": self.current_time / 1000.0,
            "utilization": utilization,
        }


class ParallelPlagiarismPetriModel:
    def __init__(
        self,
        num_files: int,
        num_processes: int,
        shingle_size: int = 7,
        chunksize: Optional[int] = None,
        mu_sigma: Optional[Dict[str, Tuple[float, float]]] = None,
        deterministic: bool = False,
    ) -> None:
        self.N = num_files
        self.P = num_processes
        self.k = shingle_size
        self.C = (
            chunksize
            if chunksize is not None
            else (num_files if num_processes == 1 else max(1, math.ceil(num_files / (4 * num_processes))))
        )
        self.M = math.ceil(self.N / self.C)
        self.deterministic = deterministic

        if mu_sigma is not None:
            self.params = mu_sigma
        else:
            self.params = self.calibrated_params(self.P, self.k, self.C)

    @staticmethod
    def calibrated_params(P: int, k: int, C: int) -> Dict[str, Tuple[float, float]]:
        if P == 1:
            return {
                "t1": (39.8 + 1.15 * k, 2.1),
                "t2": (0.0, 0.0),
                "t3": (0.0, 0.0),
                "t4": ((38.6 + 1.28 * k) * C, 18.5),
                "t5": (0.0, 0.0),
                "t6": (0.0, 0.0),
            }
        return {
            "t1": (39.8 + 1.15 * k, 2.1),
            "t2": (84.5 + 14.2 * P, 6.4),
            "t3": (0.38 * C, 0.05 * math.sqrt(C)),
            "t4": ((38.6 + 1.28 * k) * C, 2.9 * math.sqrt(C)),
            "t5": (0.015 * C, 0.003 * math.sqrt(C)),
            "t6": (12.0 + 0.8 * P, 1.5),
        }

    def _sample_delay(self, tr_name: str) -> Callable[[], float]:
        mu, sigma = self.params[tr_name]
        if self.deterministic or sigma == 0.0:
            return lambda m=mu: m
        return lambda m=mu, s=sigma: max(0.0, random.gauss(m, s))

    def build_network(self, log_events: bool = False) -> StochasticPetriNet:
        net = StochasticPetriNet(log_events=log_events)

        p1 = net.add_place("p1", 1)
        p2 = net.add_place("p2", 0)
        p3 = net.add_place("p3", 0)
        p4 = net.add_place("p4", 0)
        p5 = net.add_place("p5", 0)
        p6 = net.add_place("p6", 0)
        p7 = net.add_place("p7", 0)
        p8 = net.add_place("p8", 0)

        t1 = Transition("t1", self._sample_delay("t1"), priority=0, prob=1.0)
        t1.add_input(p1, 1)
        t1.add_output(p2, 1)

        t2 = Transition("t2", self._sample_delay("t2"), priority=0, prob=1.0)
        t2.add_input(p2, 1)
        t2.add_output(p3, self.P)
        t2.add_output(p4, self.M)

        t3 = Transition("t3", self._sample_delay("t3"), priority=0, prob=1.0)
        t3.add_input(p3, 1)
        t3.add_input(p4, 1)
        t3.add_output(p5, 1)

        t4 = Transition("t4", self._sample_delay("t4"), priority=0, prob=1.0)
        t4.add_input(p5, 1)
        t4.add_output(p6, 1)

        t5 = Transition("t5", self._sample_delay("t5"), priority=1, prob=1.0)
        t5.add_input(p6, 1)
        t5.add_output(p3, 1)
        t5.add_output(p7, 1)

        t6 = Transition("t6", self._sample_delay("t6"), priority=0, prob=1.0)
        t6.add_input(p7, self.M)
        t6.add_output(p8, 1)

        for tr in (t1, t2, t3, t4, t5, t6):
            net.add_transition(tr)

        return net

    def simulate_many(self, runs: int = 100) -> Dict[str, float]:
        times = []
        utils = []
        for _ in range(runs):
            out = self.build_network(log_events=False).run("p3", self.P)
            times.append(out["time_sec"])
            utils.append(out["utilization"])
        return {
            "mean_sec": statistics.mean(times),
            "std_sec": statistics.stdev(times) if runs > 1 else 0.0,
            "min_sec": min(times),
            "max_sec": max(times),
            "mean_util": statistics.mean(utils),
        }