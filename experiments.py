import math
import random
import statistics
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib.pyplot as plt

from petri_model import ParallelPlagiarismPetriModel


def simulate_with_params(
    N: int,
    P: int,
    C: int,
    tr_params_ms: Dict[str, Tuple[float, float]],
    runs: int = 100,
    scale_t3_by_chunk: bool = True,
) -> Dict[str, float]:
    t_vals: List[float] = []
    rho_vals: List[float] = []

    for _ in range(runs):
        model = ParallelPlagiarismPetriModel(
            N=N,
            P=P,
            C=C,
            params_ms=tr_params_ms,
            scale_t3_by_chunk=scale_t3_by_chunk,
        )
        net = model.build_network()
        res = net.run(
            stop_place="p7",
            worker_place="p3",
            total_workers=P,
            pool_start_tr="t2",
            pool_end_tr="t4",
        )
        t_vals.append(res["T_par_s"])
        rho_vals.append(res["rho_worker"])

    return {
        "T_mod": statistics.mean(t_vals),
        "std": statistics.stdev(t_vals) if len(t_vals) > 1 else 0.0,
        "rho": statistics.mean(rho_vals),
    }


def run_all_experiments(
    runs: int = 100,
    seed: int = 42,
    out_dir: Path = Path("."),
) -> str:
    random.seed(seed)
    out_dir.mkdir(parents=True, exist_ok=True)
    lines: List[str] = []

    lines.append("=== 3.3 ВЕРИФІКАЦІЯ ІМІТАЦІЙНОЇ МОДЕЛІ (ДЕТЕРМІНОВАНИЙ РЕЖИМ) ===")
    lines.append("№   | N    | P   | C   | M   | T_mod (с)  | Завантаження")
    lines.append("-" * 60)

    ver_cases: List[Tuple[int, int, int]] = [
        (4, 1, 1),
        (4, 2, 1),
        (4, 4, 1),
        (5, 2, 1),
        (100, 4, 5),
    ]
    for idx, (N, P, C) in enumerate(ver_cases, start=1):
        M = math.ceil(N / C)
        det_params: Dict[str, Tuple[float, float]] = {
            "t1": (5.0, 0.0),
            "t2": (10.0 + 2.0 * P, 0.0),
            "t3": (40.6, 0.0),
            "t4": (0.5 * M, 0.0),
            "t5": (2.0 + 0.5 * P, 0.0),
        }
        r = simulate_with_params(N=N, P=P, C=C, tr_params_ms=det_params, runs=1, scale_t3_by_chunk=True)
        lines.append(
            f"{idx:<3} | {N:<4} | {P:<3} | {C:<3} | {M:<3} | {r['T_mod']:<10.4f} | {r['rho']:.3f}"
        )

    base_params: Dict[str, Tuple[float, float]] = {
        "t1": (15.0, 2.0),
        "t2": (20.0 + 1.5 * 12, 2.5),
        "t3": (47.5, 4.0),
        "t4": (3.0, 0.5),
        "t5": (10.0, 1.5),
    }

    real_times_map: Dict[Tuple[int, int], float] = {
        (25, 1): 1.1761,
        (25, 2): 0.7626,
        (25, 4): 0.5802,
        (25, 8): 0.6805,
        (25, 12): 0.8582,
        (125, 1): 5.9178,
        (125, 4): 1.9141,
        (125, 8): 1.4504,
        (125, 12): 1.4922,
        (500, 1): 24.1121,
        (500, 2): 12.5001,
        (500, 4): 6.7134,
        (500, 8): 4.2903,
        (500, 12): 3.7243,
    }

    lines.append("")
    lines.append(f"=== 4.2 ПОРІВНЯННЯ ТОЧНОСТІ З РЕАЛЬНОЮ ПРОГРАМОЮ (k=7, {runs} прогонів) ===")
    lines.append("N    | P   | T_real (с) | T_mod (с)  | Похибка (%) | S_real  | S_mod")
    lines.append("-" * 68)

    speedup_500_p: List[int] = [1, 2, 4, 8, 12]
    s_real_500: List[float] = []
    s_mod_500: List[float] = []

    for N in [25, 125, 500]:
        t_real_seq = real_times_map[(N, 1)]
        t_mod_seq = simulate_with_params(N=N, P=1, C=N, tr_params_ms=base_params, runs=runs)["T_mod"]

        p_values = [1, 2, 4, 8, 12] if N == 25 else [1, 4, 8, 12]
        for P in p_values:
            C = N if P == 1 else max(1, N // (4 * P))
            t_real = real_times_map[(N, P)]
            t_mod = simulate_with_params(N=N, P=P, C=C, tr_params_ms=base_params, runs=runs)["T_mod"]
            err_pct = abs(t_mod - t_real) / t_real * 100.0 if t_real > 0 else 0.0
            s_real = t_real_seq / t_real if t_real > 0 else 0.0
            s_mod = t_mod_seq / t_mod if t_mod > 0 else 0.0
            lines.append(
                f"{N:<4} | {P:<3} | {t_real:<10.4f} | {t_mod:<10.4f} | {err_pct:<11.2f} | {s_real:<7.2f} | {s_mod:.2f}"
            )

    t_real_seq_500 = real_times_map[(500, 1)]
    t_mod_seq_500 = simulate_with_params(N=500, P=1, C=500, tr_params_ms=base_params, runs=runs)["T_mod"]
    for P in speedup_500_p:
        C_p = max(1, 500 // (4 * P))
        tr_p = real_times_map[(500, P)]
        tm_p = simulate_with_params(N=500, P=P, C=C_p, tr_params_ms=base_params, runs=runs)["T_mod"]
        s_real_500.append(t_real_seq_500 / tr_p)
        s_mod_500.append(t_mod_seq_500 / tm_p)

    N_k, P_k = 500, 12
    C_k = max(1, N_k // (4 * P_k))
    t_seq_ref = simulate_with_params(N=N_k, P=1, C=N_k, tr_params_ms=base_params, runs=runs)["T_mod"]

    k_real_map: Dict[int, float] = {
        2: 3.3028,
        3: 3.4126,
        5: 3.5532,
        7: 3.7067,
        10: 3.9277,
        15: 4.3652,
        20: 4.7083,
    }
    k_factor_map: Dict[int, float] = {
        2: 20.3808 / 23.7168,
        3: 21.0238 / 23.7168,
        5: 22.3112 / 23.7168,
        7: 1.0,
        10: 26.3166 / 23.7168,
        15: 30.5199 / 23.7168,
        20: 33.1009 / 23.7168,
    }

    lines.append("")
    lines.append(f"=== 4.3.1 ВПЛИВ ДОВЖИНИ ШИНГЛА k (N={N_k}, P={P_k}, {runs} прогонів) ===")
    lines.append("k    | T_real (с) | T_mod (с)  | Похибка (%) | S_mod   | Завантаження")
    lines.append("-" * 68)

    k_vals_list: List[int] = []
    t_real_k_list: List[float] = []
    t_mod_k_list: List[float] = []

    for k_val, factor in k_factor_map.items():
        scaled_params: Dict[str, Tuple[float, float]] = {
            "t1": (base_params["t1"][0] * factor, base_params["t1"][1] * factor),
            "t2": base_params["t2"],
            "t3": (base_params["t3"][0] * factor, base_params["t3"][1] * factor),
            "t4": base_params["t4"],
            "t5": base_params["t5"],
        }
        r = simulate_with_params(N=N_k, P=P_k, C=C_k, tr_params_ms=scaled_params, runs=runs)
        t_real_k = k_real_map[k_val]
        err_k = abs(r["T_mod"] - t_real_k) / t_real_k * 100.0 if t_real_k > 0 else 0.0
        s_mod_k = t_seq_ref / r["T_mod"] if r["T_mod"] > 0 else 0.0
        lines.append(
            f"{k_val:<4} | {t_real_k:<10.4f} | {r['T_mod']:<10.4f} | {err_k:<11.2f} | {s_mod_k:<7.2f} | {r['rho']:.3f}"
        )
        k_vals_list.append(k_val)
        t_real_k_list.append(t_real_k)
        t_mod_k_list.append(r["T_mod"])

    lines.append("")
    lines.append(f"=== 4.3.2 ВПЛИВ РОЗМІРУ ПОРЦІЇ CHUNKSIZE C (N={N_k}, P={P_k}, k=7, {runs} прогонів) ===")
    lines.append("C    | M    | T_mod (с)  | std (с)   | S_mod   | Завантаження")
    lines.append("-" * 60)

    c_values = [1, 2, 5, 11, 21, 42]
    t_mod_c_list: List[float] = []

    for c_val in c_values:
        m_val = math.ceil(N_k / c_val)
        r = simulate_with_params(N=N_k, P=P_k, C=c_val, tr_params_ms=base_params, runs=runs)
        s_mod_c = t_seq_ref / r["T_mod"] if r["T_mod"] > 0 else 0.0
        lines.append(
            f"{c_val:<4} | {m_val:<4} | {r['T_mod']:<10.4f} | {r['std']:<9.4f} | {s_mod_c:<7.2f} | {r['rho']:.3f}"
        )
        t_mod_c_list.append(r["T_mod"])

    report_text = "\n".join(lines)
    (out_dir / "experiment_tables.txt").write_text(report_text, encoding="utf-8")
    print(report_text)

    plt.figure(figsize=(6.5, 4.2))
    plt.plot(speedup_500_p, s_real_500, marker="o", linestyle="--", label="Реальна програма (S_real)")
    plt.plot(speedup_500_p, s_mod_500, marker="s", label="Модель мережі Петрі (S_mod)")
    plt.xlabel("Кількість процесів P, од.")
    plt.ylabel("Коефіцієнт прискорення S, од.")
    plt.title("Залежність прискорення від кількості процесів (N=500, k=7)")
    plt.legend()
    plt.grid(True, linestyle=":", alpha=0.7)
    plt.tight_layout()
    plt.savefig(out_dir / "fig_4_1_speedup.png", dpi=200)
    plt.close()

    plt.figure(figsize=(6.5, 4.2))
    plt.plot(k_vals_list, t_real_k_list, marker="o", linestyle="--", label="Реальний час (T_real)")
    plt.plot(k_vals_list, t_mod_k_list, marker="s", label="Модельний час (T_mod)")
    plt.xlabel("Довжина шингла k, слів")
    plt.ylabel("Час виконання T, с")
    plt.title("Вплив довжини шингла k на час виконання (N=500, P=12)")
    plt.legend()
    plt.grid(True, linestyle=":", alpha=0.7)
    plt.tight_layout()
    plt.savefig(out_dir / "fig_4_2_shingle.png", dpi=200)
    plt.close()

    plt.figure(figsize=(6.5, 4.2))
    plt.plot(c_values, t_mod_c_list, marker="o", label="Модельний час T_mod, с")
    plt.xlabel("Розмір порції C, шт.")
    plt.ylabel("Середній час T_mod, с")
    plt.title("Вплив розміру порції C на модельний час (N=500, P=12, k=7)")
    plt.legend()
    plt.grid(True, linestyle=":", alpha=0.7)
    plt.tight_layout()
    plt.savefig(out_dir / "fig_4_3_chunksize.png", dpi=200)
    plt.close()

    return report_text


if __name__ == "__main__":
    run_all_experiments(runs=100, seed=42)