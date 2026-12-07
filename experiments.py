import random
from pathlib import Path
from typing import Dict, List, Tuple
import matplotlib.pyplot as plt
from petri_model import ParallelPlagiarismPetriModel


def run_verification(out_lines: List[str]) -> None:
    header = "=== 3.3 ВЕРИФІКАЦІЯ ІМІТАЦІЙНОЇ МОДЕЛІ (ДЕТЕРМІНОВАНИЙ РЕЖИМ) ==="
    cols = f"{'№':<3} | {'N':<4} | {'P':<3} | {'C':<3} | {'M':<3} | {'T_mod (с)':<10} | {'Завантаження'}"
    sep = "-" * 60
    print(f"\n{header}\n{cols}\n{sep}")
    out_lines.extend([header, cols, sep])

    test_cases = [
        (4, 1, 1),
        (4, 2, 1),
        (4, 4, 1),
        (5, 2, 1),
        (100, 4, 5),
    ]

    for idx, (n_val, p_val, c_val) in enumerate(test_cases, start=1):
        test_delays = {
            "t1": (5.0, 0.0),
            "t2": (10.0 + 2.0 * p_val, 0.0),
            "t3": (0.5 * c_val, 0.0),
            "t4": (40.0 * c_val, 0.0),
            "t5": (0.1 * c_val, 0.0),
            "t6": (2.0 + 0.5 * p_val, 0.0),
        }
        model = ParallelPlagiarismPetriModel(
            num_files=n_val,
            num_processes=p_val,
            chunksize=c_val,
            mu_sigma=test_delays,
            deterministic=True,
        )
        net = model.build_network(log_events=(idx == 4))
        result = net.run("p3", p_val)
        row = (
            f"{idx:<3} | {n_val:<4} | {p_val:<3} | {c_val:<3} | {model.M:<3} | "
            f"{result['time_sec']:<10.4f} | {result['utilization']:.3f}"
        )
        print(row)
        out_lines.append(row)


def run_accuracy_comparison(out_lines: List[str]) -> Tuple[List[int], List[float], List[float]]:
    header = "\n=== 4.2 ПОРІВНЯННЯ ТОЧНОСТІ З РЕАЛЬНОЮ ПРОГРАМОЮ (k=7, 100 прогонів) ==="
    cols = (
        f"{'N':<4} | {'P':<3} | {'T_real (с)':<10} | {'T_mod (с)':<10} | "
        f"{'Похибка (%)':<11} | {'S_real':<7} | {'S_mod'}"
    )
    sep = "-" * 68
    print(f"{header}\n{cols}\n{sep}")
    out_lines.extend([header, cols, sep])

    real_data: Dict[Tuple[int, int], float] = {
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

    seq_real_map: Dict[int, float] = {}
    seq_mod_map: Dict[int, float] = {}

    p_500: List[int] = []
    s_real_500: List[float] = []
    s_mod_500: List[float] = []

    for (n_val, p_val), t_real in real_data.items():
        stats = ParallelPlagiarismPetriModel(n_val, p_val, shingle_size=7).simulate_many(runs=100)
        t_mod = stats["mean_sec"]
        if p_val == 1:
            seq_real_map[n_val] = t_real
            seq_mod_map[n_val] = t_mod
        rel_error = abs(t_mod - t_real) / t_real * 100.0
        s_real = seq_real_map[n_val] / t_real
        s_mod = seq_mod_map[n_val] / t_mod

        if n_val == 500:
            p_500.append(p_val)
            s_real_500.append(round(s_real, 2))
            s_mod_500.append(round(s_mod, 2))

        row = (
            f"{n_val:<4} | {p_val:<3} | {t_real:<10.4f} | {t_mod:<10.4f} | "
            f"{rel_error:<11.2f} | {s_real:<7.2f} | {s_mod:.2f}"
        )
        print(row)
        out_lines.append(row)

    return p_500, s_real_500, s_mod_500


def run_shingle_length_experiment(out_lines: List[str]) -> Tuple[List[int], List[float], List[float]]:
    header = "\n=== 4.3.1 ВПЛИВ ДОВЖИНИ ШИНГЛА k (N=500, P=12, 100 прогонів) ==="
    cols = (
        f"{'k':<4} | {'T_real (с)':<10} | {'T_mod (с)':<10} | {'Похибка (%)':<11} | "
        f"{'S_mod':<7} | {'Завантаження'}"
    )
    sep = "-" * 68
    print(f"{header}\n{cols}\n{sep}")
    out_lines.extend([header, cols, sep])

    real_k_data: Dict[int, float] = {
        2: 3.3028,
        3: 3.4126,
        5: 3.5532,
        7: 3.7067,
        10: 3.9277,
        15: 4.3652,
        20: 4.7083,
    }

    k_vals: List[int] = []
    t_real_vals: List[float] = []
    t_mod_vals: List[float] = []

    for k_val, t_real_par in real_k_data.items():
        seq_stats = ParallelPlagiarismPetriModel(500, 1, shingle_size=k_val).simulate_many(runs=100)
        par_stats = ParallelPlagiarismPetriModel(500, 12, shingle_size=k_val).simulate_many(runs=100)
        t_mod = par_stats["mean_sec"]
        rel_error = abs(t_mod - t_real_par) / t_real_par * 100.0
        s_mod = seq_stats["mean_sec"] / t_mod

        k_vals.append(k_val)
        t_real_vals.append(t_real_par)
        t_mod_vals.append(t_mod)

        row = (
            f"{k_val:<4} | {t_real_par:<10.4f} | {t_mod:<10.4f} | {rel_error:<11.2f} | "
            f"{s_mod:<7.2f} | {par_stats['mean_util']:.3f}"
        )
        print(row)
        out_lines.append(row)

    return k_vals, t_real_vals, t_mod_vals


def run_chunksize_experiment(out_lines: List[str]) -> Tuple[List[int], List[float]]:
    header = "\n=== 4.3.2 ВПЛИВ РОЗМІРУ ПОРЦІЇ CHUNKSIZE C (N=500, P=12, k=7, 100 прогонів) ==="
    cols = f"{'C':<4} | {'M':<4} | {'T_mod (с)':<10} | {'std (с)':<9} | {'S_mod':<7} | {'Завантаження'}"
    sep = "-" * 60
    print(f"{header}\n{cols}\n{sep}")
    out_lines.extend([header, cols, sep])

    seq_time = ParallelPlagiarismPetriModel(500, 1, shingle_size=7).simulate_many(runs=100)["mean_sec"]

    c_vals = [1, 2, 5, 11, 21, 42]
    t_mod_c: List[float] = []

    for c_val in c_vals:
        model = ParallelPlagiarismPetriModel(500, 12, shingle_size=7, chunksize=c_val)
        stats = model.simulate_many(runs=100)
        s_mod = seq_time / stats["mean_sec"]
        t_mod_c.append(stats["mean_sec"])

        row = (
            f"{c_val:<4} | {model.M:<4} | {stats['mean_sec']:<10.4f} | {stats['std_sec']:<9.4f} | "
            f"{s_mod:<7.2f} | {stats['mean_util']:.3f}"
        )
        print(row)
        out_lines.append(row)

    return c_vals, t_mod_c


def build_plots(
    p_500: List[int],
    s_real_500: List[float],
    s_mod_500: List[float],
    k_vals: List[int],
    t_real_k: List[float],
    t_mod_k: List[float],
    c_vals: List[int],
    t_mod_c: List[float],
    out_dir: Path,
) -> None:
    plt.rcParams["font.sans-serif"] = "DejaVu Sans"

    plt.figure(figsize=(7, 4.5))
    plt.plot(p_500, s_real_500, marker="o", linestyle="--", color="black", label="Реальна програма (S_real)")
    plt.plot(p_500, s_mod_500, marker="s", linestyle="-", color="dimgray", label="Модель мережі Петрі (S_mod)")
    plt.title("Залежність прискорення від кількості процесів (N=500, k=7)")
    plt.xlabel("Кількість процесів P, од.")
    plt.ylabel("Коефіцієнт прискорення S, од.")
    plt.grid(True, linestyle=":", alpha=0.6)
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_dir / "fig_4_1_speedup.png", dpi=300)
    plt.close()

    plt.figure(figsize=(7, 4.5))
    plt.plot(k_vals, t_real_k, marker="o", linestyle="--", color="black", label="Реальний час (T_real)")
    plt.plot(k_vals, t_mod_k, marker="s", linestyle="-", color="dimgray", label="Модельний час (T_mod)")
    plt.title("Вплив довжини шингла k на час виконання (N=500, P=12)")
    plt.xlabel("Довжина шингла k, слів")
    plt.ylabel("Час виконання T, с")
    plt.grid(True, linestyle=":", alpha=0.6)
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_dir / "fig_4_2_shingle.png", dpi=300)
    plt.close()

    plt.figure(figsize=(7, 4.5))
    plt.plot(c_vals, t_mod_c, marker="o", linestyle="-", color="black", label="Модельний час T_mod, с")
    plt.title("Вплив розміру порції C на модельний час (N=500, P=12, k=7)")
    plt.xlabel("Розмір порції C, шт.")
    plt.ylabel("Середній час T_mod, с")
    plt.grid(True, linestyle=":", alpha=0.6)
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_dir / "fig_4_3_chunksize.png", dpi=300)
    plt.close()


if __name__ == "__main__":
    random.seed(42)
    out_dir = Path(__file__).resolve().parent
    lines: List[str] = []

    run_verification(lines)
    p_500, s_real_500, s_mod_500 = run_accuracy_comparison(lines)
    k_vals, t_real_k, t_mod_k = run_shingle_length_experiment(lines)
    c_vals, t_mod_c = run_chunksize_experiment(lines)

    build_plots(
        p_500,
        s_real_500,
        s_mod_500,
        k_vals,
        t_real_k,
        t_mod_k,
        c_vals,
        t_mod_c,
        out_dir,
    )

    (out_dir / "experiment_tables.txt").write_text("\n".join(lines), encoding="utf-8")
    print("\nГотово! Таблиці збережено у experiment_tables.txt, графіки — у PNG поруч із файлом.")