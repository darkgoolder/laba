# runner.py — рабочий скрипт ЛР12, вариант 21.
# Вызывается из work.jl: python3 runner.py <diag|variant|ab|verdict>
import sys, os, json, csv
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import torch

import lab07_lib as L07
import lab11_lib as L11
import lab12_lib as L 

VARIANT = 21
SNAP_STEPS = (100, 300, 700, 1000)
TOL = {"nn_psnr": 0.5, "coverage": 0.10, "diversity": 0.05}


def to_serializable(m):
    return {k: float(v) for k, v in m.items()}


def windowed(hist, key, steps, w=100):
    """Средние по окну w шагов перед каждым снимком.
    hist[key] пополняется каждые 10 шагов, поэтому 100 шагов = 10 записей."""
    arr = hist[key]
    out = {}
    for step in steps:
        j = step // 10
        lo = max(0, j - 10)
        out[int(step)] = float(np.mean(arr[lo:j])) if j > 0 else float(np.mean(arr[:1]))
    return out


def step_diag():
    kind, a_cfg, _ = L.variant_settings(VARIANT)
    Xtr = L07.dataset(kind)[0][:a_cfg["n_train"]]
    os.makedirs("samples", exist_ok=True)
    os.makedirs("reports", exist_ok=True)

    snap_metrics = {}
    def cb(step, G):
        m = to_serializable(L11.metrics(G, kind, seed=0))
        snap_metrics[step] = m
        torch.save(L11.sample(G, 16, seed=2000 + step), f"samples/A{VARIANT}_step{step}.pt")
        print(f"[A] шаг {step}: {m}", flush=True)

    G, hist = L11.train_gan(Xtr, a_cfg, seed=101, snapshots=SNAP_STEPS, on_snapshot=cb)
    m_final = to_serializable(L11.metrics(G, kind, seed=0))
    torch.save({"cfg": a_cfg, "state": G.state_dict()}, f"samples/G_A_{VARIANT}.pt")

    data = {
        "final_metrics": m_final,
        "snapshots": snap_metrics,
        "D_real_by_step": windowed(hist, "d_real", SNAP_STEPS),
        "D_fake_by_step": windowed(hist, "d_fake", SNAP_STEPS),
    }
    with open(f"reports/diag_A{VARIANT}.json", "w") as f:
        json.dump(data, f, indent=2)

    with open(f"reports/diag_A{VARIANT}.txt", "w") as f:
        f.write(f"Диагностика режима A, вариант {VARIANT}, seed 101\n")
        f.write("=" * 60 + "\n")
        f.write("шаг | D(real) | D(fake) | nn_psnr | coverage | diversity\n")
        for step in SNAP_STEPS:
            m = snap_metrics[step]
            f.write(f"{step:4d} | {data['D_real_by_step'][step]:.3f}   | "
                    f"{data['D_fake_by_step'][step]:.3f}   | "
                    f"{m['nn_psnr']:.2f}   | {m['coverage']:.3f}    | {m['diversity']:.3f}\n")
        f.write("\nФинал (шаг 1000): " + json.dumps(m_final, indent=2) + "\n")


def step_variant():
    kind, a_cfg, b_cfg = L.variant_settings(VARIANT)

    # собираем сырые списки по seed сами, не полагаясь на формат variant_summary
    A = {m: [] for m in L11.METRICS}
    B = {m: [] for m in L11.METRICS}
    for s in L11.SEEDS:
        A_ = L11.cached_run(kind, a_cfg, s)
        B_ = L11.cached_run(kind, b_cfg, s)
        for m in L11.METRICS:
            A[m].append(A_[m])
            B[m].append(B_[m])

    # summarize из lab11_lib возвращает ровно 7-элементные строки
    M = L11.summarize(A, B)

    rows = []
    for metric, ma, sa, mb, d, q, fl in M:
        rows.append({"metric": metric, "A": float(ma), "s": float(sa),
                     "B": float(mb), "delta": float(d),
                     "ratio": float(q), "gt2s": bool(fl)})

    per_seed = {"nn_psnr": {"A": [], "B": []},
                "coverage": {"A": [], "B": []},
                "diversity": {"A": [], "B": []}}
    for m in per_seed:
        per_seed[m]["A"] = [float(x) for x in A[m]]
        per_seed[m]["B"] = [float(x) for x in B[m]]

    payload = {"rows": rows, "per_seed": per_seed, "seeds": list(L11.SEEDS),
               "kind": kind, "cfg_A": a_cfg, "cfg_B": b_cfg}
    with open(f"reports/summary{VARIANT}.json", "w") as f:
        json.dump(payload, f, indent=2, default=str)

    with open(f"reports/summary{VARIANT}.txt", "w") as f:
        f.write(f"Таблица метрик, вариант {VARIANT} (5 seed × 2 режима)\n")
        f.write("=" * 90 + "\n")
        f.write(f"{'метрика':<12}{'A':>10}{'s':>10}{'B':>10}{'Δ':>10}{'|Δ|/s':>10}{'|Δ|>2s':>10}\n")
        for r in rows:
            ratio = "inf" if r["ratio"] == float("inf") else f"{r['ratio']:.2f}"
            f.write(f"{r['metric']:<12}{r['A']:>10.4f}{r['s']:>10.4f}{r['B']:>10.4f}"
                    f"{r['delta']:>+10.4f}{ratio:>10}{'да' if r['gt2s'] else 'нет':>10}\n")
        f.write("\nЗначения по seed (главные метрики):\n")
        for m in ("nn_psnr", "coverage", "diversity"):
            f.write(f"\n{m}:\n")
            f.write(f"  seed   : {list(L11.SEEDS)}\n")
            f.write(f"  A      : {per_seed[m]['A']}\n")
            f.write(f"  B      : {per_seed[m]['B']}\n")
            f.write(f"  B - A  : {[round(b - a, 4) for a, b in zip(per_seed[m]['A'], per_seed[m]['B'])]}\n")

    with open(f"reports/summary{VARIANT}.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["metric", "A", "s", "B", "delta", "ratio", "gt2s"])
        w.writeheader()
        for r in rows:
            w.writerow(r)


def step_ab():
    kind, _, b_cfg = L.variant_settings(VARIANT)
    Xtr = L07.dataset(kind)[0][:b_cfg["n_train"]]
    os.makedirs("samples", exist_ok=True)
    os.makedirs("reports", exist_ok=True)

    def cb(step, G):
        torch.save(L11.sample(G, 32, seed=3000 + step), f"samples/B{VARIANT}_step{step}.pt")
        print(f"[B] шаг {step}: снимок сохранён", flush=True)

    G, hist = L11.train_gan(Xtr, b_cfg, seed=101, snapshots=(1000,), on_snapshot=cb)
    m_final = to_serializable(L11.metrics(G, kind, seed=0))
    torch.save({"cfg": b_cfg, "state": G.state_dict()}, f"samples/G_B_{VARIANT}.pt")

    data = {
        "final_metrics": m_final,
        "D_real_by_step": windowed(hist, "d_real", SNAP_STEPS),
        "D_fake_by_step": windowed(hist, "d_fake", SNAP_STEPS),
    }
    with open(f"reports/diag_B{VARIANT}.json", "w") as f:
        json.dump(data, f, indent=2)

    with open(f"reports/diag_B{VARIANT}.txt", "w") as f:
        f.write(f"Диагностика режима B (sn=True), вариант {VARIANT}, seed 101\n")
        f.write("=" * 60 + "\n")
        f.write(f"Шаг 1000: D(real)={data['D_real_by_step'][1000]:.3f}, "
                f"D(fake)={data['D_fake_by_step'][1000]:.3f}\n")
        f.write("Метрики: " + json.dumps(m_final, indent=2) + "\n")


def step_verdict():
    with open(f"reports/summary{VARIANT}.json") as f:
        data = json.load(f)
    rows = {r["metric"]: r for r in data["rows"]}

    def verdict_for(metric):
        r = rows[metric]
        tol = TOL[metric]
        d = r["delta"]
        if r["gt2s"] and d > tol:
            return "помог"
        if r["gt2s"] and d < -tol:
            return "навредил"
        return "эффект не найден при пяти seed"

    cov = rows["coverage"]
    main_metric = "coverage" if (cov["A"] > 1e-6 or cov["B"] > 1e-6) else "nn_psnr"

    with open(f"reports/verdict{VARIANT}.txt", "w") as f:
        f.write(f"Вердикт по варианту {VARIANT}\n")
        f.write("=" * 60 + "\n")
        f.write(f"Главная метрика режима 4: {main_metric}\n\n")
        for m in ("nn_psnr", "coverage", "diversity"):
            r = rows[m]
            ratio = "inf" if r["ratio"] == float("inf") else f"{r['ratio']:.2f}"
            f.write(f"{m:<10}  Δ={r['delta']:+.4f}  s={r['s']:.4f}  "
                    f"|Δ|/s={ratio}  |Δ|>2s={'да' if r['gt2s'] else 'нет'}  "
                    f"допуск={TOL[m]}  ->  {verdict_for(m)}\n")
        f.write(f"\nИтог по главной метрике ({main_metric}): {verdict_for(main_metric)}\n")


if __name__ == "__main__":
    {"diag": step_diag, "variant": step_variant,
     "ab": step_ab, "verdict": step_verdict}[sys.argv[1]]()