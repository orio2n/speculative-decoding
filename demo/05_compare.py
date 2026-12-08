#!/usr/bin/env python3
"""Étape 5 : comparer les runs de 04_bench.py (results_py/*.json).

Affiche dans le terminal :
  1. le speedup par type de tâche à la plus petite concurrence (barres) ;
  2. le débit et le speedup pour chaque concurrence ;
  3. la longueur acceptée (tokens produits par forward) par tâche ;
  4. l'évolution du gain avec la charge (moyenne géométrique sur les tâches) ;

    python demo/05_compare.py                              # tous les runs de results_py/
    python demo/05_compare.py baseline mtp ngram           # sous-ensemble, dans cet ordre
    python demo/05_compare.py --baseline baseline_t07 baseline_t07 mtp_t07
    python demo/05_compare.py --csv results_py/summary.csv
"""
from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path

import common as C
from prompts import TASK_LABELS


def geomean(xs: list[float]) -> float | None:
    xs = [x for x in xs if x and x > 0]
    return math.exp(sum(map(math.log, xs)) / len(xs)) if xs else None


def fmt_speedup(s: float | None) -> str:
    if s is None:
        return C.dim("–")
    txt = f"×{s:.2f}"
    return C.green(txt) if s >= 1.05 else C.red(txt) if s < 0.95 else txt


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("names", nargs="*", help="runs à comparer (défaut : tous)")
    p.add_argument("--results", default=str(C.RESULTS_PY))
    p.add_argument("--baseline", default="baseline", help="run de référence (défaut baseline)")
    p.add_argument("--csv", help="exporte toutes les mesures dans ce fichier CSV")
    args = p.parse_args()

    res_dir = Path(args.results)
    files = ([res_dir / f"{n}.json" for n in args.names] if args.names
             else sorted(res_dir.glob("*.json")))
    runs = {}
    for f in files:
        if not f.exists():
            raise SystemExit(f"{f} introuvable : python demo/04_bench.py --name {f.stem}")
        d = json.loads(f.read_text(encoding="utf-8"))
        if "rows" in d:
            runs[d["name"]] = d
    if not runs:
        raise SystemExit(f"aucun résultat dans {res_dir}/ : lancer d'abord demo/04_bench.py")

    names = list(runs)
    if not args.names:  # baseline d'abord
        names.sort(key=lambda n: (n != args.baseline, n))
    base = runs.get(args.baseline)
    if base is None:
        print(C.yellow(f"pas de run « {args.baseline} » : speedups non calculés"))
    params = {json.dumps(runs[n]["params"], sort_keys=True) for n in names}
    if len(params) > 1:
        print(C.yellow("attention : les runs n'ont pas tous les mêmes paramètres "
                       "(max_tokens, temperature…) : " + ", ".join(
                           f"{n}={runs[n]['params']}" for n in names)))

    idx = {(n, r["task"], r["concurrency"]): r for n in names for r in runs[n]["rows"]}
    tasks = [t for t in TASK_LABELS if any(k[1] == t for k in idx)]
    concs = sorted({k[2] for k in idx})

    def speedup(n, t, c):
        r, b = idx.get((n, t, c)), idx.get((args.baseline, t, c))
        return r["output_tps"] / b["output_tps"] if r and b and b["output_tps"] else None

    others = [n for n in names if n != args.baseline]

    # 1. barres : speedup par tâche à la plus petite concurrence
    c0 = concs[0]
    if base and others:
        print(C.bold(f"\n1. Speedup du débit vs {args.baseline}, par type de tâche (concurrence {c0})\n"))
        top = max([speedup(n, t, c0) or 0 for n in others for t in tasks] + [1.0])
        for t in tasks:
            print(f"  {TASK_LABELS[t]}")
            for n in others:
                s = speedup(n, t, c0)
                if s is None:
                    continue
                print(f"    {C.pad(C.cname(n), 12)} "
                      f"{C.paint(C.pad(C.bar(s / top, 40), 41), C.name_color(n))}{fmt_speedup(s)}")
            print(f"    {C.pad(C.cname(args.baseline), 12)} "
                  f"{C.paint(C.pad(C.bar(1 / top, 40), 41), C.name_color(args.baseline))}×1.00")

    # 2. débit + speedup, une table par concurrence
    print(C.bold("\n2. Débit de sortie total (tok/s) et speedup\n"))
    for c in concs:
        rows = []
        for n in names:
            cells = []
            for t in tasks:
                r = idx.get((n, t, c))
                cells.append(f"{r['output_tps']:.0f} {fmt_speedup(speedup(n, t, c)) if n != args.baseline else C.dim('réf.')}"
                             if r else C.dim("–"))
            rows.append([C.cname(n)] + cells)
        print(C.dim(f"  concurrence = {c}"))
        print("  " + C.table([""] + [TASK_LABELS[t] for t in tasks], rows).replace("\n", "\n  ") + "\n")

    # 3. acceptation
    spec_names = [n for n in names if any(idx.get((n, t, c), {}).get("accept_len") for t in tasks for c in concs)]
    if spec_names:
        print(C.bold("3. Tokens produits par forward du modèle cible (longueur acceptée, baseline = 1)\n"))
        rows = []
        for n in spec_names:
            cells = []
            for t in tasks:
                rs = [idx[(n, t, c)] for c in concs if (n, t, c) in idx and idx[(n, t, c)]["accept_len"]]
                if rs:
                    al = sum(r["accept_len"] for r in rs) / len(rs)
                    ar = sum(r["accept_rate"] for r in rs) / len(rs)
                    cells.append(f"{al:.2f} {C.dim(f'({ar:.0%})')}")
                else:
                    cells.append(C.dim("–"))
            rows.append([C.cname(n)] + cells)
        print("  " + C.table([""] + [TASK_LABELS[t] for t in tasks], rows).replace("\n", "\n  "))
        print(C.dim("  (entre parenthèses : taux d'acceptation des tokens proposés)\n"))

    # 4. le gain fond avec la charge
    if base and others and len(concs) > 1:
        print(C.bold("4. Speedup en fonction de la charge (moyenne géométrique sur les tâches) "
                     "et TPOT médian\n"))
        rows = []
        for n in names:
            cells = []
            for c in concs:
                s = geomean([speedup(n, t, c) for t in tasks])
                tp = [idx[(n, t, c)]["median_tpot_ms"] for t in tasks
                      if (n, t, c) in idx and idx[(n, t, c)]["median_tpot_ms"]]
                tpot = C.dim(f"{sum(tp) / len(tp):.1f} ms") if tp else ""
                cells.append(f"{fmt_speedup(s) if n != args.baseline else 'réf.'} {tpot}")
            rows.append([C.cname(n)] + cells)
        print("  " + C.table([""] + [f"c = {c}" for c in concs], rows).replace("\n", "\n  "))
        print(C.dim("  → le gain diminue quand la charge augmente : le GPU n'a plus de calcul « gratuit »"
                    " pour vérifier des tokens qui seront rejetés.\n"))

    if args.csv:
        fields = ["name", "task", "concurrency", "requests", "errors", "tokens", "wall_s", "output_tps",
                  "speedup", "median_tpot_ms", "p90_tpot_ms", "user_tps", "median_ttft_ms",
                  "median_e2e_s", "tokens_per_chunk", "accept_len", "accept_rate"]
        with open(args.csv, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
            w.writeheader()
            for (n, t, c), r in sorted(idx.items()):
                s = speedup(n, t, c)
                w.writerow({**r, "name": n, "speedup": round(s, 3) if s else ""})
        print(C.dim(f"→ {args.csv}"))


if __name__ == "__main__":
    main()
