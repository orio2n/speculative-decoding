#!/usr/bin/env python3
"""Étape 4 : bench Python (types de tâche × niveaux de charge) sur le serveur lancé.

Pour chaque (tâche, concurrence), envoie N requêtes en streaming avec au plus `c` requêtes
en vol, et mesure : débit total (tok/s), TPOT et TTFT médians, et les compteurs de
speculative decoding (longueur acceptée, taux d'acceptation). Résultats dans
results_py/<name>.json (fusionnés si le fichier existe : on peut lancer en plusieurs fois),
puis comparaison avec 05_compare.py.

    python demo/04_bench.py --name baseline                         # toutes tâches, c = 1 4 16
    python demo/04_bench.py --name mtp
    python demo/04_bench.py --name ngram --tasks edit rewrite chat --concurrency 1
    python demo/04_bench.py --name mtp --tasks code --concurrency 1 4 16 64
"""
from __future__ import annotations

import argparse
import json
import time
from concurrent.futures import ThreadPoolExecutor

import common as C
from prompts import TASK_LABELS, TASKS


def run_cell(url: str, model: str, task: str, c: int, n: int, args) -> dict:
    prompts = [TASKS[task][i % len(TASKS[task])] for i in range(n)]
    bodies = [C.chat_body(model, pr, args.max_tokens, args.temperature, args.seed + i, args.think)
              for i, pr in enumerate(prompts)]
    before = C.spec_snapshot(url)
    t0 = time.perf_counter()
    with ThreadPoolExecutor(max_workers=c) as pool:
        results = list(pool.map(lambda b: C.stream_chat(url, b), bodies))
    wall = time.perf_counter() - t0
    spec = C.spec_delta(before, C.spec_snapshot(url))

    ok = [r for r in results if not r.error]
    tokens = sum(r.tokens for r in ok)
    chunks = sum(len(r.chunk_sizes()) for r in ok)
    tpot = C.median([r.tpot for r in ok])
    return {
        "task": task, "concurrency": c, "requests": n, "errors": len(results) - len(ok),
        "error_sample": next((r.error for r in results if r.error), None),
        "tokens": tokens, "wall_s": round(wall, 3),
        "output_tps": round(tokens / wall, 2) if wall else 0.0,
        "median_tpot_ms": round(tpot * 1000, 2) if tpot else None,
        "p90_tpot_ms": round(C.percentile([r.tpot for r in ok], 0.9) * 1000, 2) if tpot else None,
        "user_tps": round(1 / tpot, 1) if tpot else None,
        "median_ttft_ms": round(C.median([r.ttft for r in ok]) * 1000, 1) if ok else None,
        "median_e2e_s": round(C.median([r.e2e for r in ok]), 3) if ok else None,
        "tokens_per_chunk": round(tokens / chunks, 3) if chunks else None,
        "accept_len": round(spec["accept_len"], 3) if spec["accept_len"] else None,
        "accept_rate": round(spec["accept_rate"], 3) if spec["accept_rate"] else None,
        "per_pos": [round(v, 3) for v in spec["per_pos"]],
    }


def fmt_row(name: str, row: dict) -> str:
    acc = (f"accept {row['accept_len']:.2f} tok/fwd ({row['accept_rate']:.0%})"
           if row["accept_len"] else C.dim("pas de spec decode"))
    err = C.red(f"  {row['errors']} erreurs : {row['error_sample'][:80]}") if row["errors"] else ""
    tpot = f"{row['median_tpot_ms']:6.1f}" if row["median_tpot_ms"] else "   n/a"
    tps = C.bold(f"{row['output_tps']:8.1f} tok/s")
    return (f"{C.pad(C.cname(name), 10)} {row['task']:<8} c={row['concurrency']:<3} "
            f"{tps}   TPOT {tpot} ms   "
            f"TTFT {row['median_ttft_ms'] or 0:6.0f} ms   {acc}{err}")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    C.add_server_args(p)
    p.add_argument("--name", required=True, help="nom du config servi (baseline, mtp, ngram…)")
    p.add_argument("--tasks", nargs="+", default=list(TASKS), choices=list(TASKS))
    p.add_argument("--concurrency", nargs="+", type=int, default=[1, 4, 16])
    p.add_argument("--requests", type=int,
                   help="requêtes par cellule (défaut : max(nb de prompts de la tâche, 2 × c))")
    C.add_gen_args(p, max_tokens=256)
    p.add_argument("--out", default=str(C.RESULTS_PY), help="dossier de sortie (défaut results_py/)")
    p.add_argument("--no-warmup", action="store_true")
    args = p.parse_args()

    url = C.server_url(args)
    C.wait_ready(url)
    model = C.served_model(url)
    if not args.no_warmup:
        C.warmup(url, model, n=3)

    out_dir = C.Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / f"{args.name}.json"
    data = json.loads(out.read_text(encoding="utf-8")) if out.exists() else {"rows": []}
    params = {"max_tokens": args.max_tokens, "temperature": args.temperature,
              "seed": args.seed, "think": args.think}
    if data.get("params") and data["params"] != params:
        print(C.yellow(f"{out} contenait des mesures avec d'autres paramètres : elles sont remplacées"))
        data["rows"] = []
    data.update({"name": args.name, "model": model, "url": url, "params": params})

    info = f"{model} @ {url} | max_tokens={args.max_tokens} temperature={args.temperature}"
    print(f"{C.cname(args.name)}  {C.dim(info)}")
    t_start = time.time()
    for task in args.tasks:
        print(C.dim(f"── {TASK_LABELS[task]}"))
        for c in args.concurrency:
            n = args.requests or max(len(TASKS[task]), 2 * c)
            row = run_cell(url, model, task, c, n, args)
            print(fmt_row(args.name, row))
            data["rows"] = [r for r in data["rows"]
                            if (r["task"], r["concurrency"]) != (task, c)] + [row]
            out.write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")
    print(C.dim(f"terminé en {time.time() - t_start:.0f} s → {out}"))
    print(C.dim("comparer : python demo/05_compare.py"))


if __name__ == "__main__":
    main()
