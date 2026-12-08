#!/usr/bin/env python3
"""Étape 1 : une requête en streaming, chronométrée.

Envoie un prompt au serveur vLLM lancé, affiche la réponse au fil de l'eau, puis les chiffres
clés : TTFT, débit, tokens reçus par chunk (≈ tokens produits par forward) et acceptation du
speculative decoding. La réponse est sauvegardée dans samples/<name>.json : 02_lossless.py et
03_race.py la relisent. Si samples/baseline.json existe, le speedup est affiché directement.

    vllm serve --config configs/baseline.yaml        # terminal 1
    python demo/01_chat.py --name baseline           # terminal 2
    (Ctrl+C dans le terminal 1, puis)  vllm serve --config configs/mtp.yaml
    python demo/01_chat.py --name mtp                # → « ×2.1 plus rapide que baseline »
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter

import common as C
from prompts import TASKS, pick_prompt


def print_chunk_histogram(sizes: list[int]) -> None:
    if not sizes:
        return
    cnt = Counter(sizes)
    total = len(sizes)
    print(f"  {'tokens par chunk':<18}moyenne {C.bold(f'{sum(sizes) / total:.2f}')}"
          f"   {C.dim('(baseline : toujours 1 ; spec decode : des paquets de 1 à k+1)')}")
    for size in sorted(cnt):
        frac = cnt[size] / total
        print(f"  {'':<18}{size} tok {C.bar(frac, 30):<30} {frac:5.0%}")


def reference_name(args) -> str | None:
    """Run de référence : --vs, sinon baseline<suffixe> (mtp_0.8b → baseline_0.8b), sinon baseline."""
    if args.vs:
        return args.vs
    if args.name.startswith("baseline"):
        return None
    suffix = args.name[args.name.find("_"):] if "_" in args.name else ""
    for cand in dict.fromkeys([f"baseline{suffix}", "baseline"]):
        if (C.SAMPLES / f"{cand}.json").exists():
            return cand
    return None


def compare_to(ref: dict, res: C.Result, args, prompt: str, model: str) -> None:
    if ref.get("model") != model:
        print(C.dim(f"  (samples/{ref['name']}.json vient d'un autre modèle ({ref.get('model')}) : "
                    "pas de comparaison ; voir --vs)"))
        return
    same_setup = (ref.get("prompt") == prompt and ref["params"]["max_tokens"] == args.max_tokens
                  and ref["params"]["temperature"] == args.temperature)
    if not same_setup:
        print(C.dim(f"  (samples/{ref['name']}.json a été produit avec un autre prompt ou d'autres "
                    "paramètres : pas de comparaison)"))
        return
    ref_tps = ref["tokens"] / ref["e2e"]
    speedup = res.tps / ref_tps
    color = C.green if speedup >= 1 else C.red
    print(f"  {'vs ' + ref['name']:<18}{color(C.bold(f'×{speedup:.2f}'))} "
          f"({ref_tps:.1f} → {res.tps:.1f} tok/s, {ref['e2e']:.1f} s → {res.e2e:.1f} s)")
    if args.temperature == 0:
        if ref["text"] == res.text:
            print(f"  {'sortie':<18}{C.green('identique ✓')} (lossless)")
        else:
            print(f"  {'sortie':<18}{C.yellow('différente')} → "
                  f"python demo/02_lossless.py {ref['name']} {args.name}")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    C.add_server_args(p)
    p.add_argument("--name", required=True, help="nom du run (baseline, mtp, ngram, draft…) "
                   "→ samples/<name>.json")
    p.add_argument("--task", default="code", choices=list(TASKS), help="type de prompt (défaut : code)")
    p.add_argument("--index", type=int, default=0, help="numéro du prompt dans la tâche")
    p.add_argument("--prompt", help="prompt libre (remplace --task)")
    C.add_gen_args(p, max_tokens=512)
    p.add_argument("--quiet", action="store_true", help="ne pas afficher le texte généré")
    p.add_argument("--no-warmup", action="store_true")
    p.add_argument("--vs", help="run de référence pour le speedup (défaut : baseline<suffixe> s'il "
                   "existe, ex. mtp_0.8b → baseline_0.8b, sinon baseline)")
    args = p.parse_args()

    url = C.server_url(args)
    C.wait_ready(url)
    model = C.served_model(url)
    prompt = args.prompt or pick_prompt(args.task, args.index)
    if not args.no_warmup:
        C.warmup(url, model)

    print(f"{C.cname(args.name)}  {C.dim(f'{model} @ {url}')}")
    print(C.dim("prompt : " + (prompt if len(prompt) < 160 else prompt[:160] + " […]")))
    print(C.dim("─" * 80))

    def show(res: C.Result) -> None:
        if not args.quiet:
            sys.stdout.write(res.events[-1][1])
            sys.stdout.flush()

    before = C.spec_snapshot(url)
    body = C.chat_body(model, prompt, args.max_tokens, args.temperature, args.seed, args.think)
    res = C.stream_chat(url, body, on_event=show)
    spec = C.spec_delta(before, C.spec_snapshot(url))
    if res.error:
        raise SystemExit(C.red(f"\nerreur : {res.error}"))

    print("\n" + C.dim("─" * 80))
    print(f"  {'tokens générés':<18}{res.tokens}  {C.dim(f'(prompt : {res.prompt_tokens}, fin : {res.finish_reason})')}")
    print(f"  {'TTFT':<18}{res.ttft * 1000:.0f} ms  {C.dim('(prefill : le spec decode ne l’accélère pas)')}")
    print(f"  {'durée totale':<18}{res.e2e:.2f} s")
    print(f"  {'débit':<18}{C.bold(f'{res.tps:.1f} tok/s')}"
          + (f"   {C.dim(f'TPOT {res.tpot * 1000:.1f} ms/token')}" if res.tpot else ""))
    print_chunk_histogram(res.chunk_sizes())
    print(f"  {'spec decode':<18}{C.describe_spec(spec)}")

    ref = reference_name(args)
    if ref and ref != args.name and (C.SAMPLES / f"{ref}.json").exists():
        compare_to(C.load_sample(ref), res, args, prompt, model)

    C.SAMPLES.mkdir(exist_ok=True)
    out = C.SAMPLES / f"{args.name}.json"
    out.write_text(json.dumps({
        "name": args.name, "url": url, "model": model, "prompt": prompt,
        "params": {"max_tokens": args.max_tokens, "temperature": args.temperature,
                   "seed": args.seed, "think": args.think},
        "spec": spec, **res.to_dict()}, ensure_ascii=False, indent=1), encoding="utf-8")
    (C.SAMPLES / f"{args.name}.txt").write_text(res.text, encoding="utf-8")
    print(C.dim(f"  → {out.relative_to(C.ROOT)}"))


if __name__ == "__main__":
    main()
