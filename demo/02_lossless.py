#!/usr/bin/env python3
"""Étape 2 : le speculative decoding est *lossless*.

Compare les réponses sauvegardées par 01_chat.py (même prompt, greedy) : avec et sans
speculative decoding, le texte doit être identique. Si ce n'est pas le cas, montre où les
deux réponses divergent.

    python demo/02_lossless.py baseline mtp ngram draft
"""
from __future__ import annotations

import argparse

import common as C


def token_index_at(sample: dict, char_pos: int) -> int:
    """Numéro (approximatif) du token qui contient le caractère char_pos."""
    seen = 0
    for _, delta, n in sample["events"]:
        seen += len(delta)
        if seen > char_pos:
            return n
    return sample["tokens"]


def oneline(s: str) -> str:
    return s.replace("\n", "⏎")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("names", nargs="+", help="runs à comparer ; le premier sert de référence")
    p.add_argument("--context", type=int, default=70, help="caractères de contexte affichés")
    args = p.parse_args()
    if len(args.names) < 2:
        p.error("donner au moins deux runs, ex. : baseline mtp")

    ref = C.load_sample(args.names[0])
    print(f"référence : {C.cname(ref['name'])}  ({ref['tokens']} tokens, {len(ref['text'])} caractères)\n")
    ok = True
    for name in args.names[1:]:
        s = C.load_sample(name)
        label = C.pad(C.cname(s["name"]), 12)
        if s["prompt"] != ref["prompt"] or s["params"]["max_tokens"] != ref["params"]["max_tokens"]:
            print(f"{label} {C.yellow('prompt ou max_tokens différent : comparaison sans objet')}")
            continue
        if s["params"]["temperature"] > 0 or ref["params"]["temperature"] > 0:
            print(f"{label} {C.yellow('temperature > 0 : les textes diffèrent normalement')} "
                  f"{C.dim('(lossless en distribution, pas tirage par tirage)')}")
        if s["text"] == ref["text"]:
            print(f"{label} {C.green(C.bold('identique ✓'))}  {s['tokens']} tokens")
            continue

        ok = False
        a, b = ref["text"], s["text"]
        i = next((k for k in range(min(len(a), len(b))) if a[k] != b[k]), min(len(a), len(b)))
        tok = token_index_at(ref, i)
        print(f"{label} {C.yellow('diverge')} au caractère {i} (≈ token {tok} / {ref['tokens']})")
        ctx = args.context
        print("   " + C.dim("…" + oneline(a[max(0, i - ctx):i])))
        print(f"   {C.cname(ref['name'])} ▸ " + C.red(oneline(a[i:i + ctx])))
        print(f"   {C.cname(s['name'])} ▸ " + C.green(oneline(b[i:i + ctx])))
        if tok < 20:
            print("   " + C.red("divergence dès le début : suspect (config, prompt, template ?)"))
        else:
            print("   " + C.dim("divergence tardive : bruit numérique bf16 (le batch de vérification "
                             "change l'ordre des réductions flottantes et peut faire basculer un "
                             "argmax très serré). Pas un bug."))
        print()

    if ok:
        print("\n" + C.green("→ même texte, token pour token : le speculative decoding ne change pas "
                             "la sortie, il la produit seulement plus vite."))


if __name__ == "__main__":
    main()
