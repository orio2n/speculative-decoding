#!/usr/bin/env python3
"""Snapshot des compteurs Prometheus de speculative decoding exposés par vLLM (/metrics).

Les compteurs sont cumulatifs depuis le démarrage du serveur : bench.sh prend un
snapshot avant et après chaque run, et plot_results.py calcule la différence.

Usage : python scripts/spec_metrics.py --url http://localhost:8000 > snapshot.json
"""
import argparse
import json
import re
import urllib.request

# vllm:spec_decode_<name>_total{labels} <value>
LINE = re.compile(r"^vllm:spec_decode_([a-z_]+)_total(\{[^}]*\})?\s+(\S+)$")
POSITION = re.compile(r'position="(\d+)"')
FIELDS = {
    "num_drafts": "drafts",                # nb d'étapes de vérification
    "num_draft_tokens": "draft_tokens",    # nb de tokens proposés
    "num_accepted_tokens": "accepted_tokens",  # nb de tokens proposés acceptés
}


def snapshot(url: str) -> dict:
    text = urllib.request.urlopen(f"{url}/metrics", timeout=10).read().decode()
    out = {"drafts": 0.0, "draft_tokens": 0.0, "accepted_tokens": 0.0, "accepted_per_pos": {}}
    for line in text.splitlines():
        m = LINE.match(line)
        if not m:
            continue
        name, labels, value = m.group(1), m.group(2) or "", float(m.group(3))
        if name == "num_accepted_tokens_per_pos":
            pos = POSITION.search(labels)
            if pos:
                key = pos.group(1)
                out["accepted_per_pos"][key] = out["accepted_per_pos"].get(key, 0.0) + value
        elif name in FIELDS:
            out[FIELDS[name]] += value  # somme sur les labels (engine, model_name…)
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--url", default="http://localhost:8000")
    print(json.dumps(snapshot(p.parse_args().url)))
