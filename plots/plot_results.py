#!/usr/bin/env python3
"""Figures de comparaison baseline vs speculative decoding, à partir de results/.

Entrée attendue (produite par scripts/bench.sh) :
    results/<config>/config.yaml
    results/<config>/<dataset>_c<concurrency>.json              # sortie de `vllm bench serve`
    results/<config>/<dataset>_c<concurrency>.spec_before.json  # compteurs spec decode
    results/<config>/<dataset>_c<concurrency>.spec_after.json

Usage :
    python plots/plot_results.py                          # configs principaux
    python plots/plot_results.py --configs baseline mtp   # sous-ensemble
    python plots/plot_results.py --format png,pdf

Dépendances : matplotlib, pyyaml.
"""
from __future__ import annotations

import argparse
import csv
import json
import re
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path

import matplotlib.pyplot as plt
import yaml
from matplotlib.ticker import FuncFormatter

# --------------------------------------------------------------------------- style
# La couleur suit la *méthode* (jamais le rang) : mtp est toujours bleu, etc.
# La baseline est la référence : gris neutre en pointillés.
TEXT, TEXT_2, GRID = "#191919", "#666666", "#e6e6e6"
BASELINE_COLOR = "#8c8c8c"
METHOD_ORDER = ["mtp", "draft_model", "ngram", "eagle"]
METHOD_COLORS = {"mtp": "#257de0", "draft_model": "#f47230", "ngram": "#00b894", "eagle": "#6a4ce2"}
EXTRA_COLORS = ["#f2a600", "#ee7fac", "#008a17", "#ec4647"]
METHOD_LABELS = {"baseline": "Baseline", "mtp": "MTP", "draft_model": "Draft 0.8B",
                 "ngram": "N-gram", "eagle": "EAGLE"}
DATASET_LABELS = {"mt-bench": "Chat (MT-Bench)", "instructcoder": "Code (InstructCoder)",
                  "aime": "Maths (AIME)", "blazedit": "Édition de code (Blazedit)"}


def tick_label(ds: str) -> str:  # sur 2 lignes pour les axes x
    return DATASET_LABELS.get(ds, ds).replace(" (", "\n(")
DATASET_ORDER = list(DATASET_LABELS)

plt.rcParams.update({
    "figure.dpi": 110, "savefig.dpi": 200, "savefig.bbox": "tight",
    "font.size": 10, "axes.titlesize": 11, "axes.titleweight": "semibold",
    "axes.titlecolor": TEXT, "axes.labelcolor": TEXT_2, "axes.edgecolor": GRID,
    "xtick.color": TEXT_2, "ytick.color": TEXT_2, "xtick.major.size": 0, "ytick.major.size": 0,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True,
    "legend.frameon": False, "lines.linewidth": 2, "lines.markersize": 6,
})


# --------------------------------------------------------------------------- données
@dataclass
class Run:
    config: str
    method: str          # baseline | mtp | draft_model | ngram | …
    k: int               # num_speculative_tokens (0 pour la baseline)
    dataset: str
    concurrency: int
    output_tput: float   # tokens générés / s (tous utilisateurs confondus)
    tpot_ms: float       # temps par token de sortie, médiane (latence ressentie)
    ttft_ms: float       # temps avant le 1er token, médiane
    e2el_ms: float       # latence de bout en bout, médiane
    drafts: float = 0.0
    draft_tokens: float = 0.0
    accepted: float = 0.0
    accepted_per_pos: dict[int, float] = field(default_factory=dict)


def normalize_method(spec: dict | None) -> str:
    if not spec:
        return "baseline"
    method = spec.get("method") or ("draft_model" if spec.get("model") else "unknown")
    if "mtp" in method:          # qwen3_next_mtp, mtp, deepseek_mtp…
        return "mtp"
    if method.startswith("eagle"):
        return "eagle"
    return method


def load_config(cfg_dir: Path) -> tuple[str, int]:
    cfg = yaml.safe_load((cfg_dir / "config.yaml").read_text())
    spec = cfg.get("speculative-config")
    if isinstance(spec, str):
        spec = json.loads(spec)
    return normalize_method(spec), int(spec.get("num_speculative_tokens", 0)) if spec else 0


def load_runs(results: Path) -> list[Run]:
    runs = []
    for cfg_dir in sorted(p for p in results.iterdir() if (p / "config.yaml").exists()):
        method, k = load_config(cfg_dir)
        for f in sorted(cfg_dir.glob("*_c*.json")):
            m = re.fullmatch(r"(.+)_c(\d+)\.json", f.name)
            if not m:
                continue  # fichiers .spec_before / .spec_after
            res = json.loads(f.read_text())
            run = Run(cfg_dir.name, method, k, m.group(1), int(m.group(2)),
                      output_tput=res["output_throughput"],
                      tpot_ms=res.get("median_tpot_ms", float("nan")),
                      ttft_ms=res.get("median_ttft_ms", float("nan")),
                      e2el_ms=res.get("median_e2el_ms", float("nan")))
            before = cfg_dir / f"{f.stem}.spec_before.json"
            after = cfg_dir / f"{f.stem}.spec_after.json"
            if before.exists() and after.exists():
                b, a = json.loads(before.read_text()), json.loads(after.read_text())
                run.drafts = a["drafts"] - b["drafts"]
                run.draft_tokens = a["draft_tokens"] - b["draft_tokens"]
                run.accepted = a["accepted_tokens"] - b["accepted_tokens"]
                run.accepted_per_pos = {
                    int(p): a["accepted_per_pos"][p] - b["accepted_per_pos"].get(p, 0.0)
                    for p in a["accepted_per_pos"]}
            runs.append(run)
    return runs


# --------------------------------------------------------------------------- helpers
def color_of(method: str, extra: dict[str, str] = {}) -> str:
    if method == "baseline":
        return BASELINE_COLOR
    if method in METHOD_COLORS:
        return METHOD_COLORS[method]
    if method not in extra:
        extra[method] = EXTRA_COLORS[len(extra) % len(EXTRA_COLORS)]
    return extra[method]


def label_of(run_or_cfg: Run, with_k: bool = True) -> str:
    base = METHOD_LABELS.get(run_or_cfg.method, run_or_cfg.method)
    return f"{base} (k={run_or_cfg.k})" if with_k and run_or_cfg.k else base


def line_style(method: str) -> dict:
    if method == "baseline":
        return dict(color=BASELINE_COLOR, linestyle="--", marker="o", markersize=5)
    return dict(color=color_of(method), marker="o")


def ordered_datasets(runs: list[Run]) -> list[str]:
    present = {r.dataset for r in runs}
    return [d for d in DATASET_ORDER if d in present] + sorted(present - set(DATASET_ORDER))


def ordered_configs(runs: list[Run], wanted: list[str] | None) -> list[str]:
    present = {r.config for r in runs}
    if wanted:
        return [c for c in wanted if c in present]
    first = {r.config: r for r in runs}
    rank = {m: i for i, m in enumerate(["baseline"] + METHOD_ORDER)}
    return sorted(present, key=lambda c: (rank.get(first[c].method, 99), first[c].k, c))


def index(runs: list[Run]) -> dict[tuple[str, str, int], Run]:
    return {(r.config, r.dataset, r.concurrency): r for r in runs}


def baseline_config(runs: list[Run], configs: list[str]) -> str | None:
    for c in configs:
        if any(r.config == c and r.method == "baseline" for r in runs):
            return c
    return next((r.config for r in runs if r.method == "baseline"), None)


def save(fig, out: Path, name: str, formats: list[str]) -> None:
    for fmt in formats:
        fig.savefig(out / f"{name}.{fmt}")
    plt.close(fig)
    print(f"  -> {out / name}.{{{','.join(formats)}}}")


def log2_axis(ax, values: list[int]) -> None:
    ax.set_xscale("log", base=2)
    ax.set_xticks(values)
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{int(v)}"))
    ax.minorticks_off()


def shared_legend(fig, axes, ncol: int) -> None:
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=ncol, bbox_to_anchor=(0.5, 1.02))


# --------------------------------------------------------------------------- figures
def fig_speedup_bars(runs, configs, base, out, formats, concurrency=1):
    """Speedup du débit de sortie vs baseline, par tâche, à concurrence fixe."""
    idx = index(runs)
    datasets = ordered_datasets(runs)
    spec_cfgs = [c for c in configs if c != base]
    if not spec_cfgs:
        return
    n = len(spec_cfgs)
    width = 0.8 / n
    fig, ax = plt.subplots(figsize=(1.9 * len(datasets) + 2, 4))
    for i, cfg in enumerate(spec_cfgs):
        xs, ys, run0 = [], [], None
        for j, ds in enumerate(datasets):
            r, b = idx.get((cfg, ds, concurrency)), idx.get((base, ds, concurrency))
            if r and b:
                run0 = r
                xs.append(j - 0.4 + width * (i + 0.5))
                ys.append(r.output_tput / b.output_tput)
        if not run0:
            continue
        bars = ax.bar(xs, ys, width=width, color=color_of(run0.method), label=label_of(run0),
                      edgecolor="white", linewidth=1.5)
        ax.bar_label(bars, labels=[f"{y:.2f}×" for y in ys], padding=2, fontsize=8, color=TEXT)
    ax.axhline(1, color=BASELINE_COLOR, linestyle="--", linewidth=1.2, label="Baseline (1×)")
    ax.set_xticks(range(len(datasets)), [tick_label(d) for d in datasets])
    ax.set_ylabel("Speedup du débit de sortie (×)")
    ax.set_ylim(0, ax.get_ylim()[1] * 1.15)
    ax.grid(axis="x", visible=False)
    ax.set_title(f"Gain du speculative decoding par type de tâche (concurrence = {concurrency})",
                 loc="left")
    ax.legend(loc="upper left", ncol=n + 1)
    save(fig, out, f"1_speedup_par_tache_c{concurrency}", formats)


def fig_vs_concurrency(runs, configs, base, out, formats, metric, name, ylabel, title,
                       relative=False):
    """Small multiples (un panneau par tâche), une ligne par config, x = concurrence."""
    idx = index(runs)
    datasets = ordered_datasets(runs)
    concs = sorted({r.concurrency for r in runs})
    fig, axes = plt.subplots(1, len(datasets), figsize=(3.6 * len(datasets), 3.6),
                             sharey=True, squeeze=False)
    axes = axes[0]
    shown = [c for c in configs if not (relative and c == base)]
    for ax, ds in zip(axes, datasets):
        for cfg in shown:
            pts = [(c, idx[(cfg, ds, c)]) for c in concs if (cfg, ds, c) in idx]
            if relative:
                pts = [(c, r) for c, r in pts if (base, ds, c) in idx]
            if not pts:
                continue
            ys = [metric(r) / (metric(idx[(base, ds, c)]) if relative else 1) for c, r in pts]
            run0 = pts[0][1]
            ax.plot([c for c, _ in pts], ys, label=label_of(run0), **line_style(run0.method))
        if relative:
            ax.axhline(1, color=BASELINE_COLOR, linestyle="--", linewidth=1.2)
        log2_axis(ax, concs)
        ax.set_title(DATASET_LABELS.get(ds, ds), loc="left")
        ax.set_xlabel("Requêtes concurrentes")
    axes[0].set_ylabel(ylabel)
    shared_legend(fig, axes, ncol=len(shown))
    fig.suptitle(title, x=0.01, ha="left", y=1.1, fontweight="semibold", color=TEXT)
    save(fig, out, name, formats)


def fig_acceptance(runs, configs, out, formats):
    """(a) longueur moyenne acceptée par tâche ; (b) taux d'acceptation par position."""
    spec = [r for r in runs if r.config in configs and r.drafts > 0]
    if not spec:
        print("  (pas de compteurs spec decode : figure d'acceptation ignorée)")
        return
    datasets = ordered_datasets(spec)
    cfgs = [c for c in configs if any(r.config == c for r in spec)]
    # agrégation sur toutes les concurrences (l'acceptation ne dépend que du texte)
    agg = defaultdict(lambda: {"drafts": 0.0, "accepted": 0.0, "pos": defaultdict(float)})
    for r in spec:
        for key in [(r.config, r.dataset), (r.config, "*")]:
            agg[key]["drafts"] += r.drafts
            agg[key]["accepted"] += r.accepted
            for p, v in r.accepted_per_pos.items():
                agg[key]["pos"][p] += v
    first = {r.config: r for r in spec}

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4), gridspec_kw={"width_ratios": [1.6, 1]})
    width = 0.8 / len(cfgs)
    for i, cfg in enumerate(cfgs):
        xs, ys = [], []
        for j, ds in enumerate(datasets):
            a = agg.get((cfg, ds))
            if a and a["drafts"]:
                xs.append(j - 0.4 + width * (i + 0.5))
                ys.append(1 + a["accepted"] / a["drafts"])  # +1 : le token "bonus" du vérifieur
        bars = ax1.bar(xs, ys, width=width, color=color_of(first[cfg].method),
                       label=label_of(first[cfg]), edgecolor="white", linewidth=1.5)
        ax1.bar_label(bars, labels=[f"{y:.2f}" for y in ys], padding=2, fontsize=8, color=TEXT)
    ax1.axhline(1, color=BASELINE_COLOR, linestyle="--", linewidth=1.2, label="Baseline")
    ax1.set_xticks(range(len(datasets)), [tick_label(d) for d in datasets])
    ax1.set_ylabel("Tokens produits par forward du 9B")
    ax1.set_ylim(0, ax1.get_ylim()[1] * 1.3)
    ax1.grid(axis="x", visible=False)
    ax1.set_title("(a) Longueur moyenne acceptée (baseline = 1)", loc="left")
    ax1.legend(loc="upper left", ncol=2)

    for cfg in cfgs:
        a = agg[(cfg, "*")]
        pos = sorted(a["pos"])
        if not pos:
            continue
        ax2.plot([p + 1 for p in pos], [a["pos"][p] / a["drafts"] for p in pos],
                 label=label_of(first[cfg]), **line_style(first[cfg].method))
    ax2.set_ylim(0, 1.05)
    ax2.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:.0%}"))
    ax2.set_xlabel("Position du token spéculé")
    ax2.set_ylabel("Taux d'acceptation")
    ax2.xaxis.get_major_locator().set_params(integer=True)
    ax2.set_title("(b) Acceptation par position (toutes tâches)", loc="left")
    ax2.legend(loc="upper right")
    save(fig, out, "5_acceptation", formats)


def fig_k_sweep(runs, base, out, formats, concurrency=1):
    """Speedup (concurrence fixe) en fonction du nombre de tokens spéculés k."""
    by_method = defaultdict(set)
    for r in runs:
        if r.method != "baseline":
            by_method[r.method].add(r.k)
    methods = [m for m, ks in by_method.items() if len(ks) >= 2]
    if not methods or base is None:
        print("  (pas de balayage de k : figure ignorée — lancer run_all.sh mtp_k1 mtp_k3 mtp_k4)")
        return
    idx = index(runs)
    datasets = ordered_datasets(runs)
    fig, axes = plt.subplots(1, len(datasets), figsize=(3.4 * len(datasets), 3.4),
                             sharey=True, squeeze=False)
    axes = axes[0]
    for ax, ds in zip(axes, datasets):
        b = idx.get((base, ds, concurrency))
        for m in methods:
            pts = sorted((r.k, r.output_tput / b.output_tput) for r in runs
                         if b and r.method == m and r.dataset == ds and r.concurrency == concurrency)
            if pts:
                ax.plot(*zip(*pts), label=METHOD_LABELS.get(m, m), **line_style(m))
        ax.axhline(1, color=BASELINE_COLOR, linestyle="--", linewidth=1.2)
        ax.xaxis.get_major_locator().set_params(integer=True)
        ax.set_title(DATASET_LABELS.get(ds, ds), loc="left")
        ax.set_xlabel("Tokens spéculés (k)")
    axes[0].set_ylabel("Speedup vs baseline (×)")
    shared_legend(fig, axes, ncol=len(methods))
    fig.suptitle(f"Choix de k (concurrence = {concurrency})", x=0.01, ha="left", y=1.1,
                 fontweight="semibold", color=TEXT)
    save(fig, out, f"6_balayage_k_c{concurrency}", formats)


# --------------------------------------------------------------------------- résumé
def write_summary(runs, configs, base, out: Path) -> None:
    idx = index(runs)
    rows = []
    for r in sorted(runs, key=lambda r: (r.config, r.dataset, r.concurrency)):
        b = idx.get((base, r.dataset, r.concurrency)) if base else None
        rows.append({
            "config": r.config, "method": r.method, "k": r.k, "dataset": r.dataset,
            "concurrency": r.concurrency,
            "output_tok_s": round(r.output_tput, 1),
            "speedup": round(r.output_tput / b.output_tput, 3) if b else "",
            "median_tpot_ms": round(r.tpot_ms, 2), "median_ttft_ms": round(r.ttft_ms, 1),
            "median_e2el_ms": round(r.e2el_ms, 1),
            "mean_accept_len": round(1 + r.accepted / r.drafts, 3) if r.drafts else "",
            "accept_rate": round(r.accepted / r.draft_tokens, 3) if r.draft_tokens else "",
        })
    with open(out / "summary.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"  -> {out / 'summary.csv'}")

    # tableau markdown lisible dans le terminal : speedup à concurrence 1
    c1 = [r for r in rows if r["concurrency"] == min(x["concurrency"] for x in rows)
          and r["config"] in configs]
    datasets = ordered_datasets(runs)
    print(f"\nSpeedup du débit vs baseline (concurrence = {c1[0]['concurrency']}) :\n")
    print("| config | " + " | ".join(datasets) + " |")
    print("|---" * (len(datasets) + 1) + "|")
    for cfg in configs:
        cells = {r["dataset"]: r["speedup"] for r in c1 if r["config"] == cfg}
        print(f"| {cfg} | " + " | ".join(f"{cells[d]:.2f}×" if cells.get(d) != "" and d in cells
                                         else "–" for d in datasets) + " |")
    print()


# --------------------------------------------------------------------------- main
def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--results", type=Path, default=Path("results"))
    p.add_argument("--out", type=Path, default=Path("figures"))
    p.add_argument("--configs", nargs="+", default=["baseline", "mtp", "draft", "ngram"],
                   help="configs affichés sur les figures 1 à 5 (un par méthode)")
    p.add_argument("--format", default="png", help="ex. png,pdf,svg")
    args = p.parse_args()

    runs = load_runs(args.results)
    if not runs:
        raise SystemExit(f"aucun résultat dans {args.results}/ — lancer d'abord scripts/run_all.sh")
    args.out.mkdir(parents=True, exist_ok=True)
    formats = args.format.split(",")
    configs = ordered_configs(runs, args.configs) or ordered_configs(runs, None)
    base = baseline_config(runs, configs)
    if base is None:
        raise SystemExit("aucun run baseline trouvé : les speedups ne peuvent pas être calculés")
    main_runs = [r for r in runs if r.config in configs]
    c_min = min(r.concurrency for r in runs)

    print(f"configs : {configs} (référence : {base})")
    fig_speedup_bars(main_runs, configs, base, args.out, formats, concurrency=c_min)
    fig_vs_concurrency(main_runs, configs, base, args.out, formats,
                       metric=lambda r: r.output_tput, name="2_debit_vs_concurrence",
                       ylabel="Débit de sortie (tokens/s)",
                       title="Débit total en fonction de la charge")
    fig_vs_concurrency(main_runs, configs, base, args.out, formats,
                       metric=lambda r: r.output_tput, name="3_speedup_vs_concurrence",
                       ylabel="Speedup vs baseline (×)", relative=True,
                       title="Le gain du speculative decoding diminue quand la charge augmente")
    fig_vs_concurrency(main_runs, configs, base, args.out, formats,
                       metric=lambda r: r.tpot_ms, name="4_tpot_vs_concurrence",
                       ylabel="TPOT médian (ms/token, ↓ mieux)",
                       title="Latence par token ressentie par un utilisateur")
    fig_acceptance(main_runs, configs, args.out, formats)
    fig_k_sweep(runs, base, args.out, formats, concurrency=c_min)
    write_summary(runs, configs, base, args.out)


if __name__ == "__main__":
    main()
