"""Outils partagés par les scripts de démo (bibliothèque standard uniquement).

Les scripts de demo/ ne dépendent que de Python ≥ 3.10 : on peut les lancer depuis la machine
GPU, ou depuis un portable relié au serveur (`--url http://<ip>:8000` ou tunnel SSH).
"""
from __future__ import annotations

import json
import os
import re
import statistics
import sys
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
from spec_metrics import snapshot as _snapshot  # noqa: E402  (scripts/spec_metrics.py)

SAMPLES = ROOT / "samples"
RESULTS_PY = ROOT / "results_py"

if os.name == "nt":
    os.system("")  # active les séquences ANSI dans la console Windows

# --------------------------------------------------------------------------- couleurs
USE_COLOR = sys.stdout.isatty() or bool(os.environ.get("FORCE_COLOR"))
ANSI = re.compile(r"\x1b\[[0-9;?]*[A-Za-z]")


def paint(text: str, *codes: int) -> str:
    if not USE_COLOR or not codes:
        return str(text)
    return f"\x1b[{';'.join(map(str, codes))}m{text}\x1b[0m"


def bold(t): return paint(t, 1)
def dim(t): return paint(t, 2)
def green(t): return paint(t, 32)
def red(t): return paint(t, 31)
def yellow(t): return paint(t, 33)


def name_color(name: str) -> int:
    """Même couleur pour une méthode dans tous les scripts (et sur les figures)."""
    n = name.lower()
    for key, code in [("baseline", 90), ("mtp", 34), ("draft", 33), ("ngram", 32), ("eagle", 35)]:
        if key in n:
            return code
    return 36


def cname(name: str) -> str:
    return paint(name, 1, name_color(name))


def visible_len(s: str) -> int:
    return len(ANSI.sub("", s))


def pad(s: str, width: int, right: bool = False) -> str:
    fill = " " * max(0, width - visible_len(s))
    return fill + s if right else s + fill


def table(headers: list[str], rows: list[list[str]], right_from: int = 1) -> str:
    """Tableau texte aligné (tient compte des codes couleur)."""
    widths = [max(visible_len(str(r[i])) for r in [headers] + rows) for i in range(len(headers))]
    def line(cells):
        return "  ".join(pad(str(c), w, right=i >= right_from) for i, (c, w) in enumerate(zip(cells, widths)))
    sep = "  ".join("─" * w for w in widths)
    return "\n".join([bold(line(headers)), dim(sep)] + [line(r) for r in rows])


def bar(fraction: float, width: int) -> str:
    """Barre horizontale avec des huitièmes de bloc."""
    fraction = max(0.0, fraction)
    eighths = int(round(fraction * width * 8))
    full, rest = divmod(eighths, 8)
    return "█" * full + ("" if rest == 0 else " ▏▎▍▌▋▊▉"[rest])


# --------------------------------------------------------------------------- serveur
def add_server_args(p) -> None:
    p.add_argument("--port", type=int, default=8000, help="port du serveur vLLM (défaut 8000)")
    p.add_argument("--url", help="URL complète du serveur (défaut : http://127.0.0.1:<port>)")


def add_gen_args(p, max_tokens: int = 512) -> None:
    p.add_argument("--max-tokens", type=int, default=max_tokens)
    p.add_argument("--temperature", type=float, default=0.0,
                   help="0 = greedy (défaut) ; ex. 0.7 pour montrer le cas sampling")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--think", action="store_true",
                   help="laisse Qwen3.5 « réfléchir » (<think>…</think>) ; désactivé par défaut")


def server_url(args) -> str:
    return (args.url or f"http://127.0.0.1:{args.port}").rstrip("/")


def wait_ready(url: str, timeout: float = 1200) -> None:
    t0, warned = time.time(), False
    while True:
        try:
            with urllib.request.urlopen(f"{url}/health", timeout=5) as r:
                if r.status == 200:
                    if warned:
                        print(dim(f"   serveur prêt après {time.time() - t0:.0f} s"), file=sys.stderr)
                    return
        except (urllib.error.URLError, OSError):
            pass
        if time.time() - t0 > timeout:
            raise SystemExit(f"le serveur {url} ne répond pas après {timeout:.0f} s")
        if not warned:
            print(dim(f"… en attente du serveur {url} (chargement du modèle, CUDA graphs…)"),
                  file=sys.stderr)
            warned = True
        time.sleep(3)


def served_model(url: str) -> str:
    with urllib.request.urlopen(f"{url}/v1/models", timeout=10) as r:
        return json.load(r)["data"][0]["id"]


# --------------------------------------------------------------------------- spec decode
def spec_snapshot(url: str) -> dict:
    try:
        return _snapshot(url)
    except Exception:  # /metrics indisponible : on fait comme s'il n'y avait pas de spec decode
        return {"drafts": 0.0, "draft_tokens": 0.0, "accepted_tokens": 0.0, "accepted_per_pos": {}}


def spec_delta(before: dict, after: dict) -> dict:
    """Différence de deux snapshots → longueur acceptée, taux d'acceptation, par position."""
    d = {k: after[k] - before[k] for k in ("drafts", "draft_tokens", "accepted_tokens")}
    drafts = d["drafts"]
    d["accept_len"] = 1 + d["accepted_tokens"] / drafts if drafts else None
    d["accept_rate"] = d["accepted_tokens"] / d["draft_tokens"] if d["draft_tokens"] else None
    pos = sorted(after["accepted_per_pos"], key=int)
    d["per_pos"] = [(after["accepted_per_pos"][p] - before["accepted_per_pos"].get(p, 0.0)) / drafts
                    for p in pos] if drafts else []
    return d


def describe_spec(d: dict) -> str:
    if not d.get("accept_len"):
        return dim("aucun (pas de speculative decoding sur ce serveur)")
    pos = "  ".join(f"{v:.0%}" for v in d["per_pos"])
    length = bold(f"{d['accept_len']:.2f}")
    return (f"{length} tokens / forward   "
            f"acceptation {d['accept_rate']:.0%}" + (f"   par position : {pos}" if pos else ""))


# --------------------------------------------------------------------------- requêtes
@dataclass
class Result:
    text: str = ""
    events: list = field(default_factory=list)  # [t (s), texte ajouté, tokens cumulés]
    ttft: float | None = None                   # s
    e2e: float = 0.0                            # s
    tokens: int = 0
    prompt_tokens: int = 0
    finish_reason: str | None = None
    done: bool = False
    error: str | None = None

    @property
    def tps(self) -> float:
        """Débit vu par l'utilisateur : tokens / durée totale."""
        return self.tokens / self.e2e if self.e2e else 0.0

    @property
    def tpot(self) -> float | None:
        """Temps par token de sortie après le premier (s) : la latence de décodage."""
        if self.tokens > 1 and self.ttft is not None:
            return (self.e2e - self.ttft) / (self.tokens - 1)
        return None

    def chunk_sizes(self) -> list[int]:
        """Tokens reçus par chunk SSE ≈ tokens produits par forward (à concurrence 1)."""
        sizes, prev = [], 0
        for _, _, n in self.events:
            if n > prev:
                sizes.append(n - prev)
            prev = n
        return sizes

    def to_dict(self) -> dict:
        return {k: getattr(self, k) for k in
                ("text", "events", "ttft", "e2e", "tokens", "prompt_tokens", "finish_reason")}


def chat_body(model: str, prompt: str, max_tokens: int, temperature: float, seed: int,
              think: bool, stream: bool = True) -> dict:
    body = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens, "temperature": temperature, "seed": seed,
        # Qwen3.5 réfléchit par défaut ; on le coupe pour une démo lisible (--think pour l'activer)
        "chat_template_kwargs": {"enable_thinking": think},
    }
    if stream:
        body["stream"] = True
        # usage dans chaque chunk → nombre exact de tokens au fil de l'eau (extension vLLM)
        body["stream_options"] = {"include_usage": True, "continuous_usage_stats": True}
    return body


def stream_chat(url: str, body: dict, res: Result | None = None, on_event=None,
                t0: float | None = None) -> Result:
    """Envoie une requête chat en streaming et remplit `res` au fil de l'eau."""
    res = res or Result()
    req = urllib.request.Request(f"{url}/v1/chat/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    t0 = t0 or time.perf_counter()
    try:
        with urllib.request.urlopen(req, timeout=900) as resp:
            for raw in resp:
                line = raw.decode("utf-8").strip()
                if not line.startswith("data:"):
                    continue
                data = line[5:].strip()
                if data == "[DONE]":
                    break
                chunk = json.loads(data)
                now = time.perf_counter() - t0
                usage = chunk.get("usage") or {}
                if usage.get("prompt_tokens"):
                    res.prompt_tokens = usage["prompt_tokens"]
                choices = chunk.get("choices") or []
                if not choices:  # chunk final « usage seul »
                    if usage.get("completion_tokens") is not None:
                        res.tokens = usage["completion_tokens"]
                    continue
                delta = ""
                for ch in choices:
                    d = ch.get("delta") or {}
                    delta += (d.get("reasoning_content") or d.get("reasoning") or "") + (d.get("content") or "")
                    res.finish_reason = ch.get("finish_reason") or res.finish_reason
                n = usage.get("completion_tokens")
                if n is None:  # serveur sans continuous_usage_stats : 1 chunk ≈ 1 token
                    n = res.tokens + (1 if delta else 0)
                if n <= res.tokens and not delta:
                    continue
                if res.ttft is None:
                    res.ttft = now
                res.text += delta
                res.tokens = max(res.tokens, n)
                res.events.append([round(now, 5), delta, res.tokens])
                if on_event:
                    on_event(res)
    except urllib.error.HTTPError as e:
        res.error = f"HTTP {e.code} : {e.read().decode(errors='replace')[:300]}"
    except (urllib.error.URLError, OSError) as e:
        res.error = str(e)
    res.e2e = time.perf_counter() - t0
    res.done = True
    return res


def warmup(url: str, model: str, n: int = 2) -> None:
    """Quelques requêtes courtes : la 1re requête après le démarrage est plus lente."""
    for i in range(n):
        stream_chat(url, chat_body(model, f"Dis bonjour ({i}).", 16, 0.0, 0, False))


# --------------------------------------------------------------------------- divers
def median(xs):
    xs = [x for x in xs if x is not None]
    return statistics.median(xs) if xs else None


def percentile(xs, q: float):
    xs = sorted(x for x in xs if x is not None)
    if not xs:
        return None
    return xs[min(len(xs) - 1, int(round(q * (len(xs) - 1))))]


def load_sample(name_or_path: str) -> dict:
    """Un nom de run (baseline, mtp_0.8b…) → samples/<nom>.json, ou un chemin vers un .json."""
    p = Path(name_or_path)
    if p.suffix != ".json":  # attention : « mtp_0.8b » a pour suffixe « .8b »
        p = SAMPLES / f"{name_or_path}.json"
    if not p.exists():
        name = p.name[:-len(".json")]
        raise SystemExit(f"{p} introuvable : lancer d'abord  python demo/01_chat.py --name {name}")
    return json.loads(p.read_text(encoding="utf-8"))
