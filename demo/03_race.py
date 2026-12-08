#!/usr/bin/env python3
"""Étape 3 : la course côte à côte.

Deux modes, combinables :

* **replay** (un seul GPU, recommandé) : rejoue en temps réel, côte à côte, les réponses
  enregistrées par 01_chat.py. Chaque réponse a été mesurée seule sur le GPU, donc la course
  est équitable.

      python demo/03_race.py baseline mtp
      python demo/03_race.py baseline mtp ngram draft      # jusqu'à 4 colonnes

* **live** (deux serveurs lancés en même temps, idéalement un GPU chacun) : envoie le même
  prompt aux deux serveurs au même instant.

      python demo/03_race.py http://localhost:8000 http://localhost:8001 --names baseline mtp
"""
from __future__ import annotations

import argparse
import shutil
import sys
import textwrap
import threading
import time

import common as C
from prompts import TASKS, pick_prompt


class Pane:
    def __init__(self, name: str, max_tokens: int):
        self.name, self.max_tokens = name, max_tokens
        self.res = C.Result()
        self.start = 0.0
        self.speed = 1.0

    def elapsed(self) -> float:
        if self.res.done:
            return self.res.e2e
        return (time.perf_counter() - self.start) * self.speed if self.start else 0.0


def replay(pane: Pane, sample: dict, speed: float, go: threading.Event) -> None:
    go.wait()
    pane.start, pane.speed = time.perf_counter(), speed
    for t, delta, n in sample["events"]:
        wait = pane.start + t / speed - time.perf_counter()
        if wait > 0:
            time.sleep(wait)
        if pane.res.ttft is None:
            pane.res.ttft = t
        pane.res.text += delta
        pane.res.tokens = n
    pane.res.tokens = sample["tokens"]
    pane.res.e2e = sample["e2e"]
    pane.res.done = True


def live(pane: Pane, url: str, body: dict, go: threading.Event) -> None:
    go.wait()
    pane.start = time.perf_counter()
    C.stream_chat(url, body, res=pane.res, t0=pane.start)


def wrap(text: str, width: int) -> list[str]:
    lines = []
    for par in text.expandtabs(4).split("\n"):
        lines += textwrap.wrap(par, width, replace_whitespace=False, drop_whitespace=False) or [""]
    return lines


def render(panes: list[Pane], first: bool) -> None:
    cols, rows = shutil.get_terminal_size((120, 40))
    sep = C.dim(" │ ")
    w = max(20, (cols - 3 * (len(panes) - 1)) // len(panes))
    h = max(5, rows - 6)
    fastest = min((p.res.e2e for p in panes if p.res.done), default=None)
    columns = []
    for p in panes:
        t = p.elapsed()
        tps = p.res.tokens / t if t > 0 else 0.0
        stats = (f"{p.res.tokens:5d} tok  {t:6.2f} s  {C.bold(f'{tps:6.1f} tok/s')}" if w >= 36
                 else f"{p.res.tokens}t {t:.1f}s {C.bold(f'{tps:.0f} tok/s')}")
        head = [C.pad(C.cname(p.name), w), C.pad(stats, w)]
        if p.res.done:
            status = f"✔ terminé en {p.res.e2e:.2f} s"
            if fastest and p.res.e2e > fastest * 1.02:
                status += f"  ({p.res.e2e / fastest:.2f}× plus lent)"
            head.append(C.pad(C.green(status) if p.res.e2e == fastest else C.yellow(status), w))
        else:
            frac = min(1.0, p.res.tokens / max(1, p.max_tokens))
            head.append(C.pad(paint_bar(p.name, frac, w), w))
        body = wrap(p.res.text, w)[-h:]
        body += [""] * (h - len(body))
        columns.append(head + [C.dim("─" * w)] + [line.ljust(w)[:w] for line in body])
    out = "\x1b[2J\x1b[H" if first else "\x1b[H"
    out += "\n".join(sep.join(col[i] for col in columns) for i in range(len(columns[0])))
    sys.stdout.write(out + "\x1b[J")
    sys.stdout.flush()


def paint_bar(name: str, frac: float, w: int) -> str:
    return C.paint(C.bar(frac, w - 6), C.name_color(name)) + C.dim(f" {frac:4.0%}")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("sources", nargs="+", help="noms de samples (replay) ou URLs http://… (live)")
    p.add_argument("--names", nargs="+", help="noms affichés pour les sources live")
    p.add_argument("--speed", type=float, default=1.0, help="replay : vitesse de lecture (1 = temps réel)")
    p.add_argument("--task", default="code", choices=list(TASKS), help="live : type de prompt")
    p.add_argument("--index", type=int, default=0)
    p.add_argument("--prompt", help="live : prompt libre")
    C.add_gen_args(p, max_tokens=512)
    args = p.parse_args()
    if not 2 <= len(args.sources) <= 4:
        p.error("entre 2 et 4 sources")

    go = threading.Event()
    panes, threads = [], []
    prompt = args.prompt or pick_prompt(args.task, args.index)
    live_names = list(args.names or [])
    for src in args.sources:
        if src.startswith("http"):
            url = src.rstrip("/")
            C.wait_ready(url)
            model = C.served_model(url)
            C.warmup(url, model)
            name = live_names.pop(0) if live_names else url.split("//")[1]
            pane = Pane(name, args.max_tokens)
            body = C.chat_body(model, prompt, args.max_tokens, args.temperature, args.seed, args.think)
            threads.append(threading.Thread(target=live, args=(pane, url, body, go), daemon=True))
        else:
            sample = C.load_sample(src)
            pane = Pane(sample["name"], sample["params"]["max_tokens"])
            threads.append(threading.Thread(target=replay, args=(pane, sample, args.speed, go), daemon=True))
        panes.append(pane)

    prompts = {C.load_sample(s)["prompt"] for s in args.sources if not s.startswith("http")}
    if len(prompts) > 1:
        print(C.yellow("attention : les samples n'ont pas été générés avec le même prompt"))
        time.sleep(2)

    for t in threads:
        t.start()
    sys.stdout.write("\x1b[?25l")  # cache le curseur
    try:
        render(panes, first=True)
        go.set()
        while not all(p.res.done for p in panes):
            render(panes, first=False)
            time.sleep(0.04)
        render(panes, first=False)
    except KeyboardInterrupt:
        pass
    finally:
        sys.stdout.write("\x1b[?25h\n")

    ref = panes[0]
    rows = []
    for p in panes:
        if p.res.error:
            rows.append([C.cname(p.name), C.red(p.res.error[:60]), "", "", ""])
            continue
        tps = p.res.tokens / p.res.e2e if p.res.e2e else 0
        ref_tps = ref.res.tokens / ref.res.e2e if ref.res.e2e else 0
        speed = f"×{tps / ref_tps:.2f}" if ref_tps and p is not ref else "réf."
        rows.append([C.cname(p.name), str(p.res.tokens), f"{p.res.e2e:.2f} s", f"{tps:.1f}", C.bold(speed)])
    print(C.table(["", "tokens", "durée", "tok/s", f"vs {ref.name}"], rows))


if __name__ == "__main__":
    main()
