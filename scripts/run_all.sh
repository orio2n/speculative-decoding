#!/usr/bin/env bash
# Pour chaque config : démarre le serveur vLLM, attend qu'il soit prêt, lance bench.sh, l'arrête.
# Les serveurs tournent l'un après l'autre (un seul GPU, mesures non perturbées).
#   Usage : scripts/run_all.sh                       # baseline mtp draft ngram
#           scripts/run_all.sh mtp_k1 mtp_k3 mtp_k4  # balayage de k
#           BENCH=py scripts/run_all.sh              # bench Python (demo/04_bench.py) au lieu de vllm bench
#   BENCH_ARGS="--concurrency 1 4" : arguments en plus pour demo/04_bench.py
set -euo pipefail
cd "$(dirname "$0")/.."

CONFIGS=("$@")
[[ ${#CONFIGS[@]} -gt 0 ]] || CONFIGS=(baseline mtp draft ngram)
PORT=${PORT:-8000}
mkdir -p logs

SERVER_PID=""
cleanup() { [[ -n "$SERVER_PID" ]] && kill "$SERVER_PID" 2>/dev/null && wait "$SERVER_PID" 2>/dev/null || true; }
trap cleanup EXIT INT TERM

for name in "${CONFIGS[@]}"; do
  cfg=$(find configs -name "$name.yaml" | head -1)
  [[ -n "$cfg" ]] || { echo "config introuvable: $name" >&2; exit 1; }

  echo "=== $name : démarrage du serveur ($cfg) — log : logs/$name.log"
  vllm serve --config "$cfg" > "logs/$name.log" 2>&1 &
  SERVER_PID=$!
  until curl -sf "http://localhost:$PORT/health" > /dev/null; do
    if ! kill -0 "$SERVER_PID" 2>/dev/null; then
      echo "!!! le serveur $name s'est arrêté, fin du log :" >&2; tail -n 40 "logs/$name.log" >&2
      SERVER_PID=""; continue 2       # on passe au config suivant
    fi
    sleep 5
  done

  if [[ "${BENCH:-vllm}" == py ]]; then
    python demo/04_bench.py --name "$name" --port "$PORT" ${BENCH_ARGS:-}
  else
    scripts/bench.sh "$name"
  fi

  cleanup; SERVER_PID=""
  sleep 10   # laisse le GPU se libérer
done
if [[ "${BENCH:-vllm}" == py ]]; then
  echo "=== terminé. Comparaison : python demo/05_compare.py"
else
  echo "=== terminé. Figures : python plots/plot_results.py"
fi
