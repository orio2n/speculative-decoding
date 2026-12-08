#!/usr/bin/env bash
# Bench d'un config dont le serveur tourne déjà.
#   Usage : scripts/bench.sh <nom_du_config>        ex: scripts/bench.sh mtp
# Variables d'environnement (optionnelles) :
#   DATASETS="mt-bench instructcoder aime blazedit"  CONCURRENCIES="1 4 16 64"
#   OUT_LEN=512  TEMPERATURE=0  PORT=8000  RESULTS=results
set -euo pipefail
cd "$(dirname "$0")/.."

NAME=${1:?usage: scripts/bench.sh <config_name>}
CFG=$(find configs -name "$NAME.yaml" | head -1)
[[ -n "$CFG" ]] || { echo "config introuvable: $NAME" >&2; exit 1; }
MODEL=$(awk '/^model:/{print $2}' "$CFG")

PORT=${PORT:-8000}
BASE_URL="http://localhost:$PORT"
DATASETS=${DATASETS:-"mt-bench instructcoder aime blazedit"}
CONCURRENCIES=${CONCURRENCIES:-"1 4 16 64"}
OUT_LEN=${OUT_LEN:-512}
TEMPERATURE=${TEMPERATURE:-0}
OUT_DIR="${RESULTS:-results}/$NAME"
mkdir -p "$OUT_DIR"
cp "$CFG" "$OUT_DIR/config.yaml"   # le script de plot lit la méthode et k ici

dataset_path() {
  case $1 in
    mt-bench)      echo philschmid/mt-bench ;;          # chat généraliste
    instructcoder) echo likaixin/InstructCoder ;;       # génération de code
    aime)          echo AI-MO/aimo-validation-aime ;;   # maths / raisonnement
    blazedit)      echo vdaita/edit_5k_char ;;          # édition de code (le n-gram y brille)
    *) echo "dataset inconnu: $1" >&2; exit 1 ;;
  esac
}

bench() {  # bench <dataset> <concurrency> <num_prompts> [args en plus…]
  local ds=$1 c=$2 n=$3; shift 3
  vllm bench serve \
    --backend openai-chat --endpoint /v1/chat/completions \
    --base-url "$BASE_URL" --model "$MODEL" \
    --dataset-name hf --dataset-path "$(dataset_path "$ds")" --hf-output-len "$OUT_LEN" \
    --num-prompts "$n" --max-concurrency "$c" --request-rate inf \
    --temperature "$TEMPERATURE" --seed 0 \
    --percentile-metrics ttft,tpot,itl,e2el --metric-percentiles 50,90,99 \
    "$@"
}

echo ">>> warmup ($NAME)"
bench mt-bench 4 8 > /dev/null

for ds in $DATASETS; do
  for c in $CONCURRENCIES; do
    n=$(( c * 4 > 32 ? c * 4 : 32 ))
    tag="${ds}_c${c}"
    echo ">>> $NAME | $ds | concurrency=$c | prompts=$n"
    python scripts/spec_metrics.py --url "$BASE_URL" > "$OUT_DIR/$tag.spec_before.json"
    bench "$ds" "$c" "$n" --save-result --result-dir "$OUT_DIR" --result-filename "$tag.json"
    python scripts/spec_metrics.py --url "$BASE_URL" > "$OUT_DIR/$tag.spec_after.json"
  done
done
