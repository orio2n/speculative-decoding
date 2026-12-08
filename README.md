# Speculative decoding : Qwen3.5-9B avec vs sans

Démo qui compare **Qwen3.5-9B** servi par vLLM en décodage classique et avec trois variantes
de speculative decoding, sur plusieurs types de tâches et plusieurs niveaux de charge.

| Config | Fichier | Principe |
|---|---|---|
| **Baseline** | `configs/baseline.yaml` | 1 token par forward du 9B (référence) |
| **MTP** | `configs/mtp.yaml` | la tête *Multi-Token Prediction* native de Qwen3.5 propose k=2 tokens (self-speculative) |
| **Draft model** | `configs/draft.yaml` | Qwen3.5-0.8B propose k=4 tokens, le 9B vérifie (approche « historique ») |
| **N-gram** | `configs/ngram.yaml` | tokens recopiés depuis le prompt (*prompt lookup*), aucun modèle en plus |
| Balayage de k | `configs/sweep/mtp_k{1,3,4}.yaml` | MTP avec k = 1, 3, 4 (k=2 = `mtp.yaml`) |

> **Rappel du principe.** Le draft propose k tokens ; le modèle cible les vérifie **tous en un
> seul forward** et garde le plus long préfixe accepté, plus 1 token « bonus » qu'il produit
> lui-même. La sortie a exactement la même distribution que sans speculative decoding
> (*lossless*). On gagne parce qu'à petit batch le décodage est limité par la bande passante
> mémoire : vérifier k+1 tokens coûte presque le même temps que d'en générer 1.

```
.
├── configs/              # un YAML vLLM par variante (seule `speculative-config` change)
│   └── sweep/
├── scripts/
│   ├── run_all.sh        # pour chaque config : lance le serveur → bench → l'arrête
│   ├── bench.sh          # `vllm bench serve` sur 4 datasets × N concurrences
│   └── spec_metrics.py   # lit les compteurs d'acceptation sur /metrics
├── plots/plot_results.py # figures + summary.csv + tableau récapitulatif
├── results/<config>/     # (généré) JSON des benchs
└── figures/              # (généré) PNG/PDF
```

---

## 1. Prérequis

- **GPU** : le 9B en bf16 pèse environ 18 Go de poids. Il faut **au moins 24 Go** (L4, A10G,
  RTX 4090) ; 40 Go ou plus (A100/H100/L40S) sont plus confortables pour monter en concurrence.
  Avec moins de mémoire, utiliser une version FP8 ou AWQ **dans tous les configs** (même
  quantization partout, sinon la comparaison n'est pas équitable).
- **vLLM récent** avec le support de Qwen3.5 (architecture hybride Gated DeltaNet + attention).

```bash
uv venv && source .venv/bin/activate
uv pip install -U vllm matplotlib pyyaml
# optionnel : télécharger les poids à l'avance
huggingface-cli download Qwen/Qwen3.5-9B
huggingface-cli download Qwen/Qwen3.5-0.8B    # pour configs/draft.yaml
```

> ⚠️ **À vérifier selon ta version de vLLM** (`vllm serve --help=speculative-config`) :
> - le nom de la méthode MTP : `qwen3_next_mtp` (Qwen3-Next/Qwen3.5) ou `mtp` sur les versions
>   les plus récentes ;
> - le draft model : `"method": "draft_model"`. Sur les anciennes versions, retirer `method`.
>   Le support d'un draft **hybride** (récurrent) est le point le plus fragile : si
>   `draft.yaml` ne démarre pas, passe-le, MTP est de toute façon la méthode recommandée pour
>   Qwen3.5.

---

## 2. Servir un modèle

Tous les configs écoutent sur le port 8000. **Ne lance qu'un serveur à la fois** sur un même GPU.

```bash
vllm serve --config configs/baseline.yaml     # référence
vllm serve --config configs/mtp.yaml          # MTP (k=2)
vllm serve --config configs/draft.yaml        # draft Qwen3.5-0.8B (k=4)
vllm serve --config configs/ngram.yaml        # n-gram (k=4)
```

Équivalent sans YAML (pour MTP) :

```bash
vllm serve Qwen/Qwen3.5-9B --port 8000 --dtype bfloat16 --max-model-len 8192 \
  --gpu-memory-utilization 0.90 --seed 0 \
  --speculative-config '{"method": "qwen3_next_mtp", "num_speculative_tokens": 2}'
```

Vérifier que le serveur répond :

```bash
curl -s localhost:8000/health && echo OK
curl -s localhost:8000/v1/models | jq -r '.data[].id'
```

---

## 3. Voir la différence « à la main »

### 3.1 Une requête chronométrée

Avec un serveur lancé, envoyer **la même requête** à chaque config, en greedy
(`temperature: 0`) :

```bash
NAME=mtp   # baseline | mtp | draft | ngram : à adapter au serveur lancé
mkdir -p samples
curl -s localhost:8000/v1/chat/completions -H 'Content-Type: application/json' \
  -o samples/$NAME.json -w 'durée totale : %{time_total} s\n' -d '{
    "model": "Qwen/Qwen3.5-9B",
    "messages": [{"role": "user", "content": "Écris une fonction Python qui fusionne deux listes triées, avec docstring et tests."}],
    "max_tokens": 512, "temperature": 0, "seed": 0
  }'
jq -r '.usage.completion_tokens' samples/$NAME.json    # nombre de tokens générés
jq -r '.choices[0].message.content' samples/$NAME.json > samples/$NAME.txt
```

Débit ≈ `completion_tokens / durée`. On voit typiquement un facteur ×1,5 à ×2,5 entre
`baseline` et `mtp`.

### 3.2 Vérifier que c'est *lossless*

En greedy, la sortie doit être identique avec et sans speculative decoding :

```bash
diff samples/baseline.txt samples/mtp.txt && echo "sorties identiques"
```

Quelques divergences tardives restent possibles en bf16 : changer la taille de batch du forward
modifie l'ordre des réductions flottantes, ce qui peut faire basculer un argmax très serré. Ce
n'est pas un bug. Une divergence dès les premiers tokens, en revanche, en est un.

### 3.3 Taux d'acceptation en direct

vLLM écrit régulièrement une ligne de stats dans le log du serveur :

```
SpecDecoding metrics: Mean acceptance length: 2.41, Accepted throughput: …,
Drafted throughput: …, Per-position acceptance rate: 0.812, 0.597, …
```

On peut aussi interroger les compteurs Prometheus :

```bash
curl -s localhost:8000/metrics | grep -E '^vllm:spec_decode_num_(drafts|draft_tokens|accepted_tokens)_total'
python scripts/spec_metrics.py   # même chose, en JSON agrégé
```

- **Longueur moyenne acceptée** = `1 + accepted_tokens / drafts`, soit le nombre de tokens
  produits par forward du 9B. C'est le plafond théorique du speedup.
- **Taux d'acceptation** = `accepted_tokens / draft_tokens`.

---

## 4. Benchmark

### 4.1 Tout lancer d'un coup (recommandé)

```bash
scripts/run_all.sh                          # baseline, mtp, draft, ngram
scripts/run_all.sh mtp_k1 mtp_k3 mtp_k4     # optionnel : balayage de k (figure 6)
```

Pour chaque config, le script démarre le serveur (log dans `logs/<config>.log`), attend
`/health`, lance `scripts/bench.sh`, puis arrête le serveur avant de passer au suivant. Si un
config ne démarre pas (le draft hybride, par exemple), il affiche la fin du log et passe au
suivant.

### 4.2 Un seul config, serveur déjà lancé

```bash
vllm serve --config configs/mtp.yaml &      # dans un autre terminal
scripts/bench.sh mtp
```

Paramètres réglables par variables d'environnement :

```bash
DATASETS="mt-bench instructcoder" CONCURRENCIES="1 8 32" OUT_LEN=256 scripts/bench.sh mtp
TEMPERATURE=0.7 RESULTS=results_t07 scripts/run_all.sh   # même campagne en sampling
```

| Dataset (`DATASETS`) | Source HF | Ce qu'il teste |
|---|---|---|
| `mt-bench` | `philschmid/mt-bench` | chat généraliste, le cas le moins favorable |
| `instructcoder` | `likaixin/InstructCoder` | génération de code, très prévisible |
| `aime` | `AI-MO/aimo-validation-aime` | maths / raisonnement long |
| `blazedit` | `vdaita/edit_5k_char` | édition de code : la sortie recopie l'entrée, le cas idéal du n-gram |

Par défaut : concurrences `1 4 16 64`, `max(32, 4 × concurrence)` prompts par run, 512 tokens
de sortie maximum, greedy, `--seed 0` (mêmes prompts pour tous les configs), et un warmup avant
les mesures.

### 4.3 La commande sous-jacente

C'est ce que `bench.sh` exécute pour chaque (dataset, concurrence) :

```bash
vllm bench serve \
  --backend openai-chat --endpoint /v1/chat/completions \
  --base-url http://localhost:8000 --model Qwen/Qwen3.5-9B \
  --dataset-name hf --dataset-path philschmid/mt-bench --hf-output-len 512 \
  --num-prompts 32 --max-concurrency 1 --request-rate inf \
  --temperature 0 --seed 0 \
  --percentile-metrics ttft,tpot,itl,e2el --metric-percentiles 50,90,99 \
  --save-result --result-dir results/mtp --result-filename mt-bench_c1.json
```

Le résumé s'affiche dans le terminal. Les lignes à comparer entre configs sont
`Output token throughput (tok/s)` et `Median TPOT (ms)`.

---

## 5. Figures

```bash
python plots/plot_results.py                       # → figures/*.png + figures/summary.csv
python plots/plot_results.py --format png,pdf      # PDF vectoriel pour un rapport
python plots/plot_results.py --configs baseline mtp ngram   # sous-ensemble
```

Le script affiche aussi un tableau récapitulatif (speedup à concurrence 1) :

```
| config | mt-bench | instructcoder | aime | blazedit |
|---|---|---|---|---|
| baseline | 1.00× | 1.00× | 1.00× | 1.00× |
| mtp | …× | …× | …× | …× |
```

| Figure | Question à laquelle elle répond |
|---|---|
| `1_speedup_par_tache_c1` | Quel gain à 1 utilisateur, selon le type de tâche ? |
| `2_debit_vs_concurrence` | Débit total (tok/s) quand la charge augmente |
| `3_speedup_vs_concurrence` | **Le message clé** : le gain fond quand le GPU devient limité par le calcul |
| `4_tpot_vs_concurrence` | Latence par token ressentie par un utilisateur |
| `5_acceptation` | (a) tokens produits par forward, par tâche ; (b) acceptation selon la position du token spéculé |
| `6_balayage_k_c1` | Quel k choisir ? Au-delà d'un certain k, les tokens en plus sont presque toujours rejetés |

`figures/summary.csv` contient toutes les mesures (débit, speedup, TPOT, TTFT, latence de bout
en bout, longueur acceptée, taux d'acceptation) pour chaque config × dataset × concurrence.

---

## 6. Lire les résultats sans se tromper

- **Le speculative decoding accélère le décodage, pas le prefill.** Le TTFT (temps avant le
  premier token) ne baisse pas et peut même augmenter un peu.
- **Comparer avec le TPOT, pas l'ITL.** Avec speculative decoding, les tokens arrivent par
  paquets : l'ITL (*inter-token latency*) mesure l'écart entre paquets, ce qui est trompeur. Le
  TPOT `(latence − TTFT) / (tokens − 1)` est la bonne mesure de latence par token.
- **Gain attendu à concurrence 1 : de l'ordre de ×1,5 à ×2,5** avec MTP. Il diminue quand la
  concurrence augmente et peut passer sous 1× à forte charge : les tokens rejetés sont du calcul
  gaspillé, et le GPU n'a plus de puissance de calcul « gratuite » à leur consacrer.
- **Le n-gram dépend énormément de la tâche** : il est nul ou légèrement négatif sur du chat
  libre, excellent sur de l'édition ou du résumé.
- **Mémoire KV** : le draft model et la tête MTP prennent de la VRAM, donc le cache KV est un
  peu plus petit qu'avec la baseline (à `gpu-memory-utilization` égal). À très forte
  concurrence, cela peut limiter le nombre de requêtes servies en parallèle.
- **Mode « thinking »** : Qwen3.5 réfléchit par défaut (`<think>…</think>`). On n'active pas de
  `reasoning-parser` côté serveur, pour que le bench compte bien tous les tokens générés,
  raisonnement compris. Ces traces de raisonnement sont d'ailleurs assez prévisibles : un bon
  cas pour le speculative decoding.
- **Sampling** (`TEMPERATURE=0.7`) : la méthode reste *lossless* en distribution, mais
  l'acceptation baisse un peu. C'est intéressant à montrer en complément du greedy.
