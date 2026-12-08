# Speculative decoding : Qwen3.5-9B avec vs sans

Démo pas à pas qui compare **Qwen3.5-9B** servi par vLLM en décodage classique (*baseline*) et
avec trois variantes de speculative decoding, sous plusieurs angles : une requête chronométrée,
la vérification que la sortie est identique, une course côte à côte, l'effet du type de tâche,
de la charge, de k et du sampling.

| Config | Fichier | Principe |
|---|---|---|
| **Baseline** | `configs/baseline.yaml` | 1 token par forward du 9B (référence) |
| **MTP** | `configs/mtp.yaml` | la tête *Multi-Token Prediction* native de Qwen3.5 propose k=2 tokens (self-speculative) |
| **Draft model** | `configs/draft.yaml` | Qwen3.5-0.8B propose k=4 tokens, le 9B vérifie (approche « historique ») |
| **N-gram** | `configs/ngram.yaml` | tokens recopiés depuis le prompt (*prompt lookup*), aucun modèle en plus |
| Balayage de k | `configs/sweep/mtp_k{1,3,4}.yaml` | MTP avec k = 1, 3, 4 (k=2 = `mtp.yaml`) |

> **Le principe en une phrase.** Le draft propose k tokens ; le modèle cible les vérifie **tous
> en un seul forward** et garde le plus long préfixe accepté, plus 1 token « bonus » qu'il produit
> lui-même. La sortie a exactement la même distribution que sans speculative decoding
> (*lossless*). On gagne parce qu'à petit batch le décodage est limité par la bande passante
> mémoire : vérifier k+1 tokens coûte presque le même temps que d'en générer 1.

```
.
├── configs/                 # un YAML vLLM par variante (seule `speculative-config` change)
│   ├── sweep/               # MTP avec k = 1, 3, 4
│   └── 0.8b/                # option : même démo avec Qwen3.5-0.8B (petit GPU)
├── demo/                    # scripts Python de la démo (bibliothèque standard uniquement)
│   ├── 01_chat.py           # une requête en streaming, chronométrée → samples/<nom>.json
│   ├── 02_lossless.py       # compare les sorties : identiques avec et sans spec decode ?
│   ├── 03_race.py           # course côte à côte (replay ou 2 serveurs en live)
│   ├── 04_bench.py          # bench tâches × concurrence → results_py/<nom>.json
│   ├── 05_compare.py        # tableaux de comparaison dans le terminal (+ CSV)
│   ├── prompts.py           # prompts par tâche : chat, code, maths, edit, rewrite
│   └── common.py
├── scripts/
│   ├── run_all.sh           # pour chaque config : lance le serveur → bench → l'arrête
│   ├── bench.sh             # bench « officiel » : `vllm bench serve` sur 4 datasets HF
│   └── spec_metrics.py      # lit les compteurs d'acceptation sur /metrics
├── plots/plot_results.py    # figures à partir de results/ (bench officiel)
├── samples/  results_py/  results/  figures/  logs/   # (générés)
```

**Sommaire**

0. [Démo express](#0-démo-express--15-min) : les commandes à enchaîner, sans explication
1. [Installation](#1-installation)
2. [Étape 1 : la baseline](#2-étape-1--la-baseline)
3. [Étape 2 : MTP, même requête](#3-étape-2--mtp-même-requête)
4. [Étape 3 : la sortie est identique](#4-étape-3--la-sortie-est-identique-lossless)
5. [Étape 4 : la course côte à côte](#5-étape-4--la-course-côte-à-côte)
6. [Étape 5 : n-gram et draft model](#6-étape-5--n-gram-et-draft-model)
7. [Étape 6 : le gain dépend de la tâche](#7-étape-6--le-gain-dépend-de-la-tâche)
8. [Étape 7 : le gain fond avec la charge](#8-étape-7--le-gain-fond-avec-la-charge)
9. [Étape 8 : choisir k](#9-étape-8--choisir-k)
10. [Étape 9 : en sampling](#10-étape-9--en-sampling-temperature--0)
11. [Option : la démo avec Qwen3.5-0.8B](#11-option--la-démo-avec-qwen35-08b)
12. [Bench complet automatique + figures](#12-bench-complet-automatique--figures)
13. [Lire les résultats sans se tromper](#13-lire-les-résultats-sans-se-tromper)
14. [Dépannage](#14-dépannage)

---

## 0. Démo express (≈ 15 min)

Deux terminaux sur la machine GPU : **T1** fait tourner le serveur, **T2** lance les scripts.
Un seul serveur à la fois : `Ctrl+C` dans T1 avant d'en lancer un autre. Les scripts attendent
tout seuls que le serveur soit prêt.

```bash
# T1                                         # T2
vllm serve --config configs/baseline.yaml
                                             python demo/01_chat.py --name baseline
                                             python demo/04_bench.py --name baseline --concurrency 1 16
# Ctrl+C
vllm serve --config configs/mtp.yaml
                                             python demo/01_chat.py --name mtp          # → ×2 et « identique ✓ »
                                             python demo/04_bench.py --name mtp --concurrency 1 16
# Ctrl+C
vllm serve --config configs/ngram.yaml
                                             python demo/01_chat.py --name ngram
                                             python demo/04_bench.py --name ngram --concurrency 1 16
# (le serveur peut rester allumé, la suite ne lit que des fichiers)
                                             python demo/02_lossless.py baseline mtp ngram
                                             python demo/03_race.py baseline mtp ngram
                                             python demo/05_compare.py
```

Petit GPU ? Même enchaînement avec `configs/0.8b/*_0.8b.yaml` et des noms en `_0.8b` :
voir [§ 11](#11-option--la-démo-avec-qwen35-08b).

---

## 1. Installation

**GPU** : le 9B en bf16 pèse environ 18 Go de poids. Il faut **au moins 24 Go** (L4, A10G,
RTX 4090) ; 40 Go ou plus (A100/H100/L40S) sont plus confortables pour monter en concurrence.
Avec moins de mémoire, utiliser une version FP8 ou AWQ **dans tous les configs** (même
quantization partout, sinon la comparaison n'est pas équitable), ou faire la démo avec
Qwen3.5-0.8B ([§ 11](#11-option--la-démo-avec-qwen35-08b), 8 Go suffisent).

```bash
git clone <ce dépôt> && cd speculative-decoding
uv venv && source .venv/bin/activate
uv pip install -U vllm matplotlib pyyaml

# télécharger les poids à l'avance (sinon le 1er démarrage est long)
huggingface-cli download Qwen/Qwen3.5-9B
huggingface-cli download Qwen/Qwen3.5-0.8B    # pour configs/draft.yaml et l'option 0.8B (§ 11)
```

Vérifier les noms de méthodes acceptés par **ta** version de vLLM :

```bash
vllm --version
vllm serve --help=speculative-config
```

> ⚠️ Selon la version de vLLM :
> - la méthode MTP s'appelle `qwen3_next_mtp` ou `mtp` (à changer dans `configs/mtp.yaml` et
>   `configs/sweep/*.yaml`) ;
> - le draft model : `"method": "draft_model"` ; sur les anciennes versions, retirer `method`.
>   Le support d'un draft **hybride** (Gated DeltaNet) est le point le plus fragile : si
>   `draft.yaml` ne démarre pas, passe-le, MTP est de toute façon la méthode recommandée.

> 💻 **Présenter depuis un portable** : les scripts `demo/` n'utilisent que la bibliothèque
> standard Python (≥ 3.10). On peut les lancer sur le portable, avec un tunnel vers le GPU :
> `ssh -L 8000:localhost:8000 user@machine-gpu`, puis les mêmes commandes (ou `--url http://<ip>:8000`).

---

## 2. Étape 1 : la baseline

**T1** : servir le modèle sans speculative decoding.

```bash
vllm serve --config configs/baseline.yaml
```

Attendre la ligne `Application startup complete.` (1 à 3 min). Contrôle rapide depuis T2 :

```bash
curl -s localhost:8000/health && echo OK
curl -s localhost:8000/v1/models | python -m json.tool | grep '"id"'
```

**T2** : une requête chronométrée.

```bash
python demo/01_chat.py --name baseline
```

Le script envoie un prompt de code en greedy (`temperature=0`), affiche la réponse en
streaming puis :

```
  tokens générés    512  (prompt : 31, fin : length)
  TTFT              48 ms
  durée totale      11.90 s
  débit             43.0 tok/s   TPOT 23.2 ms/token
  tokens par chunk  moyenne 1.00
                    1 tok ██████████████████████████████  100%
  spec decode       aucun (pas de speculative decoding sur ce serveur)
  → samples/baseline.json
```

👀 **À regarder**
- le **débit** (tok/s) : c'est le chiffre de référence ;
- **tokens par chunk = 1** : sans spec decode, chaque forward du 9B produit exactement 1 token.

Variantes utiles : `--task chat|code|maths|edit|rewrite`, `--prompt "ton texte"`,
`--max-tokens 1024`, `--quiet` (n'affiche pas le texte), `--think` (laisse Qwen3.5 réfléchir).

---

## 3. Étape 2 : MTP, même requête

**T1** : `Ctrl+C`, puis :

```bash
vllm serve --config configs/mtp.yaml
```

Équivalent sans YAML :

```bash
vllm serve Qwen/Qwen3.5-9B --port 8000 --dtype bfloat16 --max-model-len 8192 \
  --gpu-memory-utilization 0.90 --seed 0 \
  --speculative-config '{"method": "qwen3_next_mtp", "num_speculative_tokens": 2}'
```

**T2** : exactement la même commande, avec un autre nom.

```bash
python demo/01_chat.py --name mtp
```

```
  débit             92.4 tok/s   TPOT 10.7 ms/token
  tokens par chunk  moyenne 2.31
                    1 tok ██████▏                          21%
                    2 tok ████████▍                        28%
                    3 tok ███████████████▍                 51%
  spec decode       2.38 tokens / forward   acceptation 69%   par position : 81%  57%
  vs baseline       ×2.15 (43.0 → 92.4 tok/s, 11.9 s → 5.5 s)
  sortie            identique ✓ (lossless)
```

👀 **À regarder**
- **`vs baseline ×…`** : le speedup, calculé directement à partir de `samples/baseline.json` ;
- **tokens par chunk** : le texte arrive maintenant par paquets de 1 à k+1 = 3 tokens, un paquet
  par forward du 9B. C'est le speculative decoding rendu visible ;
- **tokens / forward** (longueur acceptée) = `1 + acceptés / vérifications` : le plafond
  théorique du speedup. Le vrai speedup est un peu en dessous (coût de la tête MTP, de la
  vérification) ;
- **par position** : la 1re proposition est souvent acceptée, la 2e moins (il faut que la 1re
  le soit aussi) ;
- **sortie identique ✓**.

En parallèle, le log du serveur (T1) affiche régulièrement :

```
SpecDecoding metrics: Mean acceptance length: 2.41, Accepted throughput: …,
Drafted throughput: …, Per-position acceptance rate: 0.812, 0.597, …
```

Les mêmes compteurs bruts sont sur `/metrics` :

```bash
curl -s localhost:8000/metrics | grep -E '^vllm:spec_decode_num_(drafts|draft_tokens|accepted_tokens)_total'
python scripts/spec_metrics.py     # même chose, en JSON agrégé
```

---

## 4. Étape 3 : la sortie est identique (lossless)

Aucun serveur nécessaire : le script compare les fichiers `samples/*.json`.

```bash
python demo/02_lossless.py baseline mtp
```

```
référence : baseline  (512 tokens, 1873 caractères)

mtp          identique ✓  512 tokens

→ même texte, token pour token : le speculative decoding ne change pas la sortie, il la produit seulement plus vite.
```

Ou à la main : `diff samples/baseline.txt samples/mtp.txt && echo identiques`.

👀 **Si ça diverge**, le script montre où :
- **divergence tardive** (après des centaines de tokens) : normal en bf16. La vérification
  traite k+1 tokens à la fois, ce qui change l'ordre des réductions flottantes et peut faire
  basculer un argmax très serré. Ce n'est pas un bug ;
- **divergence dans les 20 premiers tokens** : suspect (prompt, paramètres ou template différents).

---

## 5. Étape 4 : la course côte à côte

### 5.1 Replay (un seul GPU, recommandé)

Rejoue **en temps réel**, en colonnes, les réponses enregistrées à l'étape 1 et 2. Chaque
réponse a été mesurée seule sur le GPU : la course est équitable.

```bash
python demo/03_race.py baseline mtp
python demo/03_race.py baseline mtp ngram draft      # jusqu'à 4 colonnes
python demo/03_race.py baseline mtp --speed 0.5      # au ralenti, pour voir les paquets
```

Agrandir le terminal avant de lancer. À la fin :

```
          tokens   durée  tok/s  vs baseline
baseline     512  11.90 s   43.0        réf.
mtp          512   5.54 s   92.4       ×2.15
```

### 5.2 Live (deux serveurs en même temps)

Deux GPU (le plus propre) :

```bash
# T1
CUDA_VISIBLE_DEVICES=0 vllm serve --config configs/baseline.yaml --port 8000
# T3
CUDA_VISIBLE_DEVICES=1 vllm serve --config configs/mtp.yaml --port 8001
# T2
python demo/03_race.py http://localhost:8000 http://localhost:8001 --names baseline mtp
python demo/03_race.py http://localhost:8000 http://localhost:8001 --names baseline mtp --task edit
```

Un seul GPU de 80 Go : ajouter `--gpu-memory-utilization 0.45` aux deux `vllm serve` (les
options en ligne de commande priment sur le YAML). ⚠️ Les deux serveurs se partagent alors la
bande passante mémoire pendant la course : c'est spectaculaire, mais le chiffre exact n'est pas
fiable. Pour les chiffres, utiliser le replay.

---

## 6. Étape 5 : n-gram et draft model

Même recette que l'étape 2, une méthode à la fois.

```bash
# T1 : Ctrl+C puis
vllm serve --config configs/ngram.yaml
# T2
python demo/01_chat.py --name ngram
```

```bash
# T1 : Ctrl+C puis
vllm serve --config configs/draft.yaml
# T2
python demo/01_chat.py --name draft
```

Puis :

```bash
python demo/02_lossless.py baseline mtp ngram draft
python demo/03_race.py baseline mtp ngram draft
```

👀 **À regarder** : sur un prompt de code « à écrire », le n-gram gagne peu (il n'y a presque
rien à recopier depuis le prompt). Sur une **édition de code**, la réponse recopie l'entrée :
le n-gram devient excellent. Pour le montrer avec `01_chat.py`, enregistrer une baseline sur la
même tâche :

```bash
# serveur baseline
python demo/01_chat.py --name baseline_edit --task edit
# serveur ngram
python demo/01_chat.py --name ngram_edit --task edit --vs baseline_edit
# serveur mtp
python demo/01_chat.py --name mtp_edit --task edit --vs baseline_edit
python demo/03_race.py baseline_edit mtp_edit ngram_edit
```

---

## 7. Étape 6 : le gain dépend de la tâche

`04_bench.py` envoie plusieurs prompts par type de tâche et mesure débit, TPOT, TTFT et
acceptation. Une commande par serveur :

```bash
# serveur baseline
python demo/04_bench.py --name baseline --concurrency 1
# serveur mtp
python demo/04_bench.py --name mtp --concurrency 1
# serveur ngram
python demo/04_bench.py --name ngram --concurrency 1
# serveur draft
python demo/04_bench.py --name draft --concurrency 1
```

```
mtp   code     c=1      93.1 tok/s   TPOT   10.6 ms   TTFT     52 ms   accept 2.41 tok/fwd (71%)
```

Puis, sans serveur :

```bash
python demo/05_compare.py
```

```
1. Speedup du débit vs baseline, par type de tâche (concurrence 1)

  Code
    mtp          ████████████████████████████████▌        ×2.15
    ngram        ███████████████▌                         ×1.08
    baseline     ███████████████                          ×1.00
  Édition de code
    mtp          ███████████████████████████████▏         ×2.08
    ngram        ████████████████████████████████████████ ×2.67
  …
3. Tokens produits par forward du modèle cible (longueur acceptée, baseline = 1)
```

| Tâche (`--tasks`) | Contenu | Ce qu'on s'attend à voir |
|---|---|---|
| `chat` | questions ouvertes | le cas le moins favorable ; n-gram ≈ ×1 |
| `code` | écrire une fonction / un script | très prévisible : bon pour MTP et draft |
| `maths` | raisonnement pas à pas | intermédiaire |
| `edit` | modifier un code fourni et le renvoyer en entier | la sortie recopie l'entrée : **le n-gram brille** |
| `rewrite` | corriger les fautes d'un texte fourni | idem |

Les chiffres de ce README sont des ordres de grandeur, pas des mesures : ce sont les tiens qui
comptent.

---

## 8. Étape 7 : le gain fond avec la charge

Même bench, en montant le nombre de requêtes simultanées (par défaut `--concurrency 1 4 16`) :

```bash
# serveur baseline
python demo/04_bench.py --name baseline --tasks code chat --concurrency 1 4 16 64
# serveur mtp
python demo/04_bench.py --name mtp --tasks code chat --concurrency 1 4 16 64

python demo/05_compare.py baseline mtp
```

```
4. Speedup en fonction de la charge (moyenne géométrique sur les tâches) et TPOT médian

               c = 1          c = 4          c = 16         c = 64
baseline   réf. 23.1 ms   réf. 24.0 ms   réf. 27.9 ms   réf. 41.5 ms
mtp       ×2.10 10.9 ms  ×1.85 12.2 ms  ×1.40 18.3 ms  ×1.05 38.0 ms
```

👀 **À regarder** : à 1 utilisateur, le GPU est limité par la mémoire et a du calcul « gratuit »
pour vérifier les tokens proposés. Plus la charge monte, plus le GPU devient limité par le
calcul : les tokens rejetés deviennent du calcul gaspillé et le gain diminue, jusqu'à pouvoir
passer sous ×1.

`04_bench.py` fusionne les résultats dans `results_py/<nom>.json` : on peut lancer les tâches
et les concurrences en plusieurs fois. `--requests N` fixe le nombre de requêtes par mesure,
`--max-tokens` la longueur des réponses (256 par défaut).

---

## 9. Étape 8 : choisir k

```bash
# T1, un serveur à la fois
vllm serve --config configs/sweep/mtp_k1.yaml   # puis mtp_k3, mtp_k4 (k=2 = configs/mtp.yaml)
# T2
python demo/04_bench.py --name mtp_k1 --concurrency 1 16
python demo/04_bench.py --name mtp_k3 --concurrency 1 16
python demo/04_bench.py --name mtp_k4 --concurrency 1 16

python demo/05_compare.py baseline mtp_k1 mtp mtp_k3 mtp_k4
```

👀 **À regarder** : la longueur acceptée augmente avec k mais de moins en moins (section 3 du
comparatif : les dernières positions sont rarement acceptées), alors que le coût de chaque
étape augmente. Le meilleur k est petit (2 ou 3 en général), et plus petit encore à forte
charge.

---

## 10. Étape 9 : en sampling (temperature > 0)

Le speculative decoding reste *lossless* en distribution (les tirages ne sont pas identiques
un à un, mais suivent la même loi). L'acceptation baisse un peu.

```bash
# serveur baseline
python demo/04_bench.py --name baseline_t07 --temperature 0.7 --concurrency 1
# serveur mtp
python demo/04_bench.py --name mtp_t07 --temperature 0.7 --concurrency 1

python demo/05_compare.py --baseline baseline_t07 baseline_t07 mtp_t07
```

---

## 11. Option : la démo avec Qwen3.5-0.8B

Même démo, avec **Qwen3.5-0.8B** comme modèle servi (≈ 1,6 Go de poids). Utile pour :
- un **petit GPU** (8 Go suffisent) ou une répétition sur un portable ;
- la **course live sur un seul GPU** (deux serveurs 0.8B tiennent sans problème) ;
- montrer que le gain dépend aussi de la taille du modèle cible.

| Config | Fichier |
|---|---|
| Baseline 0.8B | `configs/0.8b/baseline_0.8b.yaml` |
| MTP 0.8B (k=2) | `configs/0.8b/mtp_0.8b.yaml` |
| N-gram 0.8B (k=4) | `configs/0.8b/ngram_0.8b.yaml` |

Pas de variante *draft model* : le 0.8B servirait de draft à lui-même.

```bash
# T1
vllm serve --config configs/0.8b/baseline_0.8b.yaml
# T2
python demo/01_chat.py --name baseline_0.8b
python demo/04_bench.py --name baseline_0.8b --concurrency 1 16

# T1 : Ctrl+C puis
vllm serve --config configs/0.8b/mtp_0.8b.yaml
# T2
python demo/01_chat.py --name mtp_0.8b            # → « vs baseline_0.8b ×… »
python demo/04_bench.py --name mtp_0.8b --concurrency 1 16

# T1 : Ctrl+C puis
vllm serve --config configs/0.8b/ngram_0.8b.yaml
# T2
python demo/01_chat.py --name ngram_0.8b
python demo/04_bench.py --name ngram_0.8b --concurrency 1 16

# sans serveur
python demo/02_lossless.py baseline_0.8b mtp_0.8b ngram_0.8b
python demo/03_race.py baseline_0.8b mtp_0.8b ngram_0.8b
python demo/05_compare.py --baseline baseline_0.8b baseline_0.8b mtp_0.8b ngram_0.8b
```

`01_chat.py` choisit tout seul la bonne référence : un run `xxx_0.8b` se compare à
`baseline_0.8b` (règle générale : `baseline<suffixe>` s'il existe, sinon `baseline` ; `--vs`
pour forcer). Il refuse de comparer deux modèles différents.

**Course live sur un seul GPU** (les options en ligne de commande priment sur le YAML) :

```bash
# T1
vllm serve --config configs/0.8b/baseline_0.8b.yaml --port 8000 --gpu-memory-utilization 0.40
# T3
vllm serve --config configs/0.8b/mtp_0.8b.yaml --port 8001 --gpu-memory-utilization 0.40
# T2
python demo/03_race.py http://localhost:8000 http://localhost:8001 --names baseline_0.8b mtp_0.8b
```

Les deux serveurs se partagent le GPU pendant la course : bien pour l'effet visuel, les
chiffres de référence restent ceux du replay.

**Tout automatiquement** :

```bash
BENCH=py scripts/run_all.sh baseline_0.8b mtp_0.8b ngram_0.8b
python demo/05_compare.py --baseline baseline_0.8b baseline_0.8b mtp_0.8b ngram_0.8b

# bench officiel + figures, dans des dossiers séparés pour ne pas mélanger avec le 9B
RESULTS=results_0.8b scripts/run_all.sh baseline_0.8b mtp_0.8b ngram_0.8b
python plots/plot_results.py --results results_0.8b --out figures_0.8b   --configs baseline_0.8b mtp_0.8b ngram_0.8b
```

👀 **À regarder**
- le speedup est en général **plus faible sur le 0.8B** que sur le 9B : un petit modèle est déjà
  rapide, et les coûts fixes de chaque étape (proposition, vérification, ordonnancement côté
  CPU) pèsent proportionnellement plus ;
- **9B + spec decode vs 0.8B** : `python demo/03_race.py baseline mtp baseline_0.8b`. Le 0.8B va
  plus vite, mais ce n'est plus le même texte ni la même qualité. Le speculative decoding, lui,
  accélère en gardant exactement la sortie du 9B ;
- si `mtp_0.8b.yaml` ne démarre pas, le checkpoint 0.8B n'a probablement pas de tête MTP (ou
  le nom de méthode est `mtp` sur ta version) : la démo reste faisable avec `ngram_0.8b`.

---

## 12. Bench complet automatique + figures

### 12.1 Avec le bench Python (`demo/04_bench.py`)

`run_all.sh` lance chaque serveur l'un après l'autre (log dans `logs/<config>.log`), attend
`/health`, bench, puis arrête le serveur :

```bash
BENCH=py scripts/run_all.sh                                  # baseline mtp draft ngram
BENCH=py BENCH_ARGS="--concurrency 1 4 16 64" scripts/run_all.sh mtp_k1 mtp_k3 mtp_k4
python demo/05_compare.py --csv results_py/summary.csv
```

### 12.2 Avec le bench officiel (`vllm bench serve`) et les figures

Datasets HF réels, plus de requêtes : plus long, mais c'est la mesure de référence.

```bash
scripts/run_all.sh                          # baseline, mtp, draft, ngram → results/
scripts/run_all.sh mtp_k1 mtp_k3 mtp_k4     # optionnel : balayage de k (figure 6)
python plots/plot_results.py                # → figures/*.png + figures/summary.csv
python plots/plot_results.py --format png,pdf
```

Un seul config, serveur déjà lancé :

```bash
scripts/bench.sh mtp
DATASETS="mt-bench instructcoder" CONCURRENCIES="1 8 32" OUT_LEN=256 scripts/bench.sh mtp
TEMPERATURE=0.7 RESULTS=results_t07 scripts/run_all.sh
```

| Dataset (`DATASETS`) | Source HF | Ce qu'il teste |
|---|---|---|
| `mt-bench` | `philschmid/mt-bench` | chat généraliste, le cas le moins favorable |
| `instructcoder` | `likaixin/InstructCoder` | génération de code, très prévisible |
| `aime` | `AI-MO/aimo-validation-aime` | maths / raisonnement long |
| `blazedit` | `vdaita/edit_5k_char` | édition de code : la sortie recopie l'entrée, le cas idéal du n-gram |

Ce que `bench.sh` exécute pour chaque (dataset, concurrence) :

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

| Figure | Question à laquelle elle répond |
|---|---|
| `1_speedup_par_tache_c1` | Quel gain à 1 utilisateur, selon le type de tâche ? |
| `2_debit_vs_concurrence` | Débit total (tok/s) quand la charge augmente |
| `3_speedup_vs_concurrence` | **Le message clé** : le gain fond quand le GPU devient limité par le calcul |
| `4_tpot_vs_concurrence` | Latence par token ressentie par un utilisateur |
| `5_acceptation` | (a) tokens produits par forward, par tâche ; (b) acceptation selon la position du token spéculé |
| `6_balayage_k_c1` | Quel k choisir ? |

---

## 13. Lire les résultats sans se tromper

- **Le speculative decoding accélère le décodage, pas le prefill.** Le TTFT (temps avant le
  premier token) ne baisse pas et peut même augmenter un peu.
- **Comparer avec le TPOT, pas l'ITL.** Les tokens arrivent par paquets : l'ITL (*inter-token
  latency*) mesure l'écart entre paquets, ce qui est trompeur. Le TPOT
  `(latence − TTFT) / (tokens − 1)` est la bonne mesure de latence par token.
- **Gain attendu à concurrence 1 : de l'ordre de ×1,5 à ×2,5** avec MTP. Il diminue quand la
  concurrence augmente et peut passer sous ×1 à forte charge.
- **Le n-gram dépend énormément de la tâche** : nul ou légèrement négatif sur du chat libre,
  excellent sur de l'édition ou de la correction de texte.
- **Mémoire KV** : le draft model et la tête MTP prennent de la VRAM, donc le cache KV est un
  peu plus petit qu'avec la baseline. À très forte concurrence, cela peut limiter le nombre de
  requêtes servies en parallèle.
- **Mode « thinking »** : les scripts `demo/` le coupent (`enable_thinking: false`) pour des
  sorties lisibles ; `--think` le réactive. Le bench officiel (`bench.sh`) le laisse actif et
  compte tous les tokens générés, raisonnement compris.
- **Toujours comparer à paramètres égaux** (même prompt, `max_tokens`, `temperature`) : les
  scripts le vérifient et préviennent sinon.

---

## 14. Dépannage

| Symptôme | Cause probable / solution |
|---|---|
| `… en attente du serveur` qui ne finit pas | le serveur charge encore, ou a planté : regarder T1 (ou `logs/<config>.log`) |
| `unknown method qwen3_next_mtp` | remplacer par `"mtp"` dans `configs/mtp.yaml`, `configs/sweep/*.yaml` et `configs/0.8b/mtp_0.8b.yaml` |
| `draft.yaml` ne démarre pas | draft hybride non supporté par ta version de vLLM : passer à la suite |
| CUDA out of memory | baisser `max-model-len`, ou passer à un checkpoint FP8/AWQ **dans tous les configs** |
| `spec decode : aucun` sur un serveur MTP | vérifier dans le log de T1 que `speculative_config` est bien pris en compte |
| pas de couleurs / caractères bizarres | `FORCE_COLOR=1`, ou utiliser un terminal UTF-8 (Windows Terminal, iTerm, …) |
| `Address already in use` | un serveur tourne encore : `pkill -f "vllm serve"` |
