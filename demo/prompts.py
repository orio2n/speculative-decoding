"""Prompts de la démo, par type de tâche.

Le gain du speculative decoding dépend du texte généré :
- chat / maths : texte libre, le cas le moins favorable (surtout pour le n-gram) ;
- code : très prévisible, bon pour MTP et le draft model ;
- edit / rewrite : la réponse recopie l'entrée → le cas idéal du n-gram (prompt lookup).
"""

TASK_LABELS = {
    "chat": "Chat",
    "code": "Code",
    "maths": "Maths",
    "edit": "Édition de code",
    "rewrite": "Correction de texte",
}

_INVENTORY = '''class Inventory:
    def __init__(self):
        self.items = {}

    def add(self, name, qty, price):
        if name in self.items:
            self.items[name]["qty"] += qty
        else:
            self.items[name] = {"qty": qty, "price": price}

    def remove(self, name, qty):
        if name not in self.items:
            raise KeyError(name)
        self.items[name]["qty"] -= qty
        if self.items[name]["qty"] <= 0:
            del self.items[name]

    def total_value(self):
        total = 0
        for name in self.items:
            total += self.items[name]["qty"] * self.items[name]["price"]
        return total

    def report(self):
        lines = []
        for name, data in sorted(self.items.items()):
            lines.append(f"{name}: {data['qty']} x {data['price']}")
        return "\\n".join(lines)
'''

_LOGS_JS = '''function parseLogLine(line) {
  const parts = line.split(" ");
  const date = parts[0];
  const time = parts[1];
  const level = parts[2];
  const message = parts.slice(3).join(" ");
  return { date: date, time: time, level: level, message: message };
}

function filterLogs(lines, level) {
  const result = [];
  for (let i = 0; i < lines.length; i++) {
    const entry = parseLogLine(lines[i]);
    if (entry.level === level) {
      result.push(entry);
    }
  }
  return result;
}

function countByLevel(lines) {
  const counts = {};
  for (let i = 0; i < lines.length; i++) {
    const entry = parseLogLine(lines[i]);
    counts[entry.level] = (counts[entry.level] || 0) + 1;
  }
  return counts;
}
'''

_USERS_CSV = '''import csv


def load_users(path):
    users = []
    with open(path) as f:
        reader = csv.DictReader(f)
        for row in reader:
            print("loading", row["email"])
            users.append({"name": row["name"], "email": row["email"], "age": int(row["age"])})
    return users


def adults(users):
    print("filtering adults")
    return [u for u in users if u["age"] >= 18]


def export(users, path):
    print("exporting", len(users), "users")
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["name", "email", "age"])
        writer.writeheader()
        for u in users:
            writer.writerow(u)
'''

_FIX = "Corrige les fautes d'orthographe et de grammaire du texte suivant. " \
       "Renvoie uniquement le texte corrigé, en entier, sans commentaire.\n\n"

TASKS: dict[str, list[str]] = {
    "chat": [
        "Explique à un collégien comment se forme un arc-en-ciel.",
        "Quels sont les avantages et les inconvénients du télétravail ? Réponds de façon structurée.",
        "Raconte une courte histoire sur un robot qui apprend à cuisiner.",
        "Donne-moi des conseils concrets pour préparer un entretien d'embauche de développeur.",
    ],
    "code": [
        "Écris une fonction Python qui fusionne deux listes triées, avec docstring et tests.",
        "Écris une classe Python LRUCache avec get et put en O(1), puis des tests pytest.",
        "Écris un script Python qui lit un CSV de ventes (date, produit, montant) et affiche "
        "le total par mois et par produit.",
        "Écris une fonction JavaScript debounce, puis un exemple d'utilisation sur un champ de recherche.",
    ],
    "maths": [
        "Résous pas à pas : un train part à 14 h à 80 km/h ; un second part de la même gare à 15 h "
        "à 120 km/h dans la même direction. À quelle heure le rattrape-t-il ?",
        "Montre pas à pas que la somme des n premiers entiers impairs vaut n².",
        "Calcule pas à pas l'intégrale de x·e^x entre 0 et 1.",
        "De combien de façons peut-on choisir parmi 10 personnes un comité de 3 personnes dont un "
        "président ? Explique le raisonnement.",
    ],
    "edit": [
        "Ajoute des annotations de type à toutes les méthodes et renomme l'attribut `items` en "
        "`stock`. Renvoie le code complet modifié, sans explication.\n\n```python\n" + _INVENTORY + "```",
        "Convertis ce code en TypeScript avec une interface `LogEntry`. Renvoie le code complet, "
        "sans explication.\n\n```javascript\n" + _LOGS_JS + "```",
        "Remplace tous les `print` par le module `logging` (`logger = logging.getLogger(__name__)`). "
        "Renvoie le fichier complet, sans explication.\n\n```python\n" + _USERS_CSV + "```",
        "Ajoute une docstring courte à chaque méthode. Renvoie le code complet, sans explication."
        "\n\n```python\n" + _INVENTORY + "```",
    ],
    "rewrite": [
        _FIX + "Le speculative decoding est une technique qui permet d'accélérer la génération de "
        "texte des grand modèles de langage. Un petit modéle, appelé draft, propose plusieurs token à "
        "l'avance, puis le gros modèle les vérifie tous en une seule passe. Si les propositions sont "
        "correctes, on gagnent plusieurs tokens pour le prix d'un seul forward. Sinon, on garde le "
        "préfixe accepté et on recommence. La qualité de la sortie reste exactement la même, se qui en "
        "fait une optimisation sans perte. Le gain dépend surtout du taux d'acceptation, qui varie "
        "selon le type de tâche : il est élevé pour le code et les texte répétitifs, plus faible pour "
        "la conversation libre.",
        _FIX + "Compte rendu de la réunion du lundi. Étaient présent : Claire, Julien, Samir et Inès. "
        "L'équipe à fait le point sur la migration vers le nouveau cluster. Les test de charge ont "
        "montrés une latence moyenne de 120 ms, ce qui est conforme au objectifs. Julien rapelle que "
        "la documentation n'est pas a jour et propose de s'en occupé avant la fin du mois. Samir "
        "signale deux incident en production la semaine dernière, tout les deux liés à un certificat "
        "expirer. Il est décidé de mettre en place une alerte automatique trente jours avant "
        "l'expiration. Prochaine réunion : lundi prochain, même heure.",
        _FIX + "Bonjour Madame Martin, je me permet de vous recontacter au sujet de ma candidature "
        "envoyer le 3 mars pour le poste d'ingénieur données. Je reste très intéressé par cette "
        "opportunité et je serait ravi de pouvoir en discuter avec vous. Mon expérience de quatre ans "
        "sur des pipelines de données, notament avec Spark et Airflow, correspond je pense au besoins "
        "décrient dans l'annonce. Je suis disponible pour un entretien les semaines prochaines, à la "
        "date qui vous conviendras. Dans l'attente de votre retour, je vous pris d'agréer mes "
        "salutations distinguées.",
        _FIX + "Cette lampe de bureau a été conçu pour les longues journée de travail. Sa lumière "
        "réglable en intensité et en température de couleur permet de réduire la fatigue visuel. Le "
        "bras articulé se plie facilement et la base lestée assure une bonne stabilitée. Un port USB "
        "intégrer permet de recharger son téléphone pendant qu'on travail. La lampe consomme moins de "
        "dix watts et est livrée avec une garantie de deux ans. Elle existe en trois coloris : noir, "
        "blanc et vert sauge.",
    ],
}


def pick_prompt(task: str, index: int = 0) -> str:
    prompts = TASKS[task]
    return prompts[index % len(prompts)]
