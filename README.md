# Tête de décision typée ou génération de texte : exactitude, calibration et latence d'un choix parmi des options en français

> **En bref.** À l'échelle réduite, les deux approches se valent en exactitude et la tête est un peu plus rapide, mais l'échantillon, le CPU et des confiances non comparables empêchent de conclure sur l'hypothèse. exactitude : 0,64 [0,54 ; 0,74] pour Tête de décision linéaire (style Jev), contre 0,64 [0,54 ; 0,73] pour LLM génératif fine-tuné (LoRA) (100 exemples de test, échelle réduite, chiffres indicatifs).

## Sommaire

1. [La question](#la-question)
2. [Le protocole](#le-protocole)
3. [Les résultats](#les-résultats)
4. [Ce qu'il faut retenir](#ce-quil-faut-retenir)
5. [Rejouer l'expérience](#rejouer-lexpérience)
6. [Contenu du dépôt](#contenu-du-dépôt)
7. [Références](#références)
8. [Glossaire](#glossaire)

## La question

Pour choisir un motif dans une liste fermée, faut-il qu'un modèle de langue écrive sa réponse mot à mot, ou peut-il simplement noter toutes les options d'un coup ? Cette expérience compare deux variantes construites sur le même modèle Qwen, entraînées sur les mêmes messages de clients en français. La première recopie le libellé de l'option choisie. La seconde, la « tête de décision », donne en une seule lecture un score à chacune des 10 options. On mesure l'exactitude, la fiabilité de la confiance annoncée et le temps de réponse. Si la tête de décision est presque aussi juste, au moins 3 fois plus rapide et bien calibrée, elle peut servir au routage rapide des messages avec un seuil de confiance.

**Hypothèse testée.** Avec le même modèle de base Qwen (1,7 Md) et les mêmes exemples d'entraînement LoRA, une tête de décision linéaire (un score par option, softmax en une passe) atteint une exactitude à moins de 1 point d'un modèle fine-tuné qui génère le libellé de l'option, avec une latence par décision au moins 3 fois plus faible et une ECE inférieure à 0,05.

| | Référence | Nouvelle approche |
|---|---|---|
| **Approche** | LLM génératif fine-tuné (LoRA) qui écrit le libellé de l'option | Tête de décision linéaire sur options (style Jev) |
| **Principe** | Le modèle reçoit l'énoncé et la liste d'options et génère en décodage glouton le libellé de l'option choisie ; fine-tuné en supervisé par LoRA sur les mêmes exemples. | Les options sont repérées par des lettres A à J dans le prompt ; la couche de sortie de vocabulaire est remplacée par une couche linéaire sans biais à 10 sorties, initialisée avec les lignes de lm_head des jetons des lettres ; une seule passe, softmax sur les options. |
| **Mise en œuvre** | transformers AutoModelForCausalLM (Qwen/Qwen3-1.7B) + peft LoRA (r=16, alpha=32, modules q,k,v,o), fp16 autocast, 1 époque, lr 2e-4, perte sur les jetons du libellé uniquement ; options tirées au hasard et ordre mélangé ; inférence model.generate (max_new_tokens=16, batch 1 pour la latence et batch 16 pour le débit) ; libellé mis en correspondance exacte avec les options, sinon réponse invalide comptée fausse ; confiance = probabilité du premier jeton du libellé. | Même base Qwen/Qwen3-1.7B, même LoRA et mêmes données ; AutoModel (sans lm_head) puis nn.Linear(hidden, 10, bias=False) initialisée depuis les lignes de lm_head.weight des jetons ' A'…' J' (modèle à embeddings liés : copie explicite) ; état caché du dernier jeton ; perte d'entropie croisée sur les 10 options ; têtes entraînées avec la LoRA ; décision = argmax du softmax, confiance = probabilité maximale ; latence mesurée sur une seule passe avant. |
| **Modèles** | [`Qwen/Qwen3-1.7B`](https://huggingface.co/Qwen/Qwen3-1.7B) | [`Qwen/Qwen3-1.7B`](https://huggingface.co/Qwen/Qwen3-1.7B) |

## Le protocole

```mermaid
flowchart LR
    D["Jeu public<br/>DeepPavlov/banking77_fr"] --> S["Même découpage<br/>100 exemples de test"]
    S --> R["Référence<br/>LLM génératif fine-tuné LoRA qui écrit le libellé de l'opti…"]
    S --> N["Nouvelle approche<br/>Tête de décision linéaire sur options style Jev"]
    R --> M["Mêmes métriques<br/>exactitude, macro-F1, ECE après température, log-loss de la confiance"]
    N --> M
    M --> C["Comparaison<br/>intervalles de confiance à 95 %"]
```

- **Données** : [`DeepPavlov/banking77_fr`](https://huggingface.co/datasets/DeepPavlov/banking77_fr) (configuration `default`), évaluation sur le découpage `test` (100 exemples). Requêtes de clients de services financiers en français avec 77 intentions proches : un choix parmi des options, vérifiable automatiquement, proche du routage ; le sous-ensemble de 10 candidats (gold + 9 négatifs tirés au hasard, ordre mélangé) reproduit la forme « décision parmi une liste fermée » d'un agent.
- **Écarts avec des données réelles** : Traduction automatique, énoncés courts de type chatbot ; un seul pas, sans boucle d'agent, sans historique ni observation ; 10 options tirées au hasard donc moins difficiles que les 77 classes ; liste d'options non hiérarchique ; pas d'options manquantes (refus non testé) ; licence de la traduction non précisée.
- **Déroulé** : Les données sont des requêtes de clients en français (DeepPavlov/banking77_fr, 77 intentions), tirées de façon équilibrée par classe. À l'échelle complète : 3 600 exemples d'entraînement, 400 de validation pour la température et 2 000 de test. Chaque décision présente 10 options : la bonne et 9 négatifs tirés au hasard, dans un ordre mélangé, avec le même tirage pour toutes les approches. Trois modèles sont comparés sur le même test : la base Qwen sans entraînement, le génératif fine-tuné par LoRA et la tête de décision linéaire. Les deux derniers partagent la même base, la même LoRA (r=16, alpha=32, q/k/v/o), une époque et un lot effectif de 16. On mesure l'exactitude et la macro-F1 avec IC à 95 % par bootstrap, l'ECE à 10 intervalles avant et après température, la log-loss de la confiance, le taux de réponses invalides, la latence en lot de 1 (p50, p95) et le débit, ainsi qu'un test de McNemar apparié entre les deux approches entraînées.
- **Deux échelles, un seul code** : l'échelle réduite (100 exemples, CPU, 9 min) valide la mécanique ; l'échelle complète n'a pas été exécutée (noyau arrêté (mémoire saturée ou plantage natif) (cellule 69, section analysis)) : résultats indicatifs.

![À gauche, le nombre de mots par message](figures/donnees_publiques.png)

*À gauche, le nombre de mots par message (train et test) : des messages courts, de type chatbot. À droite, le nombre d'exemples par intention : un déséquilibre modéré, d'où le tirage équilibré.*

**Les métriques**

| Métrique | Ce qu'elle mesure | Meilleur si |
|---|---|---|
| exactitude ★ | Part des messages pour lesquels l'option choisie est la bonne. | plus haut |
| macro-F1 | Moyenne du score F1 de chaque intention, chacune pesant autant, rare ou fréquente. | plus haut |
| ECE (après température) | Écart moyen entre la confiance annoncée et l'exactitude réelle, après recalibrage par température sur la validation. | plus bas |
| ECE (brute) | Même écart, mais calculé sur la confiance brute, sans recalibrage. | plus bas |
| log-loss de la confiance | Pénalise une confiance élevée sur une erreur et une confiance faible sur une bonne réponse. | plus bas |
| taux de réponses invalides | Part des textes générés qui ne correspondent à aucune option ; sans objet (None) pour la tête de décision. | plus bas |
| latence p50 (ms) | Temps médian d'une décision isolée (lot de 1), en millisecondes. | plus bas |
| latence p95 (ms) | Temps sous lequel tombent 95 % des décisions isolées, en millisecondes. | plus bas |
| débit (décisions/s) | Nombre de décisions traitées par seconde en inférence par lots. | plus haut |

★ métrique principale : c'est elle qui tranche la question.

## Les résultats

| Approche | exactitude ★ ↑ | macro-F1 ↑ | ECE (après température) ↓ | log-loss de la confiance ↓ | ECE (brute) ↓ | taux de réponses invalides ↓ | latence p50 (ms) ↓ | latence p95 (ms) ↓ | débit (décisions/s) ↑ | Latence médiane (ms) ↓ |
|---|---|---|---|---|---|---|---|---|---|---|
| Base sans entraînement (zéro-shot) (référence) | 0 [0 ; 0] | 0 [0 ; 0] | **0,0352 [0,034 ; 0,0365]** | **0,0359 [0,0346 ; 0,0372]** | 0,32 | 1 | 2,13e+03 | 2,31e+03 | 0,949 | 2,13e+03 |
| LLM génératif fine-tuné (LoRA) (référence) | **0,64 [0,54 ; 0,73]** | 0,559 [0,501 ; 0,671] | 0,056 [0,0696 ; 0,164] | 0,455 [0,382 ; 0,526] | **0,0808** | 0,02 | 938 | 1,23e+03 | 1,4 | 938 |
| Tête de décision linéaire (style Jev) (nouvelle approche) | **0,64 [0,54 ; 0,74]** | **0,589 [0,517 ; 0,691]** | 0,107 [0,0777 ; 0,208] | 0,552 [0,486 ; 0,616] | 0,119 | — | **548** | **665** | **1,91** | 548 |

★ métrique principale · ↑ plus haut = meilleur · ↓ plus bas = meilleur · entre crochets : intervalle de confiance à 95 % (bootstrap) · en gras : la meilleure valeur.

![Exactitude, macro-F1](figures/comparison.png)

*Exactitude, macro-F1 (plus haut = mieux), ECE et latence médiane par décision (plus bas = mieux), avec l'intervalle de confiance à 95 % quand il existe.*

![Chaque point est un intervalle de confiance](figures/fiabilite.png)

*Chaque point est un intervalle de confiance : en abscisse la confiance moyenne annoncée, en ordonnée l'exactitude réelle. Au-dessous de la diagonale, le modèle est trop sûr de lui.*

![Exactitude des trois modèles dans trois tranches de longueur de message de même effectif.…](figures/exactitude_longueur.png)

*Exactitude des trois modèles dans trois tranches de longueur de message de même effectif. Un écart qui dépend de la longueur indiquerait où chaque approche décroche.*

![Exactitude de la tête de décision selon le nombre d'exemples d'entraînement, sur un même…](figures/courbe_apprentissage.png)

*Exactitude de la tête de décision selon le nombre d'exemples d'entraînement, sur un même sous-ensemble du test ; la ligne pointillée est le génératif.*

**Lecture** (confiance faible). À l'échelle réduite (Qwen3-0.6B sur CPU, 32 exemples d'entraînement, 100 de test), la tête de décision et le génératif fine-tuné ont la même exactitude (64 %, IC95 environ 54 à 74 %). L'équivalence à un point près est donc invérifiable. La tête est plus rapide (p50 de 548 ms contre 938 ms, soit ×1,7, sous le ×3 visé) et son ECE (0,107) dépasse 0,05. Cette ECE et la latence sont toutefois mesurées dans des conditions faibles : confiances non comparables, 100 exemples, CPU, réponses courtes. Le verdict « hypothèse non soutenue » est indicatif et ne tranche pas. Rien ne reproduit ni ne contredit les ×4 à ×4,5 de la source (agent avec raisonnement, GPU, jeux).

## Ce qu'il faut retenir

**Réserves**

- On ne peut pas dire si la tête de décision égale le génératif en exactitude : seule une égalité apparente (64 % des deux côtés) est observée, avec une marge d'erreur d'environ dix points.
- Les écarts de calibration et de décisions automatisables entre les deux approches viennent en partie de la façon de calculer la confiance, et pas seulement du modèle. Il ne faut pas en conclure que l'une est mieux calibrée.
- Le gain de vitesse observé (modeste) vaut pour un petit modèle sur processeur et des réponses très courtes. Il ne dit rien du gain attendu face à un agent qui raisonne à voix haute, ni sur GPU.
- Le 0 % du modèle de base ne montre pas que le fine-tuning apporte beaucoup : le modèle n'a simplement pas respecté le format. Avec si peu d'exemples, la bonne exactitude de la tête vient sans doute surtout de ce que le modèle sait déjà.

**Limites**

- Les 10 options sont tirées au hasard parmi 77 : la tâche est plus facile qu'un choix entre motifs proches ou que le classement sur toutes les intentions.
- Les données sont une traduction automatique de messages courts de type chatbot, loin d'e-mails réels plus longs et plus bruités.
- Une seule décision, sans boucle d'agent, sans historique et sans option de refus : rien n'est dit sur l'usage agentique.
- La confiance du génératif est approchée par la probabilité du premier jeton, calculée sur les 64 plus grands logits, ce qui peut désavantager sa calibration.
- La tête de décision ne produit aucune explication textuelle : la traçabilité repose sur les probabilités.

**Pistes d'amélioration**

- La macro-F1 de cette expérience repose sur un ou deux exemples par intention : elle ne dit presque rien des classes rares.
- La tâche mêle des messages français et des libellés anglais ; elle est plus facile à traiter pour un modèle multilingue que de vrais libellés internes en français.

## Rejouer l'expérience

```mermaid
flowchart LR
    A["1. Jeu public<br/>se faire une conviction"] --> B["2. Vos données<br/>même protocole, même code"]
    B --> C["3. Décision<br/>sur vos métriques métier"]
```

### Sur le jeu public

```bash
pip install -r requirements.txt
jupyter lab experiment.ipynb
```

Dans la cellule de paramètres : `PHASE = "public"`, puis `SCALE = "reduced"` (quelques minutes sur CPU, pour vérifier) ou `SCALE = "full"` (résultats publiés). Les résultats sont écrits dans `outputs/results_public.json`, les figures dans `outputs/figures/` (les résultats publiés en sont une copie, dans `results/` et `figures/`).

### Sur vos données (environnement de services financiers)

Le même protocole, sur vos données, dans votre environnement : seule la cellule `PRIVATE_CONFIG` s'adapte. Le code de cette phase a été exécuté de bout en bout sur un jeu factice écrit comme un vrai export (dossier de fichiers, CSV « ; » en Windows-1252, colonnes à faire correspondre), contre un service simulé à la convention OpenAI (clé lue dans un fichier de secret), modèles chargés hors ligne.

**1. Préparer le jeu de données.** Colonnes attendues (les noms peuvent différer : on les fait correspondre dans `PRIVATE_CONFIG["columns"]`) :

| Colonne attendue | Type | Contenu |
|---|---|---|
| `text` | string | Message ou e-mail du client, anonymisé. |
| `reason` | string | Motif de niveau 1 (étiquette de référence). |
| `sub_reason` | string | Sous-motif de niveau 2 (étiquette de référence). |
| `options` | json list[string] | Liste des sous-motifs candidats présentés au modèle (peut être reconstituée automatiquement). |
| `received_at` | datetime | Date de réception, pour le découpage temporel. |

Volume conseillé : Au moins 5 000 textes étiquetés, avec au moins 20 textes par sous-motif pour les classes retenues, plus 1 500 textes de test.

**Conditions pour que la comparaison soit concluante**

- Au moins 20 textes par sous-motif retenu ; regrouper ou exclure les sous-motifs plus rares, en les rapportant à part.
- Étiquettes issues d'une annotation humaine avec double annotation sur 10 % et accord inter-annotateurs (kappa) rapporté.
- Découpage temporel : test sur les mois les plus récents, sans doublons ni quasi-doublons avec l'entraînement.
- Taxonomie figée sur la période, en notant les évolutions de libellés.
- Texte brut sans pièces jointes ; si e-mail, retirer signatures, citations de fils et en-têtes.
- Anonymiser noms, numéros de compte, IBAN, adresses et montants identifiants ; exclure les textes sensibles non nécessaires.
- Fournir les libellés exacts des options, car le modèle les lit dans le prompt.

**Constituer l'extraction.** Extraire les textes entrants d'une période continue depuis l'outil de gestion de la relation client, joindre le motif et le sous-motif saisis ou corrigés par les conseillers, filtrer les étiquettes vérifiées, anonymiser, puis tirer un échantillon stratifié par sous-motif en réservant les derniers mois au test.

**2. Rendre les modèles disponibles hors ligne** (si l'environnement n'a pas accès à Internet) :

```bash
python download_models.py ./models --scale full   # sur un poste connecté
```

puis copier le dossier dans l'environnement et le désigner par `LOCAL_MODELS_DIR`. Les révisions téléchargées sont celles des résultats publiés.

**3. Configurer** l'environnement du notebook à partir de `private.env.example` (ou directement la cellule `PRIVATE_CONFIG`). Jamais de clé dans le notebook : une variable, un fichier de secret monté ou la saisie masquée.

| Variable | Rôle |
|---|---|
| `PRIVATE_DATA` | jeu de données : fichier ou dossier (csv, tsv, parquet, jsonl, json, xlsx) ; `fake` pour tester le code sur un jeu factice |
| `LOCAL_MODELS_DIR` | (facultatif) dossier des poids copiés localement (`org--nom/`), pour travailler sans Internet |
| `HTTPS_PROXY, SSL_CERT_FILE, PIP_INDEX_URL` | (facultatif) proxy, autorité de certification et miroir PyPI d'entreprise |
| `SERVICE_TIMEOUT_S, SERVICE_MAX_RETRIES` | (facultatif) délai (120 s) et tentatives (3) par appel de service |

**4. Lancer** avec `PHASE = "private"` (et `SCALE = "full"`). La cellule d'initialisation affiche une liste de contrôle (jeu, colonnes, modèles, services) et s'arrête sur ce qui manque, avant tout calcul. Les résultats sont écrits dans `outputs/results_private.json` (avec versions, machine, graine et empreinte des données).

**5. Interpréter.** Métriques métier à suivre : Exactitude et macro-F1 par sous-motif, cohérence motif/sous-motif, ECE, taux de décisions automatisables à seuil de confiance donné pour 95 % d'exactitude, latence p95 et coût GPU par million de décisions.

**Garde-fous.** Conclure seulement si la tête de décision ne dégrade pas les classes rares ; la décision typée ne produit aucune explication textuelle, donc la traçabilité repose sur les probabilités et les journaux ; ne pas généraliser aux agents (boucles d'outils, détournement d'outils non testés). En phase `private`, le notebook refuse les services publics (OpenAI, Anthropic, Mistral, Hugging Face…) et le HTTP non chiffré, n'affiche aucune donnée brute et coupe la télémétrie des bibliothèques ; avec `LOCAL_MODELS_DIR`, il travaille sans accès à Internet.

## Contenu du dépôt

| Fichier | Contenu |
|---|---|
| `experiment.ipynb` | le notebook : question, données, deux approches, évaluation, analyse, bilan (sorties incluses) |
| `helpers.py` | fonctions communes : phases et échelles, services internes, lecture des données, mesures, figures |
| `results/results.json` | résultats publiés (échelle réduite) : métriques, intervalles, latences, versions et machine |
| `figures/` | figures du notebook reprises dans ce README |
| `requirements.txt` | versions exactes des bibliothèques utilisées |
| `private.env.example` | variables d'environnement pour exécuter le notebook sur vos données |
| `download_models.py` | téléchargement des poids des modèles, pour un environnement sans Internet |

## Références

**Sources de l'approche**

- [JevAgent: Bringing Decision Models into Agent Systems](https://arxiv.org/abs/2612.26255)
- [LingDT-Decision-Extract: Unified Multi-granularity Learning for Direct Decision Models](https://arxiv.org/abs/2612.26357)
- [apolinario/decision-index (benchmark Jev, MIT)](https://github.com/apolinario/decision-index)

**Autres jeux de données examinés**

| Jeu | Accès | Intérêt | Pourquoi pas ici |
|---|---|---|---|
| [abdelstark/sommelier-xlam-single-call-splits-fr](https://huggingface.co/datasets/abdelstark/sommelier-xlam-single-call-splits-fr) | Hugging Face, libre | 14 936 requêtes en français avec liste d'outils et appel attendu. | Outils anglais génériques, requêtes traduites, schémas longs qui alourdissent le calcul ; suite possible sur le choix d'outil. |
| [nvidia/When2Call](https://huggingface.co/datasets/nvidia/When2Call) | Hugging Face, libre | Décision appeler un outil, demander ou refuser, quatre options. | Anglais seulement, déséquilibré, configuration non chargeable telle quelle ; utile pour tester le refus plus tard. |
| [mteb/amazon_massive_intent](https://huggingface.co/datasets/mteb/amazon_massive_intent) | Hugging Face, libre | 60 intentions en français sur 18 scénarios. | Domaine assistant domestique, sans rapport avec les services financiers. |
| [robsol/tau2-loan-servicing-trajectories](https://huggingface.co/datasets/robsol/tau2-loan-servicing-trajectories) | Hugging Face, libre | Trajectoires multi-étapes de gestion de prêts, anglais et français québécois. | Seulement 48 scénarios, trajectoires de LLM génératifs, domaine hors du dépôt. |
| [apolinario/decision-index](https://github.com/apolinario/decision-index) | téléchargement libre | Protocole de réponse typée avec BANKING77, BFCL, CLINC. | Anglais, ~7 Go à reconstruire, licences de sources mêlées, hors Hub parquet. |

**Licences**

- Jeu de données `DeepPavlov/banking77_fr` : voir sa fiche
- `Qwen/Qwen3-1.7B` : apache-2.0
- `Qwen/Qwen3-0.6B` : apache-2.0
- Vérifier la licence de chaque modèle avant tout usage au-delà de l'évaluation.

## Glossaire

| Terme | Définition |
|---|---|
| **LoRA** | Méthode d'adaptation légère : on gèle le modèle et on n'entraîne que de petites matrices ajoutées à certaines couches. |
| **Tête de décision** | Couche linéaire qui remplace la sortie de vocabulaire et donne directement un score à chaque option. |
| **Passe avant** | Un calcul complet du modèle sur l'entrée, sans boucle de génération jeton par jeton. |
| **Softmax** | Fonction qui transforme des scores en probabilités dont la somme vaut 1. |
| **ECE** | Erreur de calibration : écart moyen entre la confiance annoncée par le modèle et son taux de réussite réel. |
| **Mise à l'échelle par température** | On divise les scores par un nombre choisi sur la validation, pour corriger la confiance sans changer la décision. |
| **Bootstrap** | On retire des exemples au hasard, avec remise, pour voir à quel point un chiffre dépend de l'échantillon. |
| **Test de McNemar** | Test apparié qui compare deux modèles sur les seuls exemples où l'un réussit et l'autre échoue. |
| **Décodage glouton** | Génération où l'on prend à chaque pas le jeton le plus probable. |
| **Latence p50 / p95** | Temps médian, et temps sous lequel tombent 95 % des décisions, mesurés une décision à la fois. |
