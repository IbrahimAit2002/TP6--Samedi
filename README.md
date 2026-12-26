# Activité Pratique N° 6 — Fine-Tuning des LLMs avec LoRA

Réalisation complète du **TP 6 : Fine-Tuning des LLMs** (Pr. Mohamed Youssfi) consistant à adapter le modèle **`Qwen/Qwen2.5-1.5B-Instruct`** à une tâche de classification structurée en JSON par **Supervised Fine-Tuning (SFT)** avec **LoRA** (`transformers`, `peft`, `trl`, `datasets`, `accelerate`).

---

## Objectif

À partir d'une description de tâche en texte libre (français), le modèle doit produire **uniquement** un objet JSON valide sans texte ni balises Markdown autour, contenant exactement trois champs :

```json
{"categorie": "bug", "priorite": "haute", "bloquant": true}
```

- **`categorie`** : `developpement`, `bug`, `reunion`, `redaction`, `analyse_donnees`, `administratif`, `support_client`, `autre`
- **`priorite`** : `haute`, `moyenne`, `basse`
- **`bloquant`** : `true` ou `false`

---

## Structure du dépôt

```text
TP6--Samedi/
├── TP6_FineTuning_LoRA_Qwen2.5.ipynb   # Notebook principal complet et exécuté (Étapes 1 & 2)
├── train.jsonl                         # Jeu d'entraînement (24 exemples conversationnels)
├── val.jsonl                           # Jeu de validation / évaluation (7 exemples)
├── results/
│   ├── courbes_loss.png                # Courbe perte d'entraînement vs validation
│   ├── comparaison_metriques.png       # Comparaison graphique Base vs Fine-tuné LoRA
│   └── resultats_evaluation.json       # Rapport complet (métriques, prédictions, tests libres)
├── finetune_classification.ipynb       # Notebook de référence du cours
├── fine_tune_test.ipynb                # Notebook exploratoire de test du cours
├── fine_tuning_v1.ipynb                # Exemple minimal SFT + LoRA du cours
├── requirements.txt                    # Dépendances Python
├── .gitignore                          # Exclut .venv/, checkpoints/, adaptateur/, modele_fusionne/
└── README.md                           # Documentation et synthèse des résultats
```

> Les dossiers générés localement lors de l'exécution (`./checkpoints`, `./adaptateur` ≈ 74 Mo, `./modele_fusionne` ≈ 3,1 Go) sont exclus du dépôt Git via `.gitignore` conformément aux bonnes pratiques GitHub.

---

## Configuration matérielle et hyperparamètres

| Paramètre | Valeur |
|---|---|
| Modèle de base | `Qwen/Qwen2.5-1.5B-Instruct` (1,54 Md de paramètres) |
| GPU / Précision | NVIDIA GeForce RTX 3060 Laptop GPU (6 Go VRAM) — `torch.bfloat16` |
| Adaptateur LoRA | `r=16`, `lora_alpha=32`, `lora_dropout=0.05`, `target_modules="all-linear"` |
| Paramètres entraînables | **18 464 768** / 1 562 179 072 (**1,18 %**) |
| Format d'entraînement | `prompt` / `completion` (loss calculée uniquement sur la réponse JSON) |
| Entraînement (`SFTConfig`) | 5 epochs, batch effectif = 8 (`2 × 4`), `lr=2e-4`, scheduler `cosine`, `warmup_steps=2` |
| Sélection du modèle | `load_best_model_at_end=True` selon `eval_loss` (meilleur checkpoint : **epoch 3**) |
| Durée d'entraînement | **35,8 secondes** |

---

## Résultats obtenus

### 1. Évolution de la perte (entraînement vs validation)

| Epoch | `eval_loss` | Perplexité ($\exp(\text{loss})$) |
|---:|---:|---:|
| 1 | 0.1135 | 1.12 |
| 2 | 0.0569 | 1.06 |
| **3 (meilleur)** | **0.0399** | **1.04** |
| 4 | 0.0535 | 1.05 |
| 5 | 0.0533 | 1.05 |

On observe que la perte de validation atteint son minimum à l'**epoch 3** (`0.0399`, perplexité ≈ `1.04`) avant de remonter légèrement aux epochs 4–5 (début de surapprentissage). Grâce à `load_best_model_at_end=True`, le meilleur checkpoint est automatiquement retenu.

![Courbes de perte](results/courbes_loss.png)

### 2. Comparaison : Modèle de base vs Fine-tuné (LoRA) vs Fusionné (`val.jsonl`, 7 exemples)

| Métrique | Étape 1 — Base | Étape 2 — LoRA | Étape 2 — Fusionné | Gain |
|---|---:|---:|---:|---:|
| **JSON valide (strict)** | 29 % (2/7) | **100 %** (7/7) | **100 %** (7/7) | **+71 pts** |
| **Catégorie correcte** | 14 % (1/7) | **86 %** (6/7) | **86 %** (6/7) | **+71 pts** |
| **Priorité correcte** | 14 % (1/7) | **71 %** (5/7) | **71 %** (5/7) | **+57 pts** |
| **Bloquant correct** | 29 % (2/7) | **71 %** (5/7) | **71 %** (5/7) | **+43 pts** |
| **Correspondance exacte** | 0 % (0/7) | **57 %** (4/7) | **57 %** (4/7) | **+57 pts** |

![Comparaison des métriques](results/comparaison_metriques.png)

### 3. Analyse qualitative et tests libres

- **Avant fine-tuning (Étape 1)** : le modèle de base encadre 5 réponses sur 7 par des balises Markdown (` ```json ... ``` `) et ajoute souvent des clés non demandées (`"description"`, `"info"`), ce qui fait échouer le parsing JSON strict et la classification métier.
- **Après fine-tuning LoRA (Étape 2)** : 100 % des sorties sont des objets JSON compacts strictement conformes au schéma attendu. Par exemple, sur une question hors-sujet inédite :
  - *« Quel temps fera-t-il demain à Casablanca ? »*
  - **Base** : renvoie `"categorie": "administratif"` et invente un champ `"info": {"ville": "Casablanca", "temps_demain": "il fait ensoleillé"}`.
  - **Fine-tuné** : `{"categorie": "autre", "priorite": "basse", "bloquant": false}`.
- **Fusion (`merge_and_unload`)** : le modèle fusionné (`./modele_fusionne`, 3,09 Go) rechargé sans PEFT obtient des scores **strictement identiques** à l'adaptateur LoRA (`./adaptateur`, 73,9 Mo), validant son aptitude au déploiement autonome.

---

## Reproduire le TP

```bash
# 1. Cloner le dépôt
git clone https://github.com/IbrahimAit2002/TP6--Samedi.git
cd TP6--Samedi

# 2. Créer un environnement virtuel et installer les dépendances
python -m venv .venv
# Windows :
.venv\Scripts\activate
# Installer PyTorch (CUDA 12.4 recommandé si GPU NVIDIA disponible) :
pip install torch --index-url https://download.pytorch.org/whl/cu124
pip install -r requirements.txt

# 3. Lancer le notebook principal
jupyter notebook TP6_FineTuning_LoRA_Qwen2.5.ipynb
```
