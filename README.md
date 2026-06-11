# LoRA Forge — pipeline de fine-tuning reproductible

> **Projet 10 du guide BASWE.** Pas un notebook lancé une fois : un **pipeline**
> qui prend un dataset métier (classification de clauses contractuelles
> françaises), applique un fine-tuning LoRA/QLoRA sur un modèle open-source,
> évalue le modèle fine-tuné **contre le modèle de base** sur un benchmark dédié
> (y compris l'oubli catastrophique), avec tracking d'expériences et
> reproductibilité par fichier de config.

## Architecture

```
data/raw_examples.jsonl ─> clean (dédup exacte + near-dup jaccard, labels validés)
                        ─> split 80/10/10 GROUPÉ par contrat (zéro fuite, vérifié)
                        ─> format chat (TRL SFTTrainer)
configs/lora_r16.yaml ──> train.py (PEFT + TRL + QLoRA, imports gardés)
                              │  early stopping · checkpoints · adapter only (<100MB)
                        Tracker (runs/*.json : params, courbes, best checkpoint)
                              │
benchmark.json ─────────> evalharness : base vs fine-tuné, par label, cas aidés /
                          cas régressés, capacités générales (oubli catastrophique)
```

## Les pièges traités

- **Fuite de données** : le split est groupé par `source_id` (contrat d'origine) —
  deux clauses du même contrat ne peuvent pas se retrouver de part et d'autre de
  train/test. `assert_no_leakage` le vérifie, les tests aussi.
- **Le test set est sacré** : jamais utilisé pour le tuning d'hyperparamètres ;
  le sweep (`sweep_grid` : rank 8/16/32 × lr × epochs, alpha = 2×rank) se compare
  sur la validation via `Tracker.comparison_table`.
- **Mieux, pas juste différent** : la comparaison head-to-head liste les cas que
  le fine-tuning a **réparés** et ceux qu'il a **cassés**, par label.
- **Oubli catastrophique** : un sous-benchmark de capacités générales tourne sur
  les deux modèles ; une chute > 10 pts lève le drapeau (le stub fine-tuné
  "oublie" volontairement l'arithmétique pour démontrer la détection).

## Démarrage (sans GPU)

```bash
uv sync --extra dev --link-mode=copy
uv run --no-sync pytest -v     # 8 tests — data, tracking, éval (stubs déterministes)
```

Toute la chaîne data/tracking/éval fonctionne sans torch. Les deux **stubs de
modèles** (base faible sur le domaine, fine-tuné fort sur le domaine mais
légèrement dégradé en général) rendent le harness démontrable offline.

## Entraînement réel (machine GPU)

```bash
uv sync --extra train
uv run python -m lora_forge.train configs/lora_r16.yaml
# -> checkpoints/legal-clauses-r16/adapter (adapter LoRA seul, ~quelques dizaines de MB)
```

Servir ensuite via vLLM/Ollama (base model + adapter), et brancher le client
réel derrière le protocole `ModelClient` pour ré-exécuter exactement le même
benchmark que les stubs.

## Headline type

`headline(comparison)` produit la phrase de portfolio :
« Fine-tuning LoRA : précision domaine 38% → 100% (+62.5 pts) ; capacités
générales 75% vs 100% — ATTENTION oubli catastrophique détecté » — chaque
chiffre est adossé aux données d'éval du repo.
