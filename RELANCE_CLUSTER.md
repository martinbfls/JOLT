# Reprise sur le cluster : 4 GEN `L_clean` plafonné

Les 4 GEN lancés sur les machines NFS le 25/11 à 22h04 ont été tués vers 22h40 (à ~20 %) par un redémarrage général
des machines (mise à jour du noyau). Ils sont à refaire depuis le début, sur le cluster, avec des experts réentraînés.

## À relancer : 4 GEN seulement

| λ (`lambda_clean`) | c (`clean_loss_cap`) | tag de cellule sur le cluster |
|---|---|---|
| 0,07 | 3 | `hybrid_eps0p0627_s2p0_photo_20ep_drop_all_tone_clean0p07_cap3_newexp` |
| 0,07 | 7 | `hybrid_eps0p0627_s2p0_photo_20ep_drop_all_tone_clean0p07_cap7_newexp` |
| 0,15 | 3 | `hybrid_eps0p0627_s2p0_photo_20ep_drop_all_tone_clean0p15_cap3_newexp` |
| 0,15 | 7 | `hybrid_eps0p0627_s2p0_photo_20ep_drop_all_tone_clean0p15_cap7_newexp` |

Chaque cellule : trigger `hybrid` « E4 + tone » (identique à la référence), `r32p` / `cifar`, source 9 vers cible 4, seed 0,
`L_clean = -mean(min(CE_i, c))` sur les lignes déclenchées, seed de config 949338247 (celle de la référence).

Le script entraîne d'abord deux experts (un empoisonné, un propre, 20 epochs, drops à 7 et 15), puis lance les 4 GEN
derrière leur barrière. Ce sont des experts **réentraînés** : ils ne sont pas identiques à ceux de la campagne NFS.

## Commandes (depuis le nœud de connexion du cluster, racine du dépôt)

Le script est en dry-run par défaut (`DRY_RUN=1`) : le lancer d'abord tel quel.

```bash
# 1. dry-run : écrit/prévisualise les configs, ne soumet rien
SLURM_ACCOUNT=<compte> NEW_EXPERT=1 GEN_ONLY=1 \
LAMBDA_CLEAN_VALUES="0.07 0.15" CLEAN_LOSS_CAPS="3 7" \
./orchestrate_slurm/sweep_clean_regularization_slurm.sh

# 2. lancement réel : mêmes variables + DRY_RUN=0
SLURM_ACCOUNT=<compte> NEW_EXPERT=1 GEN_ONLY=1 DRY_RUN=0 \
LAMBDA_CLEAN_VALUES="0.07 0.15" CLEAN_LOSS_CAPS="3 7" \
./orchestrate_slurm/sweep_clean_regularization_slurm.sh
```

`GEN_ONLY=1` : seulement experts + GEN + visualisation, pas de flips ni de jobs user (on trie d'abord, voir plus bas).
Les défauts de `slurm_lib.sh` (compte `power`, partition `rtx6k`, environnement conda en dur) sont à vérifier.

## Prérequis à contrôler sur le cluster (non testés d'ici)
- le code de ce dépôt (branche `iclr-submission`, dernier commit) ;
- `./data/data_cifar10` présent ;
- GPU d'au moins 24 Go pour le GEN (pic mesuré : ~17 Go sur une RTX 4000 Ada) ;
- temps limite de la partition compatible avec `GEN_TIME` (1 jour par défaut) ; un GEN a duré ~3 h 15 sur les machines NFS.

## Étape suivante, après les GEN (tri avant les jobs user)

Mesure de l'ASR de chaque trigger sur l'expert propre (inférence, 1 GPU, quelques secondes) :

```bash
REF=hybrid_eps0p0627_s2p0_photo_20ep_drop_all_tone
python scripts/show_results/eval_triggers_on_clean_expert.py \
  --clean-expert experiments/federated_experiments/threat_model_direct_trigger_joint_${REF}_newexpert_clean/clean_expert/r32p_cifar/seed0/final_model.pth \
  --cells _clean0p07_cap3_newexp,_clean0p07_cap7_newexp,_clean0p15_cap3_newexp,_clean0p15_cap7_newexp \
  --out eval_triggers_clean_expert_cluster.json
```

(la ligne « reference » y sera « trigger missing » sur le cluster : normal, la référence est sur le NFS.)

Puis, pour les cellules retenues, jobs user (multikrum 3vs7, 8 budgets) : relancer le script avec `DOWNSTREAM_ONLY=1`
(ne resoumet ni experts ni GEN), une cellule à la fois, par exemple :

```bash
SLURM_ACCOUNT=<compte> NEW_EXPERT=1 DOWNSTREAM_ONLY=1 DRY_RUN=0 \
LAMBDA_CLEAN_VALUES="0.15" CLEAN_LOSS_CAPS="7" \
./orchestrate_slurm/sweep_clean_regularization_slurm.sh
```

## Ce qui n'est PAS à relancer
- Les 12 cellules du premier et du second sweep sont terminées sur les machines NFS (résultats dans
  `experiments/federated_experiments/..._clean*`), sauf les 4 jobs user tués volontairement le 25/11 à 21h58 :
  λ 0,1 / c 5 aux budgets 500 et 1000, λ 0,1 / c 1 au budget 500, λ 0,01 / c 2,3 au budget 0. Ils ne sont pas relancés.
- La référence (λ = 0) n'est pas refaite sur le cluster. Sans elle, ces 4 cellules ne se comparent pas proprement aux résultats NFS
  (experts réentraînés). Pour comparer, ajouter une cellule λ = 0 avec les mêmes experts.

## Rappel du résultat actuel (seed 0, multikrum 3vs7, côté NFS)
- sans plafond, λ = 0,01 et λ = 1 : ASR ≈ 0 à 2 % partout ; λ = 0,1 : irrégulier ;
- avec plafond, ASR proche de la référence, sauf λ = 0,1 / c = 5 (ASR de 1,2 % sur l'expert propre, mais très variable face à multikrum) ;
- CTA inchangée (~87 %) dans toutes les cellules.
