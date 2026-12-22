# AGENT MIRROR : Master Dataset

Lignes : 11696 | Sources : agent_failure_bench, inject_mix, lg_ctrl, mast_clean

## Lignes par source et split
```
split                aux  failure_recovery  hard_evaluation  test  train  validation
source                                                                              
agent_failure_bench    0               749              736   835   6352         816
inject_mix           961                 0                0     0      0           0
lg_ctrl              396                 0                0     0      0           0
mast_clean             0                 0                0    85    681          85
```

## Normalisation
Règles : ansi, email, secret, url, uuid, timestamp, memaddr, hex. Remplacements effectués : {'timestamp': 74965, 'url': 17575, 'hex': 1166, 'uuid': 536, 'email': 467, 'memaddr': 43, 'secret': 2}.
Trajectoires rendues en `[STEP i]`. Vue d'entrée du modèle : `strict`, tronquée head+tail à 24000 caractères.

## Retraits
Doublons : 595 | Fuite de scenario_id : {'scenario_id_en_commun': 0, 'action': 'aucune (splits officiels conservés)'}
Catégories invisibles retirées : True (failure_to_follow_constraints, hallucinated_tool_output, incorrect_interpretation_of_tool_results)

## Limites connues
- Les taxonomies AFB (catégorie/sous-type) et MAST (modes multi-label) ne sont pas fusionnées.
- MAST : `n_steps` approximatif (segmentation sur lignes vides).
- `failure_step_idx` : base 0 ; égal à `n_steps` quand l'étape fautive est une étape manquante.
- Vue strict : 65 textes identiques portent des labels différents (147 lignes).
- LG-Ctrl / Inject-Mix : usage auxiliaire uniquement.
- Aucun accord inter-annotateurs disponible ; données AFB synthétiques (`is_synthetic`).
