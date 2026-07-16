# Design — Simulation de station de recharge VE + agent RL

Date : 2026-07-16
Statut : Approuvé par l'utilisateur, en attente du plan d'implémentation détaillé.

## Contexte et objectif

Projet portfolio (profil ingénieur ML junior, recherche CDI AI/ML à Paris) : simuler une
station de recharge de véhicules électriques avec plusieurs bornes et une puissance totale
limitée, puis entraîner un agent RL qui décide à chaque pas de temps comment répartir la
puissance disponible entre les véhicules branchés.

Chaîne complète visée : simulation → environnement Gymnasium → baselines → agent RL →
visualisation. Le code doit être propre, testé, et compréhensible par un recruteur
technique en 10 minutes.

Stack : Python, uv, gymnasium, stable-baselines3 (PPO), pytest, ruff.

Exigences non négociables :
- la simulation doit être testable indépendamment de la partie RL (aucun import
  Gymnasium/SB3 dans `simulation/`) ;
- des baselines simples (FCFS, répartition égale, Earliest Deadline First) doivent exister
  et être évaluées avant tout entraînement RL — sans elles l'agent ne prouve rien.

## Échelle de la station

Station moyenne : 10 à 20 bornes, puissance totale 100–150 kW. Chaque borne a une
puissance max individuelle fixe (ex. 22 kW) ; la somme des puissances allouées à tous les
VE branchés ne peut jamais dépasser le budget total de la station.

## Architecture — 4 couches indépendantes

1. **`simulation/`** — cœur physique pur, aucune dépendance à Gymnasium ou SB3.
   - Modélise la station (bornes, puissance max par borne, budget total station), les VE
     (arrivée, SoC initial, SoC cible, heure de départ), et la dynamique de charge sur un
     pas de temps donné.
   - Fonction pure `allocate_power(demandes, contraintes) -> puissances_réelles` qui
     projette des demandes de puissance sur les contraintes physiques (max par borne, max
     total station). Cette fonction est réutilisée telle quelle par l'environnement
     Gymnasium (post-traitement de l'action) et par les tests unitaires.
   - Testé en pur `pytest` : la somme des puissances allouées ne dépasse jamais le budget,
     une borne ne dépasse jamais son max, le SoC ne dépasse jamais 100 %.

2. **`env/`** — wrapper Gymnasium autour de la simulation. Traduit observation/action du
   monde RL vers les primitives de `simulation/` et inversement. Ne réimplémente aucune
   logique physique.

3. **`baselines/`** — FCFS, répartition égale, Earliest Deadline First. Politiques qui
   consomment la même interface observation → action que l'agent RL, pour une comparaison
   à armes égales sur les mêmes scénarios/seeds.

4. **`agent/` + `viz/`** — entraînement PPO (stable-baselines3), notebook matplotlib pour
   les courbes et comparaisons, dashboard Streamlit pour rejouer un épisode pas à pas avec
   la stratégie de son choix (FCFS / égal / EDF / PPO).

## Simulation — détails

- Pas de temps : 15 minutes. Épisode = 1 journée (96 pas).
- Arrivées VE : processus de Poisson dans le temps. SoC initial, SoC cible et durée de
  séjour tirés de distributions paramétriques (ex. normale tronquée, uniforme).
- Bornes : puissance max fixe par borne, puissance totale plafonnée au niveau station.
- Pas de prix de l'électricité, pas de courbe de charge Li-ion réaliste en v1 (puissance
  acceptée par un VE = constante jusqu'à SoC cible, hors contrainte de bornes/station).

## Environnement Gymnasium

- **Observation** (`Box`, taille fixe) : pour chaque borne — SoC actuel, SoC cible, temps
  restant avant départ, occupée ou non — plus contexte global : heure du jour, puissance
  disponible au niveau station.
- **Action** (`Box` continu [0,1] par borne) : mise à l'échelle puis projetée via
  `allocate_power` (normalisation proportionnelle si la demande dépasse le budget) pour
  respecter le max par borne et le budget total.
- **Reward** :
  `-Σ(déficit SoC au départ) - λ·variance(déficit entre VE) + bonus_petit(utilisation efficace de la puissance)`
  - Le terme d'équité (variance du déficit) est volontairement inclus : c'est l'axe où les
    baselines naïves (FCFS, EDF) échouent différemment, ce qui donne à l'agent RL un
    avantage à démontrer et rend la comparaison instructive.

## Baselines (obligatoires avant tout entraînement RL)

- **FCFS** : alloue au maximum les VE branchés dans l'ordre d'arrivée jusqu'à épuisement
  du budget.
- **Répartition égale** : divise le budget disponible également entre VE branchés (borné
  par leur max individuel).
- **EDF (Earliest Deadline First)** : priorité aux VE dont l'heure de départ est la plus
  proche.
- Chaque baseline tourne sur le même environnement, mêmes seeds/scénarios que l'agent RL,
  pour une comparaison directe sur : déficit SoC moyen, variance/équité entre VE, taux
  d'utilisation de la puissance disponible, reward cumulée.

## Agent RL

- PPO (stable-baselines3), choisi pour sa stabilité et sa simplicité de justification en
  entretien par rapport à SAC, sur l'espace d'action continu Box.
- Entraîné sur des épisodes générés par le même processus stochastique que celui utilisé
  pour évaluer les baselines ; mêmes seeds réservées pour l'évaluation finale comparative.

## Visualisation

- Notebook matplotlib : courbes de SoC par VE dans le temps, puissance allouée dans le
  temps, barplots comparant les 4 stratégies (FCFS / égal / EDF / PPO) sur les métriques
  clés.
- Dashboard Streamlit léger : sélection d'une stratégie, rejeu pas à pas d'un épisode.

## Tests et outillage

- `pytest` pour `simulation/` (indépendant de tout RL) et pour `env/` (conformité
  Gymnasium : `check_env`, cohérence observation/action/reward).
- `ruff` pour le linting.
- `uv` pour la gestion de dépendances et l'environnement.

## Hors périmètre (v1) — pistes d'amélioration

- Prix de l'électricité variable / arbitrage économique (heures pleines/creuses).
- V2G (recharge bidirectionnelle), dégradation batterie, contraintes réseau au-delà du
  budget total de la station.
- Rejeu de données réelles (dataset public) — les arrivées restent synthétiques en v1.
- Épisodes multi-jours / entraînement sur plusieurs journées enchaînées.
