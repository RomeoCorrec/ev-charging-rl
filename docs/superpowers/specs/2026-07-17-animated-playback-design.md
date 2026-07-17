# Design — Simulation visuelle animée (type jeu vidéo) de la station de recharge

Date : 2026-07-17
Statut : Approuvé par l'utilisateur, en attente du plan d'implémentation détaillé.

## Contexte et objectif

Le dashboard Streamlit existant (`viz/dashboard.py`) affiche des métriques JSON et une
courbe matplotlib de SoC par véhicule. L'utilisateur souhaite un rendu plus visuel et
vivant : une animation façon jeu vidéo montrant les bornes de la station, avec les
véhicules qui arrivent, se chargent (visible via une couleur/barre de SoC), puis
repartent, pour un pas de temps de 15 minutes sur un épisode de 96 pas (1 journée).

Cette fonctionnalité vient **en complément** du dashboard existant, pas en remplacement.

## Architecture

1. **`src/ev_charging/viz/playback.py`** (nouveau) — couche de préparation de données pure
   Python, testée en pytest, indépendante de tout rendu.
   - `build_playback_data(env: ChargingEnv, policy_fn, seed: int) -> list[dict]` : simule
     l'épisode complet (comme `run_episode`, en réutilisant `env.reset()`/`env.step()`),
     mais produit pour **chaque pas de temps** l'état complet des `n_charge_points` bornes
     (y compris les bornes vides — contrairement à la trace de `run_episode`, qui ignore
     les bornes inoccupées), plus le contexte global.
   - Format d'une entrée (un pas de temps) :
     ```json
     {
       "step": 0,
       "hour_fraction": 0.0,
       "total_power_kw": 42.5,
       "budget_kw": 100.0,
       "charge_points": [
         {"vehicle_id": 3, "soc": 0.42, "soc_target": 0.8, "power_kw": 22.0},
         {"vehicle_id": null, "soc": null, "soc_target": null, "power_kw": 0.0}
       ]
     }
     ```
   - `vehicle_id`, `soc`, `soc_target` sont `null`/`None` quand la borne est inoccupée à ce
     pas ; `power_kw` est `0.0` dans ce cas.

2. **Template HTML/CSS/JS autonome** (nouveau fichier, ex.
   `src/ev_charging/viz/static/playback.html`) — pas de dépendance JS externe (tout
   inline), reçoit les données de l'épisode sérialisées en JSON, injectées au moment du
   rendu. Le JS ne fait aucune logique de simulation : il interpole seulement
   visuellement entre deux pas consécutifs pour lisser l'animation, et gère play/pause,
   vitesse (x1/x2/x4), et une barre de progression cliquable.

3. **`src/ev_charging/viz/dashboard.py`** (modifié) — ajoute `st.tabs(["Vue métriques",
   "Vue animée"])`. Le premier onglet garde le comportement actuel (JSON des métriques +
   courbe SoC matplotlib). Le second onglet appelle `build_playback_data`, sérialise le
   résultat en JSON, l'injecte dans le template HTML, et l'affiche via
   `st.components.v1.html(...)`.

## Rendu visuel

- Grille de `n_charge_points` (15) cases représentant les bornes.
- Case vide : grise, pointillée.
- Case occupée : rectangle coloré selon le SoC du véhicule (gradient rouge → vert, rouge
  = SoC bas, vert = proche de la cible), avec le pourcentage affiché en texte (ex.
  "SoC: 62%").
- Bandeau global en haut : puissance totale utilisée / budget (ex. "72 kW / 100 kW") et
  heure simulée (dérivée de `hour_fraction`).
- Une voiture apparaît dans une case à son arrivée (transition `vehicle_id: null → id`)
  et disparaît à son départ (transition `id → null`), sans logique de simulation côté
  JS — uniquement une lecture séquentielle des états déjà calculés.

## Contrôles de lecture

- Play / Pause.
- Sélecteur de vitesse : x1, x2, x4 (contrôle l'intervalle entre deux pas affichés).
- Barre de progression cliquable pour sauter à un pas donné.
- Tout est géré côté client en JS, sans aller-retour serveur pendant la lecture — les 96
  pas de l'épisode sont déjà entièrement chargés dans le navigateur au moment de l'ouverture
  de l'onglet.

## Tests

- `viz/playback.py` est testé en pytest pur (même approche que `viz/metrics.py`) :
  - la sortie contient exactement `episode_steps` (96) entrées ;
  - chaque entrée contient exactement `n_charge_points` (15) éléments dans
    `charge_points` ;
  - les types sont cohérents (`vehicle_id`/`soc`/`soc_target` sont `None` ensemble quand la
    borne est vide, jamais partiellement) ;
  - un véhicule apparaît et disparaît aux pas cohérents avec son `arrival_step` et
    `departure_step` (test construit avec un scénario à arrivées contrôlées, comme les
    tests existants de `simulation/test_simulator.py`).
- Le template HTML/CSS/JS n'est pas testé automatiquement (comme le reste du rendu
  Streamlit existant) — vérification manuelle en navigateur : ouvrir le dashboard,
  sélectionner une stratégie, ouvrir l'onglet "Vue animée", vérifier play/pause, les
  changements de vitesse, et qu'une voiture apparaît/se charge/disparaît visuellement de
  façon cohérente avec ses métriques.

## Hors périmètre

- Pas de logique de simulation dupliquée côté JS — le JS ne fait qu'afficher des données
  déjà calculées par `build_playback_data`.
- Pas de rendu 3D, de sprites de voiture dessinés (formes/icônes complexes) — rectangles
  colorés simples pour rester dans le budget de temps du projet.
- Le premier onglet ("Vue métriques") n'est pas modifié.
