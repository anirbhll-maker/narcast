# NarCast : prévoir les feux de forêt du lendemain en Algérie

[![tests](https://github.com/anirbhll-maker/narcast/actions/workflows/tests.yml/badge.svg)](https://github.com/anirbhll-maker/narcast/actions/workflows/tests.yml)

**[Voir la démo interactive](https://anirbhll-maker.github.io/narcast/)** : le risque prévu pour aujourd'hui et demain, et les prévisions passées, de 2019 à 2025, face aux feux vus par satellite.

![Carte du risque prévu](docs/apercu.png)

Le 10 août 2021, pendant les grands feux de Kabylie, 31 cellules de 25 km brûlaient le même jour dans le nord du pays. Si les moyens ne peuvent couvrir qu'une petite partie du territoire, où faut-il les placer ce soir ?

NarCast répond avec une probabilité de feu pour le lendemain, sur 328 cellules du nord de l'Algérie, à partir de données publiques et sans clé d'API.

## Résultats

Années de test : 2022 à 2025, 606 feux significatifs, soit 0,26 % des cellules-jours. Chaque année est prévue par des modèles entraînés sur les années précédentes seulement.

| Modèle | AP | Intervalle à 95 % | Feux couverts à 5 % | AP, départs nouveaux | Départs nouveaux couverts à 5 % |
|---|---|---|---|---|---|
| Climatologie (passé du lieu) | 0,021 | 0,013 à 0,034 | 39 % | 0,014 | 34 % |
| Indice FWI brut | 0,003 | 0,002 à 0,004 | 2 % | 0,002 | 2 % |
| FWI + historique local | 0,024 | 0,014 à 0,041 | 34 % | 0,015 | 28 % |
| Régression logistique | 0,101 | 0,057 à 0,147 | 49 % | 0,022 | 28 % |
| LightGBM | 0,156 | 0,093 à 0,214 | 51 % | 0,036 | 29 % |
| ConvGRU | 0,161 | 0,095 à 0,223 | 53 % | 0,043 | 34 % |
| **NarCast (mélange calibré)** | **0,165** | 0,098 à 0,227 | **53 %** | 0,044 | 33 % |

- **AP** : précision moyenne. Une prévision au hasard obtiendrait 0,0026.
- **Feux couverts à 5 %** : part des feux situés dans les 16 cellules les plus à risque du jour.
- **Départs nouveaux** : cellules sans aucun pixel de feu la veille (65 % des feux).

![Comparaison des modèles](reports/comparaison.png)

### Ce que ces chiffres disent vraiment

- **Le gain sur une régression logistique est réel.** L'écart d'AP est de +0,03 à +0,09 (intervalle à 95 %, bootstrap apparié par semaine).
- **Le mélange n'apporte rien de démontré face au ConvGRU seul.** L'intervalle de l'écart contient zéro.
- **Les départs nouveaux restent difficiles.** Les alertes y sont plus précises (AP 3,1 fois celle de la climatologie), mais à 5 % du territoire on n'en couvre pas plus que la climatologie. La plupart des départs sont d'origine humaine.
- **Le FWI brut est trompeur à cette échelle.** Il culmine dans la steppe, sèche mais presque sans combustible. D'où la ligne « FWI + historique local », une référence plus juste.

![Courbes de couverture et de calibration](reports/courbes.png)

### Quelles données comptent ?

LightGBM réentraîné sans un groupe de variables (AP de référence : 0,156) :

| Variante | AP |
|---|---|
| Sans les feux récents | 0,061 |
| Sans météo ni indices FWI | 0,127 |
| Sans terrain ni végétation | 0,145 |
| Sans le passé du lieu | 0,152 |
| Sans les indices FWI | 0,154 |
| Avec la météo du lendemain connue parfaitement | 0,189 |

La dernière ligne n'est pas une prévision utilisable. Elle donne une limite haute de ce qu'apporterait une bonne prévision météo : c'est la première piste d'amélioration.

## Méthode

```mermaid
flowchart LR
  A[VIIRS<br>feux par satellite] --> D
  B[MERRA-2<br>météo] --> C[Indice FWI] --> D
  B --> D
  E[WorldCover et Copernicus<br>végétation, relief] --> D
  D[Cube jour x lat x lon<br>45 variables] --> F[LightGBM]
  D --> G[ConvGRU]
  F --> H[Mélange et calibration<br>réglés sur 2019-2021]
  G --> H
  H --> I[Test 2022-2025]
```

**Cible.** Au moins 3 pixels VIIRS de 375 m dans la cellule le lendemain. Les sources de chaleur fixes, comme les torchères et les usines, sont retirées.

**Indice FWI.** Le système canadien est recodé à partir des équations de Van Wagner (1987) et vérifié sur la première journée de la série de test publiée par Van Wagner et Pickett (1985).

**LightGBM.** De petits arbres (7 feuilles), très régularisés, sur 45 variables : météo, sécheresse cumulée, anomalies, feux récents dans la cellule et autour, végétation, relief.

**ConvGRU.** Un réseau récurrent dont les états sont des cartes. Il lit 5 jours de cartes et apprend comment le risque se déplace entre cellules voisines. Écrit en PyTorch, entraîné sur processeur.

**Contre les fuites de données :**
- une ligne datée du jour *t* ne contient que ce qui est connu le soir de *t* ;
- les moyennes historiques n'utilisent que les années strictement antérieures ;
- les réglages, le mélange et la calibration sont choisis sur 2019-2021 ;
- des [tests](tests/test_pipeline.py) vérifient ces deux premières règles, l'ordre temporel des entraînements et le calcul des intervalles.

## Prévision du jour

`python -m narcast.live` télécharge les feux et la météo récents, puis calcule le risque d'aujourd'hui et de demain (`docs/live.js`).

- **Modèle.** Un LightGBM entraîné sur toute l'année, car l'étude principale ne couvre que mai à octobre. Test 2022-2025 : 68 % des feux couverts à 5 % de novembre à avril (144 feux, AP 0,185), 51 % de mai à octobre (606 feux, AP 0,151).
- **Feux.** Satellite NOAA-20, qui porte le même capteur que Suomi-NPP, dont le flux en direct est vide.
- **Météo.** NASA POWER a quelques jours de retard. Les derniers jours viennent d'Open-Meteo, corrigé de son écart moyen avec POWER.
- **À savoir.** Les scores ci-dessus sont mesurés sur des données d'archive. La qualité avec les sources en direct n'a pas encore été mesurée.

## Reproduire

Python 3.12, environ 8 Go de mémoire. L'entraînement complet a pris 41 minutes sur un portable (i5-12450H, sans carte graphique).

```bash
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
pip install -e .

python -m narcast.download     # données brutes
python -m narcast.dataset      # cube de variables
python -m narcast.train        # prévisions année par année
python -m narcast.evaluate     # reports/results.json
python -m narcast.figures      # graphiques
python -m narcast.export_web   # données de la démo
python -m narcast.live prepare # modèle annuel pour la prévision du jour
python -m narcast.live         # prévision d'aujourd'hui et de demain
pytest
```

`python -m narcast.tune gbm` (ou `convgru`) refait le choix des réglages.

## Limites

- **Pas un outil opérationnel.** C'est un projet d'étude, évalué sur le passé : ne pas l'utiliser pour une décision de sécurité.
- La météo a une résolution d'environ 50 km. Le relief fin et les vents locaux échappent au modèle.
- Le satellite passe quelques fois par jour et peut manquer un feu bref ou caché par les nuages.
- Le satellite a connu des pannes, dont deux semaines à l'été 2022. Ces 37 jours, repérés car même les torchères y sont invisibles, sont exclus de l'évaluation, mais ceux des années d'entraînement restent comptés comme sans feu.
- Certains feux détectés sont des brûlages agricoles.
- Aucune donnée sur l'état de la végétation au jour le jour (NDVI).
- Les années de test ont compté moins de feux que les précédentes : les intervalles sont larges.

## Données

[NASA FIRMS](https://firms.modaps.eosdis.nasa.gov/) (VIIRS S-NPP), [NASA POWER](https://power.larc.nasa.gov/) (MERRA-2), [ESA WorldCover 2021](https://esa-worldcover.org/), [Copernicus DEM](https://dataspace.copernicus.eu/), [Open-Meteo](https://open-meteo.com/), [geoBoundaries](https://www.geoboundaries.org/).

Projet réalisé par Anir avec l'aide de Claude Code. Code sous licence MIT.
