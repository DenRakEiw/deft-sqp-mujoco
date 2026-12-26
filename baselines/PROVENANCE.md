# Herkunft der vier Baseline-Netze

Alle vier Netze stammen aus eigenen Trainingsläufen auf diesem Rechner. Es sind keine Netze, `.npz`-Bänder oder Ghost-Daten anderer Teilnehmer enthalten.
Die Checkpoint-Ketten hat `scripts/trace_lineage.py` aus den Lauf-Ordnern gelesen (nur lesend) und mit vollen SHA256-Summen in `lineage.json` abgelegt.

| Aufgabe | Datei | SHA256 (ONNX) | Quelle (nur gelesen) | Verfahren |
|---|---|---|---|---|
| Sprint 2 m | `sprint-2m.onnx` | `8e0ecc1829769b28af2b38f382378ec39ed4597b23d02fe0b3fe1294524ba89d` | `microduck-challenges/publish-eval-ns1-2175/policy.onnx` | PPO |
| Roller Sprint 2 m | `roller-sprint-2m.onnx` | `e4b42ff36348d051f9c9dc3dd0d5912fb63aebceedb0eccd5af436801c42525c` | `microduck-challenges/logs/genroll1-r2/official_1.116_gen276.onnx` | **PPO, danach Evolutionsstrategie (ES)** |
| Hill Climb 1.5 m | `hill-climb-1m5.onnx` | `8e0b7d5b2953988350775f327312f59113e05195f1d1f22cb7957ca1425f8d9a` | `microduck-challenges/publish-eval-hrace1-2800/policy.onnx` | PPO |
| Sock Heist 6 m | `sock-heist-6m.onnx` | `73097c6a04dd4d12a075ea8e12735581abb51fcf422b2ab244dfc24e027859ba` | `mdc-070/publish-eval-hr2b-brake-1550/policy.onnx` | PPO |

## Ketten bis zum ersten, zufällig initialisierten Netz (`resume: false`)

- **Sprint:** `ns1:2175` ← `exodus1-c:1800` ← `exodus1:1475` ← `genesis11:900`
- **Hill:** `hrace1:2800` ← `fade-hill3:2750` ← `deepthought:2150` ← `heartofgold:2150` ← `c3po:1899` ← `maul:1400`
- **Heist:** `hr2b-brake:1550` ← `hr2-ns1:1200` ← Warmstart mit `ns1:2175` (dann wie Sprint)
- **Roller:** `genroll1-r2` ← `genroll1-r1` (ES, gewertet auf den Seeds 1..5) ← `genesis-duck_0916.onnx` (SHA256 `d3f5d2ac429fe1a058897a86876e1bf1e692968a9b8124b62c02e60f9ae3ba2f`, ES) ← PPO-Netz `exodus1-c` (dann wie Sprint)

Die ES-Schritte der Roller-Kette sind durch Logs und Dateien belegt, nicht durch `provenance.json`. Im Paper muss diese Baseline „PPO + ES“ heißen.
Bei den Sprint-Läufen steht `dirty: true` im Protokoll: Der Trainings-Quelltext hatte dort nicht eingecheckte Änderungen; der Diff liegt jeweils im Ordner `git/` des Laufs.

## Nicht verwendet

- Die schnellere eigene Roller-Linie `hop-ease2` / `gladstone`: Sie beginnt mit einem Referenz-Checkpoint von Pollen Robotics, für den keine Lizenz angegeben ist.
- Spätere ES-Stände der Roller-Linie: schneller auf den Seeds 1..5, auf den Entwicklungs-Seeds aber nur 7 bis 20 von 30 Zielankünften (Überanpassung).
- `racetape_2412/` und alle Bänder oder Netze anderer Teilnehmer.

## Auswahl

Checkpoint und Tempo-Befehl wurden nur auf den Entwicklungs-Seeds 201..230 gewählt (`data/baseline_selection_*.csv`). Die Eval-Seeds 101..130 kamen dabei nicht vor.

## Lizenz

- **Eigene Gewichte: Apache-2.0** (SPDX `Apache-2.0`, https://www.apache.org/licenses/LICENSE-2.0), festgelegt am 25.12.2026. Das gilt nur für diese fünf Dateien: `sprint-2m.onnx`, `roller-sprint-2m.onnx`, `hill-climb-1m5.onnx`, `sock-heist-6m.onnx`, `g1_sprint_ppo.onnx`.
- Nicht davon erfasst: Quelltext, Daten, Figuren und Video dieses Ordners sowie alles von Dritten (Arena-Paket, `microduck-challenges`, Robotermodelle).
- Trainings-Bibliothek `microduck_rl`: Apache-2.0. Für `microduck-challenges` und das Arena-Paket ist keine Lizenz angegeben. Deshalb liegt hier kein Quelltext und kein Robotermodell daraus, die Skripte laden das installierte Arena-Paket 0.7.0.
- Das Heist-Netz ist bisher nicht veröffentlicht.

# Unitree G1 (Phase 1b)

Startregler (Hauptergebnis): `g1_sprint_ppo.onnx`, von uns am 25.12.2026 trainiert mit `scripts/train_g1_ppo.py` (mjlab 1.3.0, Aufgabe `Mjlab-Velocity-Flat-Unitree-G1`, von null, Seed 1, 900 Iterationen, 4096 Umgebungen, RTX 5090, 22 min). SHA256 `2de8db2d07031cf84aee5471558de0154f6c5101e7665a1c3d924babe35b739c`. Keine fremden Gewichte oder Bewegungsdaten. Lizenz der eigenen Gewichte: Apache-2.0 (siehe Abschnitt „Lizenz“). Das Zieltempo 4,0 m/s wurde nur auf den Entwicklungs-Seeds 201..220 gewählt (`data/g1_policy.json`); es liegt über dem trainierten Bereich 1..3 m/s.

Verworfen: ein erster Trainingsversuch (Netz blieb stehen) und ein handgeschriebener Schrittgenerator (`src/g1_controller.py`, Entwicklungs-Seeds 201..220), der die Knie mit bis zu 35 rad/s dreht, erlaubt sind 20.

Modell und Konstanten werden zur Laufzeit aus dem installierten Paket `mjlab` 1.3.0 gelesen (Lizenz laut Paketangabe: Apache-2.0). Hier liegt keine Kopie.

| Datei (unter `mjlab/asset_zoo/robots/unitree_g1/`) | SHA256 |
|---|---|
| `xmls/g1.xml` (`g1_29dof_rev_1_0`) | `8c3eedf5c2052915715ba793f274cf8e08b914a869234c01ab3a510f25cd1ca3` |
| `g1_constants.py` | `856492f9cd74b32e76fedafc583e284d14542eacd20261adcebe5c5c2345a258` |

Im Paket liegt neben dem Modell keine eigene Lizenzdatei von Unitree. Die Herkunft der Meshes ist am 25.12.2026 geklärt: Alle 35 STL-Dateien sind bitgleich (Git-Blob-Summen) mit `unitree_g1/assets/` in google-deepmind/mujoco_menagerie, Commit `0b8773ab17a2472e819ac366cd9f73d4df352435`. Lizenz dort: **BSD-3-Clause**, Copyright (c) 2016-2023 HangZhou YuShu TECHNOLOGY CO.,LTD. ("Unitree Robotics"). Bei Weitergabe der Meshes muss dieser Hinweis dabei sein; Bilder im Showreel stammen aus diesen Meshes.

Abweichungen vom Prompt, maßgeblich sind die Dateien: Gesamtmasse 33,3 kg (nicht ~35 kg); Knöchel sowie Taille Roll/Pitch ±50 Nm (nicht ±25), Handgelenk Pitch/Yaw ±5 Nm.

Zusätzlich gemessen: DeepMind-MuJoCo-Humanoid, `mujoco_warp/test_data/humanoid/humanoid.xml` (mujoco_warp 3.8.1, Copyright 2021 DeepMind, Apache-2.0 laut Dateikopf), SHA256 `0a85cb5b1d86bbae5fab9ed8a5a5657c697600674f421293a15aea6754928adf`. Zur Laufzeit gelesen, keine Kopie hier.

## Shadow Hand E3M5 (Phase 1c)
- Modell: `mujoco_menagerie/shadow_hand/right_hand.xml` (google-deepmind/mujoco_menagerie, Commit `0b8773ab17a2472e819ac366cd9f73d4df352435`), lokal unter `H:\earth\microduck\hand_pilot\`. Zur Laufzeit gelesen, unverändert, keine Kopie hier.
- Lizenz: Apache-2.0 (`shadow_hand/LICENSE`, SHA256 `7d4f9b9420e327a24b9c948fcf7001967ce490a96bc4c88067c3d6f3e3d13371`). `right_hand.xml` SHA256 `9e6dd847cd1d7f2c86bc89e92e3bb0e8203940046c985c37d1e348b89d46b742`.
- Eigene Ergänzung in `src/shadow_env.py`: freie Kugel (Radius 26 mm, 60 g, condim 6, solref 0.005 1), Zeitschritt 2 ms.
- Startregler: eigener offener Fingergang (`src/shadow_controller.py`), kein Netz, keine fremden Daten; 16 Zahlen, abgestimmt nur auf den Entwicklungs-Seeds 201..204 (`data/shadow_gait.json`).
- Verworfen (Vorgabe): `mimic_p050_hand` (CC BY-NC 4.0, unphysikalische Parameter), `wonik_allegro` (kein `forcerange`).

## Faive Hand P0 (Phase 1c, zweite Hand)
- Modell: `faive_gym_oss/assets/faive_hand_p0/` (https://github.com/srl-ethz/faive_gym_oss, Commit `e46ae11fe3f52619ba52284adf8a34e92ed73a14`), Soft Robotics Lab, ETH Zürich. Lokal unter `H:\earth\microduck\hand_pilot\`, Quelldateien unverändert, keine Kopie hier.
- Lizenz: Apache-2.0 (Dateiköpfe und `LICENSE`, SHA256 `dd6b944c7d2b0ca7f357015f81525a8fd72914709ef6e8c01bbb5c7e78c5469b`). SHA256: `faive_hand.xml` `4a8727a7fb893376d4a005dec957744bf9c1d07f129887866d546c4ae5a98d2d`, `faive_metadata.xml` `9a6b4deae1381a7be35cb3d95f1e8bb98e009e920452e692b10d2e46c69a8045`, `faive_structure.xml` `1bfc44d29ca08d085bf597ff71b5c1ccd7a3dd50b7b4f88288ff85391a3947a9`.
- Änderung nur im Speicher (`src/faive_env.py`): `<option collision="all"/>` entfernt (in MuJoCo 3 ungültig), Hand mit der Handfläche nach oben gedreht, dieselbe Kugel wie bei der Shadow Hand ergänzt.
- Kontaktgrenze: Die Handgeome haben `margin=0.0005`. Alle Abstände sind deshalb `dist - includemargin`.
- Startregler: eigener offener Fingergang (`src/faive_controller.py`), abgestimmt nur auf den Entwicklungs-Seeds 201..204 (`data/faive_gait.json`).
- Zitat (README des Repositorys und arXiv geprüft am 25.12.2026): Y. Toshimitsu, B. Forrai, B. G. Cangan, U. Steger, M. Knecht, S. Weirich, R. K. Katzschmann, "Getting the Ball Rolling: Learning a Dexterous Policy for a Biomimetic Tendon-Driven Hand with Rolling Contact Joints", Humanoids 2023, doi:10.1109/Humanoids57100.2023.10375231, arXiv:2308.02453. (Der Auftrag nannte "Toshihiko et al."; richtig ist Toshimitsu et al.)
