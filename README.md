# When Better Local Models Do Not Yield Better Trajectories
### Contact Non-Smoothness, Exact Desaturation, and Event-Aware SQP in MuJoCo

[![Zenodo](https://img.shields.io/badge/Zenodo-Record_25705811-1682D4?logo=zenodo)](https://zenodo.org/records/25705811)
[![DOI](https://img.shields.io/badge/DOI-10.5281%2Fzenodo.25705811-blue)](https://doi.org/10.5281/zenodo.25705811)
[![Hugging Face Dataset](https://img.shields.io/badge/Hugging_Face-Dataset_%26_Tapes-FFD21E?logo=huggingface&logoColor=black)](https://huggingface.co/datasets/DenRakEiw/deft-sqp-mujoco)
[![Paper PDF](https://img.shields.io/badge/Paper-PDF_(v2)-red)](paper/main_preprint.pdf)
[![YouTube Showreel](https://img.shields.io/badge/YouTube-1080p_Showreel-FF0000?logo=youtube)](https://www.youtube.com/watch?v=QcB-DmFSXFo)
[![MuJoCo Upstream PR](https://img.shields.io/badge/MuJoCo_PR-%234240-orange?logo=github)](https://github.com/google-deepmind/mujoco/pull/4240)
[![License: Apache-2.0](https://img.shields.io/badge/Code_%26_Weights-Apache_2.0-green)](LICENSE)
[![License: CC BY 4.0](https://img.shields.io/badge/Paper_%26_Media-CC_BY_4.0-lightgrey)](https://creativecommons.org/licenses/by/4.0/)

**Author:** Dennis Peter Schöneberg ([`@DenRakEiw`](https://huggingface.co/DenRakEiw) · [ORCID `0009-0002-4087-539X`](https://orcid.org/0009-0002-4087-539X))  
**Zenodo Preprint:** [`zenodo.org/records/25705811`](https://zenodo.org/records/25705811) · **DOI:** [`10.5281/zenodo.25705811`](https://doi.org/10.5281/zenodo.25705811) · **Hugging Face Hub:** [`DenRakEiw/deft-sqp-mujoco`](https://huggingface.co/datasets/DenRakEiw/deft-sqp-mujoco) · **Paper (PDF):** [`paper/main_preprint.pdf`](paper/main_preprint.pdf) · **YouTube Showreel:** [**Watch in 1080p on YouTube**](https://www.youtube.com/watch?v=QcB-DmFSXFo)

[![Watch the 1080p Split-Screen Telemetry Showreel on YouTube](figures/youtube_preview.png)](https://www.youtube.com/watch?v=QcB-DmFSXFo)
*Click above to watch the 49-second 1080p split-screen slow-motion & live telemetry showcase on YouTube (Microduck Sprint & Roller, 29-DOF Unitree G1 Humanoid, 11-DOF Faive Hand P0, and 20-DOF Shadow Hand).*

---

## Overview

While trying to speed up recorded reinforcement-learning policy trajectories of a 14-joint biped for Pollen Robotics' public *Microduck Arena* in **MuJoCo 3.10.0**, we encountered two sharp numerical anomalies: moving a foot by **2 nm** across a contact boundary shifted the robot's finish position by a median of **15 mm**, and **11 %–39 %** of the policy's action values had a derivative of **identically zero**.

This repository traces both anomalies to their exact mechanisms inside MuJoCo 3.10.0, repairs the local trajectory model mathematically and numerically, and tests whether far more accurate event-aware derivatives actually yield better trajectories across **7 benchmarks on 4 robot morphologies** in **2,815 seed-paired optimiser runs** (`2,870` stored bit-exact trajectories):

1. **14-DOF Microduck biped** (Sprint 2 m, Roller Sprint 2 m, Hill Climb 1.5 m, Sock Heist 6 m; 30 evaluation seeds at 60 s CPU + 15 seeds at 15 min CPU),
2. **29-DOF Unitree G1 humanoid** (1.2 m standing sprint under `implicitfast` integration and joint-speed limits; 20 seeds at 60 s CPU),
3. **20-DOF Shadow Dexterous Hand E3M5** (in-hand 60 g sphere rotation; 20 seeds at 45 s CPU),
4. **11-DOF tendon-driven Faive Hand P0** (in-hand 60 g sphere rotation; 15 seeds at 45 s CPU).

### Four Quantified Sources of Non-Smoothness in MuJoCo 3.10.0

![Anatomy of non-smoothness on the 14-DOF biped](figures/fig1_anatomy.png)

1. **Contact-damping onset cliff (Kelvin–Voigt reference acceleration):** When a contact crosses activation (`d < d_inc`), MuJoCo's reference damping switches on discontinuously. The normal force jumps to a median of **37 N** at any step size `h`, while the resulting one-step velocity jump and trajectory shift scale as `O(h)` (**15 mm** median finish shift for a **2 nm** perturbation at `h = 5 ms`; **12 mm** on the Faive Hand).
2. **Implicit-integrator torque-limit velocity cliff:** Under `implicitfast`, actuator velocity damping is dropped from the implicit solve when force reaches `forcerange`, producing a **3.48 rad/s** single-step knee velocity jump on the Unitree G1 at `h = 5 ms` (`0.00 rad/s` under explicit Euler).
3. **Dead action values behind saturation and actuation delay:** **11 %–39 %** of trained PPO policy actions on the biped (and **32.6 %** of commands on the Faive Hand) have identically zero gradient because every servo update reading them from the delay ring is clipped.
4. **Multi-contact angle switching & faceted wheel sawtooth:** In MuJoCo's GJK/EPA + `mjc_PlaneConvex` pipeline, multi-contact activation is governed by a `1.6 mrad` feature-angle threshold rather than penetration depth (**0 misclassifications on 179,685 geom-pair evaluations**), and convex tyre meshes turn wheel spin dynamics into a per-facet sawtooth.

![Dependence of the contact-onset cliff on physics step size](figures/fig4_timestep.png)

---

## Exact Desaturation, Diagnostic SQP, and Main Negative Result

1. **Exact causal desaturation (`Proposition 1`, `src/desat.py`):** Projects every dead action coordinate onto the edge of its state- and voltage-dependent active window while keeping every stored IEEE 754 bit of the forward rollout identical (**0 fallbacks and `0.0` maximum state deviation** across all desaturated tapes on all four robots).
2. **Event-preserving finite differences (`src/solvers/tv_lqr.py`):** Keep perturbed evaluations inside the nominal step's event cell, reducing 24-step chained linearisation error on the 29-DOF Unitree G1 from **2.3 × 10⁴ %** (plain central differences) down to **0.11 %** (while remaining **140 %** on the jagged 20-DOF Shadow Hand).
3. **Yet better local models do not yield better trajectories (`DEFT-SQP` vs. same-solver control & tuned `CMA-ES`):**
   - All **7 core methods** (`CMA-ES`, `Spline CMA-ES`, `Pattern Search + Annealing`, `Spline Sampling`, `DEFT-SQP`, the plain-FD same-solver control `fd_ms` / `fd_ilqr_speed`, and `FD-iLQR`) were tuned symmetrically under a single 15-setting protocol on disjoint development seeds (`2,940` tuning runs) and compared with **Holm–Bonferroni correction** at both equal CPU time and equal executed physics steps.
   - **No advantage from event handling:** `DEFT-SQP` is significantly better than its same-solver plain-FD control (`ε = 10⁻⁶`, no desaturation, no event rows) on **0 of 7** benchmarks and significantly behind on **2** (Heist, which is sensitive to shared-server load, and Unitree G1 at `9.3 %` vs. `12.0 %`, `p_Holm = 7.0 × 10⁻⁴`, under separate hyperparameter selection), also at equal physics steps. Event-preserving differences omit jump contributions across boundaries by construction, whereas coarse central differences and rollout-based search step across them.
   - **Tuned derivative-free search leads:** Symmetric tuning raises `CMA-ES` from `0.421` (default) to `0.932` on the tuning criterion (`DEFT-SQP`: `0.751 -> 0.912`). At **1 minute** (`45 s` on hands), **Spline CMA-ES** is significantly ahead of `DEFT-SQP` on **5 of 7** benchmarks (`23.6 %` vs. `9.3 %` on Unitree G1; `+179°` vs. `+82°` on Faive Hand; `5.61 %` vs. `3.52 %` on Roller), **Spline Sampling** achieves the highest mean on the Shadow Hand (`+151°` vs. `+58°`), and **FD control + search** leads the 1-minute legged sprints (`6.04 %` Sprint, `1.09 %` Heist). At **15 minutes**, **windowed CMA-ES** on the raw action tape leads all **11 tested methods** on all four biped tasks (`8.56 %` Sprint, `6.85 %` Roller, `7.49 %` Hill, `1.48 %` Heist).

![Unitree G1 humanoid results and same-solver control](figures/fig3_unitree_g1.png)

![Shadow Hand and Faive Hand results and same-solver control](figures/fig5_dexterous_hands.png)

---

## Related Upstream Engine Contribution

While investigating the actuator force-limit discontinuity in MuJoCo 3.10.0, we noted that `mjd_transitionFD` (`src/engine/engine_derivative_fd.c`) checks finite-difference control perturbations only against `actuator_ctrlrange`, without intersecting effective stateless `actuator_forcerange` saturation bounds or honoring `mjDSBL_CLAMPCTRL`. When `forcerange` saturates strictly inside `ctrlrange`, this halves boundary finite-difference derivatives under `flg_centered=1` and produces spurious `O(1/eps)` spikes near `forcerange` for velocity-damped actuators under `implicit` / `implicitfast` and `discrete` integration. We submitted a C patch and unit tests upstream: [**`google-deepmind/mujoco#4240`**](https://github.com/google-deepmind/mujoco/pull/4240) *(open pull request)*.

---

## Repository Structure

```text
deft-sqp-mujoco/
├── baselines/                  # Apache-2.0 author-trained ONNX policies + PROVENANCE.md + SHA-256 lineage
├── src/
│   ├── arena_step.c            # Bit-exact C rollout & snapshot kernel for Microduck Arena
│   ├── env_wrap.py             # MuJoCo 3.10.0 wrapper & scoring-rule patch switches
│   ├── desat.py                # Exact causal delay-ring desaturation (Proposition 1)
│   ├── ccd_exact.py            # Standalone reimplementation of MuJoCo 3.10.0 multi-contact angle rules
│   ├── g1_env.py / g1_solvers.py          # 29-DOF Unitree G1 environment & solvers (incl. fd_ilqr_speed)
│   ├── shadow_env.py / shadow_solvers.py  # 20-DOF Shadow Hand & 11-DOF Faive Hand environments & solvers (incl. fd_ms)
│   └── solvers/                # DEFT-SQP (ms_sqp.py), spline_ps.py (Spline Sampling & Spline CMA-ES), raw_search.py, fd_ilqr.py, event_lp.py, tv_lqr.py
├── scripts/                    # Experiment runners, symmetric 7-method tuner, equal-work/load audits, figure plotters & macro exporter
├── tests/                      # 58 unit & bit-exactness tests (core, desat, CCD, chain error, symmetric tuning, G1, hands)
├── data/                       # All CSV summary/run tables + 2,870 bit-exact saved action tapes (data/raw/) + SHA-256 manifest
├── figures/                    # Vector PDFs + PNG previews of all paper figures
├── paper/                      # TMLR LaTeX source, 9,642 generated macros, 31 verified BibTeX entries & preprint PDF
└── showreel/                   # 1080p60 split-screen telemetry showcase MP4s
```

---

## Reproducibility & Verification

Every empirical number printed in [`paper/main_preprint.pdf`](paper/main_preprint.pdf) is exported programmatically from `data/*.csv` into `paper/generated_numbers.tex` (`9,642` macros; zero hand-typed empirical measurements in `paper/main.tex`).

### Requirements
- Linux / WSL2 (x86_64) with Python 3.12 and `gcc`
- `mujoco==3.10.0`, `numpy`, `scipy`, `onnxruntime`, `matplotlib`
- Robot model packages (loaded at runtime, not copied here; see [`baselines/PROVENANCE.md`](baselines/PROVENANCE.md)):
  - `microduck-arena==0.7.0` (Pollen Robotics) for the 14-DOF biped tasks
  - `mjlab==1.3.0` for the 29-DOF Unitree G1 (`g1_29dof_rev_1_0`)
  - [`google-deepmind/mujoco_menagerie`](https://github.com/google-deepmind/mujoco_menagerie) (`shadow_hand`) and [`srl-ethz/faive_gym_oss`](https://github.com/srl-ethz/faive_gym_oss) (`faive_hand_p0`) for the dexterous hand tasks

### Quick Integrity & Replay Checks
```bash
# 1. Verify that paper/generated_numbers.tex matches data/*.csv (9,642 macros)
python scripts/export_latex_macros.py --check

# 2. Verify all 31 bibliography entries against Crossref / arXiv (caches responses in paper/bib_evidence/ for --offline)
python scripts/verify_bib.py

# 3. Run full 58-test suite (bit-exact C kernel vs Python runner, causal desaturation 0.0-bit invariance, CCD rules, symmetric tuning, G1, hands)
pytest tests/

# 4. Replay all 2,870 saved action tapes in data/raw/ and verify bit-exact outcomes
python scripts/verify_tapes.py
python scripts/verify_robots.py
python scripts/make_manifest.py && python scripts/make_manifest.py check
```

---

## Citation

```bibtex
@article{schoeneberg2026contact,
  author  = {Sch{\"o}neberg, Dennis Peter},
  title   = {When Better Local Models Do Not Yield Better Trajectories: Contact Non-Smoothness, Exact Desaturation, and Event-Aware {SQP} in {MuJoCo}},
  year    = {2026},
  doi     = {10.5281/zenodo.25705811},
  url     = {https://zenodo.org/records/25705811},
  note    = {Preprint (v2) archived on CERN Zenodo. Code, data, action tapes and videos: https://github.com/DenRakEiw/deft-sqp-mujoco}
}
```

---

## License

- **Code (`src/`, `scripts/`, `tests/`), Data (`data/`), and Author-Trained Policy Weights (`baselines/*.onnx`):** [Apache License 2.0](LICENSE)
- **Paper (`paper/`), Figures (`figures/`), and Videos (`showreel/`):** [CC-BY-4.0](https://creativecommons.org/licenses/by/4.0/)
- See [`LICENSE`](LICENSE) and [`baselines/PROVENANCE.md`](baselines/PROVENANCE.md) for complete SHA-256 lineage and third-party asset attributions.
