# Do Contact Cliffs Break Local Trajectory Optimisation?
### Non-Smoothness Anatomy, Exact Desaturation, and Event-Feasible SQP in MuJoCo

[![Zenodo](https://img.shields.io/badge/Zenodo-Record_25649405-1682D4?logo=zenodo)](https://zenodo.org/records/25649405)
[![DOI](https://img.shields.io/badge/DOI-10.6084%2Fm9.figshare.35495011-blue)](https://doi.org/10.6084/m9.figshare.35495011)
[![Paper PDF](https://img.shields.io/badge/Paper-PDF-red)](paper/main_preprint.pdf)
[![YouTube Showreel](https://img.shields.io/badge/YouTube-1080p_Showreel-FF0000?logo=youtube)](https://www.youtube.com/watch?v=QcB-DmFSXFo)
[![License: Apache-2.0](https://img.shields.io/badge/Code_%26_Weights-Apache_2.0-green)](LICENSE)
[![License: CC BY 4.0](https://img.shields.io/badge/Paper_%26_Media-CC_BY_4.0-lightgrey)](https://creativecommons.org/licenses/by/4.0/)

**Author:** Dennis Peter Schöneberg ([`@DenRakEiw`](https://huggingface.co/DenRakEiw))  
**Zenodo Preprint:** [`zenodo.org/records/25649405`](https://zenodo.org/records/25649405) · **DOI:** [`10.6084/m9.figshare.35495011`](https://doi.org/10.6084/m9.figshare.35495011) · **Paper (PDF):** [`paper/main_preprint.pdf`](paper/main_preprint.pdf) · **YouTube Showreel:** [**Watch in 1080p on YouTube**](https://www.youtube.com/watch?v=QcB-DmFSXFo) · **MP4 File:** [`showreel/deft_sqp_showcase.mp4`](showreel/deft_sqp_showcase.mp4)

[![Watch the 1080p Split-Screen Telemetry Showreel on YouTube](figures/youtube_preview.png)](https://www.youtube.com/watch?v=QcB-DmFSXFo)
*Click above to watch the 49-second 1080p split-screen slow-motion & live telemetry showcase on YouTube (Microduck Sprint & Roller, 29-DOF Unitree G1 Humanoid, 11-DOF Faive Hand P0, and 20-DOF Shadow Hand).*

---

## Overview

Do the discrete contact and saturation events of a soft-contact physics engine defeat local derivative-based trajectory optimisation?

We investigate this question empirically and mathematically in **MuJoCo 3.10.0** across **four robot morphologies**:
1. **14-DOF Microduck biped** (Sprint 2 m, Roller Sprint 2 m, Hill Climb 1.5 m, Sock Heist 6 m; 30 paired evaluation seeds per task),
2. **29-DOF Unitree G1 humanoid** (1.2 m standing sprint under `implicitfast` integration and joint-speed limits; 20 seeds),
3. **20-DOF Shadow Dexterous Hand E3M5** (in-hand 60 g sphere rotation; 20 seeds),
4. **11-DOF tendon-driven Faive Hand P0** (in-hand 60 g sphere rotation; 15 seeds).

### Four Measured Sources of Non-Smoothness in MuJoCo 3.10.0

![Anatomy of non-smoothness on the 14-DOF biped](figures/fig1_anatomy.png)

1. **Contact-damping onset cliff (Kelvin–Voigt reference acceleration):** When a contact crosses activation (`d < d_inc`), MuJoCo's reference damping switches on discontinuously. The normal force jumps to a median of **37 N** independently of the physics time step `h`, while the resulting one-step velocity jump and trajectory shift scale as `O(h)` (**15 mm** median finish shift for a **2 nm** perturbation at `h = 5 ms`; **12 mm** on the Faive Hand).
2. **Implicit-integrator torque-limit velocity cliff:** Under `implicitfast`, actuator velocity damping is dropped from the implicit solve when force reaches `forcerange`, producing a **3.48 rad/s** single-step knee velocity jump on the Unitree G1 at `h = 5 ms` (`0.00 rad/s` under explicit Euler).
3. **Dead action values behind saturation and actuation delay:** **11 %–39 %** of trained PPO policy actions on the biped (and **32.6 %** of commands on the Faive Hand) have identically zero gradient because every servo update reading them from the delay ring is clipped.
4. **Multi-contact angle switching & faceted wheel sawtooth:** In MuJoCo's GJK/EPA + `mjc_PlaneConvex` pipeline, multi-contact activation is governed by a `1.6 mrad` feature-angle threshold rather than penetration depth (**0 misclassifications on 179,685 geom-pair evaluations**), and convex tyre meshes turn wheel spin dynamics into a per-facet sawtooth.

![Dependence of the contact-onset cliff on physics step size](figures/fig4_timestep.png)

---

## Diagnostic Method & Central Negative Result

We prove (**Proposition 1**) that a **causal desaturation projection** (`src/desat.py`) moves all dead action values to the boundary of the linear actuation window while leaving every stored floating-point bit of the forward rollout unchanged (**0 fallbacks, `0.0` state difference across all benchmark runs**). On top of this projection, we construct **`DEFT-SQP`** (`ms_sqp` in code), a one-step multiple-shooting SQP solver with event-preserving finite differences and quadratic event hinges.

**Key empirical takeaway — local models break, but short-horizon multiple shooting largely absorbs the damage:**
- Event-preserving differences reduce 24-step chained linearisation error on the 29-DOF Unitree G1 from **23,000 %** (plain central differences) to **0.11 %**.
- Yet when plain central differences are placed inside the **exact same multiple-shooting subproblem, parameter grid, and true-simulator line search** (`fd_ilqr_speed` on G1, `fd_ms` on both hands), the plain-FD control already recovers **83 %** of `DEFT-SQP`'s lead over standard `FD-iLQR` on the Unitree G1 (`12.9 %` vs `13.6 %` gain; paired difference `7.5 [-7.5, 22.9] ms`, inconclusive) and matches or nominally exceeds it on the Faive Hand (`+127°` vs `+112°`).
- Only on the **20-DOF Shadow Hand** does the event machinery retain a narrow, uncorrected advantage over the same-solver control (`+88°` vs `+72°`; paired difference `-16 [-31, -2]°`).
- Where contact events are dense (faceted roller wheels) or when the CPU budget increases from **1 minute to 15 minutes**, derivative-free pattern search catches up with or overtakes the derivative-based solvers.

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
│   ├── env_wrap.py             # MuJoCo 3.10.0 wrapper & Table 4 rule-patch switches
│   ├── desat.py                # Exact causal delay-ring desaturation (Proposition 1)
│   ├── ccd_exact.py            # Standalone reimplementation of MuJoCo 3.10.0 multi-contact angle rules
│   ├── g1_env.py / g1_solvers.py          # 29-DOF Unitree G1 environment & solvers (incl. fd_ilqr_speed)
│   ├── shadow_env.py / shadow_solvers.py  # 20-DOF Shadow Hand & 11-DOF Faive Hand environments & solvers (incl. fd_ms)
│   └── solvers/                # DEFT-SQP (ms_sqp.py), event_lp.py, fd_ilqr.py, raw_search.py, tv_lqr.py
├── scripts/                    # Experiment runners, figure plotters, macro exporter & bit-exact tape verifiers
├── tests/                      # Unit & bit-exactness test suite (core, desat, CCD, chain error, G1, hands)
├── data/                       # All CSV summary/run tables + bit-exact saved action tapes (data/raw/)
├── figures/                    # Vector PDFs + PNG previews of all paper figures
├── paper/                      # TMLR LaTeX source, programmatically generated macros, verified BibTeX & preprint PDF
└── showreel/                   # 1080p60 split-screen telemetry showcase MP4s
```

---

## Reproducibility & Verification

Every number printed in [`paper/main_preprint.pdf`](paper/main_preprint.pdf) is exported programmatically from `data/*.csv` into `paper/generated_numbers.tex` (`2,502` macros; zero hand-typed measurements in `paper/main.tex`).

### Requirements
- Linux / WSL2 (x86_64) with Python 3.12 and `gcc`
- `mujoco==3.10.0`, `numpy`, `scipy`, `onnxruntime`, `highspy`, `matplotlib`, `cma`
- Robot model packages (loaded at runtime, not copied here; see [`baselines/PROVENANCE.md`](baselines/PROVENANCE.md)):
  - `microduck-arena==0.7.0` (Pollen Robotics) for the 14-DOF biped tasks
  - `mjlab==1.3.0` for the 29-DOF Unitree G1 (`g1_29dof_rev_1_0`)
  - [`google-deepmind/mujoco_menagerie`](https://github.com/google-deepmind/mujoco_menagerie) (`shadow_hand`) and [`srl-ethz/faive_gym_oss`](https://github.com/srl-ethz/faive_gym_oss) (`faive_hand_p0`) for the dexterous hand tasks

### Quick Integrity & Replay Checks
```bash
# 1. Verify that paper/generated_numbers.tex matches data/*.csv (2,502 macros)
python scripts/export_latex_macros.py --check

# 2. Verify all 30 bibliography entries against cached Crossref / arXiv records (or omit --offline for live API check)
python scripts/verify_bib.py --offline

# 3. Run unit tests (bit-exact C kernel vs Python runner, causal desaturation 0.0-bit invariance, CCD rules, G1, hands)
pytest tests/

# 4. Replay saved action tapes in data/raw/ and verify bit-exact outcomes
python scripts/verify_tapes.py
python scripts/verify_robots.py
```

---

## Citation

```bibtex
@article{schoeneberg2026contact,
  author  = {Sch{\"o}neberg, Dennis Peter},
  title   = {Do Contact Cliffs Break Local Trajectory Optimisation? Non-Smoothness Anatomy, Exact Desaturation, and Event-Feasible {SQP} in {MuJoCo}},
  year    = {2026},
  doi     = {10.6084/m9.figshare.35495011},
  url     = {https://zenodo.org/records/25649405},
  note    = {Preprint archived on Zenodo and Figshare. Code and data: https://github.com/DenRakEiw/deft-sqp-mujoco}
}
```

---

## License

- **Code (`src/`, `scripts/`, `tests/`), Data (`data/`), and Author-Trained Policy Weights (`baselines/*.onnx`):** [Apache License 2.0](LICENSE)
- **Paper (`paper/`), Figures (`figures/`), and Videos (`showreel/`):** [CC-BY-4.0](https://creativecommons.org/licenses/by/4.0/)
- See [`LICENSE`](LICENSE) and [`baselines/PROVENANCE.md`](baselines/PROVENANCE.md) for complete SHA-256 lineage and third-party asset attributions.
