"""Faive Hand P0 (srl-ethz/faive_gym_oss, assets/faive_hand_p0, Apache-2.0, Soft Robotics Lab, ETH Zurich) with the same ball, task, rules and scoring as shadow_env.py: 11 position actuators on 30 hand
joints, 19 <fixed> tendons that hold the rolling-contact joint pairs together. The three XML files are read where they lie and joined in memory; the only change to their text is that the MuJoCo 2
attribute <option collision="all"/>, which MuJoCo 3 rejects, is left out. The hand is turned palm up. Its geoms have margin 0.0005: contact forces start at dist = includemargin = +0.5 mm, so every
distance here is dist - includemargin (Problem.distances)."""
import functools, os, re
import numpy as np, mujoco
import shadow_env as H
DIR = os.environ.get("FAIVE_DIR", "/mnt/h/earth/microduck/hand_pilot/faive_gym_oss/assets/faive_hand_p0"); NU = 11
START = (.0, .115, .06); REGION = np.array([[-.075, .075], [.04, .23], [-.02, .13]]); PALM = np.array([[-.06, .06], [.05, .20], [-.015, .085]])

@functools.cache
def xml():
    r = lambda f: open(f"{DIR}/{f}", encoding="utf-8").read(); inner = lambda t: re.search(r"<mujoco[^>]*>(.*)</mujoco>", t, re.S).group(1); m, n = re.subn(r'<option collision="all"\s*/>', "", inner(r("faive_metadata.xml"))); assert n == 1
    t = inner(r("faive_hand.xml")).replace('<include file="faive_metadata.xml"/>', m).replace('<include file="faive_structure.xml"/>', inner(r("faive_structure.xml"))); assert "<include" not in t; return f'<mujoco model="faive_hand_p0">{t}</mujoco>'
@functools.cache
def spec(margin=0.):
    s = mujoco.MjSpec.from_string(xml()); s.meshdir = DIR; s.option.timestep = H.DT; s.body("root").quat = [0, 0, 1, 0]                                    # palm up, fingers along +y
    for g in s.geoms: g.name = g.meshname
    b = s.worldbody.add_body(name="object", pos=START); b.add_freejoint(name="object")
    b.add_geom(name="object", type=mujoco.mjtGeom.mjGEOM_SPHERE, size=[H.RADIUS, 0, 0], mass=H.MASS, condim=6, priority=1, friction=[.7, .01, .003], solref=[.005, 1], solimp=[.5, .99, .0001, .5, 2], margin=0, gap=margin); return s
def model(margin=0.): return spec(margin).compile()

class Problem(H.Problem):
    nu, nj, start, region, palm, tag = NU, 30, START, REGION, PALM, 47
    make = staticmethod(model)
    def pose(s, u0):
        """joint pose of command u0 (disturbed by up to 0.03 rad) that satisfies the rolling-contact and distal couplings"""
        m = s.m; p = np.zeros(s.nj); ad = lambda n: m.jnt_qposadr[m.joint(n).id]; hi = m.actuator_ctrlrange[:, 1]; lo = m.actuator_ctrlrange[:, 0]; u = np.clip(u0 + s.jpert[:NU], lo, hi)
        for i in range(NU):
            n = m.joint(m.actuator_trnid[i, 0]).name; p[ad(n)] = u[i]
            if mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, n + "_virt") >= 0: p[ad(n + "_virt")] = u[i]
            if n.endswith("pp2mp"): f = n[:-5]; p[ad(f + "mp2dp")] = p[ad(f + "mp2dp_virt")] = .71 * u[i]
        return p
