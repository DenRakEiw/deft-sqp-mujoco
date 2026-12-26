"""Contact sheet of stored hand runs (8 moments per run): render_shadow.py <out.png> <run.npz | gait:seed> ...   needs MUJOCO_GL=egl"""
import sys
from common_run import *
import mujoco, shadow_env as H
if os.environ.get("HAND") == "faive": import faive_env as V, faive_controller as C
else: import shadow_controller as C; V = H
from PIL import Image
def frames(src, n=8, w=300, h=260):
    seed = int(src[5:]) if src.startswith("gait:") else int(os.path.basename(src).split("_")[0]); P = V.Problem(seed)
    if src.startswith("gait:"): a, _ = C.start_tape(P)
    else: z = np.load(src); a = z["a"]; P.snaps[0] = z["x0"]
    s = V.spec(); s.worldbody.add_light(pos=[.3, 0, 1.5], dir=[0, 0, -1]); s.visual.headlight.ambient[:] = .4; o = s.geom("object"); o.rgba = [.95, .45, .19, 1]; b = s.body("object")
    for k, c in ((0, (.15, .5, .9, 1)), (1, (.98, .98, .98, 1))): b.add_geom(type=mujoco.mjtGeom.mjGEOM_SPHERE, size=[.006, 0, 0], pos=[.0245 * (1 - 2 * k), 0, 0], rgba=c, contype=0, conaffinity=0, mass=0)   # coloured poles make the turning visible
    m = s.compile(); d = mujoco.MjData(m); r = mujoco.Renderer(m, h, w); cam = mujoco.MjvCamera(); cam.lookat[:] = [.33, 0, .04] if V is H else [0, .13, .02]; cam.distance = .34; cam.azimuth, cam.elevation = 200 if V is H else 290, -50; out = []; at = set(np.linspace(0, (H.T + H.HOLD) * H.DEC - 1, n).astype(int))
    def rec(k, x):
        if k in at: d.qpos[:] = x.qpos; mujoco.mj_forward(m, d); r.update_scene(d, cam); out.append(r.render().copy())
    print(src, P.roll(a, rec=rec)); return np.hstack(out)
if __name__ == "__main__": Image.fromarray(np.vstack([frames(x) for x in sys.argv[2:]])).save(sys.argv[1])
