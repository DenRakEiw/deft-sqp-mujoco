"""Split-screen slow-motion clip: the network's own run (left) against the DEFT-SQP run (key ms_sqp) from the same start, seed and servo delays (right), with live telemetry.
render_showreel.py [--clips roller-sprint-2m:101,sprint-2m:101] [--method ms_sqp] [--slow 6.67] [--out showreel/preview_splitscreen.mp4]
Everything on screen comes from replaying the stored action tapes in the exact simulator kernel; nothing is animated by hand. Needs MUJOCO_GL=egl or osmesa."""
import argparse, os, subprocess, sys
os.environ.setdefault("MUJOCO_GL", "egl"); os.environ.setdefault("OMP_NUM_THREADS", "2")
ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")); sys.path.insert(0, ROOT + "/src")
import numpy as np, mujoco, matplotlib
from PIL import Image, ImageDraw, ImageFont
import env_wrap as W, baselines as B
BG, PANEL, INK, INK2, GRID, COL = (17, 17, 17), (25, 25, 25), (239, 239, 239), (156, 156, 156), (52, 52, 52), ((51, 140, 237), (231, 102, 36)); FPS, WID, HEI, VH = 30, 1920, 1080, 600
F = lambda s, b=False: ImageFont.truetype(os.path.join(matplotlib.get_data_path(), "fonts/ttf", "DejaVuSans-Bold.ttf" if b else "DejaVuSans.ttf"), s)
NAME = {"sprint-2m": "Sprint 2 m", "roller-sprint-2m": "Roller Sprint 2 m", "hill-climb-1m5": "Hill Climb 1.5 m", "sock-heist-6m": "Sock Heist 6 m"}

class Run:
    def __init__(s, event, seed, a, hold=60):
        P = s.P = W.Problem(event, seed); r = P.roll(a); assert r.ok; s.v, s.n = r.v, r.n; m = P.m; P.set_events([g for g in range(P.ncourse0) if m.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH and m.geom_contype[g] | m.geom_conaffinity[g]], [])
        z = P.rec(4 * r.n, "qpos", "marg", "vin", "clip", "com", "prog"); P.roll(a, rec=z); k = 4 * P.NS; T = 4 * r.n - k; s.q = z.qpos[k:]; s.vin = z.vin[k:]; s.clip = 100 * (z.clip[k:] > 0).mean(1); s.z = 1e3 * z.marg[k:, 2 * P.nlim::3].min(1); s.prog = z.prog[k:]; tr = s.q[:, P.freeq:P.freeq + 3] @ P.dir; s.lead = 1e3 * (tr - z.com[k:] @ P.dir); s.lead -= s.lead[0]; s.T = T; s.time = r.time_s

def display(P, start):
    """Display-only model: the arena's robot file with its visual meshes, the course geoms copied from the physics model, lights, a checker floor and the finish line. It never steps."""
    import arena; T = mujoco.mjtGeom; kind = "rollers/robot_allcollisions_rollers.xml" if "roller" in P.event else "legs/robot_allcollisions.xml"; sp = mujoco.MjSpec.from_file(os.path.join(os.path.dirname(arena.__file__), "assets/robot", kind)); m = P.m; w = sp.worldbody
    sp.visual.global_.offwidth, sp.visual.global_.offheight = 1920, 1080; sp.visual.headlight.ambient = [.35] * 3; sp.visual.headlight.diffuse = [.45] * 3; sp.visual.quality.shadowsize = 4096; sp.visual.map.zfar = 60
    sp.add_texture(name="sky_", type=mujoco.mjtTexture.mjTEXTURE_SKYBOX, builtin=mujoco.mjtBuiltin.mjBUILTIN_GRADIENT, rgb1=[.33, .36, .40], rgb2=[.10, .11, .12], width=256, height=1536)
    sp.add_texture(name="chk_", type=mujoco.mjtTexture.mjTEXTURE_2D, builtin=mujoco.mjtBuiltin.mjBUILTIN_CHECKER, rgb1=[.30, .32, .34], rgb2=[.38, .40, .42], width=256, height=256); mat = sp.add_material(name="chk_", texrepeat=[10, 10], texuniform=True, reflectance=.05); mat.textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = "chk_"
    w.add_light(pos=[0, -1.5, 4], dir=[.15, .3, -1], type=mujoco.mjtLightType.mjLIGHT_DIRECTIONAL, castshadow=True, diffuse=[.6] * 3)
    for g in range(m.ngeom):
        if m.geom_type[g] == T.mjGEOM_MESH: continue
        d = mujoco.MjData(m); mujoco.mj_kinematics(m, d); q = np.zeros(4); mujoco.mju_mat2Quat(q, d.geom_xmat[g]); plane = m.geom_type[g] == T.mjGEOM_PLANE; wall = m.geom(g).name.startswith("wall")
        z = dict(type=int(m.geom_type[g]), size=m.geom_size[g], pos=d.geom_xpos[g], quat=q, contype=0, conaffinity=0)
        if wall: w.add_geom(**z, rgba=[.55, .62, .70, .22])
        else: w.add_geom(**z, material="chk_") if plane else w.add_geom(**z, rgba=[.45, .47, .50, 1])
    f = start + P.dir * P.len; w.add_geom(type=T.mjGEOM_BOX, size=[.006, .30, .0006], pos=[f[0], f[1], .0008], quat=[np.cos(np.arctan2(P.dir[1], P.dir[0]) / 2), 0, 0, np.sin(np.arctan2(P.dir[1], P.dir[0]) / 2)], contype=0, conaffinity=0, rgba=[.95, .95, .95, 1]) if "hill" not in P.event else None
    v = sp.compile(); names = lambda x: [(x.joint(j).name, int(x.jnt_qposadr[j])) for j in range(x.njnt)]; assert names(v) == names(m), "joint layout differs from the physics model"; return v

def text_z(z): return "> 50 mm" if z > 49.99 else f"{z * 1e6:+.0f} nm" if abs(z) < 1e-3 else f"{z * 1e3:+.0f} µm" if abs(z) < .1 else f"{z:+.2f} mm"
def clip(event, seed, method, write):
    a0, _ = B.start_tape(event, seed); f = f"{ROOT}/data/raw/table1/{event}_{seed}_{method}.npz"; R = [Run(event, seed, a0), Run(event, seed, np.load(f)["a"])]; P = R[0].P; m = display(P, R[0].q[0][P.freeq:P.freeq + 3] - P.dir * R[0].prog[0])
    ren = mujoco.Renderer(m, VH, WID // 2 - 6); d = mujoco.MjData(m); cam = mujoco.MjvCamera(); cam.azimuth, cam.elevation, cam.distance = 122, -12, .80; opt = mujoco.MjvOption(); opt.geomgroup[:] = 1; opt.geomgroup[3] = 0; N = max(r.T for r in R); rows = (("supply voltage (V)", "vin", 5.9, 7.45, "{:.2f} V"), ("servos at current/PWM limit (%)", "clip", 0, 100, "{:.0f} %"), ("lowest point above floor (mm)", "z", -6, 6, None), ("trunk lead over centre of mass (mm)", "lead", None, None, "{:+.0f} mm"))
    lim = {k: (lo, hi) if lo is not None else (min(getattr(r, k).min() for r in R) - 5, max(getattr(r, k).max() for r in R) + 5) for _, k, lo, hi, _ in rows}; y0, h, pw = VH + 118, 88, 1180; X = lambda t: 330 + pw * t / N
    base = Image.new("RGB", (WID, HEI), BG); g = ImageDraw.Draw(base); g.text((24, 14), f"{NAME[event]}   seed {seed}", font=F(26, True), fill=INK); g.text((WID - 24, 18), f"slow motion {200 / FPS:.1f}x   same start, same servo delays", font=F(20), fill=INK2, anchor="ra")
    for i, (lab, k, *_ ) in enumerate(rows):
        y = y0 + i * h; g.rectangle((330, y, 330 + pw, y + h - 14), fill=PANEL); g.text((24, y + 8), lab.rsplit(" (", 1)[0], font=F(17), fill=INK); g.text((24, y + 34), "(" + lab.rsplit(" (", 1)[1], font=F(15), fill=INK2)
        if lim[k][0] < 0 < lim[k][1]: yy = y + (h - 14) * (1 - (0 - lim[k][0]) / (lim[k][1] - lim[k][0])); g.line((330, yy, 330 + pw, yy), fill=GRID, width=1)
    g.text((1560, y0 - 32), "network (PPO)" if event != "roller-sprint-2m" else "network (PPO+ES)", font=F(16, True), fill=COL[0]); g.text((1750, y0 - 32), "DEFT-SQP", font=F(16, True), fill=COL[1])
    pts = [[[(X(t), y0 + i * h + (h - 14) * (1 - (np.clip(v, *lim[k]) - lim[k][0]) / (lim[k][1] - lim[k][0]))) for t, v in enumerate(getattr(r, k))] for i, (_, k, *_) in enumerate(rows)] for r in R]; acc = base.copy(); ga = ImageDraw.Draw(acc)
    for t in range(N + FPS * 3 // 2):
        for j, r in enumerate(R):
            for i in range(4):
                if 0 < t < r.T: ga.line((*pts[j][i][t - 1], *pts[j][i][t]), fill=COL[j], width=2)
        im = acc.copy(); g = ImageDraw.Draw(im)
        for j, r in enumerate(R):
            u = min(t, r.T - 1); d.qpos[:] = r.q[u]; mujoco.mj_kinematics(m, d); mujoco.mj_camlight(m, d); p = d.qpos[r.P.freeq:r.P.freeq + 3]; cam.lookat[:] = (p[0], p[1], max(p[2] - .03, .08)); ren.update_scene(d, cam, opt); x0 = j * (WID // 2 + 6); im.paste(Image.fromarray(ren.render()), (x0, 58))
            fin = u * .005 >= r.v * .005 - .005 and t >= r.T - 1; g.rectangle((x0, 58, x0 + WID // 2 - 6, 62), fill=COL[j]); g.text((x0 + 20, 74), ("Network (PPO+ES)" if event == "roller-sprint-2m" else "Network (PPO)") if j == 0 else "DEFT-SQP (ours)", font=F(28, True), fill=INK, stroke_width=2, stroke_fill=BG)
            g.text((x0 + WID // 2 - 26, 74), f"{r.v * .005:.3f} s  finish" if t >= r.v else f"{t * .005:.3f} s", font=F(28, True), fill=INK, anchor="ra", stroke_width=2, stroke_fill=BG); g.rectangle((x0 + 20, 58 + VH - 26, x0 + 20 + 900, 58 + VH - 18), fill=GRID); g.rectangle((x0 + 20, 58 + VH - 26, x0 + 20 + 900 * float(np.clip(r.prog[u] / r.P.len, 0, 1)), 58 + VH - 18), fill=COL[j])
            for i, (_, k, _, _, fm) in enumerate(rows): v = getattr(r, k)[u]; g.text((1560 + 190 * j, y0 + i * h + 22), fm.format(v) if fm else text_z(v), font=F(20, True), fill=INK)
        if t < N: g.line((X(t), y0 - 4, X(t), y0 + 4 * h - 14), fill=INK2, width=1)
        if t >= max(r.v for r in R): g.text((WID // 2, 58 + VH - 60), f"{(R[0].v - R[1].v) * 5:.0f} ms faster", font=F(34, True), fill=INK, anchor="ma", stroke_width=3, stroke_fill=BG)
        write(im)
    ren.close()
if __name__ == "__main__":
    q = argparse.ArgumentParser(); q.add_argument("--clips", default="roller-sprint-2m:101,sprint-2m:101"); q.add_argument("--method", default="ms_sqp"); q.add_argument("--out", default="showreel/preview_splitscreen.mp4"); q.add_argument("--still"); o = q.parse_args(); import imageio_ffmpeg
    out = os.path.join(ROOT, o.out); p = subprocess.Popen([imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{WID}x{HEI}", "-r", str(FPS), "-i", "-", "-c:v", "libx264", "-preset", "medium", "-crf", "18", "-pix_fmt", "yuv420p", "-movflags", "+faststart", out], stdin=subprocess.PIPE); n = [0]
    def write(im):
        p.stdin.write(im.tobytes()); n[0] += 1
        if o.still and n[0] in (120, 262): im.save(f"{o.still}_{n[0]}.png")
    for c in o.clips.split(","): e, s = c.split(":"); clip(e, int(s), o.method, write)
    p.stdin.close(); assert p.wait() == 0; print(out, n[0], "frames", round(n[0] / FPS, 1), "s")
