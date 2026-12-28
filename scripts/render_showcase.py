"""Cross-domain split-screen showreel: start controller (left) against DEFT-SQP (key ms_sqp, right) for Microduck, Unitree G1, Faive Hand and Shadow Hand, with live telemetry.
render_showcase.py [--clips sprint-2m:101,roller-sprint-2m:101,g1:101,faive:101,shadow:101] [--preview roller-sprint-2m,g1,faive] [--stills <prefix>]
Every picture and number comes from replaying the stored tapes in data/raw in the exact simulator kernel; each replay must hit the stored score bit for bit. Captions and the closing table are read from
data/*.csv. One process per clip. Needs MUJOCO_GL=egl or osmesa. Robot files are read where they lie (baselines/PROVENANCE.md)."""
import argparse, csv, os, subprocess, sys, tempfile
from concurrent.futures import ThreadPoolExecutor
os.environ.setdefault("MUJOCO_GL", "egl")
from render_showreel import *
T_ = mujoco.mjtGeom; TASK = {"g1": "Unitree G1 sprint start 1.2 m", "faive": "Faive Hand P0 ball spin", "shadow": "Shadow Hand ball spin", **NAME}
TAB = {"g1": "table3_unitree_g1", "faive": "table4b_faive_hand", "shadow": "table4_shadow_hand"}; RAW = {"g1": "table3_ppo", "faive": "table4b", "shadow": "table4"}
METHOD = dict(raw_cma="CMA-ES", raw_sa="random search", desat_sa="search, desaturated", fd_ilqr="FD-iLQR", fd_ilqr_speed="FD-iLQR, speed rows", fd_ms="FD, same solver", spline_ps="spline sampling", spline_cma="spline CMA-ES", fd_ms_then_sa="FD + search", desat_ilqr="iLQR, desaturated", ilqr_then_lp="iLQR + LP", ms_slp="shooting LP", event_lp_naive="event LP, naive", event_lp_exact="event LP")
rows_of = lambda f: list(csv.DictReader(open(f"{ROOT}/data/{f}.csv")))
class Side: pass

def summary(task):
    """(gain of ms_sqp, best other method, its gain, seeds, unit) from the result tables"""
    R = [r for r in rows_of(TAB.get(task, "table1_benchmark")) if r.get("event", task) == task]; k = "gain_deg" if "gain_deg" in R[0] else "gain_start_pct"; g = {r["method"]: float(r[k]) for r in R if r["method"] in METHOD or r["method"] == "ms_sqp"}
    b = max((m for m in g if m != "ms_sqp"), key=g.get); return g["ms_sqp"], METHOD[b], g[b], next(r for r in R if r["method"] == "ms_sqp").get("seeds") or next(r for r in R if r["method"] == "ms_sqp")["runs"], "°" if k == "gain_deg" else " %"

def secured(task):
    """True if the paired 95 % interval of DEFT-SQP against every other method excludes zero in its favour"""
    R = [r for r in rows_of(TAB.get(task, "table1_benchmark")) if r.get("event", task) == task and r["method"] in METHOD]
    return all(float(r["minus_ms_sqp_hi"]) < 0 if "gain_deg" in r else float(r["minus_ms_sqp_lo"]) > 0 for r in R)

def scene(sp):
    sp.visual.global_.offwidth, sp.visual.global_.offheight = 1920, 1080; sp.visual.headlight.ambient = [.35] * 3; sp.visual.headlight.diffuse = [.45] * 3; sp.visual.quality.shadowsize = 4096
    sp.add_texture(name="sky_", type=mujoco.mjtTexture.mjTEXTURE_SKYBOX, builtin=mujoco.mjtBuiltin.mjBUILTIN_GRADIENT, rgb1=[.33, .36, .40], rgb2=[.10, .11, .12], width=256, height=1536)
def duck(task, seed):
    a0, info = B.start_tape(task, seed); r = next(r for r in rows_of("table1_runs") if (r["event"], r["seed"], r["method"]) == (task, str(seed), "ms_sqp")); L = []
    for a, want in ((a0, r["start_s"]), (np.load(f"{ROOT}/data/raw/table1/{task}_{seed}_ms_sqp.npz")["a"], r["time_s"])):
        s = Run(task, seed, a); assert abs(s.v * .005 - float(want)) < 1e-5, (s.v * .005, want); s.end = s.v; s.frac = np.clip(s.prog / s.P.len, 0, 1); L.append(s)
    P = L[0].P; m = display(P, L[0].q[0][P.freeq:P.freeq + 3] - P.dir * L[0].prog[0]); f = P.freeq; net = "PPO+ES" if "roller" in task else "PPO"; note = ""
    if info["start_noise"]: note = f"Left: network run with action noise {info['start_noise']:g}; its clean run falls on this seed."
    elif info["start_vx"] != B.NETS[task][1]: note = f"Left: network at speed command {info['start_vx']:g}; it falls at its usual {B.NETS[task][1]:g} on this seed."
    rows = (("supply voltage (V)", "vin", 5.9, 7.45, "{:.2f} V"), ("servos at current/PWM limit (%)", "clip", 0, 100, "{:.0f} %"), ("lowest point above floor (mm)", "z", -6, 6, text_z), ("trunk lead over centre of mass (mm)", "lead", None, None, "{:+.0f} mm"))
    look = lambda q: (q[f], q[f + 1], max(q[f + 2] - .03, .08)); return L, m, rows, dict(az=122, el=-12, dist=.80, look=look), dict(dt=.005, step=1, left=f"Network ({net})", col=f"network ({net})", note=note, same="same start, same servo delays")

def g1(task, seed):
    import g1_env as G; L = []
    for me in ("controller", "ms_sqp"):
        P = G.Problem(seed); z = np.load(f"{ROOT}/data/raw/table3_ppo/{seed}_{me}.npz"); m = P.m; d2 = mujoco.MjData(m); s = Side(); q, v, sat, clr, lead = [], [], [], [], []
        def rec(k, d):                                                            # d.qpos is the state after the step, actuator_force the torque of the step
            d2.qpos[:] = d.qpos; mujoco.mj_kinematics(m, d2); mujoco.mj_comPos(m, d2); q.append(d.qpos.copy()); v.append(d.qvel[0]); sat.append(100 * float((np.abs(d.actuator_force) >= P.lim * (1 - 1e-12)).mean())); clr.append(1e3 * P.clear(d2).min()); lead.append(1e3 * (d.qpos[0] - d2.subtree_com[0, 0]))
        r = P.roll(z["a"], rec=rec); assert r.ok and r.v == float(z["v"]); s.q = np.array(q); s.speed, s.sat, s.z = np.array(v), np.array(sat), np.array(clr); s.lead = np.array(lead) - lead[0]; s.T, s.end = len(q), r.v; s.frac = np.clip((s.q[:, 0] - P.x0) / P.len, 0, 1); L.append(s)
    sp = mujoco.MjSpec.from_file(G.G1 + "/xmls/g1.xml"); scene(sp); w = sp.worldbody
    sp.add_texture(name="chk_", type=mujoco.mjtTexture.mjTEXTURE_2D, builtin=mujoco.mjtBuiltin.mjBUILTIN_CHECKER, rgb1=[.30, .32, .34], rgb2=[.38, .40, .42], width=256, height=256); mat = sp.add_material(name="chk_", texrepeat=[2, 2], texuniform=True, reflectance=.05); mat.textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = "chk_"
    w.add_geom(type=T_.mjGEOM_PLANE, size=[0, 0, .05], material="chk_"); w.add_light(pos=[0, -2, 5], dir=[.15, .3, -1], type=mujoco.mjtLightType.mjLIGHT_DIRECTIONAL, castshadow=True, diffuse=[.6] * 3); w.add_geom(type=T_.mjGEOM_BOX, size=[.015, .8, .001], pos=[P.x0 + P.len, 0, .0015], rgba=[.95, .95, .95, 1])
    m = sp.compile(); assert [m.joint(j).name for j in range(m.njnt)] == [P.m.joint(j).name for j in range(m.njnt)]
    rows = (("joints at torque limit (%)", "sat", 0, 30, "{:.0f} %"), ("lowest point above floor (mm)", "z", None, None, lambda x: f"{x:+.1f} mm"), ("forward speed of pelvis (m/s)", "speed", None, None, "{:.2f} m/s"), ("pelvis lead over centre of mass (mm)", "lead", None, None, "{:+.0f} mm"))
    return L, m, rows, dict(az=125, el=-10, dist=2.7, look=lambda q: (q[0], q[1], .68)), dict(dt=.005, step=1, left="Network (PPO)", col="network (PPO)", note="", same="same start, same actuator delays")

def hand(task, seed):
    import shadow_env as H
    if task == "faive": import faive_env as V
    else: V = H
    L = []
    for me in ("controller", "ms_sqp"):
        z = np.load(f"{ROOT}/data/raw/{RAW[task]}/{seed}_{me}.npz"); a = z["a"]; P = V.Problem(seed); P.reset(np.load(f"{ROOT}/data/raw/{RAW[task]}/{seed}_controller.npz")["a"][0]); assert np.array_equal(P.snaps[0], z["x0"]); m, o = P.m, P.oq + 3; q0 = P.snaps[0]; s = Side(); q, frc, cmd, gap, ang = [], [], [], [], []; done = [0., P.d.qpos[o:o + 4].copy(), 0]
        def rec(k, d):
            q.append(d.qpos.copy()); u = a[min(k // H.DEC, H.T - 1)].astype(float); f = d.actuator_force; frc.append(100 * float(((f <= P.fl * (1 - 1e-12)) | (f >= P.fh * (1 - 1e-12))).mean())); cmd.append(100 * float(((u <= P.cl) | (u >= P.ch)).mean())); gap.append(1e3 * P.distances(d.qpos.copy())[P.finger].min())
            if k < H.T * H.DEC:
                x = done[0] + H.turn(d.qpos[o:o + 4], done[1]); ang.append(np.rad2deg(x))
                if k % H.DEC == H.DEC - 1: done[0], done[1] = x, d.qpos[o:o + 4].copy()
            else: ang.append(ang[-1])                                             # the held phase does not count
        r = P.roll(a, rec=rec); assert r.ok and r.v == float(z["v"]) and abs(ang[-1] - r.prog) < 1e-9, (r, ang[-1]); s.q = np.array(q); s.frc, s.cmd, s.gap, s.ang = map(np.array, (frc, cmd, gap, ang)); s.T = len(q); s.end = H.T * H.DEC; L.append(s)
    top = max(s.ang.max() for s in L)
    for s in L: s.frac = np.clip(s.ang / top, 0, 1)
    sp = V.spec.__wrapped__(); scene(sp); sp.worldbody.add_light(pos=[.3, 0, 1.5], dir=[0, 0, -1], castshadow=True, diffuse=[.5] * 3)
    sp.add_texture(name="ball_", type=mujoco.mjtTexture.mjTEXTURE_CUBE, builtin=mujoco.mjtBuiltin.mjBUILTIN_CHECKER, rgb1=[.95, .45, .19], rgb2=[.97, .97, .97], width=128, height=128); mat = sp.add_material(name="ball_"); mat.textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = "ball_"; g = sp.geom("object"); g.material = "ball_"; m = sp.compile(); assert m.nq == P.m.nq
    rows = (("actuators at force limit (%)", "frc", 0, 50, "{:.0f} %"), ("commands at range limit (%)", "cmd", 0, 100, "{:.0f} %"), ("nearest finger to ball (mm)", "gap", -.5, 4, lambda x: "> 4 mm" if x > 3.999 else f"{x:+.2f} mm"), ("rotation of the ball (°)", "ang", None, None, "{:.0f}°"))
    cam = dict(az=110, el=-60, dist=.29, look=lambda q: (.01, .115, .015)) if task == "faive" else dict(az=120, el=-50, dist=.33, look=lambda q: (.335, 0, .035))
    return L, m, rows, cam, dict(dt=H.DT, step=2 if task == "faive" else 4, left="Start controller", col="start controller", note="", same="same ball, same start")

def split(task, seed, write, only=None):
    R, m, rows, cv, o = (hand if task in ("faive", "shadow") else g1 if task == "g1" else duck)(task, seed); spin = task in ("faive", "shadow"); ren = mujoco.Renderer(m, VH, WID // 2 - 6); d = mujoco.MjData(m); cam = mujoco.MjvCamera(); cam.azimuth, cam.elevation, cam.distance = cv["az"], cv["el"], cv["dist"]; opt = mujoco.MjvOption(); opt.geomgroup[:] = 1; opt.geomgroup[3] = 0
    N = max(r.T for r in R); dt = o["dt"]; y0, h, pw = VH + 118, 88, 1180; X = lambda t: 330 + pw * t / N; lim = {k: (lo, hi) if lo is not None else (min(getattr(r, k).min() for r in R) - .04 * (w := max(getattr(r, k).max() for r in R) - min(getattr(r, k).min() for r in R)), max(getattr(r, k).max() for r in R) + .04 * w) for _, k, lo, hi, _ in rows}
    g_, other, og, seeds, unit = summary(task); own = R[1].ang[-1] - R[0].ang[-1] if spin else 100 * (1 - R[1].end / R[0].end); fmt = (lambda x: f"{x:+.0f}°") if spin else (lambda x: f"{x:.1f} %"); word = "more rotation" if spin else "faster"
    base = Image.new("RGB", (WID, HEI), BG); g = ImageDraw.Draw(base); g.text((24, 14), f"{TASK[task]}   seed {seed}", font=F(26, True), fill=INK); g.text((WID - 24, 18), f"slow motion {1 / (FPS * o['step'] * dt):.1f}x   {o['same']}", font=F(20), fill=INK2, anchor="ra")
    g.text((24, y0 - 46), f"This seed: {fmt(own)} {word}.  Mean of {seeds} seeds: {fmt(g_)}.  {o['note']}", font=F(18), fill=INK2)
    for i, (lab, k, *_) in enumerate(rows):
        y = y0 + i * h; g.rectangle((330, y, 330 + pw, y + h - 14), fill=PANEL); g.text((24, y + 8), lab.rsplit(" (", 1)[0], font=F(16), fill=INK); g.text((24, y + 34), "(" + lab.rsplit(" (", 1)[1], font=F(15), fill=INK2)
        if lim[k][0] < 0 < lim[k][1]: yy = y + (h - 14) * lim[k][1] / (lim[k][1] - lim[k][0]); g.line((330, yy, 330 + pw, yy), fill=GRID, width=1)
    for j, t in enumerate((o["col"], "DEFT-SQP")): g.text((1540 + 200 * j, y0 - 32), t, font=F(16, True), fill=COL[j])
    pts = [[[(X(t), y0 + i * h + (h - 14) * (1 - (np.clip(v, *lim[k]) - lim[k][0]) / (lim[k][1] - lim[k][0]))) for t, v in enumerate(getattr(r, k))] for i, (_, k, *_) in enumerate(rows)] for r in R]; acc = base.copy(); ga = ImageDraw.Draw(acc); old = 0; nf = int(np.ceil(N / o["step"])); half = WID // 2 - 6
    for n in range(nf + FPS * 3 // 2):
        t = min(n * o["step"], N) if n < nf else N
        for j, r in enumerate(R):
            for i in range(4):
                for u in range(max(old, 1), min(t + 1, r.T)): ga.line((*pts[j][i][u - 1], *pts[j][i][u]), fill=COL[j], width=2)
        old = t
        if only and n not in {int(x * nf) if x < 1 else nf + 5 for x in only}: continue
        im = acc.copy(); g = ImageDraw.Draw(im)
        for j, r in enumerate(R):
            u = min(t, r.T - 1); d.qpos[:] = r.q[u]; mujoco.mj_kinematics(m, d); mujoco.mj_comPos(m, d); mujoco.mj_camlight(m, d); mujoco.mj_tendon(m, d); cam.lookat[:] = cv["look"](r.q[u]); ren.update_scene(d, cam, opt); x0 = j * (WID // 2 + 6); im.paste(Image.fromarray(ren.render()), (x0, 58)); tx = dict(font=F(28, True), fill=INK, stroke_width=2, stroke_fill=BG)
            g.rectangle((x0, 58, x0 + half, 62), fill=COL[j]); g.text((x0 + 20, 74), o["left"] if j == 0 else "DEFT-SQP", **tx)
            clock = f"{min(t, r.end) * dt:.2f} s   {r.ang[u]:.0f}°" if spin else f"{r.end * dt:.3f} s  finish" if t >= r.end else f"{t * dt:.3f} s"; g.text((x0 + half - 20, 74), clock, anchor="ra", **tx)
            g.rectangle((x0 + 20, 58 + VH - 26, x0 + half - 20, 58 + VH - 18), fill=GRID); g.rectangle((x0 + 20, 58 + VH - 26, x0 + 20 + (half - 40) * float(r.frac[u]), 58 + VH - 18), fill=COL[j])
            for i, (_, k, _, _, fm) in enumerate(rows): v = getattr(r, k)[u]; g.text((1540 + 200 * j, y0 + i * h + 22), fm.format(v) if isinstance(fm, str) else fm(v), font=F(20, True), fill=INK)
        if t < N: g.line((X(t), y0 - 4, X(t), y0 + 4 * h - 14), fill=INK2, width=1)
        if t >= max(r.end for r in R): g.text((WID // 2, 58 + VH - 70), f"{own:+.0f}° rotation" if spin else f"{(R[0].end - R[1].end) * dt * 1e3:.0f} ms faster", font=F(34, True), fill=INK, anchor="ma", stroke_width=3, stroke_fill=BG)
        write(im)
    ren.close()

def card(write, only=None, sec=6):
    """closing table: mean gain of every task, also where another method is better"""
    im = Image.new("RGB", (WID, HEI), BG); g = ImageDraw.Draw(im); g.text((160, 90), "Mean gain over the start controller, all seeds", font=F(40, True), fill=INK); g.text((160, 150), "Same CPU time for every method: 60 s per run (robots), 45 s per run (hands)", font=F(22), fill=INK2); xs = (160, 700, 900, 1200)
    for x, t, c in zip(xs, ("Task", "Seeds", "DEFT-SQP", "Best other method"), (INK2, INK2, COL[1], INK2)): g.text((x, 235), t, font=F(24, True), fill=c)
    ks = (*NAME, "g1", "shadow", "faive"); win = ", ".join(TASK[k] for k in ks if secured(k))
    for i, k in enumerate(ks):
        a, nm, b, n, un = summary(k); y = 295 + 88 * i; g.line((160, y - 14, 1760, y - 14), fill=GRID); f = (lambda v: f"+{v:.0f}°") if un == "°" else (lambda v: f"{v:.2f} %"); g.text((xs[0], y + 8), TASK[k], font=F(26), fill=INK); g.text((xs[1], y + 8), n, font=F(26), fill=INK2); g.text((xs[2], y + 6), f(a), font=F(28, a > b), fill=INK); g.text((xs[3], y + 6), f(b), font=F(28, b > a), fill=INK); g.text((xs[3] + 170, y + 10), nm, font=F(24), fill=INK2)
    g.text((160, 930), "Bold: larger mean. At this CPU time DEFT-SQP is " + (f"clearly ahead of every other method (95 % interval, paired over seeds) only on: {win}." if win else "on no task clearly ahead of every other method (95 % interval, paired over seeds)."), font=F(20), fill=INK2)
    for _ in range(1 if only else sec * FPS): write(im)

if __name__ == "__main__":
    q = argparse.ArgumentParser(); q.add_argument("--clips", default="sprint-2m:101,roller-sprint-2m:101,g1:101,faive:101,shadow:101"); q.add_argument("--preview", default="roller-sprint-2m,g1,faive"); q.add_argument("--out", default="showreel/deft_sqp_showcase.mp4"); q.add_argument("--preview-out", default="showreel/preview_splitscreen.mp4"); q.add_argument("--stills"); q.add_argument("--workers", type=int, default=4); q.add_argument("--one"); q.add_argument("--seg"); o = q.parse_args(); import imageio_ffmpeg; FF = imageio_ffmpeg.get_ffmpeg_exe()
    if o.one:                                                                     # worker: one clip into one file (or a few stills)
        from common_run import slot; keep = None if os.environ.get("PAPER_NOSLOT") else slot(); e, _, s = o.one.partition(":"); n = [0]; only = (.1, .5, .9, 1) if o.stills else None
        if not o.stills: p = subprocess.Popen([FF, "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{WID}x{HEI}", "-r", str(FPS), "-i", "-", "-c:v", "libx264", "-threads", "1", "-preset", "medium", "-crf", "18", "-pix_fmt", "yuv420p", o.seg], stdin=subprocess.PIPE)
        def write(im):
            n[0] += 1; im.save(f"{o.stills}_{e}_{n[0]}.png") if o.stills else p.stdin.write(im.tobytes())
        card(write, only) if e == "card" else split(e, int(s), write, only)
        if not o.stills: p.stdin.close(); assert p.wait() == 0
        print(e, n[0], "frames", round(n[0] / FPS, 1), "s"); sys.exit()
    C = o.clips.split(",") + ["card"]
    with tempfile.TemporaryDirectory() as tmp:
        J = [(c, f"{tmp}/{i}.mp4") for i, c in enumerate(C)]; job = lambda j: subprocess.run([sys.executable, __file__, "--one", j[0], "--seg", j[1]] + (["--stills", o.stills] if o.stills else []), stdin=subprocess.DEVNULL).returncode
        with ThreadPoolExecutor(o.workers) as ex: bad = [c for (c, _), r in zip(J, ex.map(job, J)) if r]
        assert not bad, bad
        if not o.stills:
            for out, want in ((o.out, None), (o.preview_out, {*o.preview.split(","), "card"})):
                open(f"{tmp}/l.txt", "w").writelines(f"file '{f}'\n" for c, f in J if want is None or c.split(":")[0] in want); subprocess.run([FF, "-y", "-loglevel", "error", "-f", "concat", "-safe", "0", "-i", f"{tmp}/l.txt", "-c", "copy", "-movflags", "+faststart", os.path.join(ROOT, out)], check=True); print(out)
