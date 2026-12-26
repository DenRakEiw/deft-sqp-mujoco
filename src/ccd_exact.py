"""The discrete contact rules of MuJoCo 3.10.0 (native CCD, multiccd on, the default since 3.8.0): how many contacts a mesh pair gets, and why.

Mesh-mesh (engine_collision_gjk.c, multicontact()): further contacts exist iff the final EPA face touches a face pair closer than 1.6e-3 rad to anti-parallel
(dot < -0.99999872) or an edge whose |sine| to the opposing face is below 1.59999931e-3 AND that edge runs over the face polygon; penetration depth plays no role.
Plane-mesh (engine_collision_convex.c, mjc_PlaneConvex): the lowest hull vertex, plus those of its hull NEIGHBOURS that are below the plane and at least
0.3 * rbound away from the first contact point, at most 3 contacts.
`final_face` reads the engine's own final EPA face from its public mjc_ccd entry point; `decide` and `plane_contacts` are independent ports of the rules.
"""
import ctypes as C, os
import numpy as np, mujoco
from env_wrap import hull

FACE_TOL, EDGE_TOL, FACE_RAD, PLANE_FAC, PLANE_MAX = 0.99999872, 0.00159999931, 1.6e-3, 0.3, 3
assert mujoco.__version__ == "3.10.0" and mujoco.mjMAXCONPAIR == 50, "structure layouts below are those of MuJoCo 3.10.0"
_l = C.CDLL(os.path.join(os.path.dirname(mujoco.__file__), "libmujoco.so.3.10.0"))

class _Vx(C.Structure): _fields_ = [("v", C.c_double * 3), ("v1", C.c_double * 3), ("v2", C.c_double * 3), ("i1", C.c_int), ("i2", C.c_int)]
class _Cfg(C.Structure): _fields_ = [("it", C.c_int), ("tol", C.c_double), ("mc", C.c_int), ("cut", C.c_double), ("buf", C.c_void_p)]
class _Sta(C.Structure):
    _fields_ = [("dist", C.c_double), ("x1", C.c_double * 150), ("x2", C.c_double * 150), ("nx", C.c_int), ("mi", C.c_int), ("tol", C.c_double), ("mc", C.c_int), ("cut", C.c_double),
                ("gi", C.c_int), ("ei", C.c_int), ("es", C.c_int), ("sx", _Vx * 4), ("ns", C.c_int), ("pad", C.c_char * 4096)]
_l.mjc_ccd.restype = C.c_double; _l.mjc_ccd.argtypes = [C.c_void_p] * 4
_l.mjc_initCCDObj.argtypes = [C.c_void_p, C.c_void_p, C.c_void_p, C.c_int, C.c_double]; _l.mjc_initCCDObj.restype = None
_FD = np.dtype([("verts", "i4"), ("adj", "i4", 3), ("v", "f8", 3), ("d2", "f8"), ("index", "i4"), ("p", "i4")]); _VD = np.dtype([("v", "f8", 3), ("v1", "f8", 3), ("v2", "f8", 3), ("i1", "i4"), ("i2", "i4")])
assert _FD.itemsize == 56 and _VD.itemsize == 80
_buf = None

def final_face(m, d, g1, g2):
    """Runs the unmodified engine routine on a private buffer: -> (signed distance, vertices of geom 1, vertices of geom 2) of the final EPA face, None if apart"""
    global _buf
    N = int(m.opt.ccd_iterations); nb = 80 * (5 + N) + 56 * 6 * N + 8 * 6 * N + 400
    if _buf is None or len(_buf) < nb // 8 + 64: _buf = np.zeros(nb // 8 + 64)
    _buf[:] = 0; o1, o2 = (C.c_char * 8192)(), (C.c_char * 8192)()
    _l.mjc_initCCDObj(o1, m._address, d._address, g1, 0.0); _l.mjc_initCCDObj(o2, m._address, d._address, g2, 0.0)
    st, cf = _Sta(), _Cfg(N, m.opt.ccd_tolerance, 1, 0.0, _buf.ctypes.data); r = _l.mjc_ccd(C.byref(cf), C.byref(st), o1, o2)
    if not r < 0: return r, None, None
    raw = _buf.view("u1"); V = raw[:80 * (5 + N)].view(_VD); F = raw[80 * (5 + N):80 * (5 + N) + 56 * 6 * N].view(_FD); F = F[F["d2"] > 0]
    if not len(F): return r, None, None
    a = int(F["verts"][np.argmin(np.abs(np.sqrt(F["d2"]) + r))]); ix = (a & 1023, (a >> 10) & 1023, (a >> 20) & 1023)
    return r, [int(V[i]["i1"]) for i in ix], [int(V[i]["i2"]) for i in ix]

class Mesh:
    """Vertices, polygon normals, polygons and vertex -> polygon map of a mesh geom (mesh frame)"""
    def __init__(s, m, g):
        k = int(m.geom_dataid[g]); a, n = m.mesh_vertadr[k], m.mesh_vertnum[k]; s.V = m.mesh_vert[a:a + n].astype(float); p, q = m.mesh_polyadr[k], m.mesh_polynum[k]
        s.N = m.mesh_polynormal[p:p + q].astype(float); s.P = [m.mesh_polyvert[m.mesh_polyvertadr[i]:m.mesh_polyvertadr[i] + m.mesh_polyvertnum[i]].copy() for i in range(p, p + q)]
        s.M = [m.mesh_polymap[m.mesh_polymapadr[i]:m.mesh_polymapadr[i] + m.mesh_polymapnum[i]].tolist() for i in range(a, a + n)]

def feature(I):
    """distinct vertices of one geom on the EPA face, in the engine's order: 1 vertex, 2 edge, 3 face"""
    a, b, c = I
    if a != b: return (a, b) if c in (a, b) else (a, b, c)
    return (a, c) if a != c else (a,)
def _faces(M, f):
    if len(f) == 1: return M.M[f[0]]
    e = [x for x in M.M[f[0]] if x in M.M[f[1]]][:2]; return e if len(f) == 2 else [x for x in e if x in M.M[f[2]]][:1]
def _edges(M, f):
    if len(f) == 2: return [(f[0], f[1])]
    r = []
    for i in M.M[f[0]]: p = M.P[i].tolist(); r.append((f[0], p[p.index(f[0]) - 1]))
    return r
def candidates(M1, M2, I1, I2):
    """pairs the engine tests for this EPA face, in its order: ('FF', face1, face2), ('EF', edge1, face2), ('FE', face1, edge2)"""
    f1, f2 = feature(I1), feature(I2); a, b = _faces(M1, f1), _faces(M2, f2); r = [("FF", i, j) for i in a for j in b]
    if len(f1) < 3 and len(f1) <= len(f2): r += [("EF", e, j) for j in b for e in _edges(M1, f1)]
    elif len(f2) < 3: r += [("FE", i, e) for i in a for e in _edges(M2, f2)]
    return r
def _vec(c, M1, M2):
    k, p, q = c
    if k == "FF": return M1.N[p], M2.N[q]
    if k == "EF": e = M1.V[p[1]] - M1.V[p[0]]; return e / np.linalg.norm(e), M2.N[q]
    e = M2.V[q[1]] - M2.V[q[0]]; return M1.N[p], e / np.linalg.norm(e)
def angle(c, M1, M2, R1, R2):
    """signed distance in rad to the engine's threshold: > 0 = aligned closely enough for further contacts"""
    u, v = _vec(c, M1, M2); u, v = R1 @ u, R2 @ v
    return FACE_RAD - np.arctan2(np.linalg.norm(np.cross(u, v)), -(u @ v)) if c[0] == "FF" else EDGE_TOL - abs(u @ v)
def overlap(c, M1, M2, R1, R2, x1, x2):
    """length of the edge above the face polygon in m (< 0: misses); None for face pairs"""
    k, p, q = c
    if k == "FF": return None
    if k == "EF": A, B, n = M1.V[list(p)] @ R1.T + x1, M2.V[M2.P[q]] @ R2.T + x2, R2 @ M2.N[q]
    else: A, B, n = M2.V[list(q)] @ R2.T + x2, M1.V[M1.P[p]] @ R1.T + x1, R1 @ M1.N[p]
    lo, hi, L = 0.0, 1.0, np.linalg.norm(A[1] - A[0])
    for i in range(len(B)):
        t = np.cross(n, B[(i + 1) % len(B)] - B[i]); t /= np.linalg.norm(t); s0, s1 = (A[0] - B[i]) @ t, (A[1] - B[i]) @ t
        if abs(s1 - s0) < 1e-15:
            if s0 < 0: return s0
            continue
        z = -s0 / (s1 - s0)
        if s1 > s0: lo = max(lo, z)
        else: hi = min(hi, z)
    return (hi - lo) * L

def decide(M1, M2, I1, I2, R1, R2, x1, x2):
    """-> dict(multi: further contacts predicted, angle: signed threshold distance in rad of the deciding (else the closest) pair, aligned: angle test alone, pair, overlap)"""
    L = candidates(M1, M2, I1, I2); al = [angle(c, M1, M2, R1, R2) for c in L]
    for c, a in zip(L, al):
        if a > 0: o = overlap(c, M1, M2, R1, R2, x1, x2); return dict(multi=o is None or o > 0, aligned=True, angle=a, pair=c, overlap=o)
    i = int(np.argmax(al)) if al else -1; return dict(multi=False, aligned=False, angle=al[i] if al else -9.0, pair=L[i] if al else None, overlap=None)

class Rules:
    """Rule evaluation on MjData whose geom poses are the ones the collision pass used."""
    def __init__(s, m): s.m, s._m, s._h = m, {}, {}
    def mesh(s, g):
        if g not in s._m: s._m[g] = Mesh(s.m, g)
        return s._m[g]
    def pair(s, d, g1, g2):
        _, I1, I2 = final_face(s.m, d, g1, g2)
        return None if I1 is None else decide(s.mesh(g1), s.mesh(g2), I1, I2, d.geom_xmat[g1].reshape(3, 3), d.geom_xmat[g2].reshape(3, 3), d.geom_xpos[g1], d.geom_xpos[g2])
    def row(s, d, g1, g2):
        """(kind, e, n, predicted multi) for the kernel's angle margin: 1 edge of geom 1 on a face of geom 2, 2 the reverse, 3 face-face"""
        if min(s.m.geom_dataid[g1], s.m.geom_dataid[g2]) < 0: return None                      # analytic shape (cylinder patch): no mesh rule
        o = s.pair(d, g1, g2)
        if o is None or o["pair"] is None or (o["aligned"] and not o["multi"]): return None
        k = {"EF": 1, "FE": 2, "FF": 3}[o["pair"][0]]; u, v = _vec(o["pair"], s.mesh(g1), s.mesh(g2)); return (k, *((v, u) if k == 2 else (u, v)), o["multi"])
    def plane_contacts(s, d, plane, g):
        """predicted number of plane-mesh contacts (0..3)"""
        if g not in s._h: s._h[g] = hull(s.m, g)
        V, _, nb = s._h[g]; R = d.geom_xmat[g].reshape(3, 3); n = d.geom_xmat[plane].reshape(3, 3)[:, 2]; X = V @ R.T + d.geom_xpos[g]; h = (X - d.geom_xpos[plane]) @ n; i = int(h.argmin())
        if h[i] > 0: return 0
        p, tol = [X[i] - .5 * h[i] * n], PLANE_FAC * s.m.geom_rbound[g]
        for j in nb[i]:                                                                       # engine order; distance is measured to the FIRST contact point
            if len(p) >= PLANE_MAX: break
            if h[j] < 0 and np.linalg.norm(X[j] - p[0]) >= tol: p.append(X[j] - .5 * h[j] * n)
        return len(p)
