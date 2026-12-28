// Bit-exact C kernel of the Microduck Arena control step (arena 0.7.0, runner version 5, MuJoCo 3.10.0).
// Mirrors arena.runner._step + arena.actuator.Servos.drive for one robot replaying an open-loop action tape,
// plus event margins (contact, joint stop, contact multiplicity) and optional simulator patches.
// tests/test_core.py compares it bit for bit with the unmodified Python runner.
#include <math.h>
#include <stdlib.h>
#include <string.h>
#include <mujoco/mujoco.h>
#define NJ 14
#define RING 7

typedef struct { double KT, KT2, R, FB, FS, LM, LE, LMS, LES, LMQ, LEQ, DS, AL, FV, EG, MP, MC, KP, VN, VD, VM; } Act;
typedef struct { double ring[RING][NJ], tau[NJ], vin; int nd, pad; } Servo;   // vin: supply voltage of the last drive
typedef struct { mjData* d; double fl[64]; Servo s; double start, comstart, mark[2]; int tip, pad; } Snap;
typedef struct { double e[3], n[3]; int kind, pad; } Pair2;        // kind 0 none, 1 edge(g1)-face(g2), 2 face(g1)-edge(g2), 3 face-face

typedef struct {
  Act a;
  int qp[NJ], dv[NJ], ac[NJ];
  int NS, freeq, trunk, FH, steps_max, floor, ncourse0;            // course geoms: ids >= ncourse0
  double L, dir[3], FG, TOL;
  int nlag, *lag; unsigned char *mark, *watch; int nlight;         // servo-delay stream, traffic-light schedule per timed step
  // events
  int nlim, *limq; double* limr;                                   // joint stops: qpos address, range [nlim][2]
  int nf, *fg, *fnv, *fvadr; double* fv; int *fnb_adr, *fnb;        // floor candidates: geom, hull vertices, hull graph (adr per vertex, -1 terminated)
  int np, *pg;                                                     // mesh pairs [np][2]
  // patches (com_finish = self_limit = ramp = 0 and max_tip >= FH: the original simulator)
  int com_finish, max_tip; double self_limit, ramp;
} Ctx;

typedef struct {                                                   // optional outputs, [substeps since t0]
  double* prog; double* marg; unsigned long long *sigA, *sigB; int* low; const int* low0; const Pair2* p2;
  double *qpos, *qvel, *gx, *gm, *con, *vin, *tau, *com; int *ncon, *clip, *src; int cap;
} Rec;

static inline double cl(double x, double lo, double hi) { x = x < lo ? lo : x; return x > hi ? hi : x; }

static double drive(const Ctx* c, mjModel* m, mjData* d, Servo* s, const double* tg, int* clip) {
  const Act* A = &c->a;
  memmove(s->ring[0], s->ring[1], (RING - 1) * NJ * sizeof(double)); memcpy(s->ring[RING - 1], tg, NJ * sizeof(double));
  const double* u = s->ring[RING - 1 - c->lag[s->nd++]];
  double r[NJ]; for (int i = 0; i < NJ; i++) r[i] = fabs(s->tau[i]);
  double S = ((r[0] + r[1]) + (r[2] + r[3])) + ((r[4] + r[5]) + (r[6] + r[7])); for (int i = 8; i < NJ; i++) S += r[i];  // numpy's pairwise sum
  double vin = A->VN - A->VD * S; if (vin < A->VM) vin = A->VM;
  double span = A->R * A->MC / vin, f[64]; for (int i = 0; i < m->nv; i++) f[i] = 0;
  for (int i = 0; i < d->nefc; i++) if (d->efc_type[i] == mjCNSTR_FRICTION_DOF) f[d->efc_id[i]] += d->efc_force[i];
  for (int i = 0; i < NJ; i++) {
    int k = c->dv[i]; double q = d->qpos[c->qp[i]], dq = d->qvel[k], du = (u[i] - q) * A->KP * A->EG, ce = A->KT * dq / vin;
    double d1 = cl(du, ce - span, ce + span), d2 = cl(d1, -A->MP, A->MP);
    if (clip) clip[i] = d2 != d1 ? 2 : d1 != du ? 1 : 0;           // 2 PWM limit, 1 current limit
    double tau = A->KT * (vin * d2) / A->R - A->KT2 * dq / A->R;
    double ext = -d->qfrc_bias[k] + d->qfrc_constraint[k] - f[k], mot = d->qfrc_actuator[k];
    double z = exp(-pow(fabs(dq) / A->DS, A->AL)), fl = A->FB + z * A->FS;
    fl = fl + fabs(ext * A->LE - mot * A->LM); fl = fl + z * fabs(ext * A->LES - mot * A->LMS);
    double qd = fabs(mot) > fabs(ext) ? A->LEQ * (ext * ext) : A->LMQ * (mot * mot);
    m->dof_frictionloss[k] = fl + z * qd; m->dof_damping[k] = A->FV; s->tau[i] = tau; d->ctrl[c->ac[i]] = tau;
  }
  s->vin = vin; return vin;
}

// ---- patched forward: contact damping B(dist) fades in over `ramp` metres instead of switching on at dist = 0
static void fwd_ramp(const mjModel* m, mjData* d, double w) {
  mj_fwdPosition(m, d);
  for (int i = 0; i < d->nefc; i++) if (d->efc_type[i] == mjCNSTR_CONTACT_PYRAMIDAL || d->efc_type[i] == mjCNSTR_CONTACT_ELLIPTIC || d->efc_type[i] == mjCNSTR_CONTACT_FRICTIONLESS) {
    double s = -d->contact[d->efc_id[i]].dist / w; d->efc_KBIP[4 * i + 1] *= s < 0 ? 0 : s > 1 ? 1 : s;
  }
  mj_fwdVelocity(m, d); mj_fwdActuation(m, d); mj_fwdAcceleration(m, d); mj_fwdConstraint(m, d);
}
static long long nstep = 0, nforward = 0;                            // physics steps and extra forward passes of this process (work counters)
void work(long long* o) { o[0] = nstep; o[1] = nforward; }
static void phys(const Ctx* c, mjModel* m, mjData* d) {
  nstep++;
  if (c->ramp <= 0) { mj_step(m, d); return; }
  fwd_ramp(m, d, c->ramp); mj_implicit(m, d);
}
static void fwd(const Ctx* c, mjModel* m, mjData* d) { nforward++; if (c->ramp <= 0) mj_forward(m, d); else fwd_ramp(m, d, c->ramp); }

int margin_count(const Ctx* c) { return 2 * c->nlim + 3 * c->nf + 2 * c->np; }

// Signed event margins of the substep just taken (collision poses = poses before integration, as MuJoCo used them).
// joint: q-lo, hi-q | floor: lowest vertex height, height of the lowest neighbour that may add a contact, facet competition | pairs: distance, multicontact angle
static void margins(const Ctx* c, const mjModel* m, mjData* d, const double* q0, double* o, int* low, const int* low0, const Pair2* p2) {
  for (int i = 0; i < c->nlim; i++) { double q = q0[c->limq[i]]; o[2 * i] = q - c->limr[2 * i]; o[2 * i + 1] = c->limr[2 * i + 1] - q; }
  o += 2 * c->nlim;
  const double *fp = d->geom_xpos + 3 * c->floor, *fm = d->geom_xmat + 9 * c->floor; double n[3] = {fm[2], fm[5], fm[8]};
  for (int g = 0; g < c->nf; g++, o += 3) {
    int id = c->fg[g]; const double *x = d->geom_xpos + 3 * id, *R = d->geom_xmat + 9 * id; double w[3], b = 0;
    for (int k = 0; k < 3; k++) { w[k] = R[k] * n[0] + R[3 + k] * n[1] + R[6 + k] * n[2]; b += n[k] * (x[k] - fp[k]); }
    o[0] = o[1] = o[2] = .05; if (low) low[g] = -1;
    if (b > m->geom_rbound[id] + .04) continue;
    const double* V = c->fv + 3 * c->fvadr[g]; int nv = c->fnv[g], best = 0; double h0 = 1e9, tol = .3 * m->geom_rbound[id];
    static double h[8192];
    for (int i = 0; i < nv; i++) { h[i] = b + V[3 * i] * w[0] + V[3 * i + 1] * w[1] + V[3 * i + 2] * w[2]; if (h[i] < h0) h0 = h[i], best = i; }
    int ref = low0 ? low0[g] : best; if (ref < 0) ref = best;
    o[0] = h0; if (low) low[g] = best;
    const int* nb = c->fnb + c->fnb_adr[c->fvadr[g] + ref];
    for (; *nb >= 0; nb++) {                                       // mjc_PlaneConvex: only hull neighbours farther than 0.3 rbound from the first contact point
      const double *a = V + 3 * *nb, *z = V + 3 * ref; double e = 0; for (int k = 0; k < 3; k++) { double q = a[k] - z[k] + .5 * h[ref] * w[k]; e += q * q; }
      if (sqrt(e) >= tol && h[*nb] < o[1]) o[1] = h[*nb];
    }
    for (int i = 0; i < nv; i++) {                                 // facet competition: a vertex well away from the reference one becomes the lowest
      double e = 0; for (int k = 0; k < 3; k++) { double q = V[3 * i + k] - V[3 * ref + k]; e += q * q; }
      if (e >= tol * tol && h[i] - h[ref] < o[2]) o[2] = h[i] - h[ref];
    }
  }
  for (int p = 0; p < c->np; p++, o += 2) {
    int g1 = c->pg[2 * p], g2 = c->pg[2 * p + 1]; double best = 1e9;
    for (int i = 0; i < d->ncon; i++) if (d->contact[i].geom1 == g1 && d->contact[i].geom2 == g2 && d->contact[i].dist < best) best = d->contact[i].dist;
    if (best > 1e8) {
      const double *x = d->geom_xpos + 3 * g1, *y = d->geom_xpos + 3 * g2; double e = 0; for (int k = 0; k < 3; k++) e += (x[k] - y[k]) * (x[k] - y[k]);
      best = sqrt(e) > m->geom_rbound[g1] + m->geom_rbound[g2] + .02 ? .02 : mj_geomDistance(m, d, g1, g2, .02, NULL);
      if (best < 1e-13) best = 1e-13;
    } else if (best > -1e-13) best = -1e-13;
    o[0] = best; o[1] = .05;
    if (p2 && p2[p].kind) {
      const double *R1 = d->geom_xmat + 9 * g1, *R2 = d->geom_xmat + 9 * g2, *A = p2[p].kind == 2 ? R2 : R1, *B = p2[p].kind == 2 ? R1 : R2; double u[3], v[3], q = 0;
      for (int k = 0; k < 3; k++) { u[k] = A[3 * k] * p2[p].e[0] + A[3 * k + 1] * p2[p].e[1] + A[3 * k + 2] * p2[p].e[2]; v[k] = B[3 * k] * p2[p].n[0] + B[3 * k + 1] * p2[p].n[1] + B[3 * k + 2] * p2[p].n[2]; q += u[k] * v[k]; }
      if (p2[p].kind == 3) { double z[3]; mju_cross(z, u, v); o[1] = -(.0016 - atan2(mju_norm3(z), -q)); } else o[1] = -(.00159999931 - fabs(q));   // <0: second contact exists
    }
  }
}

static unsigned long long mix(unsigned long long h, unsigned long long x) { h ^= x + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2); return h * 0xff51afd7ed558ccdULL; }

static void record(const Ctx* c, mjModel* m, mjData* d, Rec* r, int k, const double* q0, double prog) {
  if (r->prog) r->prog[k] = prog;
  if (r->marg) margins(c, m, d, q0, r->marg + (size_t)k * margin_count(c), r->low ? r->low + k * c->nf : NULL, r->low0 ? r->low0 + k * c->nf : NULL, r->p2 ? r->p2 + k * c->np : NULL);
  if (r->sigA) {                                                   // A: which geom pairs touch, which stops are active. B: also how many contacts each pair has
    unsigned long long a = 7, b = 7; int cnt[50];
    for (int i = 0; i < d->ncon; i++) { cnt[i] = 1; for (int j = 0; j < i; j++) if (d->contact[j].geom1 == d->contact[i].geom1 && d->contact[j].geom2 == d->contact[i].geom2) { cnt[j]++; cnt[i] = 0; break; } }
    for (int i = 0; i < d->ncon; i++) if (cnt[i]) { unsigned long long p = 1000ULL * d->contact[i].geom1 + d->contact[i].geom2; a = mix(a, p); b = mix(b, p * 64 + cnt[i]); }
    for (int i = 0; i < c->nlim; i++) { double q = q0[c->limq[i]]; if (q < c->limr[2 * i]) a = mix(a, 100000 + i), b = mix(b, 100000 + i); if (q > c->limr[2 * i + 1]) a = mix(a, 200000 + i), b = mix(b, 200000 + i); }
    r->sigA[k] = a; r->sigB[k] = b;
  }
  if (r->qpos) memcpy(r->qpos + (size_t)k * m->nq, q0, m->nq * sizeof(double));
  if (r->qvel) memcpy(r->qvel + (size_t)k * m->nv, d->qvel, m->nv * sizeof(double));
  if (r->gx) memcpy(r->gx + (size_t)k * 3 * m->ngeom, d->geom_xpos, 3 * m->ngeom * sizeof(double));
  if (r->gm) memcpy(r->gm + (size_t)k * 9 * m->ngeom, d->geom_xmat, 9 * m->ngeom * sizeof(double));
  if (r->com) memcpy(r->com + 3 * k, d->subtree_com + 3 * c->trunk, 3 * sizeof(double));
  if (r->ncon) r->ncon[k] = d->ncon;
  if (r->con) for (int i = 0; i < d->ncon && i < 50; i++) { double* o = r->con + ((size_t)k * 50 + i) * 4; mjtNum f[6]; mj_contactForce(m, d, i, f); o[0] = d->contact[i].geom1; o[1] = d->contact[i].geom2; o[2] = d->contact[i].dist; o[3] = f[0]; }
}

static double dot3(const double* a, const double* b) { return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]; }

void snap_init(Snap* s, const mjModel* m) { s->d = mj_makeData(m); }
void snap_free(Snap* s) { mj_deleteData(s->d); s->d = NULL; }
static void save(const mjModel* m, const mjData* d, const Snap* w, Snap* o) { mj_copyData(o->d, m, d); memcpy(o->fl, m->dof_frictionloss, m->nv * sizeof(double)); o->s = w->s; o->start = w->start; o->comstart = w->comstart; o->mark[0] = w->mark[0]; o->mark[1] = w->mark[1]; o->tip = w->tip; }
static void load(const Ctx* c, mjModel* m, mjData* d, const Snap* s, Snap* w) { mj_copyData(d, m, s->d); memcpy(m->dof_frictionloss, s->fl, m->nv * sizeof(double)); for (int i = 0; i < NJ; i++) m->dof_damping[c->dv[i]] = c->a.FV; mjData* k = w->d; *w = *s; w->d = k; }

// Status: 0 finish, 1 fall, 2 caught, 3 cap or time limit, 4 numerical failure, 5 forbidden self-contact force, 6 stopped at `t1` as asked.
// T: joint targets [n][14] (last row repeats). keep: snapshots keep[t] for t0 < t (state before step t). out: ticks (continuous), steps, last progress, max self-contact force.
int roll(const Ctx* c, mjModel* m, mjData* d, const Snap* from, const double* T, int n, int t0, int t1, double cap, Snap* keep, int nkeep, Rec* r, double* out) {
  Snap w; w.d = NULL; load(c, m, d, from, &w); double q0[128], pre = 0, x = 0, cx = 0; int k = 0; out[0] = out[2] = out[3] = 0;
  for (int t = t0;; t++) {
    if (keep && t > t0 && t < nkeep) save(m, d, &w, keep + t);
    out[1] = t; if (t >= t1) return 6;
    if (t == c->NS) { w.start = dot3(c->dir, d->qpos + c->freeq); w.comstart = dot3(c->dir, d->subtree_com + 3 * c->trunk); }
    int g = t - c->NS; if (g >= c->steps_max || (g > 0 && 4. * g > cap)) return 3;
    const double* tg = T + NJ * (t < n ? t : n - 1); int cross = 0; double v = 0;
    if (g >= 0) { pre = dot3(c->dir, d->qpos + c->freeq) - w.start; if (g == 0) cx = 0; }
    for (int b = 0; b < 4; b++, k++) {
      int rec = r && k < r->cap; if (rec && r->src) r->src[k] = 0;
      double vin = drive(c, m, d, &w.s, tg, rec && r->clip ? r->clip + NJ * k : NULL);
      if (rec && r->vin) r->vin[k] = vin; if (rec && r->tau) memcpy(r->tau + NJ * k, w.s.tau, sizeof w.s.tau);
      memcpy(q0, d->qpos, m->nq * sizeof(double)); phys(c, m, d);
      x = dot3(c->dir, d->qpos + c->freeq) - w.start; if (rec) record(c, m, d, r, k, q0, c->com_finish ? dot3(c->dir, d->subtree_com + 3 * c->trunk) - w.comstart : x);
      if (g >= 0 && !cross) {
        if (!c->com_finish) { if (x >= c->L) { cross = 1; double e = x - pre; v = 4 * g + b + 1 - (x - c->L) / (e > 1e-9 ? e : 1e-9); } pre = x; }
        else { double y = dot3(c->dir, d->subtree_com + 3 * c->trunk) - w.comstart; if (y >= c->L) { cross = 1; double e = y - cx; v = 4 * g + b - (y - c->L) / (e > 1e-9 ? e : 1e-9); } cx = y; }
      }
      if (c->self_limit > 0 || (r && r->con)) for (int i = 0; i < d->ncon; i++) if (d->contact[i].geom1 < c->ncourse0 && d->contact[i].geom2 < c->ncourse0) { mjtNum f[6]; mj_contactForce(m, d, i, f); if (f[0] > out[3]) out[3] = f[0]; }
    }
    drive(c, m, d, &w.s, tg, NULL); fwd(c, m, d); out[1] = t + 1; out[2] = x;
    for (int i = 0; i < m->nq; i++) if (!isfinite(d->qpos[i])) return 4;
    if (d->warning[mjWARN_BADQPOS].number || d->warning[mjWARN_BADQVEL].number || d->warning[mjWARN_BADQACC].number) return 4;
    if (g < 0) continue;
    if (c->self_limit > 0 && out[3] > c->self_limit) return 5;
    w.tip = -d->xmat[9 * c->trunk + 8] > c->FG ? w.tip + 1 : 0; if (w.tip >= c->FH) return 1;
    if (c->nlight) {
      const double* h = d->qpos + c->freeq;
      if (c->mark[g]) { w.mark[0] = h[0]; w.mark[1] = h[1]; } else if (c->watch[g] && hypot(h[0] - w.mark[0], h[1] - w.mark[1]) > c->TOL) return 2;
    }
    if (cross) { if (w.tip > c->max_tip) return 1; out[0] = v; if (keep && t + 1 < nkeep) save(m, d, &w, keep + t + 1); return 0; }
  }
}

// One control step from a perturbed snapshot. dx: tangent [2 nv] (qpos in dof coordinates, qvel), d1/d2: change of the targets of steps t-1 and t-2 still in the delay ring.
// y: tangent difference to the state in `next`. marg: event margins [4][margin_count]. Used by the one-step multiple-shooting linearisation.
void one_step(const Ctx* c, mjModel* m, mjData* d, const Snap* s, const double* dx, const double* d1, const double* d2, const double* tg, const Snap* next, double* y, Rec* r) {
  Snap w; w.d = NULL; load(c, m, d, s, &w); double q0[128];
  mj_integratePos(m, d->qpos, dx, 1); for (int i = 0; i < m->nv; i++) d->qvel[i] += dx[m->nv + i];
  for (int i = 0; i < NJ; i++) { for (int k = 0; k < 2; k++) w.s.ring[k][i] += d2[i]; for (int k = 2; k < RING; k++) w.s.ring[k][i] += d1[i]; }   // 5 pushes per control step
  if (w.s.nd > 0) {                                                // the servo update that closed the previous step also sees the perturbed state (its voltage and friction loss are kept)
    const Act* A = &c->a; const double* u = w.s.ring[RING - 1 - c->lag[w.s.nd - 1]]; double vin = w.s.vin, span = A->R * A->MC / vin;
    for (int i = 0; i < NJ; i++) {
      double dq = d->qvel[c->dv[i]], ce = A->KT * dq / vin, du = cl(cl((u[i] - d->qpos[c->qp[i]]) * A->KP * A->EG, ce - span, ce + span), -A->MP, A->MP);
      w.s.tau[i] = A->KT * (vin * du) / A->R - A->KT2 * dq / A->R; d->ctrl[c->ac[i]] = w.s.tau[i];
    }
  }
  fwd(c, m, d);
  for (int b = 0; b < 4; b++) { drive(c, m, d, &w.s, tg, NULL); memcpy(q0, d->qpos, m->nq * sizeof(double)); phys(c, m, d); if (r) record(c, m, d, r, b, q0, c->com_finish ? dot3(c->dir, d->subtree_com + 3 * c->trunk) - w.comstart : dot3(c->dir, d->qpos + c->freeq) - w.start); }
  mj_differentiatePos(m, y, 1, next->d->qpos, d->qpos); for (int i = 0; i < m->nv; i++) y[m->nv + i] = d->qvel[i] - next->d->qvel[i];
}
// closed-loop roll-out: tape a (float32) + clipped feedback K_t (x_t - xref_t) from step t0; writes the float32 actions actually applied
int roll_fb(const Ctx* c, mjModel* m, mjData* d, const Snap* from, const float* a, const double* pose, int n, int t0, int t1, const Snap* ref, const double* xoff, const double* K, int nx, double gain, double clip, float* b) {
  Snap w; w.d = NULL; load(c, m, d, from, &w); double z[256], p1[NJ] = {0}, p2[NJ] = {0}, tg[NJ]; int nv = m->nv;
  for (int t = t0; t < t1; t++) {
    int e = t < n ? t : n - 1; mj_differentiatePos(m, z, 1, ref[t].d->qpos, d->qpos); for (int i = 0; i < nv; i++) z[nv + i] = d->qvel[i] - ref[t].d->qvel[i];
    for (int i = 0; i < NJ; i++) z[2 * nv + i] = p1[i], z[2 * nv + NJ + i] = p2[i];
    if (xoff) for (int i = 0; i < nx; i++) z[i] -= xoff[(size_t)(t - t0) * nx + i];
    for (int i = 0; i < NJ; i++) {
      double u = 0; const double* k = K + ((size_t)(t - t0) * NJ + i) * nx; for (int j = 0; j < nx; j++) u += k[j] * z[j];
      u = cl(-gain * u, -clip, clip); if (!isfinite(u)) return 1; b[NJ * t + i] = (float)(a[NJ * e + i] + u);
    }
    for (int i = 0; i < NJ; i++) { p2[i] = p1[i]; p1[i] = (double)b[NJ * t + i] - (double)a[NJ * e + i]; tg[i] = pose[i] + (double)b[NJ * t + i]; }
    for (int q = 0; q < 4; q++) { drive(c, m, d, &w.s, tg, NULL); phys(c, m, d); }
    drive(c, m, d, &w.s, tg, NULL); fwd(c, m, d);
  }
  return 0;
}
// Causal bounds for the desaturation: replays T from `from` (step t0) and collects, for the target of every step t and joint j, over exactly those servo updates that
// read it from the delay ring, lo = smallest and hi = largest target at which the current/PWM limit starts. use: number of updates, act: number of updates inside the limits.
int desat_bounds(const Ctx* c, mjModel* m, mjData* d, const Snap* from, const double* T, int n, int t0, double* lo, double* hi, int* use, int* act) {
  Snap w; w.d = NULL; load(c, m, d, from, &w); const Act* A = &c->a; int src[RING]; for (int i = 0; i < RING; i++) src[i] = -1;
  for (int i = 0; i < n * NJ; i++) lo[i] = 1e30, hi[i] = -1e30, use[i] = act[i] = 0;
  for (int t = t0; t < n; t++) for (int b = 0; b < 5; b++) {
    memmove(src, src + 1, (RING - 1) * sizeof(int)); src[RING - 1] = t; int u = src[RING - 1 - c->lag[w.s.nd]]; double q[NJ], dq[NJ]; const double* tg = T + NJ * t;
    for (int i = 0; i < NJ; i++) q[i] = d->qpos[c->qp[i]], dq[i] = d->qvel[c->dv[i]];
    int clip[NJ]; double vin = drive(c, m, d, &w.s, tg, clip), span = A->R * A->MC / vin, g = A->KP * A->EG;
    if (u >= 0) for (int i = 0; i < NJ; i++) {
      double ce = A->KT * dq[i] / vin, l = q[i] + fmax(-A->MP, fmin(ce - span, A->MP)) / g, h = q[i] + fmin(A->MP, fmax(ce + span, -A->MP)) / g; int k = NJ * u + i;
      if (l < lo[k]) lo[k] = l; if (h > hi[k]) hi[k] = h; use[k]++; act[k] += !clip[i];
    }
    if (b < 4) phys(c, m, d); else fwd(c, m, d);
  }
  return 0;
}
// overwrite the servo state of a snapshot (used once, to import the reset state from the Python runner)
void snap_set(Snap* s, const mjModel* m, const mjData* d, const double* ring, const double* tau) { mj_copyData(s->d, m, d); memcpy(s->fl, m->dof_frictionloss, m->nv * sizeof(double)); memcpy(s->s.ring, ring, sizeof s->s.ring); memcpy(s->s.tau, tau, sizeof s->s.tau); s->s.nd = 0; s->s.vin = 0; s->start = s->comstart = s->mark[0] = s->mark[1] = 0; s->tip = 0; }
void snap_copy(Snap* o, const mjModel* m, const Snap* s) { mjData* k = o->d; *o = *s; o->d = k; mj_copyData(o->d, m, s->d); }
int sizeof_snap(void) { return sizeof(Snap); }
