"""Exact causal desaturation of an action tape under a delayed, current- and voltage-limited servo.

The target of control step t reaches the motor only through the servo updates that read it from the delay ring. If a value lies outside the linear range of ALL of
those updates, the torque does not depend on it: it is moved to the nearest edge of that range (one float32 step outside, so that every update stays saturated).
Requires that the delay sequence is fixed and does not depend on the state. `desaturate` compares every substep state bit by bit with the original run and
returns the original tape if a single bit differs (reported as fallback).
"""
import ctypes as C
import numpy as np
from env_wrap import NJ, P_, ptr

def bounds(P, a, t0=0):
    """lo, hi: action range outside which step t's value has no effect; use / active: number of servo updates that read it / that are not saturated"""
    n = len(a); T = P.targets(a); lo, hi = np.zeros((n, NJ)), np.zeros((n, NJ)); use, act = np.zeros((n, NJ), np.int32), np.zeros((n, NJ), np.int32)
    P.L.desat_bounds(C.byref(P.c), P.ma, P.da, C.byref(P.snaps[t0]), ptr(T), n, t0, ptr(lo), ptr(hi), ptr(use), ptr(act)); return lo - P.gpose, hi - P.gpose, use, act

def clamp(P, a, t0=0):
    """The desaturated tape without the replay check"""
    a = np.asarray(a, dtype=np.float32); lo, hi, use, _ = bounds(P, a, t0); f = np.float32
    l, h = np.nextafter(lo.astype(f), f(-np.inf)), np.nextafter(hi.astype(f), f(np.inf)); l, h = np.nextafter(l, f(-np.inf)), np.nextafter(h, f(np.inf))
    b = np.where(use > 0, np.clip(a, l, h), a).astype(f); b[:t0] = a[:t0]; return b

def trace(P, a):
    r = P.rec(4 * len(a), "qpos", "qvel", "tau", "vin", "clip"); return P.roll(a, rec=r), r

def difference(P, a, b):
    """largest absolute difference of all recorded states, torques and voltages of two tapes (0.0 = bit-identical), finish time included"""
    (x, p), (y, q) = trace(P, a), trace(P, b); d = max(float(np.abs(getattr(p, k) - getattr(q, k)).max()) for k in ("qpos", "qvel", "tau", "vin"))
    return d if (x.status, x.v, x.n) == (y.status, y.v, y.n) else float("inf")

def desaturate(P, a, check=True):
    """-> (tape, info). info: fallback, difference, share of values without any effect before, share of clipped servo updates"""
    a = np.asarray(a, dtype=np.float32); b = clamp(P, a); _, _, use, act = bounds(P, a); u = use > 0
    info = dict(dead=float((act[u] == 0).mean()), clipped_updates=float(1 - act.sum() / use.sum()), max_abs_before=float(np.abs(a).max()), max_abs_after=float(np.abs(b).max()), difference=0.0, fallback=False)
    if check:
        info["difference"] = difference(P, a, b)
        if info["difference"] != 0.0: return a, dict(info, fallback=True)
    return b, info
