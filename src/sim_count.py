"""Counts every physics step that Python code runs through mujoco.mj_step (G1 and hands; the Microduck kernel counts its own steps in C, arena_step.c)."""
import mujoco
N = [0, 0]                                                                   # physics steps, separate forward passes (always 0 here)
_step = mujoco.mj_step
def mj_step(m, d, nstep=1): N[0] += nstep; _step(m, d, nstep)
def install(): mujoco.mj_step = mj_step
def work(): return N[0], N[1]
