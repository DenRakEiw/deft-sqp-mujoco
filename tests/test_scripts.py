"""pytest entry for the script-style tests: every part runs in its own process (one process works on one robot only). In parallel: pytest -n 8 tests/ (pytest-xdist)"""
import os, subprocess, sys
import pytest
HERE = os.path.dirname(os.path.abspath(__file__)); EVENTS = ("sprint-2m", "roller-sprint-2m", "hill-climb-1m5", "sock-heist-6m")
CASES = [(f, e, "") for f in ("test_core", "test_desat", "test_ccd", "test_chain") for e in EVENTS] + [("test_g1", k, "") for k in ("replay", "desat", "inward", "chain")] + [("test_g1_speed", None, "")] \
    + [("test_shadow", k, h) for h in ("shadow", "faive") for k in ("gap", "replay", "desat", "chain")] + [("test_hand_control", None, h) for h in ("shadow", "faive")]
@pytest.mark.parametrize("script,arg,hand", CASES, ids=lambda x: x or "-")
def test_script(script, arg, hand):
    p = subprocess.run([sys.executable, f"{HERE}/{script}.py", *([arg] if arg else [])], capture_output=True, text=True, stdin=subprocess.DEVNULL, env={**os.environ, "OMP_NUM_THREADS": "1", **({"HAND": hand} if hand else {})}); print(p.stdout); assert p.returncode == 0, p.stdout[-2000:] + p.stderr[-3000:]
