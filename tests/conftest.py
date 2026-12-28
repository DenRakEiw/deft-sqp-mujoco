"""The older test files are scripts with command-line arguments; pytest runs them as subprocesses through test_scripts.py instead of importing them."""
collect_ignore = ["test_ccd.py", "test_chain.py", "test_core.py", "test_desat.py", "test_g1.py", "test_g1_speed.py", "test_hand_control.py", "test_shadow.py"]
