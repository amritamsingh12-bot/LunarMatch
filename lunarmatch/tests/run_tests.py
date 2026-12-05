"""Dependency-free test runner (works without pytest):  python tests/run_tests.py"""
import sys, os, tempfile, pathlib, inspect, traceback
sys.path.insert(0, os.path.dirname(__file__))
import test_core as T
fails = 0
for name, fn in sorted(vars(T).items()):
    if name.startswith("test_") and callable(fn):
        try:
            kwargs = {"tmp_path": pathlib.Path(tempfile.mkdtemp())} if "tmp_path" in inspect.signature(fn).parameters else {}
            fn(**kwargs); print("PASS", name)
        except Exception:
            fails += 1; print("FAIL", name); traceback.print_exc()
sys.exit(1 if fails else 0)
