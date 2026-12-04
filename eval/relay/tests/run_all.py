#!/usr/bin/env python3
"""Plain test runner (pytest is not installed in the image).

  python tests/run_all.py            # all tests
  python tests/run_all.py chat pax   # only tests whose name contains one of the words

Runs every test_* function of tests/test_unit.py and tests/test_integration.py in file order and
prints PASS/FAIL per test; exit code 1 if anything failed. Integration tests start the mock upstream
and the relay as subprocesses on free ports >= 18800 and stop them at the end.
"""
from __future__ import annotations

import importlib
import inspect
import os
import sys
import time
import traceback
import warnings

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)
warnings.filterwarnings("ignore")

MODULES = ["test_unit", "test_integration"]


def main() -> int:
    words = sys.argv[1:]
    tests = []
    for mod_name in MODULES:
        mod = importlib.import_module(mod_name)
        fns = [(inspect.getsourcelines(f)[1], n, f) for n, f in vars(mod).items()
               if n.startswith("test_") and inspect.isfunction(f) and f.__module__ == mod.__name__]
        for _, n, f in sorted(fns):
            full = "%s.%s" % (mod_name, n)
            if not words or any(w in full for w in words):
                tests.append((full, f))
    failed = []
    t_all = time.time()
    for name, fn in tests:
        t0 = time.time()
        try:
            fn()
            print("PASS %-75s %6.1fs" % (name, time.time() - t0), flush=True)
        except Exception:  # noqa: BLE001
            failed.append(name)
            print("FAIL %-75s %6.1fs" % (name, time.time() - t0), flush=True)
            traceback.print_exc()
    try:
        import harness
        if harness._H is not None:
            harness._H.stop()
    except Exception:  # noqa: BLE001
        pass
    print("\n%d passed, %d failed in %.1fs" % (len(tests) - len(failed), len(failed), time.time() - t_all))
    for n in failed:
        print("  failed:", n)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
