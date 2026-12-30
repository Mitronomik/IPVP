"""Recompute locked analysis with the missing standard library import supplied."""
import json
import runpy

if __name__ == '__main__':
    runpy.run_path("analyze.py", init_globals={"json": json}, run_name="__main__")
