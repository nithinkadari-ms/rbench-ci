"""Runs crates/contextual-py/tests/smoke.py with forward-slash temporary paths.

smoke.py writes Windows paths into TOML basic strings ("C:\\Users\\..."), where `\\U` is an
escape, so on Windows the config does not parse and the smoke test stops at its first line.
This wrapper changes only that: temporary folders come back with forward slashes (which
Windows accepts) and the path variables it reads are given with forward slashes too. Run
after the unchanged smoke.py has failed, to see whether anything else breaks on the platform.
"""

import importlib.util
import os
import sys
import tempfile


def main():
    smoke_path = os.path.abspath(sys.argv[1])
    for key in ("CONTEXTUAL_MODELS_DIR", "CONTEXTUAL_DOCX_RENDERER", "CONTEXTUAL_PPTX_RENDERER"):
        if os.environ.get(key):
            os.environ[key] = os.environ[key].replace("\\", "/")
    original = tempfile.mkdtemp

    def mkdtemp(*args, **kwargs):
        return original(*args, **kwargs).replace("\\", "/")

    tempfile.mkdtemp = mkdtemp
    spec = importlib.util.spec_from_file_location("smoke", smoke_path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module.main()


if __name__ == "__main__":
    main()
