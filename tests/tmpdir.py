"""Temporary directories for tests, created inside the project (``<repo>/.tmp``), never in the
system temp folder."""

import os
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TMP_ROOT = os.path.join(ROOT, ".tmp")


def project_tempdir() -> tempfile.TemporaryDirectory:
    os.makedirs(TMP_ROOT, exist_ok=True)
    return tempfile.TemporaryDirectory(dir=TMP_ROOT)
