#!/usr/bin/env python
"""Print the versions every measured number in docs/checks was produced with."""

from __future__ import annotations

import sys

import fastapi
import librosa
import numpy
import pytest
import scipy
import sklearn
import soundfile
import sqlalchemy


def main() -> int:
    print("python", sys.version.split()[0])
    print("numpy", numpy.__version__)
    print("scipy", scipy.__version__)
    print("scikit-learn", sklearn.__version__)
    print("soundfile", soundfile.__version__)
    print("librosa", librosa.__version__)
    print("fastapi", fastapi.__version__)
    print("sqlalchemy", sqlalchemy.__version__)
    print("pytest", pytest.__version__)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
