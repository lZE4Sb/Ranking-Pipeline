import os
import sys
from pathlib import Path

# На Windows при прямом вызове python.exe без активации conda MKL DLL
# из Library/bin не находятся, и NumPy BLAS падает до импорта numpy.
if sys.platform == "win32":
    _lib = Path(sys.prefix) / "Library" / "bin"
    if _lib.is_dir() and str(_lib) not in os.environ.get("PATH", "").split(os.pathsep):
        os.environ["PATH"] = str(_lib) + os.pathsep + os.environ.get("PATH", "")
