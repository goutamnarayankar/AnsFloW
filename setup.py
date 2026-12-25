"""Build config: optional C accelerator with pure-Python fallback.

Metadata lives in pyproject.toml. If no C compiler is available (or
ANSPECTRA_NO_NATIVE=1 is set), the package still builds and installs;
anspectra then uses its NumPy implementations at runtime.
"""
import os
import sys
import warnings

from setuptools import Extension, setup
from setuptools.command.build_ext import build_ext


class OptionalBuildExt(build_ext):
    """Build the extension if possible; never fail the install for it."""

    def build_extension(self, ext):
        try:
            super().build_extension(ext)
        except Exception as exc:  # compiler missing/broken: fall back
            warnings.warn(
                f"anspectra: native accelerator not built ({exc}); "
                "the pure-Python/NumPy fallback will be used.")


ext_modules = []
if os.environ.get("ANSPECTRA_NO_NATIVE") != "1":
    extra = ["-O3"]
    if sys.platform.startswith("linux"):
        extra.append("-fopenmp")
    ext_modules.append(Extension(
        "anspectra._native",
        sources=["src/anspectra/_native.c"],
        extra_compile_args=extra,
        libraries=(["m", "gomp"] if sys.platform.startswith("linux")
                       else [] if sys.platform == "win32" else ["m"]),
    ))

setup(ext_modules=ext_modules, cmdclass={"build_ext": OptionalBuildExt})
