import os
from importlib.metadata import PackageNotFoundError, version

# The probes already run in threads of their own (see commons.PROBE_WORKERS)
# and OpenBLAS's compete with them for the cores: with one, an analysis takes
# about 40% less. It is read when numpy loads, so it is set here, before any
# module imports it. A value set by the user stays.
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

try:
    __version__ = version("delay-check")
except PackageNotFoundError:
    __version__ = "0.0.0+dev"

__author__ = "Sicuskyle"
__license__ = "MIT"
