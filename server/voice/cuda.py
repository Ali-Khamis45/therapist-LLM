"""Make the pip-installed CUDA libraries visible to faster-whisper.

faster-whisper (ctranslate2) needs cuBLAS 12 and cuDNN 9 and looks them up by name when
the model loads. The `nvidia-*` wheels put them inside site-packages, which the dynamic
loader does not search. Loading them here first, before the model is created, means the
later lookup finds them already in the process, with no LD_LIBRARY_PATH setup.

cuBLAS 12 comes from `nvidia-cublas-cu12`. cuDNN 9 comes with `onnxruntime-gpu`, which
the voice uses; one copy serves both.
"""

from __future__ import annotations

import ctypes
import importlib.util
import logging
from pathlib import Path

log = logging.getLogger(__name__)

# Order matters: a library must be loaded after the ones it depends on.
_LIBRARIES = (
    ("nvidia.cublas", ("libcublasLt.so.12", "libcublas.so.12")),
    ("nvidia.cudnn", ("libcudnn_ops.so.9", "libcudnn_cnn.so.9", "libcudnn.so.9")),
)
_loaded = False


def preload_cuda_libraries() -> bool:
    """Load cuBLAS and cuDNN from site-packages. Returns False if they are not installed."""
    global _loaded
    if _loaded:
        return True
    for package, names in _LIBRARIES:
        spec = importlib.util.find_spec(package)
        if spec is None or not spec.submodule_search_locations:
            log.warning("%s is not installed; Whisper cannot use the GPU", package)
            return False
        directory = Path(next(iter(spec.submodule_search_locations))) / "lib"
        for name in names:
            path = directory / name
            if not path.exists():
                log.warning("%s not found in %s", name, directory)
                return False
            ctypes.CDLL(str(path), mode=ctypes.RTLD_GLOBAL)
    _loaded = True
    return True
