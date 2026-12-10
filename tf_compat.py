"""Windows Smart App Control compatibility for TensorFlow.

TensorFlow 2.20/2.21 Windows builds ship an optional TensorFlow Lite audio
microfrontend DLL (``_audio_microfrontend_op.so``) that is not Authenticode
signed.  Windows Application Control blocks that DLL, while TensorFlow's
``lite.py`` imports it eagerly during ``import tensorflow``.  As a result,
Keras and the RanSMAP CNN-LSTM fail to import even though the audio op is
never used by this project.

If the DLL cannot be loaded, register a stub for that optional module before
Keras imports TensorFlow.  On systems where the DLL is allowed, this function
does nothing.  Importing TensorFlow before calling this function may already
have failed, so call it first.
"""
from __future__ import annotations

import ctypes
import importlib.util
import logging
import sys
import types
from pathlib import Path

_LOG = logging.getLogger(__name__)

_AUDIO_OP_MODULE = (
    "tensorflow.lite.experimental.microfrontend.python.ops."
    "audio_microfrontend_op"
)
_AUDIO_OP_RELATIVE_PATH = Path(
    "lite/experimental/microfrontend/python/ops/_audio_microfrontend_op.so"
)

_prepared = False
shim_active = False


def _install_audio_op_stub() -> None:
    stub = types.ModuleType(_AUDIO_OP_MODULE)

    def audio_microfrontend(*args, **kwargs):
        raise RuntimeError(
            "TensorFlow Lite audio microfrontend is unavailable because its "
            "DLL is blocked by Windows Application Control."
        )

    stub.audio_microfrontend = audio_microfrontend
    sys.modules[_AUDIO_OP_MODULE] = stub


def prepare_tensorflow() -> None:
    """Make TensorFlow importable when Application Control blocks its audio op."""
    global _prepared, shim_active

    if _prepared or sys.platform != "win32":
        return
    _prepared = True

    # If TensorFlow is already imported, there is nothing to prepare.
    if "tensorflow" in sys.modules:
        return

    try:
        spec = importlib.util.find_spec("tensorflow")
    except (ImportError, ValueError):
        return
    if spec is None or not spec.submodule_search_locations:
        return

    dll_path = (
        Path(next(iter(spec.submodule_search_locations)))
        / _AUDIO_OP_RELATIVE_PATH
    )

    # A missing DLL and a blocked DLL both make TensorFlow's eager import fail.
    # The op is optional and unused by RanSMAP, so stub it in either case.
    if not dll_path.is_file():
        _install_audio_op_stub()
        shim_active = True
        _LOG.warning(
            "TensorFlow audio microfrontend DLL is missing; "
            "installed a compatibility stub."
        )
        return

    try:
        ctypes.WinDLL(str(dll_path))
    except OSError:
        # WinError 4551 means Application Control blocked the unsigned DLL.
        _install_audio_op_stub()
        shim_active = True
        _LOG.warning(
            "TensorFlow audio microfrontend DLL is blocked by Windows "
            "Application Control; installed a compatibility stub."
        )
