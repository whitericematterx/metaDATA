"""Neural restoration framework for raw file2video frames.

Only the torch-free helpers are imported eagerly so the baseline decoder can
run on machines where PyTorch is unavailable. Torch-dependent names are
resolved on first access.
"""

from __future__ import annotations

from importlib import import_module

from .spec import File2VideoHeader, parse_header

_LAZY: dict[str, tuple[str, str]] = {
    "Distorter": (".degradation", "Distorter"),
    "RestorationLoss": (".losses", "RestorationLoss"),
    "compute_metrics": (".losses", "compute_metrics"),
    "RestorationNet": (".model", "RestorationNet"),
    "RestorationUNet": (".model", "RestorationUNet"),
}


def __getattr__(name: str):
    try:
        module_name, attribute = _LAZY[name]
    except KeyError:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}") from None
    value = getattr(import_module(module_name, __name__), attribute)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(_LAZY))


__all__ = ["File2VideoHeader", "parse_header", *_LAZY]
