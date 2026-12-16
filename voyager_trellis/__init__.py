"""voyager-trellis: TRELLIS.2-Turbo pipeline, CLI and Python API (10 fast variations, then refine the pick).

    from voyager_trellis import TrellisTurbo
    tt = TrellisTurbo.from_pretrained()          # voyager-so/TRELLIS.2-Turbo (falls back to microsoft/TRELLIS.2-4B)
    vs = tt.variations("chair.png", n=10)
    tt.refine(vs, index=3, path="chair.glb")
"""
__version__ = "0.1.0"

from .weights import DEFAULT_REPO, FALLBACK_REPO  # noqa: E402,F401


def __getattr__(name):  # lazy: importing the package must not need torch/trellis2 (e.g. `voyager-trellis --help`)
    if name in ("TrellisTurbo", "VariationSet", "Variation", "FAST"):
        from . import pipeline
        return getattr(pipeline, name)
    raise AttributeError(name)


__all__ = ["TrellisTurbo", "VariationSet", "Variation", "FAST", "DEFAULT_REPO", "FALLBACK_REPO", "__version__"]
