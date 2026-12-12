"""Reference implementations used to check the engine.

* :mod:`.pyref`: pure Python, HF convention, tiny models only (tested).
* :mod:`.torch_ref`: PyTorch, real models (UNTESTED: needs torch). Not imported here, so the
  package stays importable without torch.
"""

from .pyref import PyReference

__all__ = ["PyReference"]
