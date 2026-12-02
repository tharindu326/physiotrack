"""Compatibility alias: the library is now imported as ``pysen2sem``.

``import physiotrack`` keeps working so that existing scripts and notebooks run
unchanged. It returns the ``pysen2sem`` package itself, and any
``physiotrack.<submodule>`` resolves to the matching ``pysen2sem`` module, so both
names always refer to the same objects. New code should import ``pysen2sem``.
"""
import importlib
import importlib.abc
import importlib.util
import sys
import warnings

import pysen2sem

warnings.warn(
    "The 'physiotrack' package was renamed to 'pysen2sem'. "
    "Replace 'import physiotrack' with 'import pysen2sem'.",
    DeprecationWarning,
    stacklevel=2,
)


class _AliasFinder(importlib.abc.MetaPathFinder, importlib.abc.Loader):
    """Resolve ``physiotrack.x.y`` to the already-importable ``pysen2sem.x.y``."""

    def find_spec(self, fullname, path=None, target=None):
        if fullname.startswith("physiotrack."):
            return importlib.util.spec_from_loader(fullname, self)
        return None

    def create_module(self, spec):
        return None

    def exec_module(self, module):
        name = module.__name__
        # The import system returns whatever sits in sys.modules after this call,
        # so the old name ends up bound to the real module, not to a copy of it.
        sys.modules[name] = importlib.import_module("pysen2sem" + name[len("physiotrack"):])


if not any(type(finder).__name__ == "_AliasFinder" for finder in sys.meta_path):
    sys.meta_path.insert(0, _AliasFinder())
sys.modules[__name__] = pysen2sem
