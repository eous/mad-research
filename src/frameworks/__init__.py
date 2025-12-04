"""Multi-agent debate framework implementations."""

from .som import SoMFramework
from .procon import ProConFramework
from .hybrid import HybridFramework

__all__ = ["SoMFramework", "ProConFramework", "HybridFramework"]
