CONFIG = dict()

from .config import Config  # noqa: E402
from .subconfigs import potpourri, convnext, vit_large, camelyon17  # noqa: E402, F401

__all__ = ["Config", "CONFIG"]