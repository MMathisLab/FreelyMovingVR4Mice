"""Compatibility helpers for DLC Live GUI processor registries.

Old DLC Live GUI versions load processor modules directly and do not provide
``dlclivegui.processors``.  Newer versions provide a registry and decorator.
"""

try:
    from dlclivegui.processors import PROCESSOR_REGISTRY, register_processor
except ModuleNotFoundError:
    PROCESSOR_REGISTRY = {}

    def register_processor(cls):
        PROCESSOR_REGISTRY[getattr(cls, "__name__", cls.__class__.__name__)] = cls
        return cls
