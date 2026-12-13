"""Shared provider plumbing: health records, plugin loading ("package.module:ClassName") and the one
generic factory used by all three provider families."""

from __future__ import annotations

import importlib
from dataclasses import dataclass
from typing import Any, TypeVar

from arabic_ocr.providers.catalog import CATALOG

T = TypeVar("T")


@dataclass
class ProviderHealth:
    ok: bool
    detail: str = ""


def load_plugin_class(spec: str):
    module_name, _, class_name = spec.partition(":")
    module = importlib.import_module(module_name)
    try:
        return getattr(module, class_name)
    except AttributeError as e:
        raise ImportError(f"{class_name} not found in {module_name}") from e


def create_provider(family: str, name: str, base: type[T], settings: Any, **context: Any) -> T:
    """Build the provider `name` of `family`: a catalog name or a plugin "package.module:Class".

    A catalog class builds itself with `from_settings(settings, **context)`. A plugin class does
    the same when it defines `from_settings` itself; otherwise it is called as `cls(settings)` (the
    original plugin contract, kept even when the plugin subclasses a built-in engine)."""
    builtin = name in CATALOG[family]
    spec = CATALOG[family].get(name, name)
    if ":" not in spec:
        raise ValueError(f"unknown {family} provider {name!r}; built-in: {sorted(CATALOG[family])}")
    cls = load_plugin_class(spec)
    if builtin or "from_settings" in vars(cls):
        provider = cls.from_settings(settings, **context)
    else:
        provider = cls(settings)
    if not isinstance(provider, base):
        raise TypeError(f"{name} is not a {base.__name__}")
    return provider


def resolve_device(requested: str) -> str:
    """'auto' -> cuda:0 when torch sees a GPU, else cpu."""
    if requested != "auto":
        return requested
    try:
        import torch

        return "cuda:0" if torch.cuda.is_available() else "cpu"
    except Exception:
        return "cpu"
