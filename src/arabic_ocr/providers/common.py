"""Shared provider plumbing: health records and plugin loading ("package.module:ClassName")."""

from __future__ import annotations

import importlib
from dataclasses import dataclass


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


def resolve_device(requested: str) -> str:
    """'auto' -> cuda:0 when torch sees a GPU, else cpu."""
    if requested != "auto":
        return requested
    try:
        import torch

        return "cuda:0" if torch.cuda.is_available() else "cpu"
    except Exception:
        return "cpu"
