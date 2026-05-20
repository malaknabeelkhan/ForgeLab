"""Load custom simulation agent classes or factory functions from a directory of .py files."""
from __future__ import annotations

import importlib.util
import logging
from pathlib import Path
from typing import Any, Callable, Optional, Type

logger = logging.getLogger(__name__)


def _load_module(py_path: Path) -> Optional[Any]:
    try:
        spec = importlib.util.spec_from_file_location(py_path.stem, py_path)
        if spec is None or spec.loader is None:
            return None
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return mod
    except Exception as e:
        logger.warning("Could not load %s: %s", py_path, e)
        return None


def _is_agent_class(cls: Any) -> bool:
    return (isinstance(cls, type)
            and hasattr(cls, "start")
            and hasattr(cls, "stop")
            and hasattr(cls, "set_hub"))


def load_agent_class(agents_dir: Optional[Path | str]) -> Optional[Type]:
    if not agents_dir:
        return None
    path = Path(agents_dir)
    if not path.is_dir():
        return None
    for py_file in sorted(path.glob("*.py")):
        if py_file.name.startswith("_"):
            continue
        mod = _load_module(py_file)
        if mod is None:
            continue
        if hasattr(mod, "Agent") and _is_agent_class(mod.Agent):
            logger.info("Using Agent class from %s", py_file.name)
            return mod.Agent
        for name in dir(mod):
            obj = getattr(mod, name)
            if _is_agent_class(obj):
                logger.info("Using %s class from %s", name, py_file.name)
                return obj
    return None


def load_agent_factory(agents_dir: Optional[Path | str]) -> Optional[Callable]:
    if not agents_dir:
        return None
    path = Path(agents_dir)
    if not path.is_dir():
        return None
    for py_file in sorted(path.glob("*.py")):
        if py_file.name.startswith("_"):
            continue
        mod = _load_module(py_file)
        if mod and hasattr(mod, "create_agent"):
            logger.info("Using create_agent factory from %s", py_file.name)
            return mod.create_agent
    return None
