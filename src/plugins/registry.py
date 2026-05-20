"""Task plugin registry — register/replace simulation tasks without modifying core code."""
from __future__ import annotations

import logging
from typing import Any, Callable

logger = logging.getLogger(__name__)


class TaskRegistry:
    def __init__(self) -> None:
        self._tasks: list[Callable] = []
        self._names: set[str] = set()

    def register(self, task_fn: Callable, name: str | None = None) -> None:
        task_name = name or getattr(task_fn, "task_name", task_fn.__name__)
        if task_name in self._names:
            logger.info("Replacing registered task: %s", task_name)
            self._tasks = [t for t in self._tasks
                           if getattr(t, "task_name", t.__name__) != task_name]
            self._names.discard(task_name)
        self._tasks.append(task_fn)
        self._names.add(task_name)

    def unregister(self, name: str) -> None:
        self._tasks = [t for t in self._tasks
                       if getattr(t, "task_name", t.__name__) != name]
        self._names.discard(name)

    def all_tasks(self) -> list[Callable]:
        return list(self._tasks)

    def clear(self) -> None:
        self._tasks.clear()
        self._names.clear()


simulation_task_registry = TaskRegistry()
