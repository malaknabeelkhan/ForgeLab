"""Self-healing JSON memory: SHA256 checksum + atomic backup/restore on corruption."""
from __future__ import annotations

import hashlib
import json
import logging
from pathlib import Path
from typing import Any, Optional

logger = logging.getLogger(__name__)


def _canonical(obj: dict) -> str:
    return json.dumps(obj, sort_keys=True, indent=2)


def compute_checksum(data: dict) -> str:
    return hashlib.sha256(_canonical(data).encode()).hexdigest()


def save_with_backup(path: Path, data: dict, *, enable_backup: bool = True) -> bool:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    backup = path.with_suffix(path.suffix + ".backup")
    if enable_backup and path.exists():
        try:
            backup.write_bytes(path.read_bytes())
        except Exception as e:
            logger.warning("Memory backup failed for %s: %s", path, e)
    try:
        tmp = path.with_suffix(".tmp")
        tmp.write_text(_canonical(data), encoding="utf-8")
        tmp.replace(path)
        path.with_suffix(path.suffix + ".checksum").write_text(compute_checksum(data), encoding="utf-8")
        # Bootstrap backup on first save so recovery works even before second write.
        if enable_backup and not backup.exists():
            try:
                backup.write_bytes(path.read_bytes())
            except Exception as e:
                logger.warning("Memory backup bootstrap failed for %s: %s", path, e)
        return True
    except Exception as e:
        logger.warning("Memory save failed for %s: %s", path, e)
        return False


def load_with_verify(path: Path) -> tuple[Optional[dict], bool]:
    path = Path(path)
    if not path.exists():
        return None, False
    backup = path.with_suffix(path.suffix + ".backup")
    checksum_path = path.with_suffix(path.suffix + ".checksum")

    def _load(p: Path) -> Optional[dict]:
        try:
            return json.loads(p.read_text(encoding="utf-8"))
        except Exception as e:
            logger.warning("Load failed %s: %s", p, e)
            return None

    data = _load(path)
    if data is not None and checksum_path.exists():
        try:
            if compute_checksum(data) != checksum_path.read_text().strip():
                logger.warning("Checksum mismatch %s — trying backup", path)
                data = None
        except Exception:
            pass

    if data is None and backup.exists():
        data = _load(backup)
        if data is not None:
            logger.info("Restored from backup: %s", path)
            save_with_backup(path, data, enable_backup=False)
            return data, True

    return data, False
