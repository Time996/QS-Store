"""Reproducible run context / artifact manifest.

A run records: code version, git commit, Python/platform, config+hash, seeds,
data versions and produced artifacts. This is the canonical audit trail.
"""
from __future__ import annotations

import hashlib
import json
import platform
import subprocess
import sys
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .paths import ROOT, RUNS


def _json_default(o: Any):
    return str(o)


def _digest(obj: Any) -> str:
    return hashlib.sha256(json.dumps(obj, ensure_ascii=False, sort_keys=True, default=_json_default).encode()).hexdigest()[:16]


def _git_commit(root: Path) -> str:
    try:
        r = subprocess.run(["git", "rev-parse", "HEAD"], cwd=root, capture_output=True, text=True, timeout=5)
        return r.stdout.strip() if r.returncode == 0 else "unknown"
    except Exception:
        return "unknown"


@dataclass
class RunContext:
    run_id: str
    purpose: str
    root: Path
    manifest_path: Path
    manifest: dict = field(default_factory=dict)

    @classmethod
    def create(cls, purpose: str, config: dict, seeds: list[int] | None = None,
               data_versions: dict | None = None, notes: str = "", root: Path | None = None) -> "RunContext":
        root = Path(root) if root else ROOT
        now = datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds")
        run_id = f"{datetime.now().strftime('%Y%m%dT%H%M%S')}-{_digest({'purpose': purpose, 'config': config, 'now': now})}"
        out = (root / "data_lake" / "runs") / run_id; out.mkdir(parents=True, exist_ok=True)
        manifest = {
            "schema": "run_manifest_v1", "run_id": run_id, "purpose": purpose, "status": "created",
            "created_at": now, "git_commit": _git_commit(root), "python": sys.version.split()[0],
            "platform": platform.platform(), "config": config, "config_hash": _digest(config),
            "seeds": seeds or [], "data_versions": data_versions or {}, "notes": notes,
            "artifacts": [], "metrics": {},
        }
        path = out / "manifest.json"
        path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2, default=_json_default), encoding="utf-8")
        registry = root / "data_lake" / "runs" / "RUN_REGISTRY.jsonl"; registry.parent.mkdir(parents=True, exist_ok=True)
        with registry.open("a", encoding="utf-8") as f:
            f.write(json.dumps({"run_id": run_id, "purpose": purpose, "created_at": now, "git_commit": manifest["git_commit"],
                                "config_hash": manifest["config_hash"], "status": "created"}, ensure_ascii=False) + "\n")
        return cls(run_id, purpose, root, path, manifest)

    def add_artifact(self, path: str | Path, kind: str = "report", description: str = "") -> None:
        p = Path(path)
        try:
            rel = str(p.resolve().relative_to(self.root.resolve())) if p.is_absolute() else str(p)
        except Exception:
            rel = str(p)
        self.manifest.setdefault("artifacts", []).append({"path": rel, "kind": kind, "description": description})
        self._save()

    def finalize(self, status: str = "completed", metrics: dict | None = None, notes: str | None = None) -> None:
        self.manifest["status"] = status; self.manifest["completed_at"] = datetime.now().astimezone().isoformat(timespec="seconds")
        if metrics is not None: self.manifest["metrics"] = metrics
        if notes is not None: self.manifest["notes"] = notes
        self._save()

    def _save(self) -> None:
        self.manifest_path.write_text(json.dumps(self.manifest, ensure_ascii=False, indent=2, default=_json_default), encoding="utf-8")


__all__ = ["RunContext"]
