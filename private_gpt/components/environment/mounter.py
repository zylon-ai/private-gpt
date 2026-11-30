from __future__ import annotations

from abc import ABC, abstractmethod
from typing import TYPE_CHECKING

from private_gpt.components.environment.layout import DEFAULT_SESSION_LAYOUT
from private_gpt.components.filesystems.path_resolver import _validate_caller_scope
from private_gpt.components.sandbox.mount import Mount

if TYPE_CHECKING:
    from collections.abc import Sequence
    from pathlib import Path

    from private_gpt.components.environment.layout import SessionMountDef


class LayoutMounter(ABC):
    """Owns the session filesystem layout — workspace, uploads, outputs.

    Responsible only for structural concerns: which canonical paths make up
    the session's persistent directory tree and how they are backed on the
    host. Bundle content (skills, tools, ...) is a separate concern handled
    by the hydration layer, never here.
    """

    def __init__(
        self, layout: Sequence[SessionMountDef] = DEFAULT_SESSION_LAYOUT
    ) -> None:
        self._layout = tuple(layout)

    @property
    def layout(self) -> tuple[SessionMountDef, ...]:
        return self._layout

    @property
    def workspace_target(self) -> str:
        """Canonical working directory: the first writable layout entry."""
        return next(m.target for m in self._layout if m.access == "rw")

    def ensure_ready(self) -> None:  # noqa: B027 — optional hook, default no-op
        """One-time idempotent setup of backing storage."""

    @abstractmethod
    def session_volumes(self, session_id: str) -> list[Mount] | None:
        """Host volumes backing this session's layout dirs, or None if not host-backed.

        Only covers the fixed session layout (workspace, uploads, outputs).
        Implementations create the host directories they return. Idempotent.
        """

    def mount_specs(self) -> list[Mount]:
        """Canonical mount specs for the session layout (writability enforcement).

        Bundle specs are added separately by the EnvironmentManager so this
        class stays unaware of content.
        """
        return [Mount(target=m.target, access=m.access) for m in self._layout]


# Backward-compatible alias so existing imports of `Mounter` keep working.
Mounter = LayoutMounter


class SandboxDirMounter(LayoutMounter):
    """No host backing — layout dirs are created inside the sandbox itself.

    Files live and die with the sandbox. Suitable for development or
    ephemeral use where persistence is not required.
    """

    def session_volumes(self, session_id: str) -> list[Mount] | None:
        return None


class LocalDirMounter(LayoutMounter):
    """Host-directory backing under a local base path.

    Layout dirs live under ``{base}/{name}/{session_id}`` so that each folder
    type sits at a top-level prefix — enabling per-folder MinIO lifecycle rules.
    """

    def __init__(
        self,
        base: Path,
        layout: Sequence[SessionMountDef] = DEFAULT_SESSION_LAYOUT,
    ) -> None:
        super().__init__(layout)
        # Absolute, whatever the root is written as: the local sandbox writes
        # these folders into commands that run in the session's workspace, so
        # a relative one would be read from there, not from this process's
        # working directory.
        self._base = base.absolute()

    def ensure_ready(self) -> None:
        self._base.mkdir(parents=True, exist_ok=True)

    def uploads_path(self, session_id: str) -> Path:
        _validate_caller_scope(session_id)
        return self._base / "uploads" / session_id

    def outputs_path(self, session_id: str) -> Path:
        _validate_caller_scope(session_id)
        return self._base / "outputs" / session_id

    def session_volumes(self, session_id: str) -> list[Mount] | None:
        # The id comes from the chat request and is joined to the base below:
        # one path segment, or it would name directories outside the base.
        _validate_caller_scope(session_id)
        volumes: list[Mount] = []
        for mount in self._layout:
            host = self._base / mount.name / session_id
            host.mkdir(parents=True, exist_ok=True)
            volumes.append(
                Mount(
                    name=mount.name,
                    target=mount.target,
                    host_path=host,
                    access=mount.access,
                )
            )
        return volumes
