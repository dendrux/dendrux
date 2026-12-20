"""Optional tenant-scoped cancellation contract for state stores."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Protocol, TypeAlias

if TYPE_CHECKING:
    from collections.abc import Sequence

    from dendrux.runtime.state import RunRecord
    from dendrux.types import RecoveryInfo

CancelTenant: TypeAlias = str | None
CancelHeader: TypeAlias = (
    "dict[str, CancelHeader] | list[CancelHeader] | str | int | float | bool | None"
)


@dataclass(frozen=True)
class CancelRunView:
    """Authorized run snapshot and its raw managed header."""

    record: RunRecord
    header: CancelHeader


@dataclass(frozen=True)
class CancelChild:
    """A raw child projection, including malformed JSON headers."""

    child_id: str
    parent_id: str | None
    header: CancelHeader


@dataclass(frozen=True)
class CancelMark:
    """A run with a durable cooperative request and its execution epoch."""

    run_id: str
    claim_epoch: int | None


@dataclass(frozen=True)
class CancelResultView:
    """Authorized run, bounded recovery metadata and undelivered note IDs."""

    record: RunRecord
    recovery: RecoveryInfo | None
    undelivered_note_ids: tuple[str, ...]


class ScopedCancelStore(Protocol):
    """Operations a store explicitly declaring scoped cancellation implements."""

    async def get_cancel_run(
        self, run_id: str, *, tenant_id: CancelTenant
    ) -> CancelRunView | None: ...

    async def get_scoped_cancel_children_page(
        self,
        parent_ids: Sequence[str],
        *,
        after: str | None,
        limit: int,
        tenant_id: CancelTenant,
    ) -> list[CancelChild]: ...

    async def mark_scoped_cancel_requested(
        self, run_ids: Sequence[str], *, tenant_id: CancelTenant
    ) -> tuple[CancelMark, ...]: ...

    async def settle_scoped_cancel_pause(self, run_id: str, *, tenant_id: CancelTenant) -> bool: ...

    async def get_scoped_cancel_result(
        self, run_id: str, *, tenant_id: CancelTenant
    ) -> CancelResultView | None: ...


def check_cancel_tenant(tenant_id: CancelTenant) -> None:
    """Reject administrative and malformed scopes at the scoped adapter boundary."""
    if tenant_id is not None and (not isinstance(tenant_id, str) or not tenant_id):
        raise ValueError("tenant_id must be None or a non-empty string")
