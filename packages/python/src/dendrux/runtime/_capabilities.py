"""Validate explicit StateStore promises without inferring legacy capabilities."""

from __future__ import annotations

import inspect
import logging
import warnings
import weakref
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, NoReturn, cast

from dendrux import _codes
from dendrux._warnings import _developer_stacklevel
from dendrux.errors import StoreCapabilityError
from dendrux.runtime.state import StoreCapabilities, _ClaimedStateStore, unclaimed_store

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable

    from dendrux.runtime._scoped_cancel import ScopedCancelStore
    from dendrux.runtime.state import StateStore

_REQUIREMENTS: dict[str, dict[str, tuple[str, ...]]] = {
    "waiting_filter": {
        "list_runs": ("include_waiting",),
        "count_runs": ("include_waiting",),
        "get_waiting_for": ("tenant_id",),
    },
    "fenced_writes": {
        name: ("claim_epoch",)
        for name in (
            "save_trace",
            "save_tool_call",
            "save_usage",
            "save_llm_interaction",
            "save_run_event",
            "add_note",
            "mark_notes_delivered",
            "update_run_meta",
            "touch_progress",
        )
    },
    "retry_ids": {
        "save_trace": ("trace_id",),
        "save_tool_call": ("row_id",),
        "save_run_event": ("event_id",),
        "save_usage": ("usage_id",),
        "save_llm_interaction": ("interaction_id",),
    },
    "checkpointing": {
        "create_run": ("seed_traces", "pii_mapping"),
        "save_tool_call": ("outcome",),
        "complete_tool_call": ("pii_mapping",),
        "consume_submission": ("pii_mapping",),
        "checkpoint_step": (),
        "get_traces_after": (),
        "conversation_traces": (),
        "save_trace": ("trace_kind",),
        "claim_paused_run": (),
        "submit_and_claim": (),
    },
    "atomic_completion": {
        "start_tool_call": (),
        "complete_tool_call": (),
        "finalize_with_event": ("trace",),
    },
    "recovery": {
        "mark_lease_expired": ("finalise_unrecoverable",),
        "get_lease_expired": (),
        "reclaim_run": (),
        "get_replayed_tool_calls": (),
    },
    "managed_subagents": {
        "bind_managed_child": (),
        "get_managed_cancel_children_page": ("after", "limit", "tenant_id"),
        "is_managed_root_stopped": (),
        "get_managed_run_control": (),
        "get_run_control": (),
        "mark_cancel_requested": (),
        "get_children_page": (),
    },
    # 0.8: batch bind of 2..32 children and their status read; requires managed_subagents.
    "managed_fanout": {
        "bind_managed_children": (),
        "get_managed_children": ("tenant_id",),
    },
}
_SCOPED_CANCEL_REQUIREMENTS = {
    "get_cancel_run": ("tenant_id",),
    "get_scoped_cancel_children_page": ("after", "limit", "tenant_id"),
    "mark_scoped_cancel_requested": ("tenant_id",),
    "settle_scoped_cancel_pause": ("tenant_id",),
    "get_scoped_cancel_result": ("tenant_id",),
}
# Managed subagents need every durability promise the bind and adoption rely on.
_MANAGED_PREREQUISITES = (
    "fenced_writes",
    "retry_ids",
    "checkpointing",
    "atomic_completion",
    "recovery",
)
_CACHE: dict[int, tuple[weakref.ReferenceType[Any], StoreCapabilities]] = {}
logger = logging.getLogger(__name__)


def _capability_target(store: Any) -> Any:
    # RunStore's init wrapper exposes its store for inspection only. Calls must
    # still go through the wrapper so initialization and closed checks run.
    return inspect.getattr_static(store, "_capability_store", store)


def _cancel_claim_binding(
    store: StateStore | None, run_id: str
) -> tuple[int, weakref.ReferenceType[object]] | None:
    if not isinstance(store, _ClaimedStateStore) or store._run_id != run_id:
        return None
    target = _capability_target(unclaimed_store(store))
    try:
        store_ref = weakref.ref(target)
    except TypeError:
        return None
    return store.claim_epoch, store_ref


def validate_capabilities(store: Any) -> StoreCapabilities:
    """Validate each declared capability once per live store object."""
    store = _capability_target(store)
    key = id(store)
    cached = _CACHE.get(key)
    if cached is not None and cached[0]() is store:
        return cached[1]
    caps = inspect.getattr_static(store, "capabilities", None)
    if caps is None:
        return StoreCapabilities()
    if not isinstance(caps, StoreCapabilities) or caps.version != 1:
        _refuse(store, "version", "capabilities", ("version=1",))
    if caps.deployment is None:
        warnings.warn(
            "StateStore capabilities should declare deployment; legacy declaration is undeclared.",
            DeprecationWarning,
            stacklevel=_developer_stacklevel(),
        )
    elif caps.deployment not in ("single_process", "single_host", "multi_server"):
        _refuse(store, "deployment", "capabilities", ("deployment",))
    for capability, methods in _REQUIREMENTS.items():
        if getattr(caps, capability):
            for method, keywords in methods.items():
                _check_method(store, capability, method, keywords)
    try:
        ref = weakref.ref(store, lambda _ref: _CACHE.pop(key, None))
    except TypeError:
        return caps
    _CACHE[key] = (ref, caps)
    return caps


def _check_method(store: Any, capability: str, method: str, keywords: tuple[str, ...]) -> None:
    # Signature inspection must not invoke application descriptors or spies.
    target = inspect.getattr_static(store, method, None)
    if not callable(target):
        _refuse(store, capability, method, keywords or (method,))
    try:
        params = inspect.signature(target).parameters
    except (TypeError, ValueError):
        _refuse(store, capability, method, keywords or (method,))
    missing = tuple(
        k
        for k in keywords
        if k not in params or params[k].kind is not inspect.Parameter.KEYWORD_ONLY
    )
    if missing:
        _refuse(store, capability, method, missing)
    if capability == "scoped_cancel" and params["tenant_id"].default is not inspect.Parameter.empty:
        _refuse(store, capability, method, ("tenant_id",))


def require_managed_subagents(store: Any) -> StoreCapabilities:
    """Refuse before any managed write unless the store can bind managed children.

    The store must declare ``managed_subagents`` and every durability capability
    the bind and adoption rely on. Narrowing one of those (for example
    ``recovery=False``) keeps the store valid for ordinary runs and turns
    managed use off; it is not a construction error.
    """
    validate_capabilities(store)
    caps = capabilities(store)
    if not caps.managed_subagents:
        _refuse(store, "managed_subagents", "bind_managed_child", ("bind_managed_child",))
    absent = tuple(name for name in _MANAGED_PREREQUISITES if not getattr(caps, name))
    if absent:
        _refuse(store, "managed_subagents", "capabilities", absent)
    return caps


@dataclass(frozen=True)
class FanoutSupport:
    """Whether a store can bind a fan-out of 2..32 managed children (0.8)."""

    capable: bool


def fanout_support(store: Any) -> FanoutSupport:
    """The one fan-out discovery: read the store's declaration, never its methods.

    Capable only when the store declares ``managed_fanout`` and is managed-capable
    (``managed_subagents`` with every prerequisite). A store that is not capable keeps the
    0.7 single-child behaviour (effective fan-out limit 1).
    """
    validate_capabilities(store)
    caps = capabilities(store)
    return FanoutSupport(
        capable=caps.managed_fanout
        and caps.managed_subagents
        and all(getattr(caps, name) for name in _MANAGED_PREREQUISITES)
    )


def require_managed_fanout(store: Any) -> StoreCapabilities:
    """Refuse before any fan-out write unless :func:`fanout_support` says capable."""
    caps = require_managed_subagents(store)
    if not fanout_support(store).capable:
        _refuse(store, "managed_fanout", "bind_managed_children", ("bind_managed_children",))
    return caps


def _refuse(store: Any, capability: str, method: str, missing: tuple[str, ...]) -> NoReturn:
    _codes.log_code(logger, _codes.STORE_CAPABILITY, run_id=None)
    raise StoreCapabilityError(type(store).__name__, capability, method, missing)


def capabilities(store: Any) -> StoreCapabilities:
    """Read a declaration; absent means legacy regardless of method signatures."""
    store = _capability_target(store)
    declared = inspect.getattr_static(store, "capabilities", None)
    if isinstance(declared, property):
        declared = declared.__get__(store, type(store))
    return declared if isinstance(declared, StoreCapabilities) else StoreCapabilities()


def waiting_filter_options(store: Any, *, include_waiting: bool) -> dict[str, Any]:
    """Discover the optional filter; preserve legacy signatures for default reads."""
    if not isinstance(include_waiting, bool):
        raise TypeError("include_waiting must be a bool")
    if include_waiting:
        return {}
    if waiting_filter_reader(store) is None:
        _refuse(store, "waiting_filter", "list_runs/count_runs", ("include_waiting",))
    # Dynamic kwargs belong to this optional extension, outside the legacy StateStore protocol.
    return {"include_waiting": False}


def waiting_filter_reader(store: Any) -> Callable[..., Awaitable[str | None]] | None:
    """Discover the declared waiting reader; legacy stores need no extra detail read."""
    if not capabilities(store).waiting_filter:
        return None
    validate_capabilities(store)
    # Signature validation covers this optional method outside the required StateStore protocol.
    return cast("Callable[..., Awaitable[str | None]]", store.get_waiting_for)


def scoped_cancel_store(
    store: StateStore, *, run_id: str | None = None
) -> ScopedCancelStore | None:
    """Validate the declaration on the underlying store and keep its call wrapper."""
    target = unclaimed_store(store)
    if target is None or not capabilities(target).scoped_cancel:
        return None
    adapter = _capability_target(target)
    absent = object()
    if all(
        inspect.getattr_static(adapter, method, absent) is absent
        for method in _SCOPED_CANCEL_REQUIREMENTS
    ):
        _codes.log_code(logger, _codes.SCOPED_CANCEL_LEGACY, run_id=run_id)
        return None
    for method, keywords in _SCOPED_CANCEL_REQUIREMENTS.items():
        _check_method(adapter, "scoped_cancel", method, keywords)
    return cast("ScopedCancelStore", target)
