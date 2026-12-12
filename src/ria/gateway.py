"""Model gateway: the one path every model call takes.

  agents ── invoke_with_retry / invoke_structured (llm.py) ──> route_call (here) ──> llm._call ──> Gemini
                                                                   │
                                              budget check, routing, fallback, ledger fields

What it does on each call
  1. Budget. If the call belongs to a tenant (a demo visitor session, set with tenant_scope), the tenant's spend for
     the quota day is checked against config.TENANT_DAILY_BUDGET_USD and TENANT_DAILY_TOKEN_BUDGET. Over budget means
     BudgetExceeded and no model call. The refusal is written to the ledger too.
  2. Routing. A RoutedModel (what get_llm(role) returns) carries the role's ordered model list from
     config.MODEL_ROUTES. A plain client (an explicit model, or a fake in tests) is a route of one.
  3. Fallback. If a model fails in a way another model can fix (daily quota used up, rate limit or server error after
     all retries, output that does not match the schema, model not found), the next model in the route is tried.
     Other errors (bad key, bad request) are raised at once: another model would fail the same way.
  4. Quota breaker. A model whose daily quota is used up is skipped for the rest of the quota day, so later requests
     do not waste a round trip on it.
  5. Ledger. Every model call writes one line to logs/llm_calls.jsonl (tracing.log_llm_call) with the gateway fields:
     request_id, tenant, route, route_index, fallback_from, skipped and outcome (ok, cache_hit, error,
     budget_denied). request_id also appears in logs/traces.jsonl, so a request can be followed call by call.

Budgets are rebuilt from the ledger itself the first time a quota day is used, so they survive a restart of the app
as long as logs/ survives. They are counted at list prices, like every cost figure in this project.

Fault injection: model names in config.GATEWAY_FAULTS (env RIA_GATEWAY_FAULTS) fail with a simulated daily-quota
error before any request is sent. Use it to show fallback working against the real API (scripts/gateway_probe.py).
"""
from __future__ import annotations

import contextlib
import contextvars
import json
import re
import threading
import time
import uuid
from typing import Any, Callable, Iterator

from ria import config, tracing
from ria.limits import next_reset_utc, quota_day
from ria.llm import LLMError, _call, build_client, is_retryable, model_name

_tenant: contextvars.ContextVar[str | None] = contextvars.ContextVar("ria_tenant", default=None)
_request_id: contextvars.ContextVar[str | None] = contextvars.ContextVar("ria_request_id", default=None)


class BudgetExceeded(LLMError):
    """The tenant has used its daily budget. No model was called."""

    def __init__(self, tenant: str, kind: str, spent: float, limit: float) -> None:
        super().__init__(f"Daily {kind} budget used up for this session ({spent:g} of {limit:g}).")
        self.tenant, self.kind, self.spent, self.limit = tenant, kind, spent, limit


class SimulatedFault(RuntimeError):
    """Raised instead of a real API call for models listed in config.GATEWAY_FAULTS."""


@contextlib.contextmanager
def tenant_scope(tenant: str | None) -> Iterator[None]:
    """Calls made inside belong to `tenant` and count against its daily budget."""
    token = _tenant.set(tenant)
    try:
        yield
    finally:
        _tenant.reset(token)


@contextlib.contextmanager
def request_context() -> Iterator[str]:
    """A fresh request id for the calls made inside. graph.ask opens one per question."""
    rid = uuid.uuid4().hex[:12]
    token = _request_id.set(rid)
    try:
        yield rid
    finally:
        _request_id.reset(token)


# ---------------------------------------------------------------- routing

class RoutedModel:
    """A role bound to an ordered list of models. Clients are built on first use."""

    def __init__(self, role: str, models: list[str], temperature: float | None = None,
                 factory: Callable[..., Any] = build_client) -> None:
        if not models:
            raise ValueError(f"Route for role {role!r} has no models")
        self.role, self.models, self.temperature, self._factory = role, models, temperature, factory
        self._clients: dict[str, Any] = {}

    @property
    def model(self) -> str:
        return self.models[0]

    def client(self, model: str) -> Any:
        if model not in self._clients:
            self._clients[model] = self._factory(self.role, model=model, temperature=self.temperature)
        return self._clients[model]


def _route(llm: Any) -> tuple[str | None, list[tuple[str, Callable[[], Any]]]]:
    if isinstance(llm, RoutedModel):
        return llm.role, [(m, (lambda m=m: llm.client(m))) for m in llm.models]
    return None, [(model_name(llm), lambda: llm)]


_DAILY_RE = re.compile(r"PerDay|per day", re.IGNORECASE)
_GONE_RE = re.compile(r"NOT_FOUND|no longer available", re.IGNORECASE)


def fallback_reason(exc: LLMError) -> str | None:
    """Why another model could help, or None when it would not."""
    if isinstance(exc, BudgetExceeded):
        return None
    cause = exc.__cause__ or exc
    text = str(cause)
    if _DAILY_RE.search(text):
        return "daily_quota"
    if isinstance(cause, ValueError) and "did not match" in text:
        return "schema_mismatch"
    if _GONE_RE.search(text):
        return "model_unavailable"
    if is_retryable(cause):
        return "retries_exhausted"
    return None


# ---------------------------------------------------------------- quota breaker

class QuotaBreaker:
    """Models whose daily quota is used up, skipped until the next quota reset (US Pacific midnight)."""

    def __init__(self, clock: Callable[[], float] = time.time) -> None:
        self.clock = clock
        self._until: dict[str, float] = {}
        self._lock = threading.Lock()

    def trip(self, model: str) -> None:
        with self._lock:
            self._until[model] = next_reset_utc(self.clock()).timestamp()

    def is_open(self, model: str) -> bool:
        with self._lock:
            until = self._until.get(model)
            if until is not None and self.clock() >= until:
                del self._until[model]
                until = None
            return until is not None


# ---------------------------------------------------------------- budgets

class BudgetTracker:
    """Spend per tenant for the current quota day. Rebuilt from the ledger once per day, then kept in memory."""

    def __init__(self, usd_limit: float, token_limit: int, clock: Callable[[], float] = time.time) -> None:
        self.usd_limit, self.token_limit, self.clock = usd_limit, token_limit, clock
        self._day: str | None = None
        self._spent: dict[str, dict[str, float]] = {}
        self._lock = threading.Lock()

    def _roll(self) -> None:
        day = quota_day(self.clock())
        if day == self._day:
            return
        self._day, self._spent = day, {}
        path = tracing.LLM_CALLS_PATH
        if path.exists():
            for line in path.read_text(encoding="utf-8-sig").splitlines():
                try:
                    rec = json.loads(line)
                except ValueError:
                    continue
                if rec.get("tenant") and rec.get("t") and quota_day(rec["t"]) == day:
                    self._add(rec["tenant"], rec)

    def _add(self, tenant: str, rec: dict[str, Any]) -> None:
        if rec.get("cache_hit") or rec.get("outcome") == "budget_denied":
            return
        s = self._spent.setdefault(tenant, {"usd": 0.0, "tokens": 0})
        s["usd"] += rec.get("cost_usd", 0.0) or 0.0
        s["tokens"] += (rec.get("input_tokens", 0) or 0) + (rec.get("output_tokens", 0) or 0)

    def check(self, tenant: str | None) -> None:
        if not tenant:
            return
        with self._lock:
            self._roll()
            s = self._spent.get(tenant, {"usd": 0.0, "tokens": 0})
        if s["usd"] >= self.usd_limit:
            raise BudgetExceeded(tenant, "cost (USD)", round(s["usd"], 6), self.usd_limit)
        if s["tokens"] >= self.token_limit:
            raise BudgetExceeded(tenant, "token", s["tokens"], self.token_limit)

    def record(self, tenant: str | None, rec: dict[str, Any]) -> None:
        if not tenant:
            return
        with self._lock:
            self._roll()
            self._add(tenant, rec)

    def spent(self, tenant: str) -> dict[str, float]:
        with self._lock:
            self._roll()
            return dict(self._spent.get(tenant, {"usd": 0.0, "tokens": 0}))


_state_lock = threading.Lock()
_budget: BudgetTracker | None = None
_breaker = QuotaBreaker()


def budget() -> BudgetTracker:
    global _budget
    with _state_lock:
        if _budget is None:
            _budget = BudgetTracker(config.TENANT_DAILY_BUDGET_USD, config.TENANT_DAILY_TOKEN_BUDGET)
        return _budget


def reset(budget_tracker: BudgetTracker | None = None, breaker: QuotaBreaker | None = None) -> None:
    """Fresh gateway state (tests, or after a config change)."""
    global _budget, _breaker
    with _state_lock:
        _budget, _breaker = budget_tracker, breaker or QuotaBreaker()


# ---------------------------------------------------------------- the call

def route_call(llm: Any, node: str, invoke: Callable[[Any], Any], key: Callable[[Any], str],
               encode: Callable[[Any], dict[str, Any]], decode: Callable[[dict[str, Any]], Any],
               usage_of: Callable[[Any], dict[str, int]]) -> Any:
    """Run one logical model call: budget check, then the route's models in order until one succeeds."""
    tenant, rid = _tenant.get(), _request_id.get()
    role, route = _route(llm)
    base = {"request_id": rid, "tenant": tenant, "route": role}
    tracker, breaker = budget(), _breaker

    def check_budget(i: int, model: str) -> None:
        try:
            tracker.check(tenant)
        except BudgetExceeded as exc:
            tracing.log_llm_call(node, model, 0.0, 0, {}, error=str(exc),
                                 extra={**base, "route_index": i, "outcome": "budget_denied"})
            raise

    check_budget(0, route[0][0])
    skipped = [m for m, _ in route if breaker.is_open(m)]
    candidates = [(i, m, get) for i, (m, get) in enumerate(route) if m not in skipped]
    if not candidates:
        raise LLMError(f"Daily quota used up (per day) on every model in the route for {role or node}: "
                       f"{[m for m, _ in route]}. Skipped until the next quota reset.")

    fallback_from: str | None = None
    last: LLMError | None = None
    for n, (i, m, get) in enumerate(candidates):
        if n > 0:
            check_budget(i, m)  # a fallback is a new call: it must fit the budget too
        client = get()

        def run(client: Any = client, m: str = m) -> Any:
            if m in config.GATEWAY_FAULTS:
                raise SimulatedFault(f"429 RESOURCE_EXHAUSTED GenerateRequestsPerDay (simulated by RIA_GATEWAY_FAULTS for {m})")
            return invoke(client)

        extra = {**base, "route_index": i, "fallback_from": fallback_from, "skipped": skipped or None}
        try:
            response, record = _call(client, run, node, key(client), encode, decode, usage_of, extra=extra)
        except LLMError as exc:
            reason = fallback_reason(exc)
            if reason == "daily_quota":
                breaker.trip(m)
            if reason is None or n == len(candidates) - 1:
                raise
            last, fallback_from = exc, m
            continue
        tracker.record(tenant, record)
        return response
    raise last or LLMError("no model was tried")  # not reached
