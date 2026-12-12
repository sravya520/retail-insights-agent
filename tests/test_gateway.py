"""Model gateway: routing, fallback, quota breaker, budgets, fault injection, ledger fields, and that every model
call in the code base goes through it."""
import json
import re
from pathlib import Path

import pytest
from pydantic import BaseModel

from ria import config, gateway, tracing
from ria.gateway import BudgetExceeded, BudgetTracker, RoutedModel, route_call, tenant_scope
from ria.llm import LLMError, get_llm, invoke_structured, invoke_with_retry

ROOT = Path(__file__).resolve().parents[1]
PRIMARY, SECONDARY = "gemini-3.5-flash-lite", "gemini-3.6-flash"  # both priced in config.PRICES


class _Reply:
    def __init__(self, content, usage):
        self.content = content
        self.usage_metadata = usage


class FakeClient:
    """A model client. `fail` is an exception to raise on every call, or None to answer."""

    def __init__(self, model, fail=None, answer="ok"):
        self.model, self.fail, self.answer, self.calls = model, fail, answer, 0

    def invoke(self, messages):
        self.calls += 1
        if self.fail:
            raise self.fail
        return _Reply(f"{self.answer} from {self.model}", {"input_tokens": 1000, "output_tokens": 500})


def routed(clients):
    by_model = {c.model: c for c in clients}
    return RoutedModel("router", [c.model for c in clients], factory=lambda role, model, temperature: by_model[model])


def ledger():
    return [json.loads(l) for l in tracing.LLM_CALLS_PATH.read_text(encoding="utf-8").splitlines()]


@pytest.fixture(autouse=True)
def _fast(monkeypatch):
    monkeypatch.setattr(config, "LLM_CACHE_ENABLED", False)
    monkeypatch.setattr(config, "LLM_MAX_ATTEMPTS", 2)
    monkeypatch.setattr(config, "LLM_BACKOFF_MULTIPLIER", 0)
    monkeypatch.setattr(config, "GATEWAY_FAULTS", set())


DAILY = RuntimeError("429 RESOURCE_EXHAUSTED: quota exceeded for GenerateRequestsPerDay")


# --- routing and fallback -------------------------------------------------------------------------------------------

def test_primary_answers_when_healthy():
    a, b = FakeClient(PRIMARY), FakeClient(SECONDARY)
    assert invoke_with_retry(routed([a, b]), [("human", "q")], node="router").content == f"ok from {PRIMARY}"
    assert (a.calls, b.calls) == (1, 0)
    (rec,) = ledger()
    assert rec["outcome"] == "ok" and rec["route"] == "router" and rec["route_index"] == 0 and rec["fallback_from"] is None


def test_daily_quota_falls_back_and_trips_the_breaker():
    a, b = FakeClient(PRIMARY, fail=DAILY), FakeClient(SECONDARY)
    llm = routed([a, b])
    assert invoke_with_retry(llm, [("human", "q")], node="router").content == f"ok from {SECONDARY}"
    first, second = ledger()
    assert first["model"] == PRIMARY and first["outcome"] == "error" and first["attempts"] == 1  # daily quota: no retry
    assert second["model"] == SECONDARY and second["outcome"] == "ok" and second["fallback_from"] == PRIMARY
    # Next call skips the exhausted model: no wasted round trip.
    invoke_with_retry(llm, [("human", "q2")], node="router")
    assert a.calls == 1 and b.calls == 2
    assert ledger()[-1]["skipped"] == [PRIMARY]


def test_server_errors_fall_back_after_retries():
    a, b = FakeClient(PRIMARY, fail=RuntimeError("503 UNAVAILABLE")), FakeClient(SECONDARY)
    invoke_with_retry(routed([a, b]), [("human", "q")], node="router")
    assert a.calls == config.LLM_MAX_ATTEMPTS and b.calls == 1


def test_errors_another_model_cannot_fix_are_raised_at_once():
    a, b = FakeClient(PRIMARY, fail=RuntimeError("400 INVALID_ARGUMENT: API key not valid")), FakeClient(SECONDARY)
    with pytest.raises(LLMError, match="API key not valid"):
        invoke_with_retry(routed([a, b]), [("human", "q")], node="router")
    assert (a.calls, b.calls) == (1, 0)


class Decision(BaseModel):
    route: str


class StructuredClient(FakeClient):
    def with_structured_output(self, schema, include_raw=True):
        outer = self

        class Runner:
            def invoke(self, messages):
                outer.calls += 1
                parsed = None if outer.fail else schema(route=f"from {outer.model}")
                return {"raw": _Reply("", {"input_tokens": 10, "output_tokens": 5}), "parsed": parsed,
                        "parsing_error": "bad json" if outer.fail else None}
        return Runner()


def test_schema_mismatch_falls_back_to_the_next_model():
    a, b = StructuredClient(PRIMARY, fail=True), StructuredClient(SECONDARY)
    out = invoke_structured(routed([a, b]), [("human", "q")], Decision, node="router")
    assert out.route == f"from {SECONDARY}"
    assert ledger()[-1]["fallback_from"] == PRIMARY


def test_last_model_failing_raises_and_every_attempt_is_in_the_ledger():
    a, b = FakeClient(PRIMARY, fail=DAILY), FakeClient(SECONDARY, fail=DAILY)
    with pytest.raises(LLMError, match="PerDay"):
        invoke_with_retry(routed([a, b]), [("human", "q")], node="router")
    assert [r["model"] for r in ledger()] == [PRIMARY, SECONDARY]
    with pytest.raises(LLMError, match="per day"):  # both tripped: refused without calling either
        invoke_with_retry(routed([a, b]), [("human", "q")], node="router")
    assert (a.calls, b.calls) == (1, 1)


def test_fault_injection_skips_the_api_call(monkeypatch):
    monkeypatch.setattr(config, "GATEWAY_FAULTS", {PRIMARY})
    a, b = FakeClient(PRIMARY), FakeClient(SECONDARY)
    assert invoke_with_retry(routed([a, b]), [("human", "q")], node="router").content == f"ok from {SECONDARY}"
    assert a.calls == 0 and "simulated by RIA_GATEWAY_FAULTS" in ledger()[0]["error"]


def test_get_llm_returns_the_configured_route_and_builds_no_client_yet(monkeypatch):
    monkeypatch.setattr(config, "GOOGLE_API_KEY", "test-key")
    llm = get_llm("router")
    assert isinstance(llm, RoutedModel) and llm.models == config.MODEL_ROUTES["router"] and llm._clients == {}
    assert not isinstance(get_llm("judge", model=SECONDARY), RoutedModel)  # explicit model: one client


# --- budgets --------------------------------------------------------------------------------------------------------

def test_tenant_budget_blocks_before_the_model_is_called():
    gateway.reset(BudgetTracker(usd_limit=0.001, token_limit=10**9))
    a = FakeClient(PRIMARY)  # 1000 in + 500 out at list price = 0.00155 USD, over the 0.001 limit after one call
    with tenant_scope("visitor-1"):
        invoke_with_retry(a, [("human", "q1")], node="router")
        with pytest.raises(BudgetExceeded):
            invoke_with_retry(a, [("human", "q2")], node="router")
    assert a.calls == 1
    denied = ledger()[-1]
    assert denied["outcome"] == "budget_denied" and denied["tenant"] == "visitor-1"
    assert tracing.totals(ledger())["llm_calls"] == 1  # the refusal is not a model call
    invoke_with_retry(a, [("human", "q3")], node="router")  # no tenant (evals, nightly job): no budget
    with tenant_scope("visitor-2"):  # budgets are per tenant
        invoke_with_retry(a, [("human", "q4")], node="router")
    assert a.calls == 3


def test_token_budget():
    gateway.reset(BudgetTracker(usd_limit=10.0, token_limit=1500))
    with tenant_scope("t"):
        invoke_with_retry(FakeClient(PRIMARY), [("human", "q")], node="n")
        with pytest.raises(BudgetExceeded, match="token"):
            invoke_with_retry(FakeClient(PRIMARY), [("human", "q2")], node="n")


def test_budget_is_rebuilt_from_the_ledger_after_a_restart():
    with tenant_scope("visitor-1"):
        invoke_with_retry(FakeClient(PRIMARY), [("human", "q")], node="n")
    spent_before = gateway.budget().spent("visitor-1")
    gateway.reset()  # a new process: empty memory, same ledger file
    assert gateway.budget().spent("visitor-1") == spent_before and spent_before["tokens"] == 1500


def test_service_maps_budget_to_429_and_refunds_the_question():
    from ria.limits import UsageLimiter
    from ria.service import AskService, BudgetReached

    class App:
        def invoke(self, payload, config=None):
            raise BudgetExceeded("s1", "cost (USD)", 0.06, 0.05)

    svc = AskService(limiter=UsageLimiter(5, 60), app_factory=App)
    with pytest.raises(BudgetReached):
        svc.ask("How many orders in 2010?", session_id="s1")
    assert svc.limit_info("s1")["session_remaining"] == 5


# --- ledger and request ids -----------------------------------------------------------------------------------------

def test_every_ledger_line_of_a_request_carries_its_request_id():
    from test_graph import services
    from ria.graph import ask, build_graph

    s = services([("data", "How many orders were returned in December 2010?")],
                 sql_replies=["SELECT COUNT(DISTINCT invoice_no) AS n FROM returns", "2 orders were returned."])
    out = ask(build_graph(s), "How many orders were returned in December 2010?", "t1")
    calls = ledger()
    assert len(calls) == 3 and {c["request_id"] for c in calls} == {out["request_id"]}
    trace = json.loads(tracing.TRACES_PATH.read_text(encoding="utf-8").splitlines()[-1])
    assert trace["request_id"] == out["request_id"]


# --- every call goes through the gateway ----------------------------------------------------------------------------

def test_no_code_calls_a_model_client_except_through_the_gateway():
    """Provider clients are built only in llm.py, and llm._call is used only by the gateway."""
    files = [p for d in ("src/ria", "evals", "scripts", "app") for p in (ROOT / d).rglob("*.py")]
    offenders = []
    for p in files:
        text = p.read_text(encoding="utf-8")
        rel = p.relative_to(ROOT).as_posix()
        if rel != "src/ria/llm.py" and re.search(r"ChatGoogleGenerativeAI|with_structured_output\(", text):
            offenders.append(f"{rel}: builds or calls a model client")
        if rel not in ("src/ria/llm.py", "src/ria/gateway.py") and re.search(r"\b_call\(", text):
            offenders.append(f"{rel}: calls llm._call directly")
        if re.search(r"\bllm\.invoke\(|_llm\.invoke\(", text):
            offenders.append(f"{rel}: invokes a model directly")
    assert offenders == []
