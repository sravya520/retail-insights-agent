"""Live check of the model gateway's fallback against the real Gemini API.

The primary model of every route is made to fail with a simulated daily-quota error (fault injection, no request is
sent for it), so every call must fall back to config.FALLBACK_MODEL. The script asks one data question through the
full graph with the response cache off, prints the ledger lines of that request, and checks:

  * every model call of the request carries the same request_id as the trace line
  * every primary-model attempt failed with the simulated fault
  * every successful call was made by the fallback model, either as a fallback after the primary failed in the same
    call (fallback_from) or with the primary skipped by the quota breaker (skipped), because after the first
    daily-quota failure the gateway skips that model for the rest of the quota day
  * the request completed: trajectory ends with the verifier and the answer was verified

Cost: about 3 calls of the fallback model, whose free daily quota is small (about 17 calls measured on 2026-10-25).

Exit codes: 0 all checks passed, 1 a check failed.
Run: python scripts/gateway_probe.py [--write]   (--write puts the result in docs/results.md, section gateway_probe)
     python scripts/gateway_probe.py --request-id ID [--write]   re-checks a saved request from the logs, no API call
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from ria import config, tracing  # noqa: E402

QUESTION = "How many orders were cancelled in January 2011?"


def _jsonl(path: Path) -> list[dict]:
    return [json.loads(l) for l in path.read_text(encoding="utf-8-sig").splitlines() if l.strip()] if path.exists() else []


def evaluate(calls: list[dict], trace: dict, primary: str, fallback: str) -> dict[str, bool]:
    failed = [c for c in calls if c["model"] == primary]
    answered = [c for c in calls if c["outcome"] == "ok"]
    return {
        "every call carries the request id": bool(calls) and all(c.get("request_id") == trace.get("request_id") for c in calls),
        "every primary attempt failed with the simulated fault": bool(failed) and all(
            c["outcome"] == "error" and "simulated by RIA_GATEWAY_FAULTS" in (c.get("error") or "") for c in failed),
        "every successful call was made by the fallback model (fallback_from or skipped primary)": bool(answered) and all(
            c["model"] == fallback and (c.get("fallback_from") == primary or primary in (c.get("skipped") or []))
            for c in answered),
        "the request completed and the answer was verified": (trace.get("trajectory") or [None])[-1] == "verifier"
            and trace.get("verified") is True,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Live fallback check for the model gateway")
    ap.add_argument("--write", action="store_true", help="write the result to docs/results.md")
    ap.add_argument("--request-id", help="re-check a request already in the logs instead of making new calls")
    args = ap.parse_args()

    primary, fallback = config.GEMINI_MODEL, config.FALLBACK_MODEL
    if args.request_id:
        rid = args.request_id
        answer = None
    else:
        config.LLM_CACHE_ENABLED = False
        config.GATEWAY_FAULTS = {primary}
        from ria.graph import ask, build_graph, default_services
        out = ask(build_graph(default_services()), QUESTION, thread_id="gateway-probe", label="gateway_probe")
        rid, answer = out["request_id"], out["answer"]

    calls = [c for c in _jsonl(tracing.LLM_CALLS_PATH) if c.get("request_id") == rid]
    traces = [t for t in _jsonl(tracing.TRACES_PATH) if t.get("request_id") == rid]
    if not calls or not traces:
        sys.exit(f"No ledger or trace lines found for request {rid}")
    trace = traces[-1]
    when = calls[0]["ts"].replace("T", " ")[:16]

    print(f"request_id {rid}  route {trace['route']}  trajectory {trace['trajectory']}  verified {trace['verified']}")
    if answer:
        print(f"answer: {answer}")
    print("\nnode                 model                    outcome  fallback_from            skipped")
    for c in calls:
        print(f"{c['node']:20s} {c['model']:24s} {c['outcome']:8s} {(c.get('fallback_from') or ''):24s} {c.get('skipped') or ''}")
    checks = evaluate(calls, trace, primary, fallback)
    print()
    for name, ok in checks.items():
        print(f"{'PASS' if ok else 'FAIL'}  {name}")

    if args.write:
        from ria.results_md import update_section
        rows = "\n".join(f"| {c['node']} | `{c['model']}` | {c['outcome']} | {c.get('fallback_from') or ''} | "
                         f"{', '.join(c.get('skipped') or [])} |" for c in calls)
        update_section("gateway_probe", f"""### Model gateway: live fallback check (`python scripts/gateway_probe.py`)

Run on {when} (local time), request `{rid}`, with the response cache off. The primary model `{primary}` was made to
fail with a simulated daily-quota error (fault injection, no request sent), so every call had to be answered by
`{fallback}`. Question: "{trace.get('question')}". Route `{trace['route']}`, trajectory
`{' > '.join(trace['trajectory'])}`, verified `{trace['verified']}`.

| Node | Model | Outcome | Fallback from | Skipped (quota breaker) |
|---|---|---|---|---|
{rows}

Checks: {sum(checks.values())} of {len(checks)} passed ({'; '.join(f"{k}: {'pass' if v else 'FAIL'}" for k, v in checks.items())}).

The first version of the third check required `fallback_from` on every successful call and reported FAIL on this
run: after the router's primary call failed, the quota breaker skipped the primary model for the two SQL calls, so
they carry `skipped` instead. That is the designed behaviour, so the check was corrected to accept either, and this
same run was re-checked from the saved logs (`--request-id {rid}`) instead of being repeated. One question, one run:
this shows the fallback path works end to end against the real API. It is not a reliability measurement.
Successful fallback-model calls: {sum(1 for c in calls if c['outcome'] == 'ok')}. Cost at list prices:
${sum(c.get('cost_usd') or 0 for c in calls):.5f}.""")
        print("\nWrote section gateway_probe to docs/results.md")
    sys.exit(0 if all(checks.values()) else 1)


if __name__ == "__main__":
    main()
