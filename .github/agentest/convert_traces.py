"""Convert the any-agent sample traces in docs/traces/*_trace.json to OTLP/JSON for agentest.

The samples are OpenTelemetry SDK span exports ({"spans": [...], "final_output": ...})
that use the older attribute names gen_ai.tool.args and the call_llm operation.
This writes one OTLP/JSON file per sample with resourceSpans, execute_tool,
gen_ai.tool.call.arguments, chat spans, and messages in the parts format.
Standard library only.

Usage: python convert_traces.py <docs/traces dir> <output dir>
"""

import glob
import json
import os
import sys
from typing import Any


def parts_messages(raw: Any) -> list[dict[str, Any]] | None:
    """Turn a JSON message list into the parts format agentest reads."""
    try:
        msgs = json.loads(raw)
    except (TypeError, ValueError):
        return None
    if not isinstance(msgs, list):
        return None
    out = []
    for m in msgs:
        if not isinstance(m, dict):
            continue
        content = m.get("content")
        if isinstance(content, list):
            content = " ".join(
                str(x.get("text", "")) for x in content if isinstance(x, dict)
            )
        out.append(
            {
                "role": m.get("role", "user"),
                "parts": [
                    {"type": "text", "content": "" if content is None else str(content)}
                ],
            }
        )
    return out


def value(v: Any) -> dict[str, Any]:
    """Wrap a span attribute value in the OTLP JSON value shape."""
    if isinstance(v, bool):
        return {"boolValue": v}
    if isinstance(v, (int, float)):
        return {"doubleValue": v}
    return {"stringValue": v if isinstance(v, str) else json.dumps(v)}


def span_status(raw: dict[str, Any]) -> dict[str, Any]:
    """Map an OpenTelemetry SDK span status to OTLP JSON."""
    codes = {"unset": 0, "ok": 1, "error": 2}
    code = str(raw.get("status_code") or "unset").lower()
    try:
        mapped = codes[code]
    except KeyError as exc:
        message = f"unknown span status: {code}"
        raise ValueError(message) from exc
    status: dict[str, Any] = {"code": mapped}
    description = raw.get("description")
    if description:
        status["message"] = str(description)
    return status


def convert(src: str, dst: str) -> None:
    """Convert one sample trace file to OTLP/JSON."""
    with open(src, encoding="utf-8") as fh:
        data = json.load(fh)
    spans = []
    for s in data["spans"]:
        ctx = s.get("context") or {}
        attrs = dict(s.get("attributes") or {})
        op = attrs.get("gen_ai.operation.name")
        if op == "call_llm":
            attrs["gen_ai.operation.name"] = "chat"
        if "gen_ai.tool.args" in attrs:
            attrs["gen_ai.tool.call.arguments"] = attrs.pop("gen_ai.tool.args")
        if op == "execute_tool" and "gen_ai.output" in attrs:
            attrs["gen_ai.tool.call.result"] = attrs["gen_ai.output"]
        if "gen_ai.input.messages" in attrs:
            pm = parts_messages(attrs["gen_ai.input.messages"])
            if pm is not None:
                attrs["gen_ai.input.messages"] = json.dumps(pm)
        if op == "invoke_agent":
            final = data.get("final_output")
            text = final if isinstance(final, str) else json.dumps(final)
            attrs["gen_ai.output.messages"] = json.dumps(
                [{"role": "assistant", "parts": [{"type": "text", "content": text}]}]
            )
        out = {
            "traceId": format(ctx.get("trace_id", 0), "032x"),
            "spanId": format(ctx.get("span_id", 0), "016x"),
            "name": s["name"],
            "startTimeUnixNano": str(s.get("start_time")),
            "endTimeUnixNano": str(s.get("end_time")),
            "attributes": [{"key": k, "value": value(v)} for k, v in attrs.items()],
        }
        source_status = s.get("status")
        if source_status is not None:
            out["status"] = span_status(source_status)
        parent = s.get("parent") or {}
        if parent.get("span_id") is not None:
            out["parentSpanId"] = format(parent["span_id"], "016x")
        spans.append(out)
    with open(dst, "w", encoding="utf-8") as fh:
        fh.write(
            json.dumps({"resourceSpans": [{"scopeSpans": [{"spans": spans}]}]}) + "\n"
        )


def main() -> None:
    """Convert every sample trace in the input folder."""
    src_dir, out_dir = sys.argv[1], sys.argv[2]
    os.makedirs(out_dir, exist_ok=True)
    files = sorted(glob.glob(os.path.join(src_dir, "*_trace.json")))
    converted = 0
    for src in files:
        name = os.path.basename(src)[: -len(".json")] + ".otlp.json"
        try:
            convert(src, os.path.join(out_dir, name))
        except (OSError, KeyError, TypeError, ValueError, AttributeError) as exc:
            sys.stderr.write(f"could not convert {src}: {exc}" + "\n")
            continue
        converted += 1
    sys.stdout.write(
        f"converted {converted} of {len(files)} traces to {out_dir}" + "\n"
    )
    if converted != len(files):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
