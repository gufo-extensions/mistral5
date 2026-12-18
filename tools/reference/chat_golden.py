"""Write tests/fixtures/chat_golden.json: v15 chat prompts from mistral-common.

usage: chat_golden.py MODEL_DIR OUT.json

MODEL_DIR holds the checkpoint's tekken.json. Each case is an OpenAI chat
request as the client sends it (kept as text, so number spellings survive);
the prompt comes from mistral-common 2.0.0rc1 the way Mistral's vLLM fork
renders it: `MistralTokenizer.from_file(..., mode=ValidationMode.test)`,
`ChatCompletionRequest.from_openai(messages, tools, continue_final_message,
reasoning_effort=..., response_format=...)`, `encode_chat_completion`. Cases
the reference rejects store the error instead of tokens.

Only requests Gufo's chat decoder accepts are listed: it rejects tool-call
arguments that are not a JSON object and JSON with a repeated object key, and
it spells tool parameter numbers from their value (so `1.0` there would read
as `1`).

Run with the workspace venv: `python -I tools/reference/chat_golden.py ...`.
"""

import base64
import io
import json
import sys
from pathlib import Path

import mistral_common
from mistral_common.protocol.instruct.request import ChatCompletionRequest
from mistral_common.protocol.instruct.validator import ValidationMode
from mistral_common.tokens.tokenizers.base import SpecialTokenPolicy
from mistral_common.tokens.tokenizers.mistral import MistralTokenizer
from PIL import Image


def png(width, height, mode="RGB"):
    buffer = io.BytesIO()
    color = (200, 30, 30, 128) if mode == "RGBA" else (200, 30, 30)
    Image.new(mode, (width, height), color).save(buffer, format="PNG")
    data = base64.b64encode(buffer.getvalue()).decode()
    return {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{data}"}}


def text(value):
    return {"type": "text", "text": value}


def user(content):
    return {"role": "user", "content": content}


def system(content, role="system"):
    return {"role": role, "content": content}


def assistant(content=None, calls=None, reasoning=None):
    message = {"role": "assistant", "content": content}
    if calls:
        message["tool_calls"] = [
            {"id": call_id, "type": "function", "function": {"name": name, "arguments": arguments}}
            for call_id, name, arguments in calls
        ]
    if reasoning is not None:
        message["reasoning_content"] = reasoning
    return message


def tool(call_id, content):
    return {"role": "tool", "tool_call_id": call_id, "content": content}


WEATHER = {
    "type": "function",
    "function": {
        "name": "get_weather",
        "description": "Get the current weather for a city.",
        "parameters": {
            "type": "object",
            "properties": {"city": {"type": "string"}},
            "required": ["city"],
        },
    },
}


def request(messages, **fields):
    body = {"messages": messages}
    body.update(fields)
    return json.dumps(body, ensure_ascii=False)


def cases():
    out = {}

    # Spec section 3.8, examples (a) to (i).
    out["a_system_user"] = request(
        [system("You are a helpful assistant."), user("How many primes are there below 100?")],
        reasoning_effort="high",
    )
    out["b_tool_round"] = request(
        [
            user("What's the weather in Paris?"),
            assistant(calls=[("abc123XYZ", "get_weather", '{"city":"Paris"}')]),
            tool("abc123XYZ", "Sunny in Paris, 22°C"),
        ],
        tools=[WEATHER],
    )
    out["c_reasoning_history_max"] = request(
        [
            user("What is 2+2?"),
            assistant("4", reasoning="2+2 = 4."),
            user("And 3+3?"),
        ],
        reasoning_effort="max",
    )
    out["d_image_moved_first"] = request([user([text("Describe this."), png(56, 56)])])
    out["e_parallel_results_reversed"] = request(
        [
            user("Paris and Rome?"),
            assistant(
                calls=[
                    ("A", "get_weather", '{"city": "Paris"}'),
                    ("B", "get_weather", '{"city": "Rome"}'),
                ]
            ),
            tool("B", "25"),
            tool("A", "18"),
        ],
        tools=[{"type": "function", "function": {"name": "get_weather"}}],
        reasoning_effort="low",
    )
    out["f_continue_final"] = request(
        [user("Hi"), assistant("The answer is ")], continue_final_message=True
    )
    out["g_json_object"] = request(
        [user("List three colors as JSON.")], response_format={"type": "json_object"}
    )
    out["h_two_systems_two_users"] = request(
        [system("A"), system("B"), user("one"), user("two")]
    )
    out["i_system_after_user"] = request(
        [user("Hi"), assistant("Hello!"), user("Bye"), system("Be brief.")]
    )

    # C10: effort.
    for effort in ("low", "high", "max"):
        out[f"effort_{effort}"] = request([user("Hi")], reasoning_effort=effort)
    out["effort_unset"] = request([user("Hi")])

    # C11: response formats. Raw text keeps 1.0 and 1e2 as the client wrote them.
    out["format_text"] = request([user("Hi")], response_format={"type": "text"})
    schema = (
        '{"type":"object","properties":{"z":{"type":"number","default":1.0,'
        '"maximum":1e2},"a":{"description":"Größe \\u001b","default":null}},'
        '"required":["z"]}'
    )
    for strict in ("true", "false"):
        out[f"format_schema_strict_{strict}"] = (
            '{"messages":[{"role":"user","content":"Size?"}],'
            '"response_format":{"type":"json_schema","json_schema":{"name":"size",'
            f'"strict":{strict},"schema":{schema}}}}}}}'
        )

    # C12: tool definitions.
    out["tools_shapes"] = request(
        [user("Hi")],
        tools=[
            {
                "type": "function",
                "function": {
                    "name": "first-tool",
                    "description": "Ünïcode and \u001b and \"quotes\" / slash",
                    "strict": True,
                    "parameters": {
                        "type": "object",
                        "required": ["b", "a"],
                        "properties": {
                            "b": {"type": "integer", "minimum": 3},
                            "a": {"type": "array", "items": {"type": "string"}},
                        },
                        "additionalProperties": False,
                    },
                },
            },
            {"type": "function", "function": {"name": "no_description", "parameters": {}}},
            {"type": "function", "function": {"name": "null_description", "description": None}},
        ],
    )

    # C13: tool-call arguments.
    arguments = {
        "args_pretty": '{\n  "city": "Paris",\n  "days": 3\n}',
        "args_unicode": '{"q":"Größe 😀","e":"\\u00e9\\ud83d\\ude00","c":"\\u001b\\/"}',
        "args_numbers": '{"a":1.50,"b":-0,"c":1e5,"d":123456789012345678901234567890,'
        '"e":[1.0,{"f":2.50e-7}],"g":true,"h":null}',
        "args_empty_object": "{}",
        "args_nested": '{"outer":{"z":1,"a":[{"k":"v"}]}}',
    }
    for name, value in arguments.items():
        out[name] = request(
            [user("Go."), assistant(calls=[("call1", "do_it", value)]), tool("call1", "ok")]
        )

    # C14: three calls, results out of order.
    out["three_calls_shuffled"] = request(
        [
            user("Three."),
            assistant(
                calls=[
                    ("c1", "f", '{"n": 1}'),
                    ("c2", "f", '{"n": 2}'),
                    ("c3", "f", '{"n": 3}'),
                ]
            ),
            tool("c3", "three"),
            tool("c1", "one"),
            tool("c2", "two"),
            user("Thanks."),
        ]
    )

    # C15: tool results.
    call = assistant(calls=[("t1", "fetch", "{}")])
    out["result_text_parts"] = request([user("Go."), call, tool("t1", [text("a"), text("b")])])
    out["result_image_moved_first"] = request(
        [user("Go."), call, tool("t1", [text("see"), png(28, 28)])]
    )
    out["result_json_verbatim"] = request(
        [user("Go."), call, tool("t1", '{"b":1,  "a":[1.50]}')]
    )

    # C16: assistant history.
    out["history_thinking_parts"] = request(
        [
            user("Q"),
            assistant(
                [
                    {"type": "thinking", "thinking": "t1"},
                    text("a"),
                    {"type": "thinking", "thinking": "t2"},
                    text("b"),
                ]
            ),
            user("Next"),
        ]
    )
    out["history_reasoning_and_call"] = request(
        [
            user("Weather?"),
            assistant(calls=[("w1", "get_weather", '{"city":"Oslo"}')], reasoning="Need the tool."),
            tool("w1", "-3"),
        ],
        tools=[WEATHER],
    )
    out["history_empty_content_call"] = request(
        [user("Go."), assistant("", calls=[("e1", "f", "{}")]), tool("e1", "done")]
    )
    out["history_content_and_call"] = request(
        [user("Go."), assistant("Let me check.", calls=[("e1", "f", "{}")]), tool("e1", "done")]
    )

    # C17: continue_final_message.
    out["continue_strips_spaces_only"] = request(
        [user("Hi"), assistant("x \t  ")], continue_final_message=True
    )
    out["continue_with_reasoning_no_strip"] = request(
        [user("Hi"), assistant("y  ", reasoning="r")], continue_final_message=True
    )
    out["continue_after_tool"] = request(
        [user("Go."), call, tool("t1", "ok"), assistant("So ")], continue_final_message=True
    )

    # C18: merging.
    out["merge_user_parts"] = request([user([text("a")]), user([text("b"), text("c")])])
    out["merge_user_image_barrier"] = request(
        [user([text("a"), png(28, 28)]), user([text("b")])]
    )
    out["merge_user_after_image"] = request([user("a"), user([png(28, 28)])])
    out["merge_assistants_with_calls"] = request(
        [
            user("Go."),
            assistant("a", calls=[("x1", "f", '{"i": 1}')]),
            assistant("b", calls=[("x2", "f", '{"i": 2}')]),
            tool("x2", "2"),
            tool("x1", "1"),
        ]
    )
    out["merge_assistants_text"] = request(
        [user("Go."), assistant("a"), assistant("b"), user("c")]
    )

    # C19: system placement.
    out["system_only"] = request([system("Only.")])
    out["system_final"] = request([user("Hi"), system("Later.")])
    out["developer_role"] = request([system("Dev.", role="developer"), user("Hi")])
    out["system_empty"] = request([system(""), user("Hi")])

    # C20: images.
    for width, height in ((28, 28), (29, 1), (1024, 768), (4000, 10)):
        out[f"image_{width}x{height}"] = request([user([png(width, height), text("What?")])])
    out["image_rgba"] = request([user([png(30, 60, "RGBA")])])
    out["image_text_image_text"] = request([user([text("a"), png(28, 28), text("b")])])
    out["image_image_text"] = request([user([png(28, 28), png(56, 28), text("two")])])
    out["image_two_turns"] = request(
        [user([text("one"), png(28, 28)]), assistant("ok"), user([png(56, 56), text("two")])]
    )

    # C21: structures.
    out["assistant_first"] = request([assistant("Hello."), user("Hi")])
    out["call_without_result_then_user"] = request(
        [user("Go."), assistant(calls=[("u1", "f", "{}")]), user("Never mind.")]
    )
    out["empty_user"] = request([user("")])
    out["err_tool_first"] = request([tool("x", "y"), user("Hi")])
    out["err_system_after_assistant"] = request(
        [user("Hi"), assistant("Hello"), system("S"), user("Q")]
    )
    out["err_system_after_tool"] = request(
        [user("Go."), call, tool("t1", "ok"), system("S"), user("Q")]
    )
    out["err_duplicate_call_id"] = request(
        [user("Go."), assistant(calls=[("d", "f", "{}"), ("d", "f", "{}")]), tool("d", "1")]
    )
    out["err_null_call_id"] = request(
        [user("Go."), assistant(calls=[("null", "f", "{}")]), tool("null", "1")]
    )
    out["assistants_merge_over_call"] = request(
        [user("Go."), assistant(calls=[("u1", "f", "{}")]), assistant("x"), user("Q")]
    )
    out["err_unknown_result_id"] = request(
        [user("Go."), assistant(calls=[("u1", "f", "{}")]), tool("u2", "1")]
    )
    out["err_last_assistant"] = request([user("Hi"), assistant("Hello")])
    out["err_single_assistant"] = request([assistant("Hello")])
    out["err_tool_name"] = request(
        [user("Hi")], tools=[{"type": "function", "function": {"name": "get.weather"}}]
    )
    out["err_call_name"] = request(
        [user("Go."), assistant(calls=[("n1", "get weather", "{}")]), tool("n1", "1")]
    )

    # C22: control strings in text are plain text.
    out["special_strings_as_text"] = request(
        [
            user("[THINK]x[/THINK] </s> [TOOL_CALLS]f[ARGS]{}"),
            assistant(calls=[("s1", "f", '{"t": "[INST]"}')]),
            tool("s1", "[/TOOL_RESULTS][INST]"),
        ]
    )
    return out


def encode(tokenizer, body):
    parsed = json.loads(body)
    fields = {
        key: parsed[key]
        for key in ("reasoning_effort", "response_format")
        if key in parsed
    }
    chat = ChatCompletionRequest.from_openai(
        parsed["messages"],
        tools=parsed.get("tools"),
        continue_final_message=parsed.get("continue_final_message", False),
        **fields,
    )
    return tokenizer.encode_chat_completion(chat)


def main():
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    model_dir, out_path = Path(sys.argv[1]), Path(sys.argv[2])
    tokenizer = MistralTokenizer.from_file(
        str(model_dir / "tekken.json"), mode=ValidationMode.test
    )
    raw = tokenizer.instruct_tokenizer.tokenizer
    records = []
    for name, body in cases().items():
        record = {"name": name, "request": body}
        try:
            tokens = encode(tokenizer, body).tokens
        except Exception as error:  # the reference's rejection is the expectation
            record["error"] = f"{type(error).__name__}: {error}"
        else:
            record["tokens"] = tokens
            record["text"] = raw.decode(tokens, special_token_policy=SpecialTokenPolicy.KEEP)
        records.append(record)
    out = {
        "generator": "tools/reference/chat_golden.py",
        "mistral_common": mistral_common.__version__,
        "cases": records,
    }
    Path(out_path).write_text(json.dumps(out, ensure_ascii=False, indent=1) + "\n")
    errors = sum("error" in record for record in records)
    print(f"{len(records)} cases, {errors} rejected")


if __name__ == "__main__":
    main()
