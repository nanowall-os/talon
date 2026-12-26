# HTTP API

`talon serve` offers a subset of the OpenAI API. It listens on `127.0.0.1` only, has no authentication and handles one
request at a time. Read the [security policy](../SECURITY.md#deployment) before you expose it through a proxy.

| Endpoint | Description |
|:---|:---|
| `GET /health` | `{"status": "ok"}` once the model is loaded |
| `GET /v1/models` | The loaded model |
| `POST /v1/chat/completions` | Chat completion |

## Chat completions

| Field | Description |
|:---|:---|
| `messages` | Roles `system`, `user`, `assistant` and `tool`. `content` is a string |
| `max_tokens` | Default 512, maximum 4096 |
| `tools`, `tool_choice` | See [function calls](#function-calls) |

Other fields are ignored. Decoding is always greedy, so `temperature` has no effect, and `stream` is not supported.
The request body is limited to 1 MiB and the prompt to 8192 tokens. Errors return a 4xx status with `error.message`.

Besides `choices` and `usage`, an answer has a `timings` object with the names used by llama.cpp's server:

| Field | Description |
|:---|:---|
| `prompt_n`, `prompt_ms`, `prompt_per_second` | Prompt processing |
| `predicted_n`, `predicted_ms`, `predicted_per_second` | Generation |
| `cache_n` | Prompt tokens taken from the function-call prefix cache |
| `draft_n`, `draft_n_accepted` | Speculative decoding |

## Function calls

Send OpenAI-style `tools`. Talon accepts up to 32 functions with flat object parameters: strings, integers, numbers and
booleans, with `required` and `enum`. Set `tool_choice` to `auto`, `required`, `none` or a named function.

A valid call returns `finish_reason: "tool_calls"` and one entry in `message.tool_calls`. Parse its `function.arguments`
as JSON. To let the model answer with the result, send the same `tools`, the assistant message, and a `tool` message with
the matching `tool_call_id` and a string result. Use `tool_choice: "none"` for the final answer.

> [!IMPORTANT]
> Talon proposes a call and never runs one. The caller must enforce permissions, check the arguments and ask for approval
> before any change. A call that passes the schema check does not prove what the user wanted.

### Fast path

For a single question with an optional system message and up to nine functions, Talon scores the first token of each
function name instead of generating the call. It keeps one system prompt and menu in memory as a prefix cache. It fills in
arguments only when they are unambiguous: no parameters, or a single integer or IP address copied from the question. A
named `tool_choice` with such arguments needs no inference at all. Everything else goes through the model's normal tool
template. `TALON_DISABLE_SELECTOR=1` turns the fast path off.

### Read-only guard

If a system message contains `read-only` and the last user message contains a word such as `delete`, `restart` or
`update`, Talon answers that read-only tools cannot make changes, without running the model. This is a keyword check: it
can also decline a harmless question that contains such a word. It is not a security boundary.
