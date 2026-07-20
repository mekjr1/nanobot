# Nanobot OpenAI-Compatible API: Run a Local Agent Behind /v1/chat/completions

nanobot can expose a minimal OpenAI-compatible endpoint for local integrations:

```bash
nanobot plugins enable api
nanobot agent -m "Hello!"
nanobot serve
```

Run the CLI check first. If `nanobot agent -m "Hello!"` fails, fix provider or config setup before debugging the API server. By default, the API binds to `127.0.0.1:8900`. You can change this in `config.json`.

For setup help, see [`quick-start.md`](./quick-start.md), [`providers.md`](./providers.md), and [`troubleshooting.md`](./troubleshooting.md).

## Authentication

Local-only `127.0.0.1` usage does not require an API key. If you bind the API
server to all interfaces with `api.host: "0.0.0.0"` or `"::"`, nanobot requires
`api.apiKey`; otherwise startup fails to avoid exposing an unauthenticated agent
endpoint on the network.

```json
{
  "api": {
    "host": "0.0.0.0",
    "port": 8900,
    "apiKey": "${NANOBOT_API_KEY}"
  }
}
```

When `api.apiKey` is set, send it as a Bearer token on API routes. The health
endpoint remains unauthenticated so local probes and load balancers can still
check process health.

```bash
curl http://127.0.0.1:8900/v1/models \
  -H "Authorization: Bearer $NANOBOT_API_KEY"
```

## Behavior

- Session isolation: pass `"session_id"` in the request body to isolate conversations; omit for a shared default session (`api:default`). If provided, it must be a string, is trimmed of surrounding whitespace, capped at 128 **UTF-8 bytes** (not characters, so Unicode ids remain usable — e.g. 32 four-byte emoji fit, 33 do not), must be encodable as UTF-8 (no lone surrogates), and must not contain ASCII control characters (including CR/LF) — invalid values return `400`.
- Single-message input: each request must contain exactly one `user` message
- Fixed model: omit `model`, pass the same model shown by `/v1/models`, or pass the stable alias `"nanobot"` — all three are treated as the configured model; any other value returns `400`
- Streaming: set `stream=true` to receive Server-Sent Events (`text/event-stream`) with OpenAI-compatible delta chunks, terminated by `data: [DONE]`; omit or set `stream=false` for a single JSON response
- **File uploads**: supports images, PDF, Word (.docx), Excel (.xlsx), PowerPoint (.pptx) via JSON base64 or `multipart/form-data` (max 10MB per file)
- API requests run in the synthetic `api` channel, so the `message` tool does **not** automatically deliver to Telegram/Discord/etc. To proactively send to another chat, call `message` with an explicit `channel` and `chat_id` for an enabled channel.

Example tool call for cross-channel delivery from an API session:

```json
{
  "content": "Build finished successfully.",
  "channel": "telegram",
  "chat_id": "123456789"
}
```

If `channel` points to a channel that is not enabled in your config, nanobot will queue the outbound event but no platform delivery will occur.

## Endpoints

- `GET /health`
- `GET /v1/models`
- `GET /v1/capabilities`
- `POST /v1/chat/completions`

## OpenLive Integration

nanobot's `/v1` surface is designed to be a first-class backend for OpenLive
chat frontends, while keeping the important invariant: **nanobot owns memory
and tools, OpenLive does not.** OpenLive should never send conversation
history, tool definitions, or a system prompt to nanobot — it only sends the
latest user turn, and nanobot replies using its own agent loop, session
store, and tool registry.

The matching client implementation lives on the
[`mekjr1/openlive` integration branch](https://github.com/mekjr1/openlive/tree/feat/nanobot-integration).

### Setup

```bash
nanobot serve
```

- Base URL: `http://<host>:<port>/v1` (default `http://127.0.0.1:8900/v1`)
- Set `api.apiKey` in `config.json` (or `NANOBOT_API_KEY` via `${VAR}`
  interpolation) whenever the server is reachable from anywhere other than
  `127.0.0.1`; nanobot refuses to start otherwise (see **Authentication**
  above).
- TLS is not terminated by nanobot itself — put a reverse proxy (nginx,
  Caddy, Cloudflare Tunnel, etc.) in front of `nanobot serve` for any
  deployment reachable outside localhost, and point OpenLive at the proxy's
  HTTPS URL.

### Capabilities discovery

Before wiring up a new deployment, OpenLive can call `GET /v1/capabilities` to
confirm the contract instead of hard-coding assumptions:

```bash
curl http://127.0.0.1:8900/v1/capabilities -H "Authorization: ******"
```

The response reports the fixed model name (and its stable alias), that
session/history/tools are agent-managed, that requests must contain exactly
one user message, SSE streaming support (including
`stream_options.include_usage`), image support, and whether `api.apiKey` is
configured (never the key value itself).

### Model alias for offline fallback

`POST /v1/chat/completions` accepts the stable alias `"nanobot"` in the
`model` field as equivalent to the configured model name — use it (or omit
`model` entirely) before live model discovery via `GET /v1/models` has run,
for example on OpenLive's first request after startup. `GET /v1/models` also
lists this alias alongside the real model name. Any other `model` value is
still rejected with `400`.

### Chat ID → session_id mapping

Map each stable OpenLive chat/conversation ID directly to nanobot's
`session_id` field so the two systems agree on where a conversation lives:

```json
{ "messages": [{"role": "user", "content": "hi"}], "session_id": "openlive-chat-42" }
```

Reusing the same `session_id` for a given OpenLive chat is what lets nanobot
replay prior turns from its own session store; there is no need (and no
support) for OpenLive to resend prior turns itself. Every successful
response — streaming or not — echoes the normalized session id back via the
`X-Nanobot-Session-Id` response header, so OpenLive can confirm which
nanobot session handled the request without nanobot leaking its internal
`api:<session_id>` storage key. `session_id` must be a plain string of at
most 128 UTF-8 bytes (Unicode is fine — this is a byte cap, not a character
count) with no control characters and no unencodable content (e.g. lone
surrogates); malformed values (wrong type, too many bytes, or containing
embedded newlines) are rejected with `400` rather than silently truncated or
forwarded into the internal key.

### Images

Send images the same way as any other client of this API: base64
`data:` URLs in the multimodal `content` array, or file uploads via
`multipart/form-data` (see **File Upload** sections below). Remote
`image_url` links are rejected.

### Streaming and usage

Set `"stream": true` for SSE. If OpenLive also sets
`"stream_options": {"include_usage": true}`, nanobot appends one extra
`chat.completion.chunk` with an empty `choices` array and populated `usage`
right before `[DONE]`, matching the OpenAI wire contract. Omitting
`stream_options` keeps the stream exactly as before (content chunks, a
`finish_reason: "stop"` chunk, then `[DONE]`).

## curl

```bash
curl http://127.0.0.1:8900/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "messages": [{"role": "user", "content": "hi"}],
    "session_id": "my-session"
  }'
```

## File Upload (JSON base64)

Send images inline using the OpenAI multimodal content format:

```bash
curl http://127.0.0.1:8900/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "messages": [{"role": "user", "content": [
      {"type": "text", "text": "Describe this image"},
      {"type": "image_url", "image_url": {"url": "data:image/png;base64,iVBOR..."}}
    ]}]
  }'
```

## File Upload (multipart/form-data)

Upload any supported file type (images, PDF, Word, Excel, PPT) via multipart:

```bash
# Single file
curl http://127.0.0.1:8900/v1/chat/completions \
  -F "message=Summarize this report" \
  -F "files=@report.docx"

# Multiple files with session isolation
curl http://127.0.0.1:8900/v1/chat/completions \
  -F "message=Compare these files" \
  -F "files=@chart.png" \
  -F "files=@data.xlsx" \
  -F "session_id=my-session"
```

Supported file types:
- **Images**: PNG, JPEG, GIF, WebP (sent to AI as base64 for vision analysis)
- **Documents**: PDF, Word (.docx), Excel (.xlsx), PowerPoint (.pptx) (text extracted and sent to AI)
- **Text**: TXT, Markdown, CSV, JSON, etc. (read directly)

## Python (`requests`)

```python
import requests

resp = requests.post(
    "http://127.0.0.1:8900/v1/chat/completions",
    json={
        "messages": [{"role": "user", "content": "hi"}],
        "session_id": "my-session",  # optional: isolate conversation
    },
    timeout=120,
)
resp.raise_for_status()
print(resp.json()["choices"][0]["message"]["content"])
```

## Python (`openai`)

```python
from openai import OpenAI

client = OpenAI(
    base_url="http://127.0.0.1:8900/v1",
    api_key="dummy",
)

resp = client.chat.completions.create(
    model="MiniMax-M2.7",
    messages=[{"role": "user", "content": "hi"}],
    extra_body={"session_id": "my-session"},  # optional: isolate conversation
)
print(resp.choices[0].message.content)
```
