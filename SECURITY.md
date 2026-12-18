# Security

## Reporting a vulnerability

Please report it privately through GitHub: the repository's **Security** tab, **Report a vulnerability**. Do not
open a public issue for it. You will get an answer within a week.

## What the server exposes

- `server\chert_api.py` listens on 127.0.0.1 by default (`--host` changes it). It serves `/v1/messages`,
  `/v1/chat/completions`, `/v1/models`, `/v1/messages/count_tokens`, `/slots`, `/props` and `/health`.
- With `--api-key`, every request must carry the key (`Authorization: Bearer <key>` or `x-api-key`). Without it,
  the API accepts any request: use that only on a machine you alone use.
- The engine (`chert.exe --serve`) listens on 127.0.0.1 only, with no key. The API starts it and is its only
  client; do not forward its port.
- Chat templates are rendered in Jinja2's sandbox. The API runs no tools itself: tool calls are returned to the
  client, which decides what to run.

If you serve Chert to other machines, put it behind a key and a firewall rule limited to the machines that need it.
