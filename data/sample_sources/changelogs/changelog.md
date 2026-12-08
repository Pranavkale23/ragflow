# AcmeCloud Product Changelog

## v2.4.0 - 2026-12-01
- Added **Webhook Dead-Letter Queue (DLQ)** replay API (`POST /v2/webhooks/replay`).
- Increased default webhook timeout from 3s to **5s** before triggering retry backoff.
- **Breaking Change**: Deprecated legacy `X-API-Key` header in favor of `Authorization: Bearer <token>`.

## v2.3.2 - 2026-11-18
- Reduced p99 latency on `/v2/events/export` by 42% using partitioned PostgreSQL reads.
- Fixed edge case where `Retry-After` header was omitted on burst 429 responses.
