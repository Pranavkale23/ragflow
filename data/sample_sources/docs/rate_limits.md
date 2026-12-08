# API Rate Limits & Quotas

AcmeCloud enforces sliding-window rate limits per workspace tier to ensure fair multi-tenant throughput.

## Tier Limits
- **Starter**: 120 requests/minute
- **Growth**: 1,200 requests/minute
- **Enterprise**: 10,000 requests/minute (burst up to 250 req/sec)

## Handling HTTP 429 Responses
Inspect the `Retry-After` response header (in seconds) and implement jittered exponential backoff in your client SDK.
