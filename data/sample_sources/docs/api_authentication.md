# API Authentication & Scoped Tokens

AcmeCloud API v2 uses scoped Bearer tokens for all REST and GraphQL requests.

## Creating an API Key
1. Open **Workspace Settings -> Developer -> API Keys**.
2. Choose **Create Scoped Key** and select least-privilege scopes (`read:metrics`, `write:webhooks`).
3. Store the key securely; secrets are displayed only once.

## Request Header Format
Send requests over HTTPS with:
```http
Authorization: Bearer <YOUR_SCOPED_TOKEN>
```

## Token Rotation Policy
- Production keys should be rotated every **90 days**.
- Revoked tokens return HTTP `401 Unauthorized` immediately across all edge regions.
