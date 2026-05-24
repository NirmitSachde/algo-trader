# ADR: Dashboard Deployment Strategy

**Date:** 2026-05  
**Status:** Accepted

## Context

The Streamlit dashboard needs to be publicly accessible to demonstrate live paper-trading P&L. Two free options exist:

1. **Streamlit Community Cloud** — reads data from a periodically synced cloud store (Cloudflare R2 or S3)
2. **Render free tier** — run dashboard in the same container as live-runner, expose via Caddy reverse proxy

## Decision

**Render free tier with Caddy** — simpler deployment, lower latency reads (DuckDB is local), no S3 sync lag.

## Consequences

- Dashboard reads `data/journal.duckdb` directly — zero propagation delay
- Render free tier sleeps after 15 minutes of inactivity (acceptable for demo purposes)
- `docker-compose.yml` exposes port 8501; Caddy terminates TLS and proxies to Streamlit
