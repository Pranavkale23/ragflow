"""Streamlit UI for the Automated RAG & AI Feature Store Pipeline."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from src.bot.rag_service import SupportBotService
from src.config import get_settings
from src.pipeline.models import DocumentStatus, SourceType
from src.pipeline.storage import create_store
from src.pipeline.sync import PipelineRunner

st.set_page_config(
    page_title="RAG Feature Store & AI Support Bot",
    page_icon="⚡",
    layout="wide",
)


@st.cache_resource
def get_store_instance():
    cfg = get_settings()
    store = create_store(cfg)
    store.init_schema()
    return cfg, store


cfg, store = get_store_instance()

st.title("⚡ Automated RAG & AI Feature Store Pipeline")
st.caption(
    "Continuous SaaS Docs, Support Tickets & Changelog Ingestion • "
    "CDC Stale-Context Prevention • OpenAI Token & Cost Telemetry"
)

tab_bot, tab_cdc, tab_costs = st.tabs(
    ["💬 AI Support Bot", "🔄 CDC & Document Freshness", "💰 Token & API Cost Analytics"]
)

with tab_bot:
    col_q, col_filter = st.columns([3, 1])
    with col_filter:
        source_choice = st.selectbox(
            "Filter Context Source",
            options=["All Sources", "saas_docs", "support_tickets", "changelogs"],
        )
        top_k = st.slider("Top-K Chunks", min_value=1, max_value=8, value=4)
    with col_q:
        question = st.text_input(
            "Ask the AI Support Bot",
            placeholder="e.g., How do webhook retries work, or what changed in v2.4.0?",
        )

    if st.button("Ask Support Bot", type="primary") and question.strip():
        try:
            bot = SupportBotService(settings=cfg, store=store)
            src_filter = (
                None if source_choice == "All Sources" else SourceType(source_choice)
            )
            with st.spinner("Retrieving active pgvector context & generating answer..."):
                result = bot.answer_question(
                    question=question.strip(), top_k=top_k, source_type=src_filter
                )
            st.markdown("### Answer")
            st.markdown(result.answer)

            m1, m2, m3 = st.columns(3)
            m1.metric("Tokens Used (Query)", f"{result.tokens_used:,}")
            m2.metric("Query Cost (USD)", f"${result.cost_usd:.6f}")
            m3.metric("Active Citations", len(result.citations))

            if result.citations:
                st.markdown("#### Verified Active Sources")
                for cite in result.citations:
                    st.markdown(
                        f"- **[{cite.index}] {cite.title}** (`{cite.source_type.value}`, "
                        f"v{cite.version}, similarity `{cite.similarity:.3f}`) — {cite.url}"
                    )
        except Exception as exc:
            st.error(f"Query failed: {exc}")

with tab_cdc:
    st.subheader("Change Data Capture (CDC) & Stale-Document Prevention")

    c1, c2 = st.columns([1, 3])
    with c1:
        if st.button("▶ Run Incremental CDC Sync Now", type="primary"):
            try:
                runner = PipelineRunner(settings=cfg, store=store)
                with st.spinner("Extracting sources, diffing SHA-256 hashes, updating pgvector..."):
                    summaries = runner.sync_all()
                st.success(f"Completed {len(summaries)} source syncs!")
            except Exception as exc:
                st.error(f"Sync failed: {exc}")

    docs = store.list_documents(include_deleted=True)
    active_docs = [d for d in docs if d.status == DocumentStatus.ACTIVE]
    deleted_docs = [d for d in docs if d.status == DocumentStatus.DELETED]
    runs = store.get_sync_runs(limit=25)

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Active Documents", len(active_docs))
    k2.metric("Deleted (Tombstoned)", len(deleted_docs))
    k3.metric("Total Sync Runs", len(runs))
    k4.metric("Backend", cfg.store_backend)

    st.markdown("#### Document Registry (`active` vs `deleted`)")
    if docs:
        doc_df = pd.DataFrame(
            [
                {
                    "id": d.id,
                    "source_type": d.source_type.value,
                    "external_id": d.external_id,
                    "title": d.title,
                    "version": d.version,
                    "status": d.status.value,
                    "content_hash": d.content_hash[:12],
                    "last_synced_at": d.last_synced_at.isoformat(),
                    "deleted_at": d.deleted_at.isoformat() if d.deleted_at else None,
                }
                for d in docs
            ]
        )
        st.dataframe(doc_df, use_container_width=True, hide_index=True)
    else:
        st.info("No documents ingested yet. Click **Run Incremental CDC Sync Now** above.")

    st.markdown("#### Sync Run Audit History")
    if runs:
        run_df = pd.DataFrame([r.model_dump() for r in runs])
        st.dataframe(run_df, use_container_width=True, hide_index=True)

with tab_costs:
    st.subheader("OpenAI Token & API Cost Observability")
    summary = store.get_cost_summary()
    logs = store.get_cost_logs(limit=100)

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total Tokens Billed", f"{summary['total_tokens']:,}")
    c2.metric("Total Spend (USD)", f"${summary['total_cost_usd']:.6f}")
    c3.metric("API Calls Logged", summary["total_calls"])
    c4.metric("Tokens Saved by CDC", f"{summary['tokens_saved_by_cdc']:,}")

    if summary["breakdown"]:
        st.markdown("#### Spend Breakdown by Operation & Model")
        st.dataframe(pd.DataFrame(summary["breakdown"]), use_container_width=True, hide_index=True)

    if logs:
        st.markdown("#### Recent API Cost Logs")
        log_df = pd.DataFrame(
            [
                {
                    "created_at": r.created_at.isoformat(),
                    "run_id": r.run_id,
                    "operation": r.operation_type,
                    "model": r.model,
                    "prompt_tokens": r.prompt_tokens,
                    "completion_tokens": r.completion_tokens,
                    "total_tokens": r.total_tokens,
                    "cost_usd": r.cost_usd,
                }
                for r in logs
            ]
        )
        st.dataframe(log_df, use_container_width=True, hide_index=True)
    else:
        st.info("No API cost records logged yet.")
