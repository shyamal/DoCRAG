"""
EKI — Enterprise Knowledge Intelligence
Streamlit Frontend
==================
Run with:
    streamlit run frontend/app.py

Requires the EKI backend to be running:
    docker compose up          (full stack)
    uvicorn main:app --reload  (API only, for local dev)
"""

import time

import requests
import streamlit as st

from api_client import EKIClient

# ─────────────────────────────────────────────────────────────────────────────
# Page config — must be the first Streamlit call
# ─────────────────────────────────────────────────────────────────────────────

st.set_page_config(
    page_title="EKI — Enterprise Knowledge Intelligence",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded",
)


# ─────────────────────────────────────────────────────────────────────────────
# Session State Defaults
# ─────────────────────────────────────────────────────────────────────────────

st.session_state.setdefault("api_url", "http://localhost:8000")
st.session_state.setdefault("api_key", "eki-dev-key-changeme")
st.session_state.setdefault("chat_history", [])  # list of {question, response, metrics, chunks, cache_hit}


# ─────────────────────────────────────────────────────────────────────────────
# Error Handling Helper
# ─────────────────────────────────────────────────────────────────────────────

def safe_api_call(fn, *args, **kwargs):
    """
    Wraps an EKIClient method call.
    Returns (result, error_message).
    On success: (data, None)
    On failure: (None, "human-readable error string")
    """
    try:
        return fn(*args, **kwargs), None
    except (requests.exceptions.ConnectionError, requests.exceptions.Timeout):
        return None, (
            "❌ Cannot reach the EKI backend (connection refused or timed out).  \n"
            "Make sure it is running:  \n"
            "```\ndocker compose up\n```  \n"
            "or for API-only local dev:  \n"
            "```\ncd /Users/Development/DoCRAG && uvicorn main:app --reload\n```"
        )
    except requests.exceptions.HTTPError as e:
        code = e.response.status_code
        if code == 401:
            return None, "❌ Invalid or missing API key. Update it on the **⚙️ Settings** page."
        if code == 429:
            return None, "⏱️ Rate limit exceeded (60 req/min). Wait a moment and try again."
        if code == 413:
            return None, "📦 File too large. Maximum upload size is 50 MB."
        if code == 400:
            try:
                detail = e.response.json().get("detail", str(e))
            except Exception:
                detail = e.response.text[:200] or str(e)
            return None, f"❌ Bad request: {detail}"
        if code == 500:
            try:
                detail = e.response.json().get("detail", str(e))
            except Exception:
                detail = e.response.text[:200] or "Internal server error"
            return None, f"❌ Backend error: {detail}"
        try:
            detail = e.response.json().get("detail", e.response.text[:200])
        except Exception:
            detail = e.response.text[:200]
        return None, f"❌ HTTP {code}: {detail}"
    except Exception as e:
        return None, f"❌ Unexpected error: {e}"


# ─────────────────────────────────────────────────────────────────────────────
# HTML Table Renderer  (avoids st.dataframe / pyarrow entirely)
# ─────────────────────────────────────────────────────────────────────────────

def render_table(rows: list[dict]) -> None:
    """
    Render a list-of-dicts as a styled HTML table.
    Values should already be pre-formatted strings before calling this.
    Avoids st.dataframe() and st.column_config — no pyarrow required.
    """
    if not rows:
        st.info("No data.")
        return
    headers = list(rows[0].keys())
    th_style = "text-align:left;padding:8px 14px;background:#f0f2f6;font-weight:600;border-bottom:2px solid #d0d3da"
    td_style = "padding:7px 14px;border-bottom:1px solid #e8eaed;font-size:14px"
    header_html = "".join(f"<th style='{th_style}'>{h}</th>" for h in headers)
    body_rows = []
    for row in rows:
        cells = []
        for h in headers:
            val = row.get(h)
            display = val if val is not None else "—"
            cells.append(f"<td style='{td_style}'>{display}</td>")
        body_rows.append("<tr>" + "".join(cells) + "</tr>")
    table_html = (
        "<div style='overflow-x:auto;margin-bottom:8px'>"
        "<table style='border-collapse:collapse;width:100%'>"
        f"<thead><tr>{header_html}</tr></thead>"
        f"<tbody>{''.join(body_rows)}</tbody>"
        "</table></div>"
    )
    st.markdown(table_html, unsafe_allow_html=True)


# ─────────────────────────────────────────────────────────────────────────────
# Sidebar Navigation
# ─────────────────────────────────────────────────────────────────────────────

with st.sidebar:
    st.title("🧠 EKI")
    st.caption("Enterprise Knowledge Intelligence")
    st.divider()

    page = st.radio(
        "Navigate",
        ["💬 Chat", "📄 Documents", "📊 Monitoring", "⚙️ Settings"],
        label_visibility="collapsed",
    )

    st.divider()
    st.caption(f"API: `{st.session_state.api_url}`")


# Build the API client from current session state (rebuilt on every Streamlit re-run)
client = EKIClient(st.session_state.api_url, st.session_state.api_key)


# ─────────────────────────────────────────────────────────────────────────────
# Page 1 — 💬 Chat
# ─────────────────────────────────────────────────────────────────────────────

def show_chat(client: EKIClient):
    st.title("💬 Chat with your documents")
    st.caption("Ask anything about your uploaded PDFs. EKI will find the relevant passages and answer.")

    # ── Query Settings expander ──────────────────────────────────────────────
    with st.expander("⚙️ Query Settings", expanded=False):
        col1, col2, col3 = st.columns(3)

        with col1:
            top_k = st.slider("Source chunks (top_k)", min_value=1, max_value=20, value=5)

        with col2:
            rewrite_strategy = st.selectbox(
                "Query strategy",
                options=["expand", "hyde", "none"],
                index=0,
                help=(
                    "**expand** — adds synonyms/related terms  \n"
                    "**hyde** — generates a hypothetical answer to improve retrieval  \n"
                    "**none** — uses your query as-is"
                ),
            )

        with col3:
            # Try to load prompt versions; fall back to a static list on error
            prompts_data, err = safe_api_call(client.get_prompts)
            if prompts_data:
                all_versions = [p["version"] for p in prompts_data.get("prompts", [])]
                active = prompts_data.get("active_version", "v1.0")
                # Put active version first
                if active in all_versions:
                    all_versions = [active] + [v for v in all_versions if v != active]
            else:
                all_versions = ["v1.0"]
                active = "v1.0"

            prompt_version = st.selectbox(
                "Prompt version",
                options=all_versions,
                index=0,
                help="Which system prompt to use for the LLM. Active version shown first.",
            )

    # ── Question input ───────────────────────────────────────────────────────
    question = st.text_area(
        "Your question",
        placeholder="e.g. What are the key findings in the Q3 report?",
        height=100,
        label_visibility="collapsed",
    )

    ask_col, _ = st.columns([1, 5])
    ask_clicked = ask_col.button("🔍 Ask EKI", type="primary", use_container_width=True)

    # ── Handle query ─────────────────────────────────────────────────────────
    if ask_clicked:
        if not question.strip():
            st.warning("Please enter a question before clicking Ask.")
            st.stop()

        if len(question.strip()) < 3:
            st.warning("Question is too short (minimum 3 characters).")
            st.stop()

        with st.spinner("Searching documents and generating answer…"):
            result, err = safe_api_call(
                client.query,
                question=question.strip(),
                top_k=top_k,
                rewrite_strategy=rewrite_strategy,
                prompt_version=prompt_version,
            )

        if err:
            st.error(err)
            st.stop()

        # Save to session history
        st.session_state.chat_history.append({
            "question": question.strip(),
            "response": result["response"],
            "metrics": result.get("metrics"),
            "chunks": result.get("chunks_used", []),
            "cache_hit": result.get("cache_hit", False),
            "status": result.get("status"),
        })

        # ── Display result ───────────────────────────────────────────────────

        # Cache hit badge
        if result.get("cache_hit"):
            st.success("⚡ **Cache Hit** — answered from semantic cache (0 tokens used)")

        # Rewritten query
        rq = result.get("rewritten_query")
        if rq and rq != question.strip():
            with st.expander(f"🔄 Query was rewritten ({result.get('rewrite_strategy', '')})", expanded=False):
                st.markdown(f"> {rq}")

        # No context warning
        if result.get("status") == "no_context":
            st.warning("⚠️ No relevant documents found. Upload some PDFs first, or rephrase your question.")

        # The answer
        st.markdown("### Answer")
        st.markdown(result["response"])

        # Metrics row
        metrics = result.get("metrics")
        if metrics:
            m1, m2, m3, m4 = st.columns(4)
            m1.metric("⏱ Latency", f"{metrics['latency_ms']:.0f} ms")
            m2.metric("🔢 Tokens", f"{metrics['total_tokens']:,}")
            m3.metric("💰 Cost", f"${metrics['estimated_cost_usd']:.6f}")
            m4.metric("🤖 Model", metrics.get("model", "—"))

        # Source chunks
        chunks = result.get("chunks_used", [])
        if chunks:
            with st.expander(f"📄 {len(chunks)} source chunk(s) used", expanded=False):
                for i, chunk in enumerate(chunks, 1):
                    page_label = f"p.{chunk['page_number']}" if chunk.get("page_number") else "page ?"
                    score_pct = f"{chunk['score'] * 100:.1f}%"
                    st.markdown(
                        f"**#{i}** &nbsp;&nbsp; Score: `{score_pct}` &nbsp;|&nbsp; {page_label}"
                    )
                    st.code(chunk["text_preview"], language=None)
                    if i < len(chunks):
                        st.divider()
        else:
            st.caption("No source chunks were used (cache hit or no context).")

    # ── Session History ──────────────────────────────────────────────────────
    history = st.session_state.chat_history
    if len(history) > 0:
        st.divider()
        with st.expander(f"🕐 Session history ({len(history)} queries)", expanded=False):
            # Show most recent first
            for item in reversed(history[-10:]):
                cache_label = " ⚡" if item.get("cache_hit") else ""
                st.markdown(f"**Q:** {item['question']}{cache_label}")
                # Truncate long answers
                ans = item["response"]
                if len(ans) > 300:
                    ans = ans[:300] + "…"
                st.markdown(f"**A:** {ans}")
                if item.get("metrics"):
                    m = item["metrics"]
                    st.caption(
                        f"⏱ {m['latency_ms']:.0f}ms · "
                        f"🔢 {m['total_tokens']:,} tokens · "
                        f"💰 ${m['estimated_cost_usd']:.6f}"
                    )
                st.divider()


# ─────────────────────────────────────────────────────────────────────────────
# Page 2 — 📄 Documents
# ─────────────────────────────────────────────────────────────────────────────

STATUS_EMOJI = {
    "ready": "✅ Ready",
    "processing": "⏳ Processing",
    "error": "❌ Error",
}


def show_documents(client: EKIClient):
    st.title("📄 Document Library")
    st.caption("Upload PDFs to add them to the knowledge base. EKI will parse, chunk, and embed them automatically.")

    # ── Upload section ───────────────────────────────────────────────────────
    st.subheader("Upload a new document")
    uploaded_file = st.file_uploader(
        "Choose a PDF file",
        type=["pdf"],
        label_visibility="collapsed",
    )

    if uploaded_file is not None:
        file_size_mb = len(uploaded_file.getvalue()) / (1024 * 1024)
        st.caption(f"📎 **{uploaded_file.name}** — {file_size_mb:.2f} MB")

        if st.button("⬆️ Ingest Document", type="primary"):
            with st.spinner(f"Ingesting '{uploaded_file.name}'… this may take 30–60s for large PDFs."):
                result, err = safe_api_call(
                    client.upload_document,
                    file_bytes=uploaded_file.getvalue(),
                    filename=uploaded_file.name,
                )

            if err:
                st.error(err)
            else:
                status_label = STATUS_EMOJI.get(result["status"], result["status"])
                st.success(
                    f"✅ **{result['filename']}** ingested successfully!  \n"
                    f"Status: {status_label} · {result['chunk_count']} chunks · "
                    f"Embedding model: `{result['embedding_model']}`"
                )
                # Force a rerun so the document list refreshes
                time.sleep(0.5)
                st.rerun()

    st.divider()

    # ── Vector store stats ───────────────────────────────────────────────────
    stats, err = safe_api_call(client.get_ingest_stats)
    if stats:
        st.info(
            f"🗄️ **Vector store:** {stats['total_vectors']:,} vectors · "
            f"{stats['embedding_dimension']}d embeddings"
        )
    elif err:
        st.warning(f"Could not load vector store stats: {err}")

    # ── Document list ────────────────────────────────────────────────────────
    hdr_col, refresh_col = st.columns([5, 1])
    hdr_col.subheader("All documents")
    if refresh_col.button("🔄 Refresh", use_container_width=True):
        st.rerun()

    docs, err = safe_api_call(client.list_documents)

    if err:
        st.error(err)
        return

    if not docs:
        st.info("No documents yet. Upload a PDF above to get started.")
        return

    rows = []
    for d in docs:
        rows.append({
            "Filename": d["filename"],
            "Status": STATUS_EMOJI.get(d["status"], d["status"]),
            "Chunks": d["chunk_count"],
            "Size (MB)": f"{d['file_size_bytes'] / (1024 * 1024):.2f} MB",
            "Uploaded": d["upload_date"].replace("T", " ")[:19],
            "Model": d["embedding_model"],
        })

    render_table(rows)
    st.caption(f"{len(docs)} document(s) total")


# ─────────────────────────────────────────────────────────────────────────────
# Page 3 — 📊 Monitoring
# ─────────────────────────────────────────────────────────────────────────────

def show_monitoring(client: EKIClient):
    st.title("📊 Monitoring Dashboard")
    st.caption("Live metrics from the EKI backend. Evaluation scores (faithfulness, relevance) appear a few seconds after each query.")

    # Auto-refresh toggle
    auto_refresh = st.checkbox("🔄 Auto-refresh every 30 seconds", value=False)

    # ── Aggregate stats ──────────────────────────────────────────────────────
    stats, err = safe_api_call(client.get_stats)
    if err:
        st.error(err)
        return

    st.subheader("Overview")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("📬 Total Queries", f"{stats['total_queries']:,}")
    c2.metric(
        "⏱ Avg Latency",
        f"{stats['avg_latency_ms']:.0f} ms",
        help="Average end-to-end query latency (including LLM call)",
    )
    c3.metric(
        "🎯 Avg Faithfulness",
        f"{stats['avg_faithfulness_score']:.1%}",
        help="How well the answer is grounded in retrieved context (0–100%)",
    )
    c4.metric(
        "💰 Total Cost",
        f"${stats['total_cost_usd']:.4f}",
        help="Cumulative OpenAI API cost across all queries",
    )

    # Secondary stats row
    s1, s2, s3 = st.columns(3)
    s1.metric("📖 Avg Context Relevance", f"{stats['avg_context_relevance_score']:.1%}")
    s2.metric("🔢 Avg Tokens / Query", f"{stats['avg_tokens_per_query']:.0f}")
    s3.metric("❌ Error Rate", f"{stats['error_rate']:.1%}")

    st.divider()

    # ── KPI Targets ──────────────────────────────────────────────────────────
    dashboard, err2 = safe_api_call(client.get_dashboard)
    if not err2 and dashboard:
        st.subheader("KPI Targets")
        kpi = dashboard["kpi_status"]

        k1, k2 = st.columns(2)
        faith_label = "✅ Target met" if kpi["faithfulness_met"] else "❌ Below target"
        faith_delta = f"Target ≥ {kpi['faithfulness_target']:.0%}"
        k1.metric("Faithfulness KPI", faith_label, faith_delta)

        lat_label = "✅ Target met" if kpi["latency_met"] else "❌ Above target"
        lat_delta = f"Target ≤ {kpi['latency_target_ms']:.0f} ms"
        k2.metric("Latency KPI", lat_label, lat_delta)

        # ── Per-prompt breakdown ─────────────────────────────────────────────
        by_prompt = dashboard.get("by_prompt_version", [])
        if by_prompt:
            st.divider()
            st.subheader("Per Prompt Version")
            prompt_rows = [
                {
                    "Version": r["prompt_version"],
                    "Queries": r["query_count"],
                    "Avg Latency": f"{r['avg_latency_ms']:.0f} ms",
                    "Faithfulness": f"{r['avg_faithfulness_score']:.1%}",
                    "Relevance": f"{r['avg_context_relevance_score']:.1%}",
                    "Total Cost": f"${r['total_cost_usd']:.6f}",
                }
                for r in by_prompt
            ]
            render_table(prompt_rows)

    st.divider()

    # ── Recent Query Logs ────────────────────────────────────────────────────
    st.subheader("Recent Queries (last 20)")
    logs, err3 = safe_api_call(client.get_logs, limit=20)

    if err3:
        st.error(err3)
    elif not logs:
        st.info("No queries yet. Use the **💬 Chat** page to ask your first question.")
    else:
        log_rows = []
        for log in logs:
            q = log.get("query") or ""
            log_rows.append({
                "Query": q[:60] + ("…" if len(q) > 60 else ""),
                "Status": log.get("status", "—"),
                "Model": log.get("model", "—"),
                "Prompt": log.get("prompt_version", "—"),
                "Latency": f"{log['latency_ms']:.0f} ms" if log.get("latency_ms") is not None else "—",
                "Tokens": log.get("total_tokens") if log.get("total_tokens") is not None else "—",
                "Cost": f"${log['estimated_cost_usd']:.6f}" if log.get("estimated_cost_usd") is not None else "—",
                "Faithfulness": f"{log['faithfulness_score']:.2f}" if log.get("faithfulness_score") is not None else "—",
                "Relevance": f"{log['context_relevance_score']:.2f}" if log.get("context_relevance_score") is not None else "—",
                "Time": (log.get("created_at") or "")[:19].replace("T", " "),
            })
        render_table(log_rows)

    # Auto-refresh: sleep then rerun (runs after full render)
    if auto_refresh:
        time.sleep(30)
        st.rerun()


# ─────────────────────────────────────────────────────────────────────────────
# Page 4 — ⚙️ Settings
# ─────────────────────────────────────────────────────────────────────────────

def show_settings():
    st.title("⚙️ Settings")
    st.caption("Configure the connection to the EKI backend. Changes take effect immediately.")

    st.subheader("API Configuration")

    with st.form("settings_form"):
        new_url = st.text_input(
            "API Base URL",
            value=st.session_state.api_url,
            help="The URL where the EKI FastAPI backend is running.",
            placeholder="http://localhost:8000",
        )
        new_key = st.text_input(
            "API Key",
            value=st.session_state.api_key,
            type="password",
            help="Your X-API-Key. Set via EKI_API_KEYS in the backend .env file.",
            placeholder="eki-dev-key-changeme",
        )
        save_clicked = st.form_submit_button("💾 Save & Test Connection", type="primary")

    if save_clicked:
        st.session_state.api_url = new_url.strip().rstrip("/")
        st.session_state.api_key = new_key.strip()

        # Test the connection with the new settings
        test_client = EKIClient(st.session_state.api_url, st.session_state.api_key)
        with st.spinner("Testing connection…"):
            health, err = safe_api_call(test_client.health)

        if err:
            st.error(err)
        else:
            st.success("✅ Connected to EKI backend!")

            # Show health details
            status = health.get("status", "unknown")
            st.markdown(f"**Status:** `{status}`")

            cbs = health.get("circuit_breakers", {})
            if cbs:
                st.subheader("Circuit Breakers")
                cb_rows = []
                for name, info in cbs.items():
                    cb_rows.append({
                        "Breaker": name.replace("_", " ").title(),
                        "State": info.get("state", "—"),
                        "Failures": info.get("failure_count", 0),
                    })
                render_table(cb_rows)

    st.divider()

    st.subheader("Quick Reference")
    st.markdown("""
| Setting | Default | Description |
|---------|---------|-------------|
| API URL | `http://localhost:8000` | FastAPI backend base URL |
| API Key | `eki-dev-key-changeme` | Set in backend `.env` as `EKI_API_KEYS` |
| Rate limit | 60 req/min | Per API key, sliding window |

**Start the backend:**
```bash
# Full stack (recommended)
docker compose up

# API only (local dev)
uvicorn main:app --reload
```

**Generate a new API key:**
```bash
python3 -c "import secrets; print('eki-' + secrets.token_hex(16))"
```
    """)


# ─────────────────────────────────────────────────────────────────────────────
# Router — dispatch to the selected page
# ─────────────────────────────────────────────────────────────────────────────

if page == "💬 Chat":
    show_chat(client)
elif page == "📄 Documents":
    show_documents(client)
elif page == "📊 Monitoring":
    show_monitoring(client)
elif page == "⚙️ Settings":
    show_settings()
