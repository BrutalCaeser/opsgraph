"""
OpsGraph Streamlit demo app.

Three panels:
  1. Chat interface — ask any question; the agent routes and answers.
  2. Graph explorer — interactive pyvis visualization of the knowledge graph.
  3. Discrepancy dashboard — count by type, total $ at risk, drill-down to evidence.

Run: streamlit run app/streamlit_app.py
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import streamlit as st
from dotenv import load_dotenv
from neo4j import GraphDatabase
from pyvis.network import Network

load_dotenv()

st.set_page_config(
    page_title="OpsGraph",
    page_icon="🔍",
    layout="wide",
    initial_sidebar_state="expanded",
)


# ── Neo4j driver ───────────────────────────────────────────────────────────────

@st.cache_resource
def get_driver():
    return GraphDatabase.driver(
        os.environ["NEO4J_URI"],
        auth=(os.environ["NEO4J_USER"], os.environ["NEO4J_PASSWORD"]),
    )


# ── Graph data helpers ─────────────────────────────────────────────────────────

@st.cache_data(ttl=60)
def load_graph_data(limit: int = 200):
    driver = get_driver()
    with driver.session() as session:
        nodes_raw = session.run("""
            MATCH (n)
            WHERE NOT n:LineItem
            RETURN elementId(n) AS nid, labels(n)[0] AS label, properties(n) AS props
            LIMIT $limit
        """, limit=limit).data()

        edges_raw = session.run("""
            MATCH (a)-[r]->(b)
            WHERE NOT a:LineItem AND NOT b:LineItem
            RETURN elementId(a) AS src, elementId(b) AS dst, type(r) AS rel
            LIMIT $limit
        """, limit=limit).data()

    return nodes_raw, edges_raw


def build_pyvis_html(nodes_raw, edges_raw) -> str:
    net = Network(height="500px", width="100%", bgcolor="#1a1a2e", font_color="white")
    net.barnes_hut(gravity=-8000, spring_length=120)

    label_colors = {
        "Vendor":        "#E74C3C",
        "PurchaseOrder": "#3498DB",
        "GoodsReceipt":  "#2ECC71",
        "Invoice":       "#F39C12",
        "Product":       "#9B59B6",
        "Discrepancy":   "#E67E22",
    }

    for n in nodes_raw:
        props = {k: v for k, v in n["props"].items() if k != "embedding"}
        label = n["label"]
        title_text = json.dumps(props, indent=2, default=str)[:500]
        display_label = (
            props.get("po_number") or props.get("invoice_number") or
            props.get("grn_number") or props.get("canonical_name") or
            props.get("sku") or props.get("discrepancy_id") or label
        )
        net.add_node(
            n["nid"],
            label=display_label,
            title=title_text,
            color=label_colors.get(label, "#95A5A6"),
            size=20 if label == "Vendor" else 15,
        )

    for e in edges_raw:
        net.add_edge(e["src"], e["dst"], label=e["rel"], color="#7F8C8D", width=1.5)

    html = net.generate_html(notebook=False)
    return html


@st.cache_data(ttl=30)
def load_discrepancies():
    driver = get_driver()
    with driver.session() as session:
        rows = session.run("""
            MATCH (inv:Invoice)-[:FLAGGED]->(d:Discrepancy)
            RETURN d.discrepancy_id   AS id,
                   d.type             AS type,
                   d.severity         AS severity,
                   d.amount_at_risk   AS amount,
                   d.detail           AS detail,
                   inv.invoice_number AS invoice,
                   d.detected_at      AS detected_at
            ORDER BY d.severity, d.amount_at_risk DESC
        """).data()
    return rows


@st.cache_data(ttl=30)
def load_stats():
    driver = get_driver()
    with driver.session() as session:
        counts = session.run("""
            MATCH (n)
            RETURN labels(n)[0] AS label, count(n) AS cnt
            ORDER BY label
        """).data()
    return {r["label"]: r["cnt"] for r in counts if r["label"]}


# ── Sidebar ────────────────────────────────────────────────────────────────────

st.sidebar.title("OpsGraph")
st.sidebar.caption("Operational Intelligence Graph — Procure-to-Pay")

stats = load_stats()
st.sidebar.markdown("### Graph Stats")
for label, count in stats.items():
    st.sidebar.metric(label, count)

page = st.sidebar.radio("View", ["Chat", "Graph Explorer", "Discrepancy Dashboard"])

# ── Chat ───────────────────────────────────────────────────────────────────────

if page == "Chat":
    st.title("Ask OpsGraph")
    st.caption("Powered by adaptive agentic-RAG | Routes: vector → graph → three-way match")

    if "messages" not in st.session_state:
        st.session_state.messages = []

    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            if msg.get("audit_trail"):
                with st.expander("Audit trail"):
                    st.json(msg["audit_trail"])

    if prompt := st.chat_input("Ask a question about your procurement data …"):
        st.session_state.messages.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)

        with st.chat_message("assistant"):
            with st.spinner("Thinking …"):
                try:
                    from opsgraph.agent.graph_agent import run_agent
                    result = run_agent(prompt)
                    answer = result["answer"]
                    audit = result["audit_trail"]
                    routing_info = f"_Routed as: **{result['query_class']}** — {result['router_reason']}_"
                except Exception as e:
                    answer = f"Error: {e}"
                    audit = []
                    routing_info = ""

            st.markdown(answer)
            if routing_info:
                st.markdown(routing_info)
            if audit:
                with st.expander("Audit trail"):
                    st.json(audit)

        st.session_state.messages.append({
            "role": "assistant",
            "content": answer,
            "audit_trail": audit,
        })

# ── Graph Explorer ─────────────────────────────────────────────────────────────

elif page == "Graph Explorer":
    st.title("Knowledge Graph Explorer")
    st.caption("Vendors, POs, GRNs, Invoices, Products (LineItems hidden for clarity)")

    limit = st.slider("Max nodes to display", 50, 500, 200, step=50)
    nodes_raw, edges_raw = load_graph_data(limit)
    st.info(f"Showing {len(nodes_raw)} nodes, {len(edges_raw)} edges")

    html = build_pyvis_html(nodes_raw, edges_raw)
    st.components.v1.html(html, height=520, scrolling=False)

    st.markdown("### Node color legend")
    cols = st.columns(6)
    for col, (label, color) in zip(cols, {
        "Vendor": "#E74C3C", "PurchaseOrder": "#3498DB", "GoodsReceipt": "#2ECC71",
        "Invoice": "#F39C12", "Product": "#9B59B6", "Discrepancy": "#E67E22",
    }.items()):
        col.markdown(
            f'<span style="background:{color};padding:4px 10px;border-radius:4px;'
            f'color:white;font-size:12px">{label}</span>',
            unsafe_allow_html=True,
        )

# ── Discrepancy Dashboard ──────────────────────────────────────────────────────

elif page == "Discrepancy Dashboard":
    st.title("Discrepancy Dashboard")
    st.caption("Flagged by the three-way match engine")

    if st.button("Run three-way match now"):
        with st.spinner("Running reconciliation …"):
            try:
                from opsgraph.reconcile.three_way_match import run_three_way_match
                driver = get_driver()
                discs = run_three_way_match(driver)
                st.success(f"Found {len(discs)} discrepancies.")
                st.cache_data.clear()
            except Exception as e:
                st.error(f"Error: {e}")

    rows = load_discrepancies()

    if not rows:
        st.info("No discrepancies flagged yet. Run three-way match to populate.")
    else:
        # Summary metrics
        total_at_risk = sum(r.get("amount") or 0 for r in rows)
        by_type: dict[str, int] = {}
        for r in rows:
            by_type[r["type"]] = by_type.get(r["type"], 0) + 1

        metric_cols = st.columns(len(by_type) + 1)
        metric_cols[0].metric("Total $ at risk", f"${total_at_risk:,.2f}")
        for i, (t, count) in enumerate(by_type.items()):
            metric_cols[i + 1].metric(t.replace("_", " ").title(), count)

        st.divider()

        # Severity filter
        severity_filter = st.multiselect(
            "Filter by severity",
            options=["critical", "high", "medium", "low"],
            default=["critical", "high"],
        )

        filtered = [r for r in rows if r.get("severity") in severity_filter]

        for disc in filtered:
            severity_color = {
                "critical": "🔴", "high": "🟠", "medium": "🟡", "low": "🟢"
            }.get(disc.get("severity", ""), "⚪")

            with st.expander(
                f"{severity_color} {disc['type'].replace('_', ' ').upper()} — "
                f"Invoice {disc['invoice']} — ${disc.get('amount') or 0:,.2f}"
            ):
                st.markdown(f"**Detail:** {disc['detail']}")
                st.markdown(f"**Severity:** {disc.get('severity', 'unknown')}")
                st.markdown(f"**Detected at:** {disc.get('detected_at', 'unknown')}")

                if st.button(f"Show invoice details", key=f"drill_{disc['id']}"):
                    driver = get_driver()
                    with driver.session() as session:
                        result = session.run("""
                            MATCH (inv:Invoice {invoice_number: $inv_num})
                            OPTIONAL MATCH (inv)-[:HAS_LINE]->(li:LineItem)
                            RETURN properties(inv) AS inv,
                                   collect(properties(li)) AS lines
                        """, inv_num=disc["invoice"]).single()
                        if result:
                            inv_props = {k: v for k, v in result["inv"].items() if k != "embedding"}
                            lines = [{k: v for k, v in li.items() if k != "embedding"}
                                     for li in result["lines"]]
                            st.json({"invoice": inv_props, "line_items": lines})
