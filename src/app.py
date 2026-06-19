# app.py

import io
import json
import uuid
from datetime import datetime

import matplotlib.patches as mpatches
import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

from allocation import (
    BFSGreedyAllocator,
    GeneticAllocator,
    GreedyAllocator,
    OptimalAllocator,
)
from nlp_module import DisasterNLP
from pathfinding import Router
from simulation import GRID_SIZE, get_base_grid, get_default_units

st.set_page_config(page_title="DROS Enterprise AI", layout="wide")

TYPE_STYLE = {
    "Fire":       {"color": "#f97316", "marker": "^", "label": "Fire"},
    "Medical":    {"color": "#ef4444", "marker": "P", "label": "Medical"},
    "Rescue":     {"color": "#a855f7", "marker": "*", "label": "Rescue"},
    "Flood":      {"color": "#3b82f6", "marker": "v", "label": "Flood"},
    "Earthquake": {"color": "#eab308", "marker": "D", "label": "Earthquake"},
}

ALGO_MAP = {
    "Optimal (Hungarian)": OptimalAllocator,
    "Genetic":             GeneticAllocator,
    "Greedy A*":           GreedyAllocator,
    "Greedy BFS":          BFSGreedyAllocator,
}


# ---------------------------------------------------------------------------
# State helpers
# ---------------------------------------------------------------------------

def fresh_state():
    st.session_state.nlp              = DisasterNLP()
    st.session_state.grid             = get_base_grid().copy()   # FIX APP defensive copy
    st.session_state.units            = get_default_units()
    st.session_state.disasters        = []
    st.session_state.assignments      = []
    st.session_state.paths_astar      = {}
    st.session_state.paths_bfs        = {}
    st.session_state.history          = []
    
    # FIX RESET: Use conditional assignment or pop to avoid modifying widget key direct restriction
    if "active_allocator" not in st.session_state:
        st.session_state.active_allocator = "Optimal (Hungarian)"
        
    st.session_state.solve_in_progress = False  # FIX APP3
    st.session_state.pop('comparison_results', None)


def _purge_stale_paths():
    """
    FIX APP5: remove path entries for:
    1. Units whose assigned disaster no longer exists.
    2. Units that have NO active assignment at all.
    """
    active_disaster_ids = {d['id'] for d in st.session_state.disasters}
    assigned_unit_ids = {
        a['u_idx'] for a in st.session_state.assignments
        if a['d_id'] in active_disaster_ids
    }
    all_path_keys = (
        set(st.session_state.paths_astar) | set(st.session_state.paths_bfs)
    )
    for u_idx in all_path_keys:
        if u_idx not in assigned_unit_ids:
            st.session_state.paths_astar.pop(u_idx, None)
            st.session_state.paths_bfs.pop(u_idx, None)


def _store_path(global_u_idx, path, algo_choice):
    """
    FIX APP1: store path from allocator result, never re-route for display.
    Clears the other dict entry so only one path style is shown per unit.
    """
    if algo_choice == "Greedy BFS":
        st.session_state.paths_bfs[global_u_idx]   = path
        st.session_state.paths_astar.pop(global_u_idx, None)
    else:
        st.session_state.paths_astar[global_u_idx] = path
        st.session_state.paths_bfs.pop(global_u_idx, None)


# ---------------------------------------------------------------------------
# Dev validation panel
# ---------------------------------------------------------------------------

def _validate_algo_isolation():
    test_grid = np.zeros((5, 5), dtype=int)
    test_grid[2, 2] = 1

    start, goal = (0, 0), (4, 4)
    bfs_path,   bfs_len,   _, bfs_exp   = Router.bfs(test_grid, start, goal)
    astar_path, astar_len, _, astar_exp = Router.a_star(test_grid, start, goal)

    bfs_ok    = (len(bfs_path) > 0 and bfs_len != -1 and bfs_exp > 0)
    astar_ok  = (len(astar_path) > 0 and astar_len != -1 and astar_exp > 0)
    distinct_ok = (bfs_exp != astar_exp)

    unit_mock    = [{"name": "Mock U", "pos": (1, 1), "type": "Fire", "status": "available"}]
    disaster_mock = [{"id": "mock_d", "type": "Fire", "priority": 0.90, "label": "HIGH", "pos": (1, 1)}]

    alloc_status = {}
    try:
        gr     = GreedyAllocator(unit_mock, disaster_mock, test_grid)
        res_gr = gr.solve()
        alloc_status["Greedy A*"] = "PASS" if len(res_gr) == 1 else "FAIL"
    except Exception as e:
        alloc_status["Greedy A*"] = f"FAIL: {e}"

    try:
        bfs_gr     = BFSGreedyAllocator(unit_mock, disaster_mock, test_grid)
        res_bfs_gr = bfs_gr.solve()
        alloc_status["Greedy BFS"] = "PASS" if len(res_bfs_gr) == 1 else "FAIL"
    except Exception as e:
        alloc_status["Greedy BFS"] = f"FAIL: {e}"

    try:
        ga     = GeneticAllocator(unit_mock, disaster_mock, test_grid, generations=5, pop_size=5)
        res_ga = ga.solve()
        alloc_status["Genetic"] = "PASS" if len(res_ga) == 1 else "FAIL"
    except Exception as e:
        alloc_status["Genetic"] = f"FAIL: {e}"

    try:
        import scipy  # noqa: F401
        opt     = OptimalAllocator(unit_mock, disaster_mock, test_grid)
        res_opt = opt.solve()
        alloc_status["Optimal"] = "PASS" if len(res_opt) == 1 else "FAIL"
    except ImportError:
        alloc_status["Optimal"] = "SKIP"
    except Exception as e:
        alloc_status["Optimal"] = f"FAIL: {e}"

    with st.sidebar.expander("🛠️ Dev: algo check", expanded=False):
        st.write("**Pathfinding Isolation:**")
        st.write(f"BFS ok: {'✅' if bfs_ok else '❌'} (expansions: {bfs_exp})")
        st.write(f"A* ok: {'✅' if astar_ok else '❌'} (expansions: {astar_exp})")
        st.write(f"Distinct Code Paths: {'✅' if distinct_ok else '⚠️'} (BFS {bfs_exp} vs A* {astar_exp})")
        st.write("**Allocator Zero-Dist Check:**")
        for k, v in alloc_status.items():
            if v == "SKIP":
                st.write(f"{k}: 🟡 SKIP (SciPy missing)")
            else:
                st.write(f"{k}: {'✅ PASS' if v == 'PASS' else '❌ ' + v}")


# ---------------------------------------------------------------------------
# PDF report generator
# ---------------------------------------------------------------------------

def _generate_pdf_report(history, grid):
    """
    Generates a professional PDF incident log report.
    Returns bytes suitable for st.download_button.
    """
    try:
        from reportlab.lib import colors
        from reportlab.lib.pagesizes import letter
        from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
        from reportlab.lib.units import inch
        from reportlab.platypus import (
            Image, PageBreak, Paragraph, SimpleDocTemplate,
            Spacer, Table, TableStyle,
        )
    except ImportError:
        st.error("reportlab not installed. Run: pip install reportlab")
        return None

    buf = io.BytesIO()
    doc = SimpleDocTemplate(
        buf, pagesize=letter,
        leftMargin=0.75 * inch, rightMargin=0.75 * inch,
        topMargin=0.75 * inch,  bottomMargin=0.75 * inch,
    )
    styles = getSampleStyleSheet()
    story  = []

    # --- Header ---
    title_style = ParagraphStyle(
        "ReportTitle", parent=styles["Title"],
        fontSize=20, spaceAfter=6,
    )
    sub_style = ParagraphStyle(
        "ReportSub", parent=styles["Normal"],
        fontSize=10, textColor=colors.HexColor("#666666"), spaceAfter=16,
    )
    story.append(Paragraph("DROS Enterprise AI — Incident Log Report", title_style))
    story.append(Paragraph(
        f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}  |  "
        f"Total resolved: {len(history)}",
        sub_style,
    ))

    # --- Summary table ---
    from collections import Counter
    type_counts = Counter(r["type"] for r in history)
    summary_data = [["Incident Type", "Count"]]
    for t, c in sorted(type_counts.items()):
        summary_data.append([t, str(c)])

    summary_table = Table(summary_data, colWidths=[3 * inch, 1.5 * inch])
    summary_table.setStyle(TableStyle([
        ("BACKGROUND",  (0, 0), (-1, 0),  colors.HexColor("#1d4ed8")),
        ("TEXTCOLOR",   (0, 0), (-1, 0),  colors.white),
        ("FONTNAME",    (0, 0), (-1, 0),  "Helvetica-Bold"),
        ("FONTSIZE",    (0, 0), (-1, -1), 10),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.HexColor("#f8fafc"), colors.white]),
        ("GRID",        (0, 0), (-1, -1), 0.5, colors.HexColor("#cccccc")),
        ("ALIGN",       (1, 0), (1, -1),  "CENTER"),
        ("TOPPADDING",  (0, 0), (-1, -1), 6),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
    ]))
    story.append(summary_table)
    story.append(Spacer(1, 16))

    # --- Grid map ---
    try:
        fig, ax = plt.subplots(figsize=(6, 6))
        ax.imshow(grid, cmap='Greys', alpha=0.2)
        ax.set_xticks(range(GRID_SIZE))
        ax.set_yticks(range(GRID_SIZE))
        ax.tick_params(labelsize=5, colors='#888888')
        ax.grid(color='#cccccc', linewidth=0.3, alpha=0.5)
        ax.set_title("Resolved Incidents Map", fontsize=9, fontweight='bold')
        ax.set_xlabel("Column (X)", fontsize=7)
        ax.set_ylabel("Row (Y)", fontsize=7)

        for rec in history:
            pos   = rec["pos"]
            dtype = rec["type"]
            style = TYPE_STYLE.get(dtype, {"color": "red", "marker": "*"})
            ax.scatter(pos[1], pos[0], marker=style["marker"], s=120,
                       color=style["color"], zorder=10, edgecolors='white', linewidths=0.8)

        # Legend
        legend_handles = [
            plt.Line2D([0], [0], marker=v["marker"], color='w',
                       markerfacecolor=v["color"], markersize=7,
                       markeredgecolor='#555', markeredgewidth=0.4, label=v["label"])
            for v in TYPE_STYLE.values()
        ]
        ax.legend(handles=legend_handles, loc='upper right', fontsize=6,
                  framealpha=0.9, edgecolor='#cccccc')

        img_buf = io.BytesIO()
        fig.tight_layout()
        fig.savefig(img_buf, format='png', dpi=120)
        plt.close(fig)
        img_buf.seek(0)
        story.append(Image(img_buf, width=5 * inch, height=5 * inch))
        story.append(Spacer(1, 16))
    except Exception:
        pass  # skip map if matplotlib fails in serverless env

    # --- Incident log table ---
    story.append(Paragraph("Incident Log", styles["Heading2"]))
    story.append(Spacer(1, 8))

    log_data = [["ID", "Type", "Unit", "Location", "Report", "Status"]]
    for rec in history:
        pos = rec.get("pos", (0, 0))
        log_data.append([
            f"...{rec['id'][-6:]}",
            rec["type"],
            rec["unit"],
            f"col {pos[1]}, row {pos[0]}",   # FIX APP7: labelled coordinates
            (rec.get("report", "")[:60] + "…") if len(rec.get("report", "")) > 60
            else rec.get("report", ""),
            "Resolved ✓",
        ])

    col_widths = [0.7*inch, 0.8*inch, 0.7*inch, 0.9*inch, 2.8*inch, 0.8*inch]
    log_table  = Table(log_data, colWidths=col_widths, repeatRows=1)
    log_table.setStyle(TableStyle([
        ("BACKGROUND",    (0, 0), (-1, 0),  colors.HexColor("#1d4ed8")),
        ("TEXTCOLOR",     (0, 0), (-1, 0),  colors.white),
        ("FONTNAME",      (0, 0), (-1, 0),  "Helvetica-Bold"),
        ("FONTSIZE",      (0, 0), (-1, -1), 8),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.HexColor("#f8fafc"), colors.white]),
        ("GRID",          (0, 0), (-1, -1), 0.4, colors.HexColor("#dddddd")),
        ("VALIGN",        (0, 0), (-1, -1), "MIDDLE"),
        ("TOPPADDING",    (0, 0), (-1, -1), 5),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
        ("WORDWRAP",      (4, 1), (4, -1),  True),
    ]))
    story.append(log_table)

    # --- Footer via onPage ---
    def _footer(canvas, doc):
        canvas.saveState()
        canvas.setFont("Helvetica", 7)
        canvas.setFillColor(colors.HexColor("#999999"))
        canvas.drawCentredString(
            letter[0] / 2,
            0.4 * inch,
            f"DROS — Confidential Operational Report  |  Page {doc.page}",
        )
        canvas.restoreState()

    doc.build(story, onFirstPage=_footer, onLaterPages=_footer)
    buf.seek(0)
    return buf.read()


# ---------------------------------------------------------------------------
# Session init
# ---------------------------------------------------------------------------

if 'grid' not in st.session_state:
    fresh_state()

if 'solve_in_progress' not in st.session_state:
    st.session_state.solve_in_progress = False

disasters_by_id = {d['id']: d for d in st.session_state.disasters}

# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------

with st.sidebar:
    st.title("🛰️ DROS Command Center")

    st.subheader("🤖 Allocation Algorithm")
    st.selectbox(
        "Active System Allocator",
        options=list(ALGO_MAP.keys()),
        key="active_allocator",
        help="Selects the active routing and assignment engine.",
    )

    st.divider()
    st.subheader("📝 Emergency Intake Form")

    # FIX APP7: clearer coordinate labels
    with st.form("disaster_form", clear_on_submit=True):
        report  = st.text_input("Incident Description")
        col_x, col_y = st.columns(2)
        ix = col_x.number_input("X (column 0–19, left→right)", 0, GRID_SIZE - 1, 5)
        iy = col_y.number_input("Y (row 0–19, top→bottom)",    0, GRID_SIZE - 1, 5)
        submitted = st.form_submit_button("Analyze & Dispatch")

    if submitted and report:
        if st.session_state.grid[int(iy), int(ix)] == 1:
            st.error("🚨 Invalid Location: Cannot place disaster on a building.")
        else:
            dtype, priority, label = st.session_state.nlp.analyze(report)
            if dtype == "Noise":
                st.warning("⚠️ Report classified as non-emergency noise.")
            else:
                st.session_state.disasters.append({
                    "id":       str(uuid.uuid4()),
                    "type":     dtype,
                    "priority": priority,
                    "label":    label,
                    "pos":      (int(iy), int(ix)),
                    "report":   report,
                })
                st.rerun()

    st.divider()
    st.subheader("🚒 Reposition Unit")

    unit_names         = [u['name'] for u in st.session_state.units]
    selected_unit_name = st.selectbox("Select unit", unit_names, label_visibility="collapsed")
    selected_unit_idx  = unit_names.index(selected_unit_name)
    current_pos        = st.session_state.units[selected_unit_idx]['pos']

    mv_col1, mv_col2 = st.columns(2)
    new_x = mv_col1.number_input("New X (col)", 0, GRID_SIZE - 1,
                                  value=int(current_pos[1]),
                                  key=f"mv_x_{selected_unit_name}")
    new_y = mv_col2.number_input("New Y (row)", 0, GRID_SIZE - 1,
                                  value=int(current_pos[0]),
                                  key=f"mv_y_{selected_unit_name}")

    if st.button("📍 Move Unit", use_container_width=True):
        new_row, new_col = int(new_y), int(new_x)
        if st.session_state.grid[new_row, new_col] == 1:
            st.error("Cannot move unit into a building!")
        else:
            old_pos = st.session_state.units[selected_unit_idx]['pos']
            st.session_state.units[selected_unit_idx]['pos'] = (new_row, new_col)

            # FIND ACTIVE ASSIGNMENT FOR THIS SPECIFIC UNIT
            active_assignment = next(
                (a for a in st.session_state.assignments
                 if a['u_idx'] == selected_unit_idx),
                None,
            )

            if active_assignment:
                d = disasters_by_id.get(active_assignment['d_id'])
                if d:
                    algo = st.session_state.active_allocator

                    if algo == "Greedy BFS":
                        new_path, new_dist, _, _ = Router.bfs(
                            st.session_state.grid, (new_row, new_col), d['pos']
                        )
                        old_path, old_dist, _, _ = Router.bfs(
                            st.session_state.grid, old_pos, d['pos']
                        )
                    else:
                        new_path, new_dist, _, _ = Router.a_star(
                            st.session_state.grid, (new_row, new_col), d['pos']
                        )
                        old_path, old_dist, _, _ = Router.a_star(
                            st.session_state.grid, old_pos, d['pos']
                        )

                    if new_dist == -1:
                        st.warning(
                            f"⚠️ {selected_unit_name} moved but no valid path "
                            f"to assigned {d['type']} incident from new position. "
                            f"Assignment cleared."
                        )
                        st.session_state.assignments = [
                            a for a in st.session_state.assignments
                            if a['u_idx'] != selected_unit_idx
                        ]
                        st.session_state.paths_astar.pop(selected_unit_idx, None)
                        st.session_state.paths_bfs.pop(selected_unit_idx, None)
                    else:
                        _store_path(selected_unit_idx, new_path, algo)
                        improvement = (old_dist - new_dist) if old_dist != -1 else 0
                        arrow = "↓" if improvement > 0 else ("↑" if improvement < 0 else "=")
                        st.success(
                            f"✅ {selected_unit_name} moved to ({new_x}, {new_y}). "
                            f"Path recalculated: "
                            f"{old_dist if old_dist != -1 else '?'} → {new_dist} steps {arrow}"
                        )
                else:
                    st.session_state.assignments = [
                        a for a in st.session_state.assignments
                        if a['u_idx'] != selected_unit_idx
                    ]
                    st.success(f"{selected_unit_name} moved to ({new_x}, {new_y})")
            else:
                st.success(f"{selected_unit_name} moved to ({new_x}, {new_y})")

            st.rerun()

    st.divider()
    if st.button("🗑️ Reset Map", use_container_width=True):
        # FIX CAUSING WIDGET ERROR: preserve active_allocator widget link during manual re-initialization
        current_allocator = st.session_state.get("active_allocator", "Optimal (Hungarian)")
        fresh_state()
        st.session_state.active_allocator = current_allocator
        st.rerun()

    if st.session_state.history:
        st.divider()
        with st.expander(f"📋 Resolved Incidents ({len(st.session_state.history)})"):
            for rec in reversed(st.session_state.history):
                st.caption(f"✅ **{rec['unit']}** resolved **{rec['type']}** (ID …{rec['id'][-6:]})")

        if st.button("⬇️ Export Incident Log (PDF)", use_container_width=True):
            with st.spinner("Generating PDF report..."):
                pdf_bytes = _generate_pdf_report(
                    st.session_state.history,
                    st.session_state.grid,
                )
            if pdf_bytes:
                st.download_button(
                    label="📄 Download PDF Report",
                    data=pdf_bytes,
                    file_name=f"dros_incident_log_{datetime.now().strftime('%Y%m%d_%H%M%S')}.pdf",
                    mime="application/pdf",
                )

    st.divider()
    _validate_algo_isolation()


# ---------------------------------------------------------------------------
# KPI Header
# ---------------------------------------------------------------------------

total_incidents = len(st.session_state.disasters)
high_priority   = sum(1 for d in st.session_state.disasters if d['label'] == "HIGH")
busy_units      = {a['u_idx'] for a in st.session_state.assignments}
n_available     = len(st.session_state.units) - len(busy_units)

st.title("Situational Awareness Dashboard")
k1, k2, k3, k4 = st.columns(4)
k1.metric("Active Incidents",    total_incidents)
k2.metric("High Priority",       high_priority)
k3.metric("Units Available",     n_available)
k4.metric("Resolved (session)",  len(st.session_state.history))
st.divider()

tab1, tab2 = st.tabs(["🔥 Live Dashboard", "📊 Algorithm Comparison"])


# ===========================================================================
# TAB 1 — Live Dashboard
# ===========================================================================

with tab1:
    l_col, r_col = st.columns([2, 1])

    with l_col:
        fig, ax = plt.subplots(figsize=(8, 8))
        fig.subplots_adjust(bottom=0.12)
        ax.imshow(st.session_state.grid, cmap='Greys', alpha=0.15)
        ax.set_xticks(range(GRID_SIZE))
        ax.set_yticks(range(GRID_SIZE))
        ax.tick_params(labelsize=6, colors='#888888')
        ax.grid(color='#cccccc', linewidth=0.3, alpha=0.5)
        ax.set_title("Live Operations Map", fontsize=11, fontweight='bold', pad=8)
        ax.set_xlabel("Column (X →)", fontsize=8, color='#888888')
        ax.set_ylabel("Row (Y ↓)",    fontsize=8, color='#888888')

        for u_idx, path in st.session_state.paths_astar.items():
            if path and len(path) > 1:
                rows_p, cols_p = zip(*path)
                ax.plot(cols_p, rows_p, linewidth=2, alpha=0.6,
                        color='#2563eb', linestyle='-', zorder=5)

        for u_idx, path in st.session_state.paths_bfs.items():
            if path and len(path) > 1:
                rows_p, cols_p = zip(*path)
                ax.plot(cols_p, rows_p, linewidth=2, alpha=0.6,
                        color='#2563eb', linestyle='--', zorder=5)

        for d in st.session_state.disasters:
            style = TYPE_STYLE.get(d['type'], {"color": "red", "marker": "*"})
            ax.scatter(d['pos'][1], d['pos'][0], marker=style['marker'], s=300,
                       color=style['color'], zorder=10, linewidths=1.5, edgecolors='white')
            txt = ax.text(d['pos'][1], d['pos'][0] - 0.65,
                          f"{d['type']} [{d['label']}]",
                          ha='center', fontsize=6.5, fontweight='bold',
                          color=style['color'], zorder=11)
            txt.set_path_effects([pe.withStroke(linewidth=2, foreground='white')])

        for i, u in enumerate(st.session_state.units):
            color = '#94a3b8' if i in busy_units else '#1d4ed8'
            ax.scatter(u['pos'][1], u['pos'][0], c=color, s=180, marker='s',
                       zorder=15, edgecolors='white', linewidths=0.8)
            txt = ax.text(u['pos'][1], u['pos'][0] + 0.85, u['name'],
                          ha='center', fontsize=7, color=color, zorder=16)
            txt.set_path_effects([pe.withStroke(linewidth=2, foreground='white')])

        legend_handles = [
            mpatches.Patch(color='#1d4ed8', label='Unit (available)'),
            mpatches.Patch(color='#94a3b8', label='Unit (busy)'),
            plt.Line2D([0], [0], color='#2563eb', linewidth=2,
                       linestyle='-',  label='A* Route (Solid)'),
            plt.Line2D([0], [0], color='#2563eb', linewidth=2,
                       linestyle='--', label='BFS Route (Dashed)'),
        ] + [
            plt.Line2D([0], [0], marker=v['marker'], color='w',
                       markerfacecolor=v['color'], markersize=8,
                       markeredgecolor='#555555', markeredgewidth=0.4,
                       label=v['label'])
            for v in TYPE_STYLE.values()
        ]
        ax.legend(handles=legend_handles, loc='upper center',
                  bbox_to_anchor=(0.5, -0.07), ncol=4, fontsize=7.5,
                  framealpha=0.95, edgecolor='#cccccc', fancybox=True)
        st.pyplot(fig)

    with r_col:
        st.subheader("Mission Intel")
        algo_choice = st.session_state["active_allocator"]
        st.info(f"Active System Allocator: **{algo_choice}**")

        solve_btn = st.button(
            "Solve Best Allocation",
            type="primary",
            use_container_width=True,
            disabled=st.session_state.get('solve_in_progress', False),
        )

        if solve_btn:
            if not st.session_state.disasters:
                st.info("No active incidents to allocate.")
            else:
                st.session_state.solve_in_progress = True

                with st.spinner(f"Running {algo_choice}..."):
                    st.session_state.assignments = []
                    st.session_state.paths_astar = {}
                    st.session_state.paths_bfs = {}

                    allocator_class = ALGO_MAP.get(algo_choice)
                    try:
                        allocator = allocator_class(
                            list(st.session_state.units),
                            list(st.session_state.disasters),
                            st.session_state.grid,
                        )
                        new_assignments_local = allocator.solve()

                        for a_local in new_assignments_local:
                            global_u_idx = a_local['u_idx']
                            st.session_state.assignments.append({
                                "u_idx": global_u_idx,
                                "d_id":  a_local['d_id'],
                            })
                            path = a_local.get("path", [])
                            _store_path(global_u_idx, path, algo_choice)

                    except ImportError:
                        st.error(
                            "Optimal Allocator requires SciPy. "
                            "Install with: pip install scipy"
                        )

                st.session_state.solve_in_progress = False
                st.rerun()

        # --- Mission cards ---
        sorted_assignments = sorted(
            st.session_state.assignments,
            key=lambda a: disasters_by_id.get(a['d_id'], {}).get('priority', 0),
            reverse=True,
        )

        if not sorted_assignments and st.session_state.disasters:
            st.caption("No missions assigned. Press 'Solve Best Allocation' to dispatch units.")

        for a in sorted_assignments:
            u = st.session_state.units[a['u_idx']]
            d = disasters_by_id.get(a['d_id'])
            if not d:
                continue

            with st.container():
                badge     = "🔴" if d['label'] == "HIGH" else "🟡"
                short_id  = d['id'][-6:]
                path_astar = st.session_state.paths_astar.get(a['u_idx'], [])
                path_bfs   = st.session_state.paths_bfs.get(a['u_idx'], [])
                active_path = path_astar or path_bfs
                dist_str   = (
                    f" | Path: **{len(active_path)-1} steps**"
                    if len(active_path) > 1 else ""
                )

                st.info(
                    f"{badge} **{u['name']}** → **{d['type']}** `…{short_id}`\n\n"
                    f"Priority: **{d['label']}** | Pos: col {d['pos'][1]}, row {d['pos'][0]}"
                    f"{dist_str}"
                )

                if st.button(f"✅ Resolve Mission …{short_id}", key=f"btn_{d['id']}"):
                    resolved_u_idx = a['u_idx']

                    st.session_state.history.append({
                        "id":     d['id'],
                        "type":   d['type'],
                        "unit":   u['name'],
                        "pos":    d['pos'],
                        "report": d.get('report', ''),
                        "timestamp": datetime.now().isoformat(),
                    })

                    if st.session_state.grid[d['pos'][0], d['pos'][1]] == 0:
                        st.session_state.units[resolved_u_idx]['pos'] = d['pos']

                    st.session_state.disasters = [
                        dis for dis in st.session_state.disasters
                        if dis['id'] != d['id']
                    ]
                    st.session_state.assignments = [
                        asn for asn in st.session_state.assignments
                        if asn['d_id'] != a['d_id']
                    ]
                    st.session_state.paths_astar.pop(resolved_u_idx, None)
                    st.session_state.paths_bfs.pop(resolved_u_idx, None)

                    disasters_by_id_refresh = {
                        dis['id']: dis for dis in st.session_state.disasters
                    }
                    next_assignment = next(
                        (asn for asn in st.session_state.assignments
                         if asn['u_idx'] == resolved_u_idx),
                        None,
                    )
                    if next_assignment:
                        next_d = disasters_by_id_refresh.get(next_assignment['d_id'])
                        if next_d:
                            new_unit_pos = st.session_state.units[resolved_u_idx]['pos']
                            algo = st.session_state.active_allocator
                            if algo == "Greedy BFS":
                                rp, _, _, _ = Router.bfs(
                                    st.session_state.grid, new_unit_pos, next_d['pos']
                                )
                                st.session_state.paths_bfs[resolved_u_idx] = rp
                                st.session_state.paths_astar.pop(resolved_u_idx, None)
                            else:
                                rp, _, _, _ = Router.a_star(
                                    st.session_state.grid, new_unit_pos, next_d['pos']
                                )
                                st.session_state.paths_astar[resolved_u_idx] = rp
                                st.session_state.paths_bfs[resolved_u_idx] = rp

                    _purge_stale_paths()
                    st.rerun()


# ===========================================================================
# TAB 2 — Algorithm Comparison
# ===========================================================================

with tab2:
    st.subheader("Algorithm Performance Comparison")
    st.markdown(
        "Runs all algorithms on the current **unassigned** incidents and available units. "
        "Path distances use each algorithm's own routing results — no re-routing."
    )

    if st.button("🚀 Run Full Comparison", use_container_width=True):
        if not st.session_state.disasters:
            st.warning("No active incidents to compare.")
        else:
            busy_unit_indices = {a['u_idx'] for a in st.session_state.assignments}
            units_for_comp    = [
                u for i, u in enumerate(st.session_state.units)
                if i not in busy_unit_indices
            ]
            already_assigned_ids = {a['d_id'] for a in st.session_state.assignments}
            disasters_for_comp   = [
                d for d in st.session_state.disasters
                if d['id'] not in already_assigned_ids
            ]

            if not units_for_comp:
                st.warning("No available units to run comparison.")
            elif not disasters_for_comp:
                st.info("All active incidents are already assigned. Nothing to compare.")
            else:
                grid    = st.session_state.grid
                results = []
                progress_bar = st.progress(0, text="Initialising...")

                allocator_classes = {
                    "Greedy A*":  GreedyAllocator,
                    "Greedy BFS": BFSGreedyAllocator,
                }
                scipy_available = False
                try:
                    import scipy
                    allocator_classes["Optimal (Hungarian)"] = OptimalAllocator
                    scipy_available = True
                except ImportError:
                    results.append({
                        "Algorithm":            "Optimal (Hungarian)",
                        "Time (ms)":            "N/A",
                        "Total Path Distance":  "N/A",
                        "Assignments":          "N/A",
                        "Unassigned Incidents": "N/A",
                    })

                total_steps = len(allocator_classes) + 3

                for i, (name, allocator_class) in enumerate(allocator_classes.items()):
                    progress_bar.progress(
                        (i + 1) / total_steps,
                        text=f"Running {name}...",
                    )
                    allocator   = allocator_class(list(units_for_comp), list(disasters_for_comp), grid)
                    assignments = allocator.solve()

                    total_dist = sum(
                        len(a.get("path", [])) - 1
                        for a in assignments
                        if len(a.get("path", [])) > 1
                    )
                    results.append({
                        "Algorithm":            name,
                        "Time (ms)":            f"{allocator.solve_time:.2f}",
                        "Total Path Distance":  total_dist,
                        "Assignments":          len(assignments),
                        "Unassigned Incidents": len(disasters_for_comp) - len(assignments),
                    })

                ga_times, ga_dists, ga_assigns = [], [], []
                num_ga_runs = 3
                for i in range(num_ga_runs):
                    progress_bar.progress(
                        (len(allocator_classes) + i + 1) / total_steps,
                        text=f"Running Genetic (run {i+1}/{num_ga_runs})...",
                    )
                    ga          = GeneticAllocator(list(units_for_comp), list(disasters_for_comp), grid)
                    assignments = ga.solve()
                    ga_times.append(ga.solve_time)
                    ga_dists.append(sum(
                        len(a.get("path", [])) - 1
                        for a in assignments
                        if len(a.get("path", [])) > 1
                    ))
                    ga_assigns.append(len(assignments))

                results.append({
                    "Algorithm":            f"Genetic ({num_ga_runs}-run avg)",
                    "Time (ms)":            f"{np.mean(ga_times):.2f}",
                    "Total Path Distance":  int(np.mean(ga_dists)),
                    "Assignments":          int(np.mean(ga_assigns)),
                    "Unassigned Incidents": int(len(disasters_for_comp) - np.mean(ga_assigns)),
                })

                progress_bar.progress(1.0, text="Comparison complete!")
                st.session_state.comparison_results = pd.DataFrame(results)

    if 'comparison_results' in st.session_state:
        st.markdown("#### Comparison Results")
        df = st.session_state.comparison_results
        st.dataframe(df, use_container_width=True)

        df_chart = df[df["Time (ms)"] != "N/A"].copy()
        df_chart["Time (ms)"]           = pd.to_numeric(df_chart["Time (ms)"],           errors="coerce")
        df_chart["Total Path Distance"]  = pd.to_numeric(df_chart["Total Path Distance"], errors="coerce")

        if not df_chart.empty:
            st.markdown("#### Solve Time (ms) — lower is better")
            st.bar_chart(df_chart.set_index("Algorithm")["Time (ms)"])
            st.markdown("#### Total Path Distance — lower is better")
            st.bar_chart(df_chart.set_index("Algorithm")["Total Path Distance"])