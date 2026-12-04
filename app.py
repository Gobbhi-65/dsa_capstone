import streamlit as st
import networkx as nx
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import pandas as pd

st.set_page_config(
    page_title="Smart Delivery Route Optimizer",
    page_icon="🚚",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------- Frontend Styling (CSS) ----------
st.markdown("""
<style>
.block-container {
    padding-top: 1.5rem;
    padding-bottom: 2.5rem;
    max-width: 1320px;
}

/* Hero banner */
.hero-banner {
    background: linear-gradient(135deg, #0f172a 0%, #1e293b 55%, #1d4ed8 100%);
    border: 1px solid rgba(148, 163, 184, 0.25);
    border-radius: 16px;
    padding: 1.6rem 2rem;
    margin-bottom: 1.4rem;
    box-shadow: 0 10px 28px rgba(15, 23, 42, 0.16);
    color: #f8fafc;
}
.hero-title {
    font-size: 1.85rem;
    font-weight: 800;
    letter-spacing: -0.02em;
    margin: 0 0 0.35rem 0;
    color: #ffffff;
}
.hero-subtitle {
    font-size: 0.95rem;
    color: #cbd5e1;
    margin: 0 0 0.85rem 0;
}
.hero-badges {
    display: flex;
    flex-wrap: wrap;
    gap: 0.5rem;
}
.hero-badge {
    background: rgba(255, 255, 255, 0.12);
    border: 1px solid rgba(255, 255, 255, 0.2);
    color: #e2e8f0;
    font-size: 0.76rem;
    font-weight: 600;
    padding: 0.24rem 0.65rem;
    border-radius: 999px;
}

/* KPI Metric Cards */
.kpi-card {
    background: linear-gradient(180deg, #ffffff 0%, #f8fafc 100%);
    border: 1px solid #e2e8f0;
    border-top: 4px solid var(--accent, #2563eb);
    border-radius: 14px;
    padding: 1rem 1.15rem;
    box-shadow: 0 4px 14px rgba(15, 23, 42, 0.05);
    height: 100%;
}
.kpi-label {
    font-size: 0.78rem;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 0.04em;
    color: #64748b;
    margin-bottom: 0.35rem;
}
.kpi-value-row {
    display: flex;
    align-items: baseline;
    justify-content: space-between;
    gap: 0.5rem;
    flex-wrap: wrap;
}
.kpi-value {
    font-size: 1.75rem;
    font-weight: 800;
    color: #0f172a;
    line-height: 1.15;
}
.kpi-delta {
    font-size: 0.78rem;
    font-weight: 700;
    padding: 0.18rem 0.55rem;
    border-radius: 999px;
    background: #dcfce7;
    color: #166534;
}

/* Section Headers */
.section-header {
    font-size: 1.08rem;
    font-weight: 700;
    margin: 0.2rem 0 0.75rem 0;
    display: flex;
    align-items: center;
    gap: 0.45rem;
}

/* Route Sequence Pills */
.seq-wrap {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    gap: 0.4rem;
    padding: 0.75rem 0.9rem;
    background: #f8fafc;
    border: 1px solid #e2e8f0;
    border-radius: 12px;
    margin-bottom: 0.5rem;
}
.seq-pill {
    font-size: 0.85rem;
    font-weight: 700;
    padding: 0.28rem 0.68rem;
    border-radius: 999px;
    background: #fef3c7;
    color: #92400e;
    border: 1px solid #f59e0b;
}
.seq-pill.depot {
    background: #dcfce7;
    color: #065f46;
    border: 1px solid #10b981;
}
.seq-arrow {
    color: #64748b;
    font-weight: 700;
    font-size: 0.9rem;
}

/* Sidebar Legend */
.legend-box {
    background: rgba(148, 163, 184, 0.1);
    border: 1px solid rgba(148, 163, 184, 0.25);
    border-radius: 12px;
    padding: 0.85rem 1rem;
    margin-top: 0.6rem;
}
.legend-title {
    font-size: 0.8rem;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 0.04em;
    margin-bottom: 0.55rem;
    opacity: 0.85;
}
.legend-item {
    display: flex;
    align-items: center;
    gap: 0.55rem;
    font-size: 0.85rem;
    margin-bottom: 0.38rem;
}
.legend-item:last-child {
    margin-bottom: 0;
}
.dot {
    width: 11px;
    height: 11px;
    border-radius: 50%;
    display: inline-block;
    flex-shrink: 0;
}
.line-swatch {
    width: 16px;
    height: 4px;
    border-radius: 2px;
    display: inline-block;
    flex-shrink: 0;
}

/* Algorithm Cards */
.algo-card {
    background: linear-gradient(180deg, #ffffff 0%, #f8fafc 100%);
    border: 1px solid #e2e8f0;
    border-left: 4px solid var(--card-accent, #3b82f6);
    border-radius: 12px;
    padding: 0.9rem 1.05rem;
    height: 100%;
    color: #1e293b;
}
.algo-card-title {
    font-size: 0.92rem;
    font-weight: 700;
    color: #0f172a;
    margin-bottom: 0.28rem;
}
.algo-card-body {
    font-size: 0.85rem;
    line-height: 1.45;
    color: #475569;
    margin: 0;
}

[data-testid="stVerticalBlockBorderWrapper"] {
    border-radius: 14px !important;
    border-color: rgba(148, 163, 184, 0.3) !important;
}
</style>
""", unsafe_allow_html=True)

# Indian cities road network: edge weights represent approximate highway distance in kilometres.
DEPOT = "Delhi"
COORDS = {
    "Delhi": (3.8, 7.4),
    "Jaipur": (2.1, 6.0),
    "Lucknow": (5.6, 6.6),
    "Mumbai": (1.5, 2.8),
    "Nagpur": (4.7, 4.3),
    "Kolkata": (8.3, 4.7),
    "Hyderabad": (4.5, 2.3),
    "Bengaluru": (3.6, 0.5),
    "Chennai": (5.8, 0.9),
}
ROADS = [
    ("Delhi", "Jaipur", 280),
    ("Delhi", "Lucknow", 550),
    ("Delhi", "Nagpur", 1050),
    ("Jaipur", "Mumbai", 1150),
    ("Jaipur", "Nagpur", 920),
    ("Lucknow", "Nagpur", 800),
    ("Lucknow", "Kolkata", 980),
    ("Mumbai", "Nagpur", 830),
    ("Mumbai", "Hyderabad", 710),
    ("Mumbai", "Bengaluru", 980),
    ("Nagpur", "Hyderabad", 500),
    ("Nagpur", "Kolkata", 1120),
    ("Hyderabad", "Bengaluru", 570),
    ("Hyderabad", "Chennai", 630),
    ("Bengaluru", "Chennai", 350),
    ("Kolkata", "Chennai", 1660),
]

def build_graph():
    graph = nx.Graph()
    for node, pos in COORDS.items():
        graph.add_node(node, pos=pos)
    for u, v, distance in ROADS:
        graph.add_edge(u, v, weight=distance)
    return graph

def shortest_path(graph, source, target):
    path = nx.dijkstra_path(graph, source, target, weight="weight")
    distance = nx.dijkstra_path_length(graph, source, target, weight="weight")
    return path, distance

def optimize_route(graph, depot, stops):
    """Greedy nearest-neighbour scheduling using shortest-road distances."""
    remaining = set(stops)
    current = depot
    order = [depot]
    total_distance = 0
    legs = []
    while remaining:
        next_stop = min(
            remaining,
            key=lambda stop: nx.shortest_path_length(
                graph, current, stop, weight="weight"
            )
        )
        path, distance = shortest_path(graph, current, next_stop)
        legs.append({"From": current, "To": next_stop,
                     "Road path": " → ".join(path), "Distance (km)": distance})
        order.extend(path[1:])
        total_distance += distance
        current = next_stop
        remaining.remove(next_stop)
    return order, total_distance, legs

def route_distance(graph, route):
    total = 0
    for a, b in zip(route, route[1:]):
        total += nx.shortest_path_length(graph, a, b, weight="weight")
    return total

def draw_network(graph, route, delivery_stops, depot=DEPOT):
    pos = nx.get_node_attributes(graph, "pos")
    fig, ax = plt.subplots(figsize=(11, 6.5), dpi=150)
    fig.patch.set_facecolor("#f8fafc")
    ax.set_facecolor("#f8fafc")

    # Subtle background coordinate grid
    ax.grid(True, linestyle="--", linewidth=0.6, color="#e2e8f0", alpha=0.8, zorder=0)
    ax.set_axisbelow(True)

    # Base road network edges
    nx.draw_networkx_edges(
        graph, pos, ax=ax, edge_color="#cbd5e1", width=2.2, alpha=0.95
    )

    # Optimized route edges with glow + directional arrows
    route_edges = [(u, v) for u, v in zip(route, route[1:]) if graph.has_edge(u, v)]
    if route_edges:
        nx.draw_networkx_edges(
            graph, pos, edgelist=route_edges,
            edge_color="#fca5a5", width=9.0, alpha=0.45, ax=ax
        )
        route_digraph = nx.DiGraph()
        route_digraph.add_nodes_from(graph.nodes(data=True))
        route_digraph.add_edges_from(route_edges)
        nx.draw_networkx_edges(
            route_digraph, pos, edgelist=route_edges,
            edge_color="#ef4444", width=3.2,
            arrows=True, arrowstyle="-|>", arrowsize=16,
            node_size=2600, ax=ax
        )

    # Categorize city nodes
    transit_nodes = [
        n for n in graph.nodes if n != depot and n not in delivery_stops
    ]
    if transit_nodes:
        nx.draw_networkx_nodes(
            graph, pos, nodelist=transit_nodes,
            node_color="#e2e8f0", node_size=2300,
            edgecolors="#64748b", linewidths=1.8, ax=ax
        )
    if delivery_stops:
        nx.draw_networkx_nodes(
            graph, pos, nodelist=delivery_stops,
            node_color="#fbbf24", node_size=2500,
            edgecolors="#b45309", linewidths=2.2, ax=ax
        )
    nx.draw_networkx_nodes(
        graph, pos, nodelist=[depot],
        node_color="#10b981", node_size=2800,
        edgecolors="#065f46", linewidths=2.5, ax=ax
    )

    # City labels
    other_labels = {n: n for n in graph.nodes if n != depot}
    nx.draw_networkx_labels(
        graph, pos, labels=other_labels,
        font_size=7.8, font_weight="bold", font_color="#0f172a", ax=ax
    )
    nx.draw_networkx_labels(
        graph, pos, labels={depot: f"{depot}\n(Depot)"},
        font_size=8.0, font_weight="bold", font_color="#ffffff", ax=ax
    )

    # Edge distance badges (km)
    edge_labels = {
        (u, v): f"{d} km"
        for (u, v), d in nx.get_edge_attributes(graph, "weight").items()
    }
    nx.draw_networkx_edge_labels(
        graph, pos, edge_labels=edge_labels,
        font_size=7.2, font_weight="bold", font_color="#334155",
        bbox=dict(boxstyle="round,pad=0.2", facecolor="#ffffff",
                  edgecolor="#cbd5e1", linewidth=0.8),
        ax=ax
    )

    # Map legend
    legend_handles = [
        Line2D([0], [0], marker="o", color="w", label=f"Depot ({depot})",
               markerfacecolor="#10b981", markeredgecolor="#065f46", markersize=11),
        Line2D([0], [0], marker="o", color="w", label="Delivery Stop",
               markerfacecolor="#fbbf24", markeredgecolor="#b45309", markersize=10),
        Line2D([0], [0], marker="o", color="w", label="Transit City",
               markerfacecolor="#e2e8f0", markeredgecolor="#64748b", markersize=9),
        Line2D([0], [0], color="#ef4444", lw=3, label="Optimized Route"),
        Line2D([0], [0], color="#cbd5e1", lw=2.2, label="Highway Network"),
    ]
    ax.legend(
        handles=legend_handles, loc="upper right", frameon=True,
        facecolor="#ffffff", edgecolor="#e2e8f0", fontsize=8.2, ncol=2
    )

    ax.set_title(
        "India City Road Network and Optimized Delivery Route",
        fontsize=13.5, fontweight="bold", color="#0f172a", pad=14
    )
    ax.margins(0.14)
    for spine in ax.spines.values():
        spine.set_edgecolor("#e2e8f0")
        spine.set_linewidth(1.0)
    ax.tick_params(left=False, bottom=False, labelleft=False, labelbottom=False)
    fig.tight_layout()
    return fig

# ---------- Hero Header ----------
st.markdown("""
<div class="hero-banner">
    <div class="hero-title">🚚 Smart Delivery Route Optimization System</div>
    <div class="hero-subtitle">Interactive inter-city dispatch planner &amp; Indian highway network visualizer</div>
    <div class="hero-badges">
        <span class="hero-badge">Indian City Network</span>
        <span class="hero-badge">Dijkstra Shortest Paths</span>
        <span class="hero-badge">Greedy Scheduling</span>
        <span class="hero-badge">Route Analytics</span>
    </div>
</div>
""", unsafe_allow_html=True)

G = build_graph()
all_locations = [n for n in G.nodes if n != DEPOT]

with st.sidebar:
    st.markdown("## ⚙️ Delivery settings")
    st.caption(f"Origin depot: **{DEPOT}**")
    selected = st.multiselect(
        "Select delivery cities",
        all_locations,
        default=["Jaipur", "Mumbai", "Bengaluru", "Kolkata"]
    )
    speed = st.number_input("Average vehicle speed (km/hour)", min_value=10,
                            max_value=120, value=60, step=5)
    service_time = st.number_input("Service time per delivery (minutes)",
                                   min_value=0, max_value=180, value=30, step=5)
    st.markdown(f"""
    <div class="legend-box">
        <div class="legend-title">Map Legend</div>
        <div class="legend-item"><span class="dot" style="background:#10b981; border:1.5px solid #065f46;"></span> Green node: Depot ({DEPOT})</div>
        <div class="legend-item"><span class="dot" style="background:#fbbf24; border:1.5px solid #b45309;"></span> Yellow nodes: Selected delivery cities</div>
        <div class="legend-item"><span class="dot" style="background:#e2e8f0; border:1.5px solid #64748b;"></span> Slate nodes: Intermediate cities</div>
        <div class="legend-item"><span class="line-swatch" style="background:#ef4444;"></span> Red edges: Optimized route</div>
    </div>
    """, unsafe_allow_html=True)

if not selected:
    st.warning("Select at least one delivery city to calculate a route.")
    st.stop()

route, total_km, legs = optimize_route(G, DEPOT, selected)
travel_minutes = (total_km / speed) * 60
service_minutes = len(selected) * service_time
total_minutes = travel_minutes + service_minutes

# A simple reference route uses the selected cities in alphabetical order.
reference_order = [DEPOT] + sorted(selected)
reference_km = route_distance(G, reference_order)
saving = reference_km - total_km
saving_pct = (saving / reference_km * 100) if reference_km else 0

# ---------- KPI Summary Row ----------
c1, c2, c3, c4 = st.columns(4)
with c1:
    st.markdown(f"""
    <div class="kpi-card" style="--accent:#2563eb;">
        <div class="kpi-label">Optimized distance</div>
        <div class="kpi-value-row">
            <span class="kpi-value">{total_km:,.0f} km</span>
        </div>
    </div>
    """, unsafe_allow_html=True)
with c2:
    st.markdown(f"""
    <div class="kpi-card" style="--accent:#0ea5e9;">
        <div class="kpi-label">Estimated total time</div>
        <div class="kpi-value-row">
            <span class="kpi-value">{total_minutes:,.0f} min</span>
        </div>
    </div>
    """, unsafe_allow_html=True)
with c3:
    st.markdown(f"""
    <div class="kpi-card" style="--accent:#f59e0b;">
        <div class="kpi-label">Delivery cities</div>
        <div class="kpi-value-row">
            <span class="kpi-value">{len(selected)}</span>
        </div>
    </div>
    """, unsafe_allow_html=True)
with c4:
    st.markdown(f"""
    <div class="kpi-card" style="--accent:#10b981;">
        <div class="kpi-label">Distance saved vs. reference</div>
        <div class="kpi-value-row">
            <span class="kpi-value">{saving:,.0f} km</span>
            <span class="kpi-delta">↓ {saving_pct:.1f}%</span>
        </div>
    </div>
    """, unsafe_allow_html=True)

st.markdown("<div style='height: 1rem;'></div>", unsafe_allow_html=True)

# ---------- Main Workspace: Route Map + Sequence Table ----------
left, right = st.columns([1.45, 1], gap="medium")
with left:
    with st.container(border=True):
        st.markdown('<div class="section-header">🗺️ Optimized route map</div>', unsafe_allow_html=True)
        st.pyplot(draw_network(G, route, selected, depot=DEPOT), use_container_width=True)

with right:
    with st.container(border=True):
        st.markdown('<div class="section-header">📍 Delivery sequence</div>', unsafe_allow_html=True)
        sequence = [DEPOT] + selected
        pills_html = '<span class="seq-arrow"> → </span>'.join(
            f'<span class="seq-pill{" depot" if stop == DEPOT else ""}">{stop}</span>'
            for stop in sequence
        )
        st.markdown(f'<div class="seq-wrap">{pills_html}</div>', unsafe_allow_html=True)
        st.caption("Each leg is calculated using the shortest road path.")
        st.dataframe(pd.DataFrame(legs), use_container_width=True, hide_index=True)

# ---------- Performance Analysis ----------
st.markdown('<div class="section-header" style="margin-top:0.8rem;">📊 Performance analysis</div>', unsafe_allow_html=True)
p1, p2 = st.columns(2, gap="medium")
with p1:
    with st.container(border=True):
        st.write("**Distance comparison**")
        comparison = pd.DataFrame({
            "Route": ["Alphabetical reference", "Greedy optimized"],
            "Distance (km)": [reference_km, total_km]
        }).set_index("Route")
        st.bar_chart(comparison)
with p2:
    with st.container(border=True):
        st.write("**Estimated time breakdown**")
        timing = pd.DataFrame({
            "Activity": ["Driving", "Delivery service"],
            "Minutes": [travel_minutes, service_minutes]
        }).set_index("Activity")
        st.bar_chart(timing)

# ---------- Algorithm Details ----------
st.markdown('<div class="section-header" style="margin-top:0.8rem;">🧠 Algorithm details</div>', unsafe_allow_html=True)
a1, a2 = st.columns(2, gap="medium")
with a1:
    st.markdown("""
    <div class="algo-card" style="--card-accent:#2563eb; margin-bottom:0.75rem;">
        <div class="algo-card-title">Graph model</div>
        <p class="algo-card-body">Each Indian city is a vertex; each major highway corridor is an undirected weighted edge.</p>
    </div>
    <div class="algo-card" style="--card-accent:#f59e0b;">
        <div class="algo-card-title">Scheduling</div>
        <p class="algo-card-body">Greedy nearest-neighbour chooses the unvisited delivery city with the smallest shortest-path distance from the current city.</p>
    </div>
    """, unsafe_allow_html=True)
with a2:
    st.markdown("""
    <div class="algo-card" style="--card-accent:#10b981; margin-bottom:0.75rem;">
        <div class="algo-card-title">Shortest path</div>
        <p class="algo-card-body">Dijkstra's algorithm finds the minimum-distance road path between two cities.</p>
    </div>
    <div class="algo-card" style="--card-accent:#0ea5e9;">
        <div class="algo-card-title">Time estimate</div>
        <p class="algo-card-body">Driving time is total distance divided by average speed; service time is added for every delivery.</p>
    </div>
    """, unsafe_allow_html=True)

st.markdown("<div style='height: 0.75rem;'></div>", unsafe_allow_html=True)
st.warning("This is a simulation using sample inter-city road distances, not live traffic or GPS data. The greedy method is a heuristic and does not guarantee the globally shortest multi-stop tour.")