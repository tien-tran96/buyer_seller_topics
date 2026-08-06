#!/usr/bin/env python3
"""
Visualize the home-transaction concept graph (5 books, buy side + sell side).

    pip install networkx matplotlib pyvis
    python visualize_graph.py                        # everything, layered by stage
    python visualize_graph.py --side sell            # only the seller's half
    python visualize_graph.py --book trench          # only what one book covers
    python visualize_graph.py --book jensen nolo     # union of several books
    python visualize_graph.py --shared 3             # topics 3+ books all cover
    python visualize_graph.py --disputes             # ONLY where the books disagree
    python visualize_graph.py --focus pmi --hops 2   # one topic's neighbourhood
    python visualize_graph.py --color side           # colour by buy/sell instead of stage
    python visualize_graph.py --list                 # print topic ids and quit

Reads home-transaction-graph.json from the same folder by default (--json to override).

WHY TWO LAYOUTS

  layered  Rows are stages of the transaction, ordered left-to-right by a
           barycenter sweep that pulls each node toward its neighbours' mean
           position. Crossings drop sharply and you can read dependency
           direction down the page. Use this to understand the graph.

  spring   Force-directed (Kamada-Kawai under 45 nodes, where it beats spring
           badly). On the full 197-node graph this is a hairball; on a --focus
           or --disputes subgraph it is the better picture.

NOTE ON SIDES
  Every topic is tagged buy, sell, or both. "both" does not mean neutral — it
  means the same object seen from opposite ends of the table, which is where
  the disagreements live. Try --disputes.
"""

import argparse, json, sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")                       # write files; never needs a display
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import FancyArrowPatch
import networkx as nx

# --- palette -----------------------------------------------------------------
STAGE_COLOR = {
    "Decide": "#5B7DB1", "Prepare": "#4E9C8A", "Represent": "#8E9A4A",
    "Finance": "#B4533F", "Price":   "#C08A3E", "Market":    "#3E8FA8",
    "Deal":    "#9A4A72", "Diligence":"#7A6BA8","Close":     "#6B4A9A",
    "After":   "#5E6A72",
}
SIDE_COLOR  = {"buy": "#2A5A8E", "sell": "#B4533F", "both": "#7A6340"}
EDGE_COLOR = {
    "GATES": "#6B3A8C", "DETERMINES": "#1E6B54", "IS_A": "#8A8F86",
    "PROTECTS": "#2A5A8E", "COST_OF": "#8A6A1F", "DOCUMENTS": "#5D635F",
    "IN_TENSION_WITH": "#8E2F2F", "INCLUDES": "#9A9C8E", "DISPUTED": "#C2185B",
}
EDGE_STYLE = {"IS_A": ":", "COST_OF": "--", "DOCUMENTS": ":",
              "IN_TENSION_WITH": (0, (5, 3)), "INCLUDES": (0, (2, 3)),
              "DISPUTED": (0, (7, 2, 1, 2))}
REL = {"gates":"GATES","determines":"DETERMINES","is-a":"IS_A","protects":"PROTECTS",
       "cost-of":"COST_OF","documents":"DOCUMENTS","alternative":"IN_TENSION_WITH",
       "includes":"INCLUDES","disputed":"DISPUTED"}


def load(path):
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    stage_of = {s["id"]: s["label"] for s in raw.get("stages", [])}
    num_of = {s["id"]: s.get("num", i + 1) for i, s in enumerate(raw.get("stages", []))}

    G = nx.DiGraph()
    for n in raw["nodes"]:
        G.add_node(n["id"],
                   name=n.get("label", n["id"]),
                   stage=stage_of.get(n.get("stage"), "—"),
                   stage_num=num_of.get(n.get("stage"), 1),
                   side=n.get("side", "both"),
                   gloss=n.get("gloss", ""),
                   sources=n.get("sources", []))
    for e in raw["edges"]:
        t = e.get("type", "")
        G.add_edge(e["from"], e["to"],
                   rel=REL.get(t, t.upper().replace("-", "_")),
                   verb=e.get("verb", ""),
                   sources=e.get("sources", []),
                   claim=e.get("claim", ""))
    return G, raw


# --- filters -----------------------------------------------------------------
def keep_nodes(G, ids):
    return G.subgraph([n for n in G.nodes if n in ids]).copy()


def filter_side(G, side):
    # "both" topics are kept on either side — that is the point of them
    return keep_nodes(G, {n for n, d in G.nodes(data=True)
                          if d["side"] == side or d["side"] == "both"})


def filter_books(G, books):
    books = set(books)
    return keep_nodes(G, {n for n, d in G.nodes(data=True)
                          if books & set(d["sources"])})


def filter_shared(G, k):
    return keep_nodes(G, {n for n, d in G.nodes(data=True) if len(d["sources"]) >= k})


def filter_disputes(G):
    # keep every edge between disputed nodes, not only the disputed ones —
    # the surrounding relationships are what make a disagreement legible
    keep = {x for u, v, d in G.edges(data=True) if d["rel"] == "DISPUTED" for x in (u, v)}
    return G.subgraph(keep).copy()


def subgraph(G, focus, hops):
    if focus not in G:
        sys.exit(f"No such topic id: {focus!r}. Run --list to see them all.")
    keep = nx.single_source_shortest_path_length(
        G.to_undirected(as_view=True), focus, cutoff=hops).keys()
    return G.subgraph(keep).copy()


# --- layout ------------------------------------------------------------------
MAX_PER_ROW = 9
SUB_GAP     = 0.78
STAGE_GAP   = 1.25


def layered_pos(G, sweeps=16):
    """Rows by stage (wrapped when crowded), ordered by barycenter sweeps."""
    import math
    stage_nums = sorted({d["stage_num"] for _, d in G.nodes(data=True)})
    members = {r: [n for n, d in G.nodes(data=True) if d["stage_num"] == r]
               for r in stage_nums}
    for r in members:
        members[r].sort(key=lambda n: G.nodes[n]["name"])

    def spread(seq):
        k = len(seq)
        return {n: 0.5 for n in seq} if k == 1 else \
               {n: (i + 0.5) / k for i, n in enumerate(seq)}

    pos_x = {}
    for r in stage_nums:
        pos_x.update(spread(members[r]))
    und = G.to_undirected(as_view=True)
    for s in range(sweeps):
        for r in (stage_nums if s % 2 == 0 else stage_nums[::-1]):
            def bary(n):
                nb = [pos_x[m] for m in und.neighbors(n)
                      if G.nodes[m]["stage_num"] != r]
                return sum(nb) / len(nb) if nb else pos_x[n]
            members[r].sort(key=bary)
            pos_x.update(spread(members[r]))

    pos, bands, y = {}, [], 0.0
    for r in stage_nums:
        seq = members[r]
        nsub = max(1, math.ceil(len(seq) / MAX_PER_ROW))
        per = math.ceil(len(seq) / nsub)
        chunks = [seq[i:i + per] for i in range(0, len(seq), per)]
        top = y + 0.42
        for ci, chunk in enumerate(chunks):
            xs = spread(chunk)
            for n in chunk:
                pos[n] = (xs[n], y)
            if ci < len(chunks) - 1:
                y -= SUB_GAP
        bands.append((top, y - 0.42, G.nodes[seq[0]]["stage"], r))
        y -= STAGE_GAP
    return pos, bands


def relax(pos, min_dist, rounds=90):
    """Push apart nodes closer than min_dist so labels stay readable."""
    import math
    keys = list(pos)
    p = {k: list(pos[k]) for k in keys}
    for _ in range(rounds):
        moved = False
        for i in range(len(keys)):
            for j in range(i + 1, len(keys)):
                a, b = keys[i], keys[j]
                dx, dy = p[b][0] - p[a][0], p[b][1] - p[a][1]
                d = math.hypot(dx, dy)
                if d < 1e-9:
                    dx, dy, d = 0.01, 0.008, 0.013
                if d < min_dist:
                    push = (min_dist - d) / 2 / d
                    p[a][0] -= dx * push; p[a][1] -= dy * push
                    p[b][0] += dx * push; p[b][1] += dy * push
                    moved = True
        if not moved:
            break
    return {k: tuple(v) for k, v in p.items()}


# --- static render -----------------------------------------------------------
def draw_static(G, out, layout="layered", verbs=False, color="stage", dpi=200):
    n = G.number_of_nodes()
    if n == 0:
        sys.exit("Nothing left after filtering — loosen the filters.")

    bands = None
    if layout == "layered":
        pos, bands = layered_pos(G)
        span = max(p[1] for p in pos.values()) - min(p[1] for p in pos.values())
        wide = max(sum(1 for p in pos.values() if abs(p[1] - yy) < 1e-9)
                   for yy in {p[1] for p in pos.values()})
        size = (max(13.0, min(wide, MAX_PER_ROW) * 1.55), max(8.0, (span + 2) * 1.25))
    elif layout == "circular":
        pos = nx.circular_layout(G)
        size = (max(11.0, min(22.0, n * 0.40)),) * 2
    else:
        pos = nx.kamada_kawai_layout(G) if n <= 45 else \
              nx.spring_layout(G, k=3.2 / (n ** 0.5), iterations=600, seed=11)
        pos = relax(pos, min_dist=0.34 if n <= 45 else 0.20)
        size = (max(11.0, min(22.0, (n ** 0.5) * 3.1)),) * 2

    def ncolor(x):
        d = G.nodes[x]
        return SIDE_COLOR.get(d["side"], "#888") if color == "side" \
               else STAGE_COLOR.get(d["stage"], "#888")

    fig, ax = plt.subplots(figsize=size)
    fig.patch.set_facecolor("#F4F3EE"); ax.set_facecolor("#F4F3EE")

    # crude but effective edge-label collision control: remember what we placed
    placed = []
    def free(x, y, w=0.10, h=0.035):
        if any(abs(px - x) < (pw + w) / 2 and abs(py - y) < (ph + h) / 2
               for px, py, pw, ph in placed):
            return False
        placed.append((x, y, w, h)); return True

    if bands:
        xs = [p[0] for p in pos.values()]
        lo, hi = min(xs), max(xs)
        for top, bot, label, num in bands:
            ax.axhspan(bot, top, xmin=0.10,
                       color=STAGE_COLOR.get(label, "#888"), alpha=0.055, zorder=0)
            ax.text(lo - (hi - lo) * 0.135, (top + bot) / 2,
                    f"{num:02d}\n{label.upper()}", ha="right", va="center",
                    family="monospace", linespacing=1.6, fontsize=9.5,
                    color=STAGE_COLOR.get(label, "#555"), weight="bold")

    for u, v, d in G.edges(data=True):
        rel = d["rel"]
        disputed = rel == "DISPUTED"
        ax.add_patch(FancyArrowPatch(
            pos[u], pos[v], connectionstyle="arc3,rad=0.13",
            arrowstyle="-" if disputed else "-|>", mutation_scale=9,
            linewidth=2.0 if disputed else 1.0,
            linestyle=EDGE_STYLE.get(rel, "-"),
            color=EDGE_COLOR.get(rel, "#888"), alpha=0.85 if disputed else 0.55,
            shrinkA=11, shrinkB=13, zorder=2 if disputed else 1))
        # every disputed edge carries the same verb and is already unmistakable
        # from its colour and dash pattern, so printing it 11 times is just noise
        if verbs and d.get("verb") and not disputed:
            mx, my = (pos[u][0] + pos[v][0]) / 2, (pos[u][1] + pos[v][1]) / 2
            span_x = max(p[0] for p in pos.values()) - min(p[0] for p in pos.values())
            if not free(mx, my, w=span_x * 0.055 * (len(d["verb"]) / 10 + 0.6)):
                continue
            ax.text(mx, my, d["verb"], fontsize=6.6 if bands else 7.4,
                    family="monospace", ha="center", va="center", zorder=4,
                    color=EDGE_COLOR.get(rel, "#666"),
                    bbox=dict(boxstyle="round,pad=0.14", fc="#F4F3EE",
                              ec="none", alpha=0.88))

    deg = dict(G.degree())
    nx.draw_networkx_nodes(
        G, pos, ax=ax,
        node_size=[150 + 95 * deg[x] for x in G.nodes],
        node_color=[ncolor(x) for x in G.nodes],
        edgecolors="#F4F3EE", linewidths=1.4, alpha=0.95)

    def label_of(x):
        d = G.nodes[x]
        return f"{d['name']}  ·{len(d['sources'])}" if len(d["sources"]) > 1 else d["name"]

    if bands:                    # stagger labels above/below within each row
        rows = {}
        for x in G.nodes:
            rows.setdefault(round(pos[x][1], 6), []).append(x)
        for yy, seq in rows.items():
            seq.sort(key=lambda x: pos[x][0])
            for i, x in enumerate(seq):
                up = i % 2 == 0
                ax.text(pos[x][0], yy + (0.20 if up else -0.20), label_of(x),
                        fontsize=7.2, color="#1B1F21", ha="center",
                        va="bottom" if up else "top", zorder=5,
                        bbox=dict(boxstyle="round,pad=0.22", fc="#F4F3EE",
                                  ec="none", alpha=0.82))
    else:
        span = max(p[1] for p in pos.values()) - min(p[1] for p in pos.values())
        for x in G.nodes:
            ax.text(pos[x][0], pos[x][1] + span * 0.028, label_of(x),
                    fontsize=8.2, color="#1B1F21", ha="center", va="bottom", zorder=5,
                    bbox=dict(boxstyle="round,pad=0.22", fc="#F4F3EE",
                              ec="none", alpha=0.82))

    present = {d["rel"] for _, _, d in G.edges(data=True)}
    handles = [Line2D([], [], color=EDGE_COLOR[k], lw=2.0 if k == "DISPUTED" else 1.8,
                      linestyle=EDGE_STYLE.get(k, "-"), label=k.lower())
               for k in EDGE_COLOR if k in present]
    if color == "side":
        handles += [Line2D([], [], marker="o", ls="", color=c, label=f"side: {s}")
                    for s, c in SIDE_COLOR.items()]
    ax.legend(handles=handles, loc="lower right", frameon=False, ncol=2,
              prop={"family": "monospace", "size": 7.6})

    ax.set_title(f"Home transaction concept graph  ·  {n} topics, "
                 f"{G.number_of_edges()} typed links  ·  {layout}, coloured by {color}",
                 family="monospace", fontsize=11.5, color="#1B1F21", loc="left", pad=16)
    if bands:
        xs = [p[0] for p in pos.values()]
        ax.set_xlim(min(xs) - (max(xs) - min(xs)) * 0.20,
                    max(xs) + (max(xs) - min(xs)) * 0.06)
        ax.margins(y=0.04)
    else:
        ax.margins(0.07)
    ax.axis("off"); fig.tight_layout()
    fig.savefig(out, dpi=dpi, facecolor=fig.get_facecolor()); plt.close(fig)
    return out


# --- interactive render ------------------------------------------------------
def draw_interactive(G, out, color="stage"):
    try:
        from pyvis.network import Network
    except ImportError:
        print("  (skipped interactive view — pip install pyvis)")
        return None

    net = Network(height="900px", width="100%", directed=True,
                  bgcolor="#F4F3EE", font_color="#1B1F21", cdn_resources="in_line")
    deg = dict(G.degree())
    for x, d in G.nodes(data=True):
        c = SIDE_COLOR.get(d["side"], "#888") if color == "side" \
            else STAGE_COLOR.get(d["stage"], "#888")
        tip = (f"{d['name']}\n{d['stage']} · {d['side']}\n{d['gloss']}\n"
               f"in: {', '.join(d['sources'])}")
        net.add_node(x, label=d["name"], title=tip, color=c,
                     size=9 + 2.4 * deg[x])          # no group= : it overrides colour
    for u, v, d in G.edges(data=True):
        disputed = d["rel"] == "DISPUTED"
        tip = f"{d['rel']}: {d['verb']}"
        if d.get("claim"):
            tip += f"\n\n{d['claim']}"
        tip += f"\n\nasserted in: {', '.join(d['sources'])}"
        net.add_edge(u, v, title=tip, label=d["verb"],
                     color=EDGE_COLOR.get(d["rel"], "#888"),
                     width=3.2 if disputed else 1.3,
                     dashes=disputed,
                     font={"size": 8, "color": "#5D635F",
                           "strokeWidth": 3, "strokeColor": "#F4F3EE"})
    net.set_options("""
    {"physics":{"solver":"forceAtlas2Based",
      "forceAtlas2Based":{"gravitationalConstant":-95,"springLength":135,
                          "springConstant":0.05,"damping":0.5,"avoidOverlap":0.7},
      "stabilization":{"iterations":600}},
     "edges":{"smooth":{"type":"continuous"},"arrows":{"to":{"scaleFactor":0.55}}},
     "interaction":{"hover":true,"tooltipDelay":120,"navigationButtons":true},
     "nodes":{"shape":"dot","font":{"size":13,"face":"helvetica"}}}
    """)
    net.write_html(str(out), notebook=False, open_browser=False)
    return out


# --- cli ---------------------------------------------------------------------
def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--json", default="home-transaction-graph.json")
    p.add_argument("--layout", default="layered", choices=["layered","spring","circular"])
    p.add_argument("--color",  default="stage",   choices=["stage","side"])
    p.add_argument("--side",   choices=["buy","sell"], help="keep one side (plus shared topics)")
    p.add_argument("--book",   nargs="+", help="keep only topics these books cover")
    p.add_argument("--shared", type=int, metavar="K", help="keep topics in K or more books")
    p.add_argument("--disputes", action="store_true", help="only where the books disagree")
    p.add_argument("--focus",  help="topic id to centre on, e.g. pmi")
    p.add_argument("--hops",   type=int, default=2)
    p.add_argument("--verbs",  action="store_true", help="print relationship verbs on edges")
    p.add_argument("--list",   action="store_true", help="print all topic ids and exit")
    p.add_argument("--out",    default="graph", help="output filename prefix")
    p.add_argument("--dpi",    type=int, default=200)
    p.add_argument("--no-html", action="store_true")
    a = p.parse_args()

    if not Path(a.json).exists():
        sys.exit(f"Can't find {a.json}. Pass --json /path/to/home-transaction-graph.json")
    G, raw = load(a.json)

    if a.list:
        for n, d in sorted(G.nodes(data=True),
                           key=lambda kv: (kv[1]["stage_num"], kv[1]["name"])):
            print(f"{n:26s} {d['stage']:10s} {d['side']:5s} {len(d['sources'])}  {d['name']}")
        print(f"\nbooks: {', '.join(raw.get('books', {}))}")
        return

    if a.disputes: G = filter_disputes(G)
    if a.side:     G = filter_side(G, a.side)
    if a.book:
        unknown = set(a.book) - set(raw.get("books", {}))
        if unknown:
            sys.exit(f"Unknown book(s) {sorted(unknown)}. "
                     f"Known: {', '.join(raw.get('books', {}))}")
        G = filter_books(G, a.book)
    if a.shared:   G = filter_shared(G, a.shared)
    if a.focus:    G = subgraph(G, a.focus, a.hops)

    lay = a.layout
    if (a.disputes or a.focus) and lay == "layered" and G.number_of_nodes() <= 45:
        lay = "spring"          # small subgraphs read far better force-directed

    print(f"{G.number_of_nodes()} topics, {G.number_of_edges()} links")
    png = draw_static(G, f"{a.out}.png", lay,
                      verbs=a.verbs or a.disputes or bool(a.focus),
                      color=a.color, dpi=a.dpi)
    print(f"wrote {png}")
    if not a.no_html:
        html = draw_interactive(G, f"{a.out}.html", color=a.color)
        if html:
            print(f"wrote {html}  (drag nodes, scroll to zoom, hover for sources)")

    disputes = [(u, v, d) for u, v, d in G.edges(data=True) if d["rel"] == "DISPUTED"]
    if disputes:
        print(f"\n{len(disputes)} disagreement(s) in view:")
        for u, v, d in disputes:
            print(f"  · {G.nodes[u]['name']} / {G.nodes[v]['name']}")
            if d.get("claim"):
                print(f"      {d['claim']}")

    print("\nBusiest topics:")
    for x, dg in sorted(G.degree, key=lambda kv: -kv[1])[:8]:
        nd = G.nodes[x]
        print(f"  {dg:3d}  {nd['name']}  ({nd['stage']}, {nd['side']}, "
              f"{len(nd['sources'])} book{'s' if len(nd['sources'])!=1 else ''})")


if __name__ == "__main__":
    main()
