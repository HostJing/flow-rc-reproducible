# -*- coding: utf-8 -*-
"""P1 B+15: GNN edge-classifier warm start for the Benders master.

Trains a 2-layer GATv2 edge classifier on (city, scenario) -> corridor
labels from *solved* instances, then predicts corridor sets for new
instances. The predicted set seeds the Benders master as a warm start:
the master MILP receives a `y_init` whose cost row is satisfied and whose
first-iteration cuts come from evaluating that solution.

Value proposition (R1 answer): as instances scale, the exact master slows
down while the learned predictor stays O(|E|) -- warm start quality
translates into fewer master rounds (measured in E3).
"""
from __future__ import annotations

import json, pathlib, random
import numpy as np

import torch
import torch.nn as nn
from torch_geometric.data import Data
from torch_geometric.nn import GATv2Conv


class EdgeNet(nn.Module):
    """GATv2 node encoder + edge MLP -> P(edge is a corridor)."""

    def __init__(self, in_dim: int, hid: int = 64):
        super().__init__()
        self.g1 = GATv2Conv(in_dim, hid, edge_dim=3)
        self.g2 = GATv2Conv(hid, hid, edge_dim=3)
        self.edge_mlp = nn.Sequential(
            nn.Linear(2 * hid + 3, hid), nn.ReLU(), nn.Linear(hid, 1))

    def forward(self, x, edge_index, edge_attr):
        h = torch.relu(self.g1(x, edge_index, edge_attr))
        h = torch.relu(self.g2(h, edge_index, edge_attr))
        src, dst = edge_index
        ef = edge_attr
        # edge features: node features + raw edge features
        feats = torch.cat([h[src], h[dst], ef], dim=-1)
        return self.edge_mlp(feats).squeeze(-1)


def build_graph_data(net, scenarios_solved):
    """node features = degree + incident demand; edge features = capacity,
    is_candidate, use_count."""
    import networkx as nx
    G = nx.DiGraph()
    for e in set(net.edges) | set(net.free_edges):
        G.add_edge(*e)
    node_list = sorted(G.nodes)
    node_idx = {n: i for i, n in enumerate(node_list)}
    demand_in = {n: 0.0 for n in node_list}
    demand_out = {n: 0.0 for n in node_list}
    for (o, d, q) in net.od:
        demand_out[o] += q
        demand_in[d] += q
    x = torch.tensor([[G.in_degree(n) + G.out_degree(n),
                       demand_in[n], demand_out[n]]
                      for n in node_list], dtype=torch.float)
    # directed edge index over the union graph (both directions for GAT)
    edge_list = sorted(set(net.edges) | set(net.free_edges))
    src, dst, efeat, is_cand = [], [], [], []
    e_idx = {}
    for e in edge_list:
        for (u, v) in ((e[0], e[1]), (e[1], e[0])):
            e_idx[(u, v)] = len(src)
            src.append(node_idx[u]); dst.append(node_idx[v])
            efeat.append([net.capacity.get(e, 0.0) if (u, v) == e else 0.0,
                          1.0 if e in set(net.edges) else 0.0,
                          1.0 if (u, v) in set(net.free_edges) else 0.0])
            is_cand.append((e in set(net.edges)))
    edge_index = torch.tensor([src, dst], dtype=torch.long)
    edge_attr = torch.tensor(efeat, dtype=torch.float)
    data = Data(x=x, edge_index=edge_index, edge_attr=edge_attr)
    meta = {"node_list": node_list, "node_idx": node_idx,
            "edge_list": edge_list, "e_idx": e_idx,
            "is_candidate": is_cand, "data": data}
    return meta


def train_multi_graph(net_target, od_target, scen_target, graph_labels,
                      epochs=40):
    """B+15 v2: multi-graph GATv2 training with per-city labels.

    graph_labels: list of {"net": net_i, "labels": corridor_dict_i}
    (labels from converged Benders runs on each city). The GNN generalises
    through node features (degree/demand) -- node names never cross graphs.
    Returns meta for the TARGET city (net_target) with trained model."""
    datas = []
    for g in graph_labels:
        m = build_graph_data(g["net"], [])
        lab = torch.zeros(m["data"].edge_index.size(1))
        for e, v in g["labels"].items():
            if v:
                for (u, vv) in ((e[0], e[1]), (e[1], e[0])):
                    if (u, vv) in m["e_idx"]:
                        lab[m["e_idx"][(u, vv)]] = 1.0
        datas.append((m, lab))
    model = EdgeNet(datas[0][0]["data"].x.size(1))
    opt = torch.optim.Adam(model.parameters(), lr=3e-3)
    model.train()
    for ep in range(epochs):
        opt.zero_grad()
        total_loss = 0.0
        for m, lab in datas:
            data = m["data"]
            logits = model(data.x, data.edge_index, data.edge_attr)
            mask = torch.tensor(m["is_candidate"], dtype=torch.bool)
            if mask.sum() == 0:
                continue
            loss = nn.functional.binary_cross_entropy_with_logits(
                logits[mask], lab[mask])
            total_loss = total_loss + loss
            loss.backward(retain_graph=True)
        opt.step()
        if ep in (0, epochs // 2, epochs - 1):
            print(f"    epoch {ep}: loss {float(total_loss):.4f}")
    model.eval()
    meta = build_graph_data(net_target, scen_target)
    meta["model"] = model
    return meta


def train_edge_classifier(net, od, scen_list, positive_sets, epochs=40):
    """positive_sets: list of corridor dicts (from greedy/Benders solutions)
    used as supervision: an edge is positive if selected in >=1 solution."""
    meta = build_graph_data(net, scen_list)
    n_dir = meta["data"].edge_index.size(1)
    label = torch.zeros(n_dir)
    for ps in positive_sets:
        for e, v in ps.items():
            if v:
                for (u, vdir) in ((e[0], e[1]), (e[1], e[0])):
                    if (u, vdir) in meta["e_idx"]:
                        label[meta["e_idx"][(u, vdir)]] = 1.0
    data = meta["data"]
    model = EdgeNet(data.x.size(1))
    opt = torch.optim.Adam(model.parameters(), lr=3e-3)
    model.train()
    for ep in range(epochs):
        opt.zero_grad()
        logits = model(data.x, data.edge_index, data.edge_attr)
        # only supervise candidate edges
        mask = torch.tensor(meta["is_candidate"], dtype=torch.bool)
        loss = nn.functional.binary_cross_entropy_with_logits(
            logits[mask], label[mask])
        loss.backward()
        opt.step()
    model.eval()
    meta["model"] = model
    return meta


def predict_warm_start(net, od, meta, k: int = 12):
    """Return a corridor dict with top-k predicted candidate edges set to 1."""
    model = meta["model"]
    with torch.no_grad():
        logits = model(meta["data"].x, meta["data"].edge_index,
                       meta["data"].edge_attr)
    scores = torch.sigmoid(logits)
    dir_edge_list = []
    for e in meta["edge_list"]:
        dir_edge_list.append((e[0], e[1]))
        dir_edge_list.append((e[1], e[0]))
    cand_dir = [i for i, e in enumerate(dir_edge_list)
                if e in set(net.edges) or (e[1], e[0]) in set(net.edges)]
    ranked = sorted(cand_dir, key=lambda i: -scores[i].item())
    warm = {e: 0 for e in net.edges}
    chosen = 0
    for i in ranked:
        e = dir_edge_list[i]
        key = e if e in set(net.edges) else (e[1], e[0])
        if key in warm and not warm[key]:
            warm[key] = 1
            chosen += 1
            if chosen >= k:
                break
    return warm, {dir_edge_list[i]: float(scores[i].item())
                  for i in ranked[:k]}


if __name__ == "__main__":
    from benders_master import load_network, make_scenarios
    from resilient_milp_baseline import greedy_resilient
    net, od = load_network("almaty_center", budget=30, max_od=42)
    net.free_capacity = {e: 1.2 for e in net.free_capacity}
    scen = make_scenarios(net, n_scen=6, seed=7)
    # supervision from greedy solutions at different lambda (cheap labels)
    sets = []
    import resilient_milp_baseline as rmb
    rmb.net = net; rmb.scen_list = scen   # patch evaluate()
    for lam in (0.0, 0.25, 0.5, 1.0):
        y, loss, chosen = rmb.greedy_resilient(net, od, scen, 15, lam)
        sets.append(y)
    meta = train_edge_classifier(net, od, scen, sets, epochs=30)
    warm, scores = predict_warm_start(net, od, meta, k=10)
    print("warm start:", sum(warm.values()), "edges | top scores:",
          [round(s, 2) for s in list(scores.values())[:5]])
    json.dump({"warm": {f"{a}->{b}": v for (a, b), v in warm.items() if v}},
              open("results/warm_start_almaty.json", "w"), indent=1)
    print("saved results/warm_start_almaty.json")
