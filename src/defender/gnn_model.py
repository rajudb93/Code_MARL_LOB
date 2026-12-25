"""Temporal heterogeneous GNN defender: per-account manipulation risk on streaming snapshots.

Design (following the heterogeneous / temporal GNN families surveyed for
financial fraud detection by Cheng et al., 2025):

- **Heterogeneous message passing** inside each snapshot. Node-type-specific
  input encoders, then ``num_layers`` rounds of ``HeteroConv`` with one
  ``SAGEConv`` per relation (submits, cancels, matches, next, and their
  reverses), sum-aggregated across relations, with residual connections and
  LayerNorm. Two hops reach account -> order -> trade -> counterparty order,
  and order -> next order of the same account (e.g. a cancelled bait followed
  by an opposite-side fill).
- **Temporal memory** across snapshots. A ``GRUCell`` carries each account's
  state from one window to the next (ROLAND/EvolveGCN-style snapshot
  recurrence), so the score at window k depends on windows 1..k only. Setting
  ``temporal=False`` gives the static-snapshot ablation.
- **Homogeneous ablation** (``heterogeneous=False``): all nodes share one encoder (features zero-padded to a
  common width, no type indicator) and one ``SAGEConv`` per layer over the union of all edges, in both directions.
  Node and edge types are gone; a submitted-then-cancelled order keeps one plain edge to its account.
- **Head**: an MLP on the account state gives one logit per account per
  window. Training uses class-weighted BCE over every (window, account) pair
  with at least one order so far, so the model learns to raise alerts as
  early as the evidence allows.

Account node *positions* are randomly remapped per episode by the graph
builder, and no id is ever a feature, so the model cannot memorise accounts.
"""

from __future__ import annotations

import copy
from collections.abc import Callable, Sequence
from dataclasses import dataclass

import numpy as np
import torch
from sklearn.metrics import average_precision_score
from torch import nn
from torch_geometric.data import HeteroData
from torch_geometric.nn import HeteroConv, SAGEConv

from src.defender.graph_builder import ACCOUNT_FEATURES, EDGE_TYPES, ORDER_FEATURES, TRADE_FEATURES

NODE_DIMS = {"account": len(ACCOUNT_FEATURES), "order": len(ORDER_FEATURES), "trade": len(TRADE_FEATURES)}


def relation_types() -> list[tuple[str, str, str]]:
    """Forward relations plus a reverse relation for each (``rev_<name>``)."""
    rev = [(dst, f"rev_{rel}", src) for src, rel, dst in EDGE_TYPES]
    return list(EDGE_TYPES) + rev


def edge_index_dict(data: HeteroData) -> dict[tuple[str, str, str], torch.Tensor]:
    out = {}
    for src, rel, dst in EDGE_TYPES:
        ei = data[src, rel, dst].edge_index if (src, rel, dst) in data.edge_types else torch.zeros(2, 0, dtype=torch.long)
        out[(src, rel, dst)] = ei
        out[(dst, f"rev_{rel}", src)] = ei.flip(0)
    return out


def homogeneous_graph(data: HeteroData) -> tuple[torch.Tensor, torch.Tensor]:
    """The same nodes and links with every type removed: padded features, undirected unique edges. Accounts first."""
    width = max(NODE_DIMS.values())
    x = torch.cat([nn.functional.pad(data[nt].x, (0, width - data[nt].x.size(1))) for nt in NODE_DIMS])
    offset, total = {}, 0
    for nt in NODE_DIMS:
        offset[nt] = total
        total += data[nt].x.size(0)
    parts = [ei + torch.tensor([[offset[src]], [offset[dst]]])
             for (src, rel, dst), ei in edge_index_dict(data).items() if not rel.startswith("rev_")]
    edges = torch.cat(parts, dim=1)
    return x, torch.unique(torch.cat([edges, edges.flip(0)], dim=1), dim=1)


def hide_modifies(data: HeteroData) -> HeteroData:
    """The same snapshot with both modify counts set to 0, their value for every account that never modifies."""
    out = HeteroData()
    for nt, names in (("account", ACCOUNT_FEATURES), ("order", ORDER_FEATURES), ("trade", TRADE_FEATURES)):
        x = data[nt].x.clone()
        x[:, [i for i, n in enumerate(names) if "modifies" in n]] = 0.0
        out[nt].x = x
    for rel in EDGE_TYPES:
        if rel in data.edge_types:
            out[rel].edge_index = data[rel].edge_index
    return out


@dataclass
class GNNConfig:
    hidden: int = 64
    num_layers: int = 2
    dropout: float = 0.1
    temporal: bool = True
    heterogeneous: bool = True
    use_modifies: bool = True  # False: shortcut control, see ``hide_modifies``
    lr: float = 2e-3
    weight_decay: float = 1e-4
    epochs: int = 15
    patience: int = 4
    max_pos_weight: float = 100.0
    grad_clip: float = 1.0
    seed: int = 0
    # Model selection: "auprc" = (val AUPRC rounded to 3 decimals, then lower val loss); "loss" = lowest val loss.
    selection: str = "auprc"


def _selection_key(selection: str, auprc: float, val_loss: float) -> tuple:
    if selection == "loss":
        return (-val_loss,)
    return (round(auprc, 3), -val_loss)


class TemporalHeteroGNN(nn.Module):
    def __init__(self, cfg: GNNConfig | None = None) -> None:
        super().__init__()
        self.cfg = cfg = cfg or GNNConfig()
        h = cfg.hidden
        if cfg.heterogeneous:
            self.encoders = nn.ModuleDict({nt: nn.Linear(d, h) for nt, d in NODE_DIMS.items()})
            rels = relation_types()
            self.convs = nn.ModuleList([
                HeteroConv({r: SAGEConv((h, h), h) for r in rels}, aggr="sum") for _ in range(cfg.num_layers)
            ])
            self.norms = nn.ModuleList([
                nn.ModuleDict({nt: nn.LayerNorm(h) for nt in NODE_DIMS}) for _ in range(cfg.num_layers)
            ])
        else:
            self.encoder = nn.Linear(max(NODE_DIMS.values()), h)
            self.convs = nn.ModuleList([SAGEConv(h, h) for _ in range(cfg.num_layers)])
            self.norms = nn.ModuleList([nn.LayerNorm(h) for _ in range(cfg.num_layers)])
        self.dropout = nn.Dropout(cfg.dropout)
        self.gru = nn.GRUCell(h, h) if cfg.temporal else None
        self.head = nn.Sequential(nn.Linear(h, h), nn.ReLU(), nn.Linear(h, 1))

    def encode(self, data: HeteroData) -> torch.Tensor:
        """Account embeddings for one snapshot, shape (num_accounts, hidden)."""
        if not self.cfg.use_modifies:
            data = hide_modifies(data)
        if not self.cfg.heterogeneous:
            x, edges = homogeneous_graph(data)
            x = torch.relu(self.encoder(x))
            for conv, norm in zip(self.convs, self.norms):
                x = norm(x + self.dropout(torch.relu(conv(x, edges))))
            return x[: data["account"].x.size(0)]
        x = {nt: torch.relu(self.encoders[nt](data[nt].x)) for nt in NODE_DIMS}
        edges = edge_index_dict(data)
        for conv, norms in zip(self.convs, self.norms):
            out = conv(x, edges)
            x = {nt: norms[nt](x[nt] + self.dropout(torch.relu(out[nt]))) if nt in out else x[nt] for nt in x}
        return x["account"]

    def step(self, data: HeteroData, state: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor | None]:
        """One snapshot: (logits per account, new recurrent state). ``forward`` is a loop of ``step``.

        Streaming surveillance (``src.defender.streaming``) calls this once per window and carries the
        state, which gives exactly the scores of ``forward`` on the whole sequence.
        """
        z = self.encode(data)
        if self.gru is not None:
            state = self.gru(z, state)
            z = state
        return self.head(z).squeeze(-1), state

    def forward(self, seq: Sequence[HeteroData]) -> torch.Tensor:
        """Logits of shape (num_snapshots, num_accounts); row k uses snapshots 0..k only."""
        state = None
        logits = []
        for data in seq:
            out, state = self.step(data, state)
            logits.append(out)
        return torch.stack(logits)


# ------------------------------------------------------------------ training
@dataclass
class GraphEpisode:
    """One episode's snapshot sequence with per-account labels (node order)."""

    graphs: list[HeteroData]
    labels: np.ndarray  # (num_accounts,) 0/1

    def active_mask(self) -> torch.Tensor:
        """(num_snapshots, num_accounts): account has submitted at least one order by t."""
        return torch.stack([g["account"].x[:, 0] > 0 for g in self.graphs])


EpisodeLoader = Callable[[], GraphEpisode]


def _validate(
    model: TemporalHeteroGNN, loaders: Sequence[EpisodeLoader], loss_fn: nn.Module
) -> tuple[np.ndarray, np.ndarray, float]:
    """End-of-episode labels and logits, plus the mean loss over all active snapshots."""
    ys, ss, losses = [], [], []
    model.eval()
    with torch.no_grad():
        for load in loaders:
            ep = load()
            logits = model(ep.graphs)
            mask = ep.active_mask()
            y = torch.as_tensor(ep.labels, dtype=torch.float32).expand_as(mask)
            losses.append(loss_fn(logits[mask], y[mask]).item())
            active = mask[-1].numpy()
            ys.append(ep.labels[active])
            ss.append(logits[-1].numpy()[active])
    return np.concatenate(ys), np.concatenate(ss), float(np.mean(losses))


def train_gnn(
    train: Sequence[EpisodeLoader],
    val: Sequence[EpisodeLoader],
    cfg: GNNConfig | None = None,
    log: Callable[[str], None] | None = None,
    init_state: dict | None = None,
) -> tuple[TemporalHeteroGNN, list[dict]]:
    """Train with early stopping on validation performance.

    ``init_state`` warm-starts from an earlier model's weights (co-evolution fine-tunes the previous
    generation's defender). The starting weights are also the first candidate for model selection, so a
    fine-tune never returns a model that validates worse than where it started.

    Model selection (``cfg.selection``): ``"auprc"`` uses validation AUPRC of end-of-episode scores, and
    breaks ties (AUPRC often saturates at 1.0 on scripted attackers) with the validation loss over all
    snapshots; ``"loss"`` uses the validation loss alone. The chosen history entry has ``selected: True``.
    Episodes are given as loader callables so they can live on disk.
    """
    cfg = cfg or GNNConfig()
    if cfg.selection not in ("auprc", "loss"):
        raise ValueError(f"selection must be 'auprc' or 'loss', got {cfg.selection!r}")
    torch.manual_seed(cfg.seed)
    rng = np.random.default_rng(cfg.seed)
    model = TemporalHeteroGNN(cfg)
    if init_state is not None:
        model.load_state_dict(init_state)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)

    pos = neg = 0
    for load in train:
        ep = load()
        lab = torch.as_tensor(ep.labels, dtype=torch.bool)
        m = ep.active_mask()
        pos += int((m & lab).sum())
        neg += int((m & ~lab).sum())
    pos_weight = torch.tensor(min(neg / max(pos, 1), cfg.max_pos_weight))
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=pos_weight)

    best_state, bad = copy.deepcopy(model.state_dict()), 0
    best_key: tuple = (-np.inf,) if cfg.selection == "loss" else (-1.0, -np.inf)
    best_index = None
    history = []
    if init_state is not None:
        yv, sv, val_loss = _validate(model, val, loss_fn)
        auprc = float(average_precision_score(yv, sv)) if yv.any() else float("nan")
        best_key, best_index = _selection_key(cfg.selection, auprc, val_loss), 0
        history.append({"epoch": -1, "train_loss": float("nan"), "val_auprc": auprc, "val_loss": val_loss})
        if log:
            log(f"  gnn start     val AUPRC {auprc:.3f}  val loss {val_loss:.4f}")
    for epoch in range(cfg.epochs):
        model.train()
        total = 0.0
        for i in rng.permutation(len(train)):
            ep = train[i]()
            mask = ep.active_mask()
            y = torch.as_tensor(ep.labels, dtype=torch.float32).expand_as(mask)
            logits = model(ep.graphs)
            loss = loss_fn(logits[mask], y[mask])
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
            opt.step()
            total += loss.item()
        yv, sv, val_loss = _validate(model, val, loss_fn)
        auprc = float(average_precision_score(yv, sv)) if yv.any() else float("nan")
        history.append({"epoch": epoch, "train_loss": total / max(len(train), 1), "val_auprc": auprc,
                        "val_loss": val_loss})
        if log:
            log(f"  gnn epoch {epoch:2d}  loss {history[-1]['train_loss']:.4f}  "
                f"val AUPRC {auprc:.3f}  val loss {val_loss:.4f}")
        key = _selection_key(cfg.selection, auprc, val_loss)
        if key > best_key:
            best_key, best_state, bad, best_index = key, copy.deepcopy(model.state_dict()), 0, len(history) - 1
        else:
            bad += 1
            if bad >= cfg.patience:
                break
    for i, h in enumerate(history):
        h["selected"] = i == best_index
    model.load_state_dict(best_state)
    model.eval()
    return model, history


@torch.no_grad()
def predict(model: TemporalHeteroGNN, graphs: Sequence[HeteroData]) -> np.ndarray:
    """Risk probabilities, shape (num_snapshots, num_accounts)."""
    model.eval()
    return torch.sigmoid(model(graphs)).numpy()
