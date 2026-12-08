"""
model.py
--------
TassSurrogateNet: GNN surrogate that predicts per-cell TASS (time-averaged
wall shear stress magnitude) on a triangulated aortic surface mesh, given
the mesh geometry plus two scalar flow-condition parameters (inlet velocity,
false-lumen constriction %).

Architecture
------------
    mesh nodes (pos_norm, normal)   [6-dim, geometry only -- no flow info]
              |
        Node Encoder (MLP)
              |
        GATv2 Block x N_layers       message passing over mesh connectivity
              |
        node embeddings
              |
        mean-pool the 3 nodes of each triangle  -> per-cell embedding
              |
        concat [cell_embedding, velocity_norm, constriction_frac]
              |
        Cell Decoder (MLP)  ->  predicted normalized log(1+TASS) per cell

Splitting the geometry encoder from the flow-condition input this way means
the GAT layers only ever have to learn "what does this shape look like",
and the (very cheap, 2-scalar) conditioning is injected right before the
final regression head -- a sensible inductive bias when there are many more
mesh nodes than training cases.

A cell-adjacency smoothness prior (from mesh_features.build_cell_adjacency)
encourages neighboring triangles to have similar predicted TASS, mirroring
the physical continuity of the wall shear stress field.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GATv2Conv
from torch.utils.checkpoint import checkpoint

class NodeEncoder(nn.Module):
    def __init__(self, in_dim=6, hidden_dim=64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
        )

    def forward(self, x):
        return self.net(x)


class GATBlock(nn.Module):
    def __init__(self, hidden_dim=64, heads=4, dropout=0.1):
        super().__init__()
        assert hidden_dim % heads == 0
        head_dim = hidden_dim // heads
        self.gat = GATv2Conv(hidden_dim, head_dim, heads=heads, concat=True,
                              dropout=dropout, add_self_loops=True)
        self.norm = nn.LayerNorm(hidden_dim)
        self.ff = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim * 2, hidden_dim),
        )
        self.norm2 = nn.LayerNorm(hidden_dim)
        self.drop = nn.Dropout(dropout)

    def forward(self, x, edge_index):
        h = self.gat(x, edge_index)
        x = self.norm(x + self.drop(h))
        x = self.norm2(x + self.drop(self.ff(x)))
        return x


class CellDecoder(nn.Module):
    """cell_embedding (hidden_dim) + flow condition (2) -> scalar."""
    def __init__(self, hidden_dim=64, cond_dim=2):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(hidden_dim + cond_dim, hidden_dim // 2),
            nn.GELU(),
            nn.Linear(hidden_dim // 2, hidden_dim // 4),
            nn.GELU(),
            nn.Linear(hidden_dim // 4, 1),
        )

    def forward(self, cell_h, cond):
        return self.net(torch.cat([cell_h, cond], dim=1))


class TassSurrogateNet(nn.Module):
    def __init__(self, in_dim=6, hidden_dim=64, n_layers=4, heads=4, dropout=0.1, cond_dim=2):
        super().__init__()
        self.encoder = NodeEncoder(in_dim, hidden_dim)
        self.gat_layers = nn.ModuleList([
            GATBlock(hidden_dim, heads, dropout) for _ in range(n_layers)
        ])
        self.decoder = CellDecoder(hidden_dim, cond_dim)

    def forward(self, x, edge_index, faces, cond):
        """
        x          : (N, in_dim) node geometric features
        edge_index : (2, E) mesh node graph
        faces      : (F, 3) triangle -> node indices
        cond       : (2,) or (1,2) flow condition [velocity_norm, constriction_frac],
                     broadcast to every cell of this mesh
        Returns: (F, 1) predicted normalized log(1+TASS)
        """
        h = self.encoder(x)
        for layer in self.gat_layers:

            if self.training and torch.is_grad_enabled():
                h = checkpoint(layer, h, edge_index, use_reentrant=False)
            else:
                h = layer(h, edge_index)

        cell_h = (h[faces[:, 0]] + h[faces[:, 1]] + h[faces[:, 2]]) / 3.0  # (F, hidden)

        cond = cond.reshape(1, -1).expand(cell_h.shape[0], -1)
        return self.decoder(cell_h, cond)

    def count_parameters(self):
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


def cell_smoothness_loss(pred, cell_edge_index):
    """Adjacent-triangle continuity prior: mean((pred_i - pred_j)^2) over
    triangle pairs that share a mesh edge."""
    src, dst = cell_edge_index
    diff = pred[src] - pred[dst]
    return (diff ** 2).mean()


def total_loss(pred, target, cell_edge_index, lambda_smooth=0.05):
    l_mse = F.mse_loss(pred, target)
    l_smooth = cell_smoothness_loss(pred, cell_edge_index)
    return l_mse + lambda_smooth * l_smooth, l_mse.item(), l_smooth.item()


if __name__ == "__main__":
    torch.manual_seed(0)
    N, F_, E = 500, 900, 1400
    x = torch.randn(N, 6)
    edge_index = torch.randint(0, N, (2, E))
    faces = torch.randint(0, N, (F_, 3))
    cell_edge_index = torch.randint(0, F_, (2, 2000))
    cond = torch.tensor([0.6, 0.3])
    y = torch.randn(F_, 1)

    model = TassSurrogateNet()
    print(f"TassSurrogateNet parameters: {model.count_parameters():,}")
    pred = model(x, edge_index, faces, cond)
    print(f"pred shape: {pred.shape}")
    loss, mse, smooth = total_loss(pred, y, cell_edge_index)
    print(f"loss={loss.item():.4f} mse={mse:.4f} smooth={smooth:.4f}")
    print("Model OK.")
