"""Layers that inject OntoKG into TransMTL: GraphEncoder (R-GCN + GATv2) and gated fusion.

Entity embeddings (768-d) are projected to d_model. With kg_batch=None the model runs as
the baseline.

Dependencies: torch, torch_geometric
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    from torch_geometric.nn import RGCNConv, GATv2Conv
    HAS_PYG = True
except ImportError:
    HAS_PYG = False

# Must match SEMANTIC_RELATIONS in OntoKG/module9_local_retrieval.py
NUM_RELATIONS = 9


class GraphEncoder(nn.Module):
    """Encode an OntoKG subgraph: Linear(768 -> d) -> R-GCN x 2 (per relation type) -> GATv2.
    """
    def __init__(self, in_dim=768, d_model=300, num_relations=NUM_RELATIONS,
                 num_bases=4, dropout=0.1):
        super().__init__()
        self.proj = nn.Linear(in_dim, d_model)
        if HAS_PYG:
            self.rgcn1 = RGCNConv(d_model, d_model, num_relations, num_bases=num_bases)
            self.rgcn2 = RGCNConv(d_model, d_model, num_relations, num_bases=num_bases)
            self.gat   = GATv2Conv(d_model, d_model, heads=1, concat=False)
        else:
            # Without torch_geometric: projection + MLP only
            self.fallback = nn.Sequential(
                nn.Linear(d_model, d_model), nn.ReLU(), nn.Linear(d_model, d_model)
            )
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, edge_index, edge_type):
        """x:          (N, 768) node features
        edge_index: (2, E)
        edge_type:  (E,)
        Returns (N, d_model).
        """
        h = self.proj(torch.nan_to_num(x))  # guards against NaN embeddings
        if not HAS_PYG or edge_index.size(1) == 0:
            # No edges or no torch_geometric: use the node features only
            return self.dropout(self.fallback(h) if not HAS_PYG else h)
        h = F.relu(self.rgcn1(h, edge_index, edge_type))
        h = self.dropout(h)
        h = F.relu(self.rgcn2(h, edge_index, edge_type))
        h = self.gat(h, edge_index)
        return self.dropout(h)


class GatedFusion(nn.Module):
    """Fuse token states (H_tok) with entity embeddings (E_kg) in the keyphrase branch:
    cross-attention, then a sigmoid gate that balances text and graph.
    """
    def __init__(self, d_model, num_heads=4, dropout=0.1):
        super().__init__()
        self.cross_attn = nn.MultiheadAttention(
            d_model, num_heads, dropout=dropout, batch_first=True
        )
        self.gate  = nn.Linear(d_model * 2, 1)
        # The gate starts almost closed (sigmoid(-3) = 0.05), so training starts close to the
        # baseline and the model opens the gate only where the graph helps.
        nn.init.zeros_(self.gate.weight)
        import os as _os
        nn.init.constant_(self.gate.bias,
                          float(_os.environ.get("OKG_GATE_BIAS_KEY", "-3.0")))
        self.norm  = nn.LayerNorm(d_model)

    def forward(self, H_tok, E_kg, kg_padding_mask=None):
        """H_tok:           (B, T, d) token states from the text encoder
        E_kg:            (B, N, d) entity embeddings from GraphEncoder
        kg_padding_mask: (B, N) True at padding positions
        Returns (B, T, d).
        """
        attn_out, _ = self.cross_attn(
            query=H_tok, key=E_kg, value=E_kg,
            key_padding_mask=kg_padding_mask,
        )
        # An article without entities is fully masked and MultiheadAttention returns NaN;
        # nan_to_num turns that into 0, i.e. no graph contribution.
        attn_out = torch.nan_to_num(attn_out)
        gate   = torch.sigmoid(self.gate(torch.cat([H_tok, attn_out], dim=-1)))
        fused  = H_tok + gate * attn_out
        return self.norm(fused)


class GatedKGDecoderFusion(nn.Module):
    """Fuse entity embeddings (E_kg) into the decoder states (H_dec) in the summary branch.

    Residual cross-attention with a gate that starts almost closed. Unlike GatedFusion there is
    no LayerNorm on the output, so at initialisation the layer is close to the identity and
    the decoder input distribution does not change abruptly, which would lower ROUGE.
    """
    def __init__(self, d_model, num_heads=4, dropout=0.1):
        super().__init__()
        self.cross_attn = nn.MultiheadAttention(
            d_model, num_heads, dropout=dropout, batch_first=True
        )
        self.gate = nn.Linear(d_model * 2, 1)
        # Initial bias -1.5 (sigmoid = 0.18): with -3 the gate received too little gradient to
        # open, while -1.5 is still small enough not to disturb the decoder at the start.
        nn.init.zeros_(self.gate.weight)
        import os as _os
        nn.init.constant_(self.gate.bias,
                          float(_os.environ.get("OKG_GATE_BIAS_SUM", "-1.5")))

    def forward(self, H_dec, E_kg, kg_padding_mask=None):
        """H_dec:           (B, T, d) decoder states
        E_kg:            (B, N, d) entity embeddings from GraphEncoder
        kg_padding_mask: (B, N) True at padding positions
        Returns (B, T, d).
        """
        attn_out, _ = self.cross_attn(
            query=H_dec, key=E_kg, value=E_kg,
            key_padding_mask=kg_padding_mask,
        )
        attn_out = torch.nan_to_num(attn_out)  # NaN when everything is masked
        g = torch.sigmoid(self.gate(torch.cat([H_dec, attn_out], dim=-1)))
        return H_dec + g * attn_out


def encode_kg_batch(graph_encoder, kg_batch, d_model, device):
    """Encode a list of subgraphs (one per article) into a padded tensor.
    kg_batch: list of B items, each a dict {x, edge_index, edge_type} or None.

    Returns:
      E_kg:         (B, N_max, d_model)
      padding_mask: (B, N_max), True at padding positions
    """
    encoded = []
    max_n = 1
    for sg in kg_batch:
        if sg is None or sg["x"].size(0) == 0:
            encoded.append(None)
        else:
            e = graph_encoder(
                sg["x"].to(device),
                sg["edge_index"].to(device),
                sg["edge_type"].to(device),
            )  # (N, d)
            encoded.append(e)
            max_n = max(max_n, e.size(0))

    B = len(kg_batch)
    E_kg = torch.zeros(B, max_n, d_model, device=device)
    mask = torch.ones(B, max_n, dtype=torch.bool, device=device)  # True = padding

    for i, e in enumerate(encoded):
        if e is not None:
            n = e.size(0)
            E_kg[i, :n] = e
            mask[i, :n] = False
        else:
            # An article without a subgraph keeps one unmasked zero slot: masking the whole row
            # would make the softmax return NaN. Attending to a zero vector has no effect.
            mask[i, 0] = False

    return E_kg, mask