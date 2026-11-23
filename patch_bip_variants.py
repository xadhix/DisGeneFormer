#!/usr/bin/env python3
"""Add parameter-free, config-selectable bipartite variants to DisGeneFormer_bip.py:
  bipartite_combine: 'last' (default, current) | 'sum' (mean over all layer embeddings, LightGCN-
                     style -> resists over-smoothing so depth can help)
  bipartite_agg:     'mean' (default, current) | 'attn' (dot-product attention weighting, no params)
Defaults reproduce current behaviour exactly, so existing checkpoints/configs are unaffected.
Also wires the two config keys through train_bip.py and eval_dump_ranks.py."""
import sys
BASE="/gpfs/bwfor/work/ws/fr_ar643-syndata/DisGeneFormer"
F1=f"{BASE}/source/DisGeneFormer_bip.py"; F2=f"{BASE}/train_bip.py"; F3=f"{BASE}/eval_dump_ranks.py"

# ---- F1: the model ----
s=open(F1).read()
if "bipartite_combine" in s:
    print("F1 already patched")
else:
    s=s.replace(
"            bipartite_edge_dropout=0.5,\n    ):",
"            bipartite_edge_dropout=0.5,\n            bipartite_combine='last',\n            bipartite_agg='mean',\n    ):",1)
    s=s.replace(
"        self.bipartite_edge_dropout = float(bipartite_edge_dropout)\n",
"        self.bipartite_edge_dropout = float(bipartite_edge_dropout)\n"
"        self.bipartite_combine = str(bipartite_combine)\n"
"        self.bipartite_agg = str(bipartite_agg)\n",1)
    old='''    def _bipartite(self, g, d, disease_edge_index):
        """LightGCN-style, leakage-safe. gene->disease (assoc), then disease->disease (kNN) so
        unseen diseases inherit neighbours' gene signal, then disease->gene. Gated (tanh, init 0 =
        identity). Association-edge dropout during training reduces target-edge leakage."""
        if self.bipartite_layers <= 0 or self._assoc_g is None:
            return g, d
        ag, ad = self._assoc_g, self._assoc_d
        if self.training and self.bipartite_edge_dropout > 0:
            keep = torch.rand(ag.size(0), device=ag.device) >= self.bipartite_edge_dropout
            ag, ad = ag[keep], ad[keep]
        ks, kt = disease_edge_index[0], disease_edge_index[1]
        ks, kt = torch.cat([ks, kt]), torch.cat([kt, ks])  # symmetrise: unseen diseases must receive
        for _ in range(self.bipartite_layers):
            d = d + torch.tanh(self.bip_gd) * self._scatter_mean(g[ag], ad, d.size(0))
            d = d + torch.tanh(self.bip_dd) * self._scatter_mean(d[ks], kt, d.size(0))
            g = g + torch.tanh(self.bip_dg) * self._scatter_mean(d[ad], ag, g.size(0))
        return g, d'''
    new='''    def _agg(self, dst, src, src_idx, dst_idx, dim_size):
        """Aggregate src[src_idx] into dst_idx buckets. mean (LightGCN) or parameter-free
        dot-product attention (weights each edge by dst-src similarity)."""
        if self.bipartite_agg == 'attn':
            from torch_geometric.utils import softmax as _gsm
            logit = (dst[dst_idx] * src[src_idx]).sum(-1, keepdim=True) / (src.size(1) ** 0.5)
            alpha = _gsm(logit, dst_idx, num_nodes=dim_size)
            out = src.new_zeros((dim_size, src.size(1)))
            out.index_add_(0, dst_idx, alpha * src[src_idx])
            return out
        return self._scatter_mean(src[src_idx], dst_idx, dim_size)

    def _bipartite(self, g, d, disease_edge_index):
        """LightGCN-style, leakage-safe. gene->disease (assoc), disease->disease (kNN), disease->gene.
        bipartite_agg: mean|attn. bipartite_combine: last (final layer) | sum (mean over all layers,
        LightGCN-style; resists over-smoothing so depth can help). Defaults = original behaviour."""
        if self.bipartite_layers <= 0 or self._assoc_g is None:
            return g, d
        ag, ad = self._assoc_g, self._assoc_d
        if self.training and self.bipartite_edge_dropout > 0:
            keep = torch.rand(ag.size(0), device=ag.device) >= self.bipartite_edge_dropout
            ag, ad = ag[keep], ad[keep]
        ks, kt = disease_edge_index[0], disease_edge_index[1]
        ks, kt = torch.cat([ks, kt]), torch.cat([kt, ks])  # symmetrise: unseen diseases must receive
        g_hist, d_hist = [g], [d]
        for _ in range(self.bipartite_layers):
            d = d + torch.tanh(self.bip_gd) * self._agg(d, g, ag, ad, d.size(0))
            d = d + torch.tanh(self.bip_dd) * self._agg(d, d, ks, kt, d.size(0))
            g = g + torch.tanh(self.bip_dg) * self._agg(g, d, ad, ag, g.size(0))
            g_hist.append(g); d_hist.append(d)
        if self.bipartite_combine == 'sum':
            g = torch.stack(g_hist, 0).mean(0)
            d = torch.stack(d_hist, 0).mean(0)
        return g, d'''
    assert old in s, "F1: _bipartite anchor not found"
    s=s.replace(old,new,1)
    open(F1,"w").write(s); print("patched F1")

# ---- F2: train_bip.py ----
s=open(F2).read()
if "bipartite_combine" in s:
    print("F2 already patched")
else:
    s=s.replace(
"    bipartite_edge_dropout = float(model_cfg.get('bipartite_edge_dropout', 0.5))\n",
"    bipartite_edge_dropout = float(model_cfg.get('bipartite_edge_dropout', 0.5))\n"
"    bipartite_combine = str(model_cfg.get('bipartite_combine', 'last'))\n"
"    bipartite_agg = str(model_cfg.get('bipartite_agg', 'mean'))\n",1)
    s=s.replace(
"                bipartite_edge_dropout=bipartite_edge_dropout\n",
"                bipartite_edge_dropout=bipartite_edge_dropout,\n"
"                bipartite_combine=bipartite_combine,\n"
"                bipartite_agg=bipartite_agg\n",1)
    assert "bipartite_combine=bipartite_combine" in s, "F2: constructor anchor not found"
    open(F2,"w").write(s); print("patched F2")

# ---- F3: eval_dump_ranks.py ----
s=open(F3).read()
if "bipartite_combine" in s:
    print("F3 already patched")
else:
    s=s.replace(
'        _kw = dict(bipartite_layers=bip_layers,\n'
'                   bipartite_edge_dropout=float(mcfg.get("bipartite_edge_dropout", 0.5)))',
'        _kw = dict(bipartite_layers=bip_layers,\n'
'                   bipartite_edge_dropout=float(mcfg.get("bipartite_edge_dropout", 0.5)),\n'
'                   bipartite_combine=str(mcfg.get("bipartite_combine", "last")),\n'
'                   bipartite_agg=str(mcfg.get("bipartite_agg", "mean")))',1)
    assert 'bipartite_combine=str' in s, "F3: _kw anchor not found"
    open(F3,"w").write(s); print("patched F3")
print("ALL PATCHED")
