import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class TemporalTCN(nn.Module):
    def __init__(self, input_dim, hidden_dim, num_layers=2, dropout=0.3):
        super().__init__()
        layers = []
        in_channels = input_dim
        for _ in range(max(1, num_layers)):
            layers.extend([
                nn.Conv1d(in_channels, hidden_dim, kernel_size=3, padding=1),
                nn.ReLU(),
                nn.Dropout(dropout),
            ])
            in_channels = hidden_dim
        self.tcn = nn.Sequential(*layers)
        self.norm = nn.LayerNorm(hidden_dim)

    def forward(self, x):
        # x: [B, T, D]
        x = x.permute(0, 2, 1)      # [B, D, T]
        x = self.tcn(x)             # [B, H, T]
        x = x.permute(0, 2, 1)      # [B, T, H]
        x = self.norm(x)
        return x


class TemporalLSTM(nn.Module):
    def __init__(self, input_dim, hidden_dim, num_layers=2, dropout=0.3):
        super().__init__()
        self.lstm = nn.LSTM(
            input_dim,
            hidden_dim,
            num_layers=num_layers,
            dropout=dropout if num_layers > 1 else 0.0,
            batch_first=True,
        )
        self.norm = nn.LayerNorm(hidden_dim)

    def forward(self, x):
        # x: [B, T, D]
        out, _ = self.lstm(x)       # [B, T, H]
        out = self.norm(out)
        return out


class TemporalGRU(nn.Module):
    def __init__(self, input_dim, hidden_dim, num_layers=2, dropout=0.3):
        super().__init__()
        self.gru = nn.GRU(
            input_dim,
            hidden_dim,
            num_layers=num_layers,
            dropout=dropout if num_layers > 1 else 0.0,
            batch_first=True,
        )
        self.norm = nn.LayerNorm(hidden_dim)

    def forward(self, x):
        # x: [B, T, D]
        out, _ = self.gru(x)        # [B, T, H]
        out = self.norm(out)
        return out


class PositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len=512):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len).float().unsqueeze(1)
        div_term = torch.exp(
            torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model)
        )

        pe[:, 0::2] = torch.sin(position * div_term)
        if d_model % 2 == 1:
            pe[:, 1::2] = torch.cos(position * div_term[:-1])
        else:
            pe[:, 1::2] = torch.cos(position * div_term)

        pe = pe.unsqueeze(0)
        self.register_buffer("pe", pe)

    def forward(self, x):
        t = x.size(1)
        return x + self.pe[:, :t, :]


class TemporalTransformer(nn.Module):
    def __init__(self, dim, heads=4, dropout=0.3, num_layers=2):
        super().__init__()
        self.pos_encoder = PositionalEncoding(dim)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=dim,
            nhead=heads,
            dim_feedforward=dim * 4,
            dropout=dropout,
            batch_first=True,
            activation="gelu",
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.norm = nn.LayerNorm(dim)

    def forward(self, x):
        x = self.pos_encoder(x)
        x = self.encoder(x)
        x = self.norm(x)
        return x


class TemporalConvStem(nn.Module):
    def __init__(self, dim, kernel_size=3, dropout=0.1):
        super().__init__()
        padding = kernel_size // 2
        self.conv = nn.Conv1d(dim, dim, kernel_size=kernel_size, padding=padding)
        self.dropout = nn.Dropout(dropout)
        self.norm = nn.LayerNorm(dim)

    def forward(self, x):
        residual = x
        x = x.transpose(1, 2)
        x = self.conv(x)
        x = x.transpose(1, 2)
        x = F.relu(x)
        x = self.dropout(x)
        x = self.norm(x + residual)
        return x


# 统一接口加载不同时序模型，全部返回 [B, T, D]
def get_model(model_type, input_dim, hidden_dim, num_layers, dropout):
    if model_type == "transformer":
        if input_dim != hidden_dim:
            raise ValueError("Transformer expects input_dim == hidden_dim in current design.")
        return TemporalTransformer(dim=hidden_dim, heads=4, dropout=dropout, num_layers=num_layers)
    if model_type == "tcn":
        return TemporalTCN(input_dim=input_dim, hidden_dim=hidden_dim, num_layers=num_layers, dropout=dropout)
    if model_type == "lstm":
        return TemporalLSTM(input_dim=input_dim, hidden_dim=hidden_dim, num_layers=num_layers, dropout=dropout)
    if model_type == "gru":
        return TemporalGRU(input_dim=input_dim, hidden_dim=hidden_dim, num_layers=num_layers, dropout=dropout)
    raise ValueError(f"Unknown model type: {model_type}")


class DynamicGraphLearner(nn.Module):
    """
    基于样本窗口自适应学习图结构与超图关联矩阵
    输入:  X [B, T, N]
    输出:
        A [B, N, N]  动态邻接矩阵
        H [B, N, E]  超图关联矩阵
    """

    def __init__(self, num_nodes, node_emb_dim=16, num_hyperedges=16):
        super().__init__()
        self.num_nodes = num_nodes
        self.num_hyperedges = num_hyperedges
        self.node_emb_dim = node_emb_dim

        self.node_emb = nn.Parameter(torch.randn(num_nodes, node_emb_dim))
        nn.init.xavier_uniform_(self.node_emb)

        # 均值 + 标准差
        self.context_proj = nn.Linear(2, node_emb_dim)
        self.hyper_proj = nn.Linear(node_emb_dim, num_hyperedges)

    def forward(self, x, temperature=1.0):
        # x: [B, T, N]
        b, _, n = x.shape

        x_mean = x.mean(dim=1)
        x_std = x.std(dim=1, unbiased=False)
        x_stat = torch.stack([x_mean, x_std], dim=-1)  # [B, N, 2]

        dynamic_context = self.context_proj(x_stat)    # [B, N, D]
        static_emb = self.node_emb.unsqueeze(0).expand(b, -1, -1)
        z = static_emb + dynamic_context

        a_logits = torch.matmul(z, z.transpose(1, 2)) / max(temperature, 1e-6)
        a = torch.softmax(a_logits, dim=-1)

        eye = torch.eye(n, device=x.device).unsqueeze(0).expand(b, -1, -1)
        a = 0.9 * a + 0.1 * eye
        a = a / (a.sum(dim=-1, keepdim=True) + 1e-8)

        h = torch.sigmoid(self.hyper_proj(z))
        return a, h


class HypergraphConv(nn.Module):
    def __init__(self, in_dim, out_dim, dropout=0.1):
        super().__init__()
        self.theta = nn.Linear(in_dim, out_dim)
        self.dropout = nn.Dropout(dropout)
        self.norm = nn.LayerNorm(out_dim)

    def forward(self, x, h):
        d_v = torch.sum(h, dim=2)
        d_v_inv_sqrt = torch.clamp(d_v, min=1e-6).pow(-0.5)

        d_e = torch.sum(h, dim=1)
        d_e_inv = torch.clamp(d_e, min=1e-6).pow(-1.0)

        x_v = d_v_inv_sqrt.unsqueeze(-1) * x
        x_e = torch.bmm(h.transpose(1, 2), x_v)
        x_e = d_e_inv.unsqueeze(-1) * x_e

        h_v = d_v_inv_sqrt.unsqueeze(-1) * h
        out = torch.bmm(h_v, x_e)

        out = self.theta(out)
        out = F.relu(out)
        out = self.dropout(out)
        out = self.norm(out)
        return out


class SpatialGraphNetwork(nn.Module):
    def __init__(self, in_dim, out_dim, dropout=0.1):
        super().__init__()
        self.w = nn.Linear(in_dim, out_dim, bias=False)
        self.a = nn.Linear(2 * out_dim, 1, bias=False)
        self.leaky_relu = nn.LeakyReLU(0.2)
        self.dropout = nn.Dropout(dropout)
        self.norm = nn.LayerNorm(out_dim)

    def forward(self, x, adj):
        b, n, _ = x.shape
        h = self.w(x)

        h1 = h.unsqueeze(2).expand(-1, -1, n, -1)
        h2 = h.unsqueeze(1).expand(-1, n, -1, -1)

        e = self.a(torch.cat([h1, h2], dim=-1)).squeeze(-1)
        e = self.leaky_relu(e)

        attn_logits = e + torch.log(adj + 1e-8)
        attention = torch.softmax(attn_logits, dim=-1)
        attention = self.dropout(attention)

        out = torch.matmul(attention, h)
        out = F.relu(out)
        out = self.norm(out)
        return out


class LightGraphPropagation(nn.Module):
    """
    Lightweight adjacency-based graph propagation for residual graph comparisons.
    """

    def __init__(self, dim, dropout=0.1):
        super().__init__()
        self.proj = nn.Linear(dim, dim, bias=False)
        self.dropout = nn.Dropout(dropout)
        self.norm = nn.LayerNorm(dim)

    def forward(self, x, adj):
        out = torch.bmm(adj, x)
        out = self.proj(out)
        out = F.relu(out)
        out = self.dropout(out)
        out = self.norm(out)
        return out


class PredictionFusion(nn.Module):
    def __init__(self, dim, output_dim=1, dropout=0.1, pooling_mode="attention"):
        super().__init__()
        self.pooling_mode = pooling_mode
        self.attn = nn.Linear(dim, 1)
        self.head = nn.Sequential(
            nn.Linear(dim, dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(dim, output_dim),
        )

    def pool_temporal(self, x):
        if self.pooling_mode == "attention":
            w = torch.softmax(self.attn(x), dim=1)
            fused = torch.sum(w * x, dim=1)
            return fused, w

        if self.pooling_mode == "last":
            fused = x[:, -1, :]
            w = None
            return fused, w

        if self.pooling_mode == "max":
            fused = torch.max(x, dim=1).values
            w = None
            return fused, w

        raise ValueError(f"Unknown pooling mode: {self.pooling_mode}")

    def forward(self, x):
        # x: [B, T, D]
        fused, w = self.pool_temporal(x)
        pred = self.head(fused)
        return pred, w


class TargetAdapterHead(nn.Module):
    """
    Lightweight target-specific adapter and regression head.
    """

    def __init__(self, dim, dropout=0.1):
        super().__init__()
        self.adapter = nn.Sequential(
            nn.Linear(dim, dim),
            nn.ReLU(),
            nn.Dropout(dropout),
        )
        self.head = nn.Linear(dim, 1)

    def forward(self, x):
        z = self.adapter(x)
        y = self.head(z)
        return y


class FeatureAttention(nn.Module):
    """
    Learn feature importance at each time step for raw multivariate inputs.
    """

    def __init__(self, input_dim, hidden_dim=32, mode="softmax", gate_init=0.1):
        super().__init__()
        self.mode = mode
        self.score = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, input_dim),
        )
        self.gate_scale = nn.Parameter(torch.tensor(float(gate_init), dtype=torch.float32))

    def forward(self, x):
        # x: [B, T, N]
        scores = self.score(x)

        if self.mode == "softmax":
            attn = torch.softmax(scores, dim=-1)
            x_out = x * attn
        elif self.mode == "residual":
            gate = torch.sigmoid(scores)
            x_out = x + self.gate_scale * gate * x
            attn = gate
        else:
            raise ValueError(f"Unknown feature attention mode: {self.mode}")

        return x_out, attn


class TargetSpecificFeatureAttention(nn.Module):
    """
    Learn target-specific feature importance for multi-output prediction.
    Return one attended sequence for each target:
        x_out: [B, O, T, N]
        attn:  [B, O, T, N]
    """

    def __init__(self, input_dim, num_targets, hidden_dim=32, gate_init=0.1):
        super().__init__()
        self.num_targets = num_targets
        self.score = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, input_dim * num_targets),
        )
        self.gate_scale = nn.Parameter(torch.tensor(float(gate_init), dtype=torch.float32))

    def forward(self, x):
        # x: [B, T, N]
        b, t, n = x.shape

        scores = self.score(x).view(b, t, self.num_targets, n)
        scores = scores.permute(0, 2, 1, 3).contiguous()   # [B, O, T, N]

        gate = torch.sigmoid(scores)
        x_expand = x.unsqueeze(1).expand(-1, self.num_targets, -1, -1)
        x_out = x_expand + self.gate_scale * gate * x_expand
        return x_out, gate


class LagAwareFeatureAttention(nn.Module):
    """
    Shared feature attention with lightweight per-feature temporal encoding.
    """

    def __init__(self, input_dim, hidden_dim=32, kernel_size=3):
        super().__init__()
        self.kernel_size = kernel_size
        self.temporal_conv = nn.Conv1d(
            in_channels=input_dim,
            out_channels=input_dim,
            kernel_size=kernel_size,
            padding=kernel_size - 1,
            groups=input_dim,
            bias=False,
        )
        self.score = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, input_dim),
        )

    def forward(self, x):
        # x: [B, T, N]
        x_time = x.transpose(1, 2)                          # [B, N, T]
        lag_feat = self.temporal_conv(x_time)[..., : x.size(1)]
        lag_feat = lag_feat.transpose(1, 2)                 # [B, T, N]
        attn = torch.softmax(self.score(lag_feat), dim=-1)
        x_out = x * attn
        return x_out, attn


class PureTemporalModel(nn.Module):
    """
    Raw multivariate sequence -> temporal backbone -> prediction
    Supports true target-specific branches when feature_attention_mode == "target_specific".
    """

    def __init__(
        self,
        input_dim,
        hidden_dim=64,
        output_dim=1,
        model_type="lstm",
        num_layers=2,
        dropout=0.1,
        use_feature_attention=False,
        feature_attention_mode="softmax",
        feature_gate_init=0.1,
        num_targets=1,
        lag_kernel_size=3,
        target_head_mode="shared",
        temporal_pooling_mode="attention",
        use_conv_stem=False,
        conv_stem_kernel_size=3,
    ):
        super().__init__()
        self.use_feature_attention = use_feature_attention
        self.feature_attention_mode = feature_attention_mode
        self.num_targets = num_targets
        self.output_dim = output_dim
        self.target_head_mode = target_head_mode
        self.use_conv_stem = use_conv_stem
        if use_feature_attention:
            if feature_attention_mode == "target_specific":
                self.feature_attention = TargetSpecificFeatureAttention(
                    input_dim=input_dim,
                    num_targets=num_targets,
                    hidden_dim=max(16, hidden_dim // 2),
                    gate_init=feature_gate_init,
                )
            elif feature_attention_mode == "lag_aware":
                self.feature_attention = LagAwareFeatureAttention(
                    input_dim=input_dim,
                    hidden_dim=max(16, hidden_dim // 2),
                    kernel_size=lag_kernel_size,
                )
            else:
                self.feature_attention = FeatureAttention(
                    input_dim=input_dim,
                    hidden_dim=max(16, hidden_dim // 2),
                    mode=feature_attention_mode,
                    gate_init=feature_gate_init,
                )
        else:
            self.feature_attention = None
        self.input_proj = nn.Linear(input_dim, hidden_dim)
        self.temporal_model = get_model(
            model_type=model_type,
            input_dim=hidden_dim,
            hidden_dim=hidden_dim,
            num_layers=num_layers,
            dropout=dropout,
        )
        self.conv_stem = (
            TemporalConvStem(hidden_dim, kernel_size=conv_stem_kernel_size, dropout=dropout)
            if use_conv_stem
            else None
        )
        self.prediction = PredictionFusion(
            hidden_dim,
            output_dim=output_dim,
            dropout=dropout,
            pooling_mode=temporal_pooling_mode,
        )
        self.target_heads = nn.ModuleList(
            [
                PredictionFusion(
                    hidden_dim,
                    output_dim=1,
                    dropout=dropout,
                    pooling_mode=temporal_pooling_mode,
                )
                for _ in range(num_targets)
            ]
        )
        self.target_adapter_heads = nn.ModuleList(
            [TargetAdapterHead(hidden_dim, dropout=dropout) for _ in range(num_targets)]
        )
        self.last_aux_losses = {}

    def forward(self, x, temperature=1.0, causal_prior=None, return_aux=False):
        del temperature, causal_prior
        self.last_aux_losses = {}

        feature_attn = None
        if (
            self.feature_attention is not None
            and self.feature_attention_mode == "target_specific"
            and self.num_targets > 1
        ):
            x_multi, feature_attn = self.feature_attention(x)           # [B, O, T, N]
            b, o, t, n = x_multi.shape

            x_multi = x_multi.view(b * o, t, n)
            x_proj = self.input_proj(x_multi)
            if self.conv_stem is not None:
                x_proj = self.conv_stem(x_proj)
            temporal_out = self.temporal_model(x_proj)
            temporal_out = temporal_out.view(b, o, t, -1)              # [B, O, T, H]

            pred_list = []
            time_attn_list = []
            for target_idx in range(o):
                pred_i, time_attn_i = self.target_heads[target_idx](temporal_out[:, target_idx, :, :])
                pred_list.append(pred_i)
                time_attn_list.append(time_attn_i)

            pred = torch.cat(pred_list, dim=-1)                        # [B, O]
            time_attn = torch.stack(time_attn_list, dim=1)             # [B, O, T, 1]

            if return_aux:
                return {
                    "pred": pred,
                    "adj": None,
                    "hyper": None,
                    "time_attn": time_attn,
                    "node_attn": feature_attn,
                    "temporal_out": temporal_out,
                }

            return pred, None

        if self.feature_attention is not None:
            x, feature_attn = self.feature_attention(x)

        x_proj = self.input_proj(x)               # [B, T, H]
        if self.conv_stem is not None:
            x_proj = self.conv_stem(x_proj)
        temporal_out = self.temporal_model(x_proj)

        if self.target_head_mode == "target_adapter" and self.num_targets > 1:
            shared_fused, time_attn = self.prediction.pool_temporal(temporal_out)
            pred = torch.cat(
                [head(shared_fused) for head in self.target_adapter_heads],
                dim=-1,
            )                                                                      # [B, O]
        else:
            pred, time_attn = self.prediction(temporal_out)

        if return_aux:
            return {
                "pred": pred,
                "adj": None,
                "hyper": None,
                "time_attn": time_attn,
                "node_attn": feature_attn,
                "temporal_out": temporal_out,
            }

        return pred, None

    def get_aux_losses(self):
        return self.last_aux_losses


class SAMGCN(nn.Module):
    """
    Dynamic Graph -> Hypergraph -> Spatial GNN -> Temporal Model -> Prediction
    """

    def __init__(
        self,
        num_nodes,
        seq_len,
        hidden_dim=64,
        num_hyperedges=16,
        dropout=0.1,
        output_dim=1,
        use_dynamic_graph=True,
        use_hypergraph=True,
        use_spatial=True,
        model_type="transformer",
        num_layers=2,
        causal_blend_alpha=0.3,
        use_feature_attention=False,
        graph_integration_mode="heavy",
        graph_fusion_init_alpha=0.1,
        graph_source="learned",
        fixed_graph_matrix=None,
        feature_attention_mode="softmax",
        feature_gate_init=0.1,
        num_targets=1,
        lag_kernel_size=3,
        temporal_pooling_mode="attention",
    ):
        super().__init__()

        self.num_nodes = num_nodes
        self.seq_len = seq_len
        self.hidden_dim = hidden_dim
        self.num_hyperedges = num_hyperedges

        self.use_dynamic_graph = use_dynamic_graph
        self.use_hypergraph = use_hypergraph
        self.use_spatial = use_spatial
        self.model_type = model_type
        self.num_layers = num_layers
        self.causal_blend_alpha = causal_blend_alpha
        self.use_feature_attention = use_feature_attention
        self.graph_integration_mode = graph_integration_mode
        self.graph_source = graph_source
        self.last_aux_losses = {}

        if use_feature_attention:
            if feature_attention_mode == "target_specific":
                raise NotImplementedError(
                    "feature_attention_mode='target_specific' is currently supported only for PureTemporalModel."
                )
            elif feature_attention_mode == "lag_aware":
                self.feature_attention = LagAwareFeatureAttention(
                    input_dim=num_nodes,
                    hidden_dim=max(16, hidden_dim // 2),
                    kernel_size=lag_kernel_size,
                )
            else:
                self.feature_attention = FeatureAttention(
                    input_dim=num_nodes,
                    hidden_dim=max(16, hidden_dim // 2),
                    mode=feature_attention_mode,
                    gate_init=feature_gate_init,
                )
        else:
            self.feature_attention = None
        self.temporal_input_proj = nn.Linear(num_nodes, hidden_dim)
        self.feature_proj = nn.Linear(1, hidden_dim)
        self.node_attn_pool = nn.Linear(hidden_dim, 1)

        self.dynamic_graph = DynamicGraphLearner(
            num_nodes=num_nodes,
            node_emb_dim=16,
            num_hyperedges=num_hyperedges,
        )
        self.hypergraph = HypergraphConv(hidden_dim, hidden_dim, dropout=dropout)
        self.spatial_gnn = SpatialGraphNetwork(hidden_dim, hidden_dim, dropout=dropout)
        self.light_graph = LightGraphPropagation(hidden_dim, dropout=dropout)

        self.temporal_model = get_model(
            model_type=model_type,
            input_dim=hidden_dim,
            hidden_dim=hidden_dim,
            num_layers=num_layers,
            dropout=dropout,
        )
        self.prediction = PredictionFusion(hidden_dim, output_dim=output_dim, dropout=dropout)
        self.prediction = PredictionFusion(
            hidden_dim,
            output_dim=output_dim,
            dropout=dropout,
            pooling_mode=temporal_pooling_mode,
        )
        self.graph_fusion_alpha = nn.Parameter(torch.tensor(float(graph_fusion_init_alpha), dtype=torch.float32))
        self.late_fusion_proj = nn.Linear(hidden_dim * 2, hidden_dim)
        self.late_prediction = PredictionFusion(
            hidden_dim * 2,
            output_dim=output_dim,
            dropout=dropout,
            pooling_mode=temporal_pooling_mode,
        )
        if fixed_graph_matrix is not None:
            self.register_buffer("fixed_graph_matrix", fixed_graph_matrix.float())
        else:
            self.fixed_graph_matrix = None

    def _apply_graph_blocks(self, xt, adj, hyper):
        used_graph_module = False
        if self.use_hypergraph:
            xt = self.hypergraph(xt, hyper)
            used_graph_module = True
        if self.use_spatial:
            xt = self.spatial_gnn(xt, adj)
            used_graph_module = True
        if not used_graph_module:
            xt = self.light_graph(xt, adj)
        return xt

    def _encode_graph_sequence(self, x, adj, hyper):
        b, t, _ = x.shape
        x_emb = self.feature_proj(x.unsqueeze(-1))

        graph_features = []
        node_attn_list = []
        for i in range(t):
            xt = x_emb[:, i, :, :]
            xt = self._apply_graph_blocks(xt, adj, hyper)

            node_w = torch.softmax(self.node_attn_pool(xt), dim=1)
            xt_pool = torch.sum(node_w * xt, dim=1)

            graph_features.append(xt_pool)
            node_attn_list.append(node_w)

        graph_seq = torch.stack(graph_features, dim=1)
        node_attn = torch.stack(node_attn_list, dim=1)
        return graph_seq, node_attn

    def _encode_temporal_sequence(self, x):
        temporal_input = self.temporal_input_proj(x)
        temporal_out = self.temporal_model(temporal_input)
        return temporal_out

    def _build_default_graph(self, x):
        b, _, n = x.shape
        adj = torch.ones(b, n, n, device=x.device) / n
        hyper = torch.ones(b, n, self.num_hyperedges, device=x.device)
        hyper = hyper / (hyper.sum(dim=1, keepdim=True) + 1e-8)
        return adj, hyper

    def _build_graph_from_source(self, x, temperature):
        if self.graph_source == "learned":
            return self.dynamic_graph(x, temperature=temperature)
        if self.fixed_graph_matrix is None:
            raise ValueError(f"graph_source='{self.graph_source}' requires fixed_graph_matrix")

        b = x.size(0)
        adj = self.fixed_graph_matrix.unsqueeze(0).expand(b, -1, -1)
        hyper = torch.ones(b, self.num_nodes, self.num_hyperedges, device=x.device)
        hyper = hyper / (hyper.sum(dim=1, keepdim=True) + 1e-8)
        return adj, hyper

    def forward(self, x, temperature=1.0, causal_prior=None, return_aux=False):
        # x: [B, T, N]
        b, t, n = x.shape
        feature_attn = None
        self.last_aux_losses = {}

        if self.feature_attention is not None:
            x, feature_attn = self.feature_attention(x)

        if self.use_dynamic_graph:
            adj, hyper = self._build_graph_from_source(x, temperature=temperature)
        else:
            adj, hyper = self._build_default_graph(x)

        if causal_prior is not None and self.causal_blend_alpha > 0:
            if causal_prior.dim() == 2:
                causal_prior = causal_prior.unsqueeze(0).expand(b, -1, -1)
            adj = (1.0 - self.causal_blend_alpha) * adj + self.causal_blend_alpha * causal_prior
            adj = adj / (adj.sum(dim=-1, keepdim=True) + 1e-8)

        node_attn = None
        graph_seq = None

        if self.graph_integration_mode == "heavy":
            graph_seq, node_attn = self._encode_graph_sequence(x, adj, hyper)
            temporal_out = self.temporal_model(graph_seq)
            pred, time_attn = self.prediction(temporal_out)
        else:
            temporal_out = self._encode_temporal_sequence(x)
            graph_seq, node_attn = self._encode_graph_sequence(x, adj, hyper)

            if self.graph_integration_mode == "residual":
                fused_seq = temporal_out + self.graph_fusion_alpha * graph_seq
                pred, time_attn = self.prediction(fused_seq)
            elif self.graph_integration_mode == "late_fusion":
                fused_seq = torch.cat([temporal_out, graph_seq], dim=-1)
                pred, time_attn = self.late_prediction(fused_seq)
            elif self.graph_integration_mode == "regularizer":
                pred, time_attn = self.prediction(temporal_out)
                self.last_aux_losses["graph_reg_loss"] = F.mse_loss(temporal_out, graph_seq)
            else:
                raise ValueError(f"Unknown graph integration mode: {self.graph_integration_mode}")

        if return_aux:
            return {
                "pred": pred,
                "adj": adj,
                "hyper": hyper,
                "time_attn": time_attn,
                "node_attn": node_attn,
                "feature_attn": feature_attn,
                "temporal_out": temporal_out,
                "graph_seq": graph_seq,
            }

        return pred, adj

    def get_aux_losses(self):
        return self.last_aux_losses
