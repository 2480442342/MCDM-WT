import torch
import torch.nn as nn
import torch.nn.functional as F
import math

# ==============================================================================
# 1. 基础组件 (AdaLN & Embeddings) - 保持不变
# ==============================================================================

def modulate(x, shift, scale):
    """
    AdaLN 核心操作: 对归一化后的特征进行平移(shift)和缩放(scale)
    x: (B, L, D)
    shift, scale: (B, D) -> (B, 1, D)
    """
    return x * (1 + scale.unsqueeze(1)) + shift.unsqueeze(1)

class TimestepEmbedder(nn.Module):
    """将标量时间步 t 映射为向量嵌入"""
    def __init__(self, hidden_size, frequency_embedding_size=256):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(frequency_embedding_size, hidden_size),
            nn.SiLU(),
            nn.Linear(hidden_size, hidden_size),
        )
        self.frequency_embedding_size = frequency_embedding_size

    @staticmethod
    def timestep_embedding(t, dim, max_period=10000):
        half = dim // 2
        freqs = torch.exp(
            -math.log(max_period) * torch.arange(start=0, end=half, dtype=torch.float32) / half
        ).to(device=t.device)
        args = t[:, None].float() * freqs[None]
        embedding = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
        if dim % 2:
            embedding = torch.cat([embedding, torch.zeros_like(embedding[:, :1])], dim=-1)
        return embedding

    def forward(self, t):
        t_freq = self.timestep_embedding(t, self.frequency_embedding_size)
        return self.mlp(t_freq)
    
class TemporalConditionEncoder(nn.Module):
    """
    时序条件编码器：
    输入完整工况轨迹 labels: (B, L, Cond_Dim)
    输出:
        global_cond: (B, D)      用于 AdaLN 全局条件调制
        token_cond:  (B, L, D)   用于逐时间步条件注入
    """
    def __init__(
        self,
        cond_dim,
        hidden_size,
        max_len=512,
        num_layers=1,
        num_heads=4,
        dropout=0.1
    ):
        super().__init__()

        self.cond_dim = cond_dim
        self.hidden_size = hidden_size
        self.max_len = max_len

        self.input_proj = nn.Linear(cond_dim, hidden_size)

        # 条件序列位置编码
        self.pos_embed = nn.Parameter(torch.zeros(1, max_len, hidden_size))

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=hidden_size,
            nhead=num_heads,
            dim_feedforward=hidden_size * 4,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True
        )

        self.encoder = nn.TransformerEncoder(
            encoder_layer,
            num_layers=num_layers
        )

        # 注意力池化，把整段条件轨迹压缩成一个全局条件向量
        self.attn_pool = nn.Sequential(
            nn.LayerNorm(hidden_size),
            nn.Linear(hidden_size, 1)
        )

    def forward(self, labels, target_len=None):
        """
        labels:
            (B, L, Cond_Dim) 推荐
            (B, Cond_Dim)    兼容旧代码
        target_len:
            需要对齐的传感器序列长度
        """
        if labels.ndim == 2:
            labels = labels.unsqueeze(1)

        B, L, C = labels.shape

        x = self.input_proj(labels)

        # 位置编码长度适配
        if L <= self.max_len:
            x = x + self.pos_embed[:, :L, :]
        else:
            pos = self.pos_embed.transpose(1, 2)
            pos = F.interpolate(pos, size=L, mode="linear", align_corners=False)
            pos = pos.transpose(1, 2)
            x = x + pos

        token_cond = self.encoder(x)  # (B, L, D)

        # 注意力池化得到全局条件
        weight = torch.softmax(self.attn_pool(token_cond), dim=1)
        global_cond = (token_cond * weight).sum(dim=1)  # (B, D)

        # 如果条件长度和数据长度不一致，则插值对齐
        if target_len is not None and token_cond.shape[1] != target_len:
            token_cond = token_cond.transpose(1, 2)
            token_cond = F.interpolate(
                token_cond,
                size=target_len,
                mode="linear",
                align_corners=False
            )
            token_cond = token_cond.transpose(1, 2)

        return global_cond, token_cond

# ==============================================================================
# 2. 核心模块 (DiT Block) - 保持不变
# ==============================================================================

class DiTBlock(nn.Module):
    """基于 Transformer 的核心块，使用 AdaLN 注入条件信息。"""
    def __init__(self, hidden_size, num_heads, cond_dim, mlp_ratio=4.0):
        super().__init__()
        self.norm1 = nn.LayerNorm(hidden_size, elementwise_affine=False, eps=1e-6)
        
        # 自动调整 num_heads，防止 hidden_size 过小时报错
        if hidden_size % num_heads != 0:
            num_heads = 4 
            
        self.attn = nn.MultiheadAttention(hidden_size, num_heads, batch_first=True)
        self.norm2 = nn.LayerNorm(hidden_size, elementwise_affine=False, eps=1e-6)
        
        mlp_hidden_dim = int(hidden_size * mlp_ratio)
        self.mlp = nn.Sequential(
            nn.Linear(hidden_size, mlp_hidden_dim),
            nn.GELU(),
            nn.Linear(mlp_hidden_dim, hidden_size)
        )

        self.adaLN_modulation = nn.Sequential(
            nn.SiLU(),
            nn.Linear(cond_dim, 6 * hidden_size, bias=True)
        )
        nn.init.constant_(self.adaLN_modulation[-1].weight, 0)
        nn.init.constant_(self.adaLN_modulation[-1].bias, 0)

    def forward(self, x, c):
        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = \
            self.adaLN_modulation(c).chunk(6, dim=-1)

        # 1. Attention Block
        x_norm = modulate(self.norm1(x), shift_msa, scale_msa)
        attn_out, _ = self.attn(x_norm, x_norm, x_norm)
        x = x + gate_msa.unsqueeze(1) * attn_out

        # 2. MLP Block
        x_norm = modulate(self.norm2(x), shift_mlp, scale_mlp)
        x = x + gate_mlp.unsqueeze(1) * self.mlp(x_norm)
        return x

class FinalLayer(nn.Module):
    """DiT 风格的最终输出层"""
    def __init__(self, hidden_size, out_channels, cond_dim):
        super().__init__()
        self.norm_final = nn.LayerNorm(hidden_size, elementwise_affine=False, eps=1e-6)
        self.linear = nn.Linear(hidden_size, out_channels)
        self.adaLN_modulation = nn.Sequential(
            nn.SiLU(),
            nn.Linear(cond_dim, 2 * hidden_size, bias=True)
        )
        nn.init.constant_(self.adaLN_modulation[-1].weight, 0)
        nn.init.constant_(self.adaLN_modulation[-1].bias, 0)

    def forward(self, x, c):
        shift, scale = self.adaLN_modulation(c).chunk(2, dim=1)
        x = modulate(self.norm_final(x), shift, scale)
        x = self.linear(x)
        return x

# ==============================================================================
# 3. 主网络架构 (纯多层直筒 DiT) - 全新重构
# ==============================================================================

class Pure_DiT(nn.Module): # 你也可以把它改回 U_DiT 名字以保持调用代码完全不修改
    def __init__(
        self,
        dim=64,                # 基础特征维度 (直筒结构建议比U型适当调大)
        depth=6,               # Transformer 块的数量 (层数)
        num_heads=4,           # 注意力头数
        channels=1,            # 输入/输出通道数
        cond_drop_prob=0.1,    # CFG 丢弃概率
        num_classes=4,         # 条件/类别数量
        **kwargs               # 接收废弃的参数(如dim_mults)防止外部调用报错
    ):
        super().__init__()
        self.cond_drop_prob = cond_drop_prob
        
        input_channels = channels 
        condition_dim = num_classes 
        
        # 1. 嵌入层 (与原版完全一致)
        self.x_embedder = nn.Linear(input_channels, dim)
        self.t_embedder = TimestepEmbedder(dim)

        # 新增：传感器序列位置编码
        self.x_pos_embed = nn.Parameter(torch.zeros(1, 512, dim))

        # 新增：完整工况轨迹编码器
        self.y_embedder = TemporalConditionEncoder(
            cond_dim=condition_dim,
            hidden_size=dim,
            max_len=512,
            num_layers=1,
            num_heads=num_heads,
            dropout=0.1
        )

        # 新增：把扩散时间条件和工况条件融合
        self.cond_fusion = nn.Sequential(
            nn.Linear(dim * 2, dim),
            nn.SiLU(),
            nn.Linear(dim, dim)
        )

        # 新增：逐时间步条件注入
        self.token_cond_proj = nn.Sequential(
            nn.LayerNorm(dim),
            nn.Linear(dim, dim)
        )
        
        # 2. 构建纯 Transformer 直筒序列
        # 取代了原本的 downs, mid_blocks 和 ups
        self.blocks = nn.ModuleList([
            DiTBlock(hidden_size=dim, num_heads=num_heads, cond_dim=dim)
            for _ in range(depth)
        ])
            
        # 3. 输出层
        self.final_layer = FinalLayer(dim, input_channels, cond_dim=dim)
        
    def forward(self, x, t, classes, cond_drop_prob=None):
        """
        x:
            (B, C, L) 或 (B, L, C)
        t:
            (B,)
        classes:
            (B, L, Cond_Dim) 推荐输入完整工况轨迹
            (B, Cond_Dim)    兼容旧输入
        """
        cond_drop_prob = cond_drop_prob if cond_drop_prob is not None else self.cond_drop_prob
        batch_size = x.shape[0]

        in_channels = self.x_embedder.in_features

        # 统一成 (B, L, C)
        if x.ndim == 3 and x.shape[1] == in_channels:
            x = x.transpose(1, 2)

        seq_len = x.shape[1]

        # 特征嵌入
        x = self.x_embedder(x)  # (B, L, D)

        # 给传感器序列加位置编码
        if seq_len <= self.x_pos_embed.shape[1]:
            x = x + self.x_pos_embed[:, :seq_len, :]
        else:
            pos = self.x_pos_embed.transpose(1, 2)
            pos = F.interpolate(pos, size=seq_len, mode="linear", align_corners=False)
            pos = pos.transpose(1, 2)
            x = x + pos

        # 模型内部不再做条件 dropout，避免和 RectifiedFlowTrainer 重复
        # 条件 dropout 统一放在 RectifiedFlowTrainer 中完成

        # 时间步嵌入
        t_emb = self.t_embedder(t)  # (B, D)

        # 使用完整工况轨迹编码，而不是 classes[:, -1, :]
        y_global, y_tokens = self.y_embedder(classes, target_len=seq_len)

        # 全局条件：用于 AdaLN
        c = self.cond_fusion(torch.cat([t_emb, y_global], dim=-1))

        # 局部条件：逐时间步注入
        x = x + self.token_cond_proj(y_tokens)

        # 直筒 Transformer
        for block in self.blocks:
            x = block(x, c)

        # 输出层
        x = self.final_layer(x, c)

        # 转回 (B, C, L)
        x = x.transpose(1, 2)

        return x