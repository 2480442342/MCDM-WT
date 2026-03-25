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
        self.y_embedder = nn.Linear(condition_dim, dim)
        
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
        x: (Batch, Channels, Length) 或 (Batch, Length, Channels)
        t: (Batch,)
        classes: (Batch, Cond_Dim) 或 (Batch, Seq, Cond_Dim)
        """
        cond_drop_prob = cond_drop_prob if cond_drop_prob is not None else self.cond_drop_prob
        batch_size = x.shape[0]
        
        # ================= 维度与数据预处理 =================
        in_channels = self.x_embedder.in_features
        
        if x.ndim == 3 and x.shape[1] == in_channels: 
             # (B, C, L) -> (B, L, C)
             x = x.transpose(1, 2)
             
        if classes.ndim == 3:
            classes = classes[:, -1, :] 
        
        # ================= 嵌入与条件生成 =================
        x = self.x_embedder(x) # (B, L, Dim)
        
        if cond_drop_prob > 0 and self.training:
            mask = torch.rand(batch_size, device=x.device) < cond_drop_prob
            classes = torch.where(mask.unsqueeze(1), torch.zeros_like(classes), classes)
            
        t_emb = self.t_embedder(t)      # (B, Dim)
        y_emb = self.y_embedder(classes)# (B, Dim)
        
        c = t_emb + y_emb             # (B, Dim)

        # ================= 核心 Transformer 层 =================
        # 不再有 skip connections 和插值，纯直筒前向传播
        for block in self.blocks:
            x = block(x, c)

        # ================= Output =================
        # 最终 AdaLN + Projection
        x = self.final_layer(x, c)
        
        # 转回 (B, C, L) 以匹配 PyTorch Conv 习惯和 Loss 计算要求
        x = x.transpose(1, 2)
        
        return x