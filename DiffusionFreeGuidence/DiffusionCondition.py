import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import math

class RectifiedFlowTrainer(nn.Module):
    def __init__(self, model, t_eps=1e-5, loss_type='mse', label_drop_prob=0.1):
        """
        基于 Flow Matching 的训练器
        """
        super().__init__()
        self.model = model
        self.t_eps = t_eps
        self.loss_type = loss_type
        self.label_drop_prob = label_drop_prob
        
        # Logit-Normal 采样的时间分布参数 (参考 EDM / Flow Matching 论文)
        self.P_mean = -0.8
        self.P_std = 0.8

    def forward(self, x_0, labels):
        """
        x_0:
            真实数据，形状一般为 (B, C, L)

        labels:
            条件变量，可以是：
            (B, Cond_Dim)
            或
            (B, L, Cond_Dim)
        """
        batch_size = x_0.shape[0]
        device = x_0.device

        # 1. 采样时间步 t，范围为 (0, 1)
        rnd_normal = torch.randn([batch_size], device=device)
        t = (rnd_normal * self.P_std + self.P_mean).exp()
        t = t / (1 + t)

        t_b = t.view(batch_size, 1, 1)

        # 2. 生成初始噪声
        x_1 = torch.randn_like(x_0)

        # 3. 构造 Rectified Flow 插值轨迹
        z_t = t_b * x_0 + (1.0 - t_b) * x_1

        # 4. 目标速度场
        target_v = x_0 - x_1

        # 5. 条件 dropout，兼容二维条件和三维时序条件
        if self.label_drop_prob > 0 and self.training:
            if labels.ndim == 3:
                # labels: (B, L, Cond_Dim)
                drop_mask = (
                    torch.rand(batch_size, device=device) < self.label_drop_prob
                ).view(batch_size, 1, 1)
            elif labels.ndim == 2:
                # labels: (B, Cond_Dim)
                drop_mask = (
                    torch.rand(batch_size, device=device) < self.label_drop_prob
                ).view(batch_size, 1)
            else:
                raise ValueError(f"Unsupported labels shape: {labels.shape}")

            labels_in = torch.where(
                drop_mask,
                torch.zeros_like(labels),
                labels
            )
        else:
            labels_in = labels

        # 6. 模型预测速度场
        pred_v = self.model(z_t, t, labels_in)

        if pred_v is None:
            raise RuntimeError(
                "模型 forward 返回了 None，请检查 Pure_DiT.forward() 最后是否写了 return x。"
            )

        if pred_v.shape != target_v.shape:
            raise RuntimeError(
                f"预测输出和目标速度场形状不一致: pred_v={pred_v.shape}, target_v={target_v.shape}"
            )

        # 7. 损失计算
        if self.loss_type == 'mse':
            loss = F.mse_loss(pred_v, target_v, reduction='mean')
        elif self.loss_type == 'l1':
            loss = F.l1_loss(pred_v, target_v, reduction='mean')
        else:
            raise NotImplementedError(f"Loss type {self.loss_type} not implemented")

        # 关键：一定要返回 loss
        return loss

class RectifiedFlowSampler(nn.Module):
    def __init__(self, model, t_eps=1e-5):
        super().__init__()
        self.model = model
        self.t_eps = t_eps

    def get_velocity(self, z, t, labels, cfg_scale):
        """
        计算经过 Classifier-Free Guidance 调整后的速度场
        """
        batch_size = z.shape[0]
        
        # ==================== 【修改开始】 ====================
        # 严格处理 t 的维度，确保它是 (Batch_Size,) 的形状
        if isinstance(t, (int, float)):
            # 如果是 Python 数值，填充为 Tensor
            t_tensor = torch.full((batch_size,), t, device=z.device, dtype=torch.float32)
        elif isinstance(t, torch.Tensor):
            if t.ndim == 0:
                # 如果是标量 Tensor (例如 tensor(0.5))，扩展为 (B,)
                t_tensor = t.unsqueeze(0).expand(batch_size)
            elif t.ndim == 1 and t.shape[0] == 1:
                # 如果是 (1,) Tensor，扩展为 (B,)
                t_tensor = t.expand(batch_size)
            else:
                # 已经是 (B,) Tensor
                t_tensor = t
        else:
            raise ValueError(f"Unsupported type for time t: {type(t)}")
        # ==================== 【修改结束】 ====================

        # 1. 有条件预测
        v_cond = self.model(z, t_tensor, labels)

        # 2. 如果启用 CFG，进行无条件预测并组合
        if cfg_scale > 0: 
            # 构造全 0 的无条件输入
            zeros_label = torch.zeros_like(labels)
            v_uncond = self.model(z, t_tensor, zeros_label)
            
            # CFG 公式: v = v_uncond + scale * (v_cond - v_uncond)
            # 这里的公式变化：scale 对应 (1 + w)
            # 如果 cfg_scale 是 w (例如 0.2)，则公式通常是 v_uncond + (1+w)*(v_cond - v_uncond) 
            # 或者 v_cond + w*(v_cond - v_uncond)
            # 这里沿用 Rectified Flow 常见的写法：
            v_final = v_uncond + (1 + cfg_scale) * (v_cond - v_uncond)
        else:
            v_final = v_cond

        return v_final

    @torch.no_grad()
    def forward(self, noise, labels, steps=50, cfg_scale=0.0, method='euler'):
        """
        采样函数 (ODE Solver)
        x_T: 初始噪声 (Batch, Seq, Dim)
        labels: 条件
        steps: 采样步数 (20-50 通常足够)
        cfg_scale: 引导强度 (相当于 w)
        method: 'euler' (快) 或 'heun' (更准)
        """
        b = noise.shape[0]
        device = noise.device
        
        # 初始化 z 为噪声 (对应 t=0)
        z = noise.clone()

        # 生成时间步序列: 0 -> 1
        time_steps = torch.linspace(0, 1, steps + 1, device=device)

        for i in range(steps):
            t_curr = time_steps[i]
            t_next = time_steps[i+1]
            dt = t_next - t_curr

            # 扩展维度以便广播计算
            dt_b = dt.view(1, 1, 1)

            if method == 'euler':
                # Euler 方法: z_{t+1} = z_t + v(z_t) * dt
                v = self.get_velocity(z, t_curr, labels, cfg_scale)
                z = z + v * dt_b
            
            elif method == 'heun':
                # Heun 方法 (改进的 Euler): 
                # 1. 预估下一步
                v1 = self.get_velocity(z, t_curr, labels, cfg_scale)
                z_guess = z + v1 * dt_b
                
                # 2. 在预估点计算速度
                v2 = self.get_velocity(z_guess, t_next, labels, cfg_scale)
                
                # 3. 取平均速度更新
                z = z + 0.5 * (v1 + v2) * dt_b

        # 最终结果 (t=1 的状态)
        return z

    # 兼容旧代码的接口
    def sample_backward(self, img_or_shape, device, label, **kwargs):
        # 简单的包装器以适应旧的调用方式
        if isinstance(img_or_shape, torch.Tensor):
            noise = img_or_shape
        else:
            noise = torch.randn(img_or_shape).to(device)
            
        return self.forward(noise, label, steps=50, cfg_scale=self.model.w if hasattr(self.model, 'w') else 1.0)