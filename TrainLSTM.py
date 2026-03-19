import torch
import torch.optim as optim
from tqdm import tqdm
from torch.utils.data import DataLoader, TensorDataset
import numpy as np
import wandb

from models.LSTM import LSTM, Config
import data.CMAPSSDataset as CMAPSSDataset

def train_lstm(args):
    """LSTM模型训练函数
    
    Args:
        args: 训练参数配置
    """
    device = args.device
    best_loss = float('inf')
    
    # 准备数据集
    datasets = CMAPSSDataset.CMAPSSDataset(
        fd_number=args.dataset,
        sequence_length=args.window_size
    )
    train_data = datasets.get_train_data()
    train_label = datasets.get_label_slice(train_data)
    
    # 创建数据加载器 (batch_size, seq_len, feature_dim)
    train_dataset = TensorDataset(train_data.to(device), train_label.to(device))
    dataloader = DataLoader(dataset=train_dataset, batch_size=args.batch_size, shuffle=True)
    
    # 初始化模型
    model = LSTM(args).to(device)
    optimizer = optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=1e-4)
    
    # 训练循环
    for epoch in range(args.epoch):
        model.train()
        epoch_loss = []
        
        with tqdm(dataloader, dynamic_ncols=True) as tqdm_loader:
            for batch_data, batch_labels in tqdm_loader:
                optimizer.zero_grad()
                
                # 前向传播
                outputs = model(batch_data)
                loss = torch.nn.functional.mse_loss(outputs.squeeze(), batch_labels)
                
                # 反向传播
                loss.backward()
                optimizer.step()
                
                # 记录loss
                epoch_loss.append(loss.item())
                tqdm_loader.set_postfix({
                    "epoch": epoch,
                    "loss": loss.item(),
                    "lr": optimizer.param_groups[0]['lr']
                })
        
        # 计算epoch平均loss
        avg_loss = np.mean(epoch_loss)
        wandb.log({"LSTM_Loss": avg_loss})
        
        # 保存最佳模型
        if avg_loss < best_loss:
            best_loss = avg_loss
            torch.save(model.state_dict(), args.save_path)
            print(f"Epoch {epoch}: Model improved, saved to {args.save_path}")

if __name__ == "__main__":
    # 初始化配置
    config = Config()
    
    # 初始化wandb
    wandb.init(project="CMAPSS-LSTM", config=vars(config))
    
    # 开始训练
    train_lstm(config)
