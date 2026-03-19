import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader
from sklearn.metrics import accuracy_score

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.manifold import TSNE
from scipy.stats import wasserstein_distance
from scipy.linalg import sqrtm

import os
from datetime import datetime
import re

# ==========================================
# 0. 全局绘图风格设置
# ==========================================
def config_plot_style():
    plt.rcdefaults()
    plt.rcParams['font.sans-serif'] = ['YouYuan', 'Arial', 'SimHei', 'sans-serif']
    plt.rcParams['axes.unicode_minus'] = False 
    
    base_size = 7
    plt.rcParams['font.size'] = base_size
    plt.rcParams['axes.labelsize'] = base_size + 2  # 9pt
    plt.rcParams['axes.titlesize'] = base_size + 2  # 9pt
    plt.rcParams['xtick.labelsize'] = base_size
    plt.rcParams['ytick.labelsize'] = base_size
    plt.rcParams['legend.fontsize'] = base_size
    
    plt.rcParams['axes.linewidth'] = 0.8
    plt.rcParams['lines.linewidth'] = 1.2
    
    # 去除网格线周围的留白
    plt.rcParams['figure.autolayout'] = False 
    
    sns.set_style("whitegrid", {"font.sans-serif": ['YouYuan', 'Arial']})

config_plot_style()

FULL_WIDTH_INCH = 17 / 2.54 

COLUMN_MAPPING = {
    'MainBearingSpeedMean': 'MS', 'GeneratorSpeedMean': 'GS',
    'MainBearingTempFrontMean': 'MS-FBT', 'MainBearingTempBackMean': 'MS-RBT',
    'GearboxDEBearingTempMean': 'GB-DBT', 'GearboxNDEBearingTempMean': 'GB-NDBT',
    'GearboxOilSumpTempMean': 'GB-OT', 'GeneratorDEBearingTempMean': 'G-DBT',
    'GeneratorNDEBearingTempMean': 'G-NDBT', 'GeneratorWindingTempUMean': 'G-UWT',
    'GeneratorWindingTempVMean': 'G-VWT', 'GeneratorWindingTempWMean': 'G-WWT',
    'YawErrorMean': 'YE', 'GridPhaseCurrentABMean': 'Grid-AB',
    'GridPhaseCurrentBCMean': 'Grid-BC', 'GridPhaseCurrentCAMean': 'Grid-CA'
}

# ==========================================
# 1. 核心修复与模型部分 (保持不变)
# ==========================================
def align_data_dimensions(real_data, syn_data):
    if real_data.ndim > 2: real_data = real_data.reshape(real_data.shape[0], -1)
    if syn_data.ndim == 3:
        target_dim = real_data.shape[1]
        N, A, B = syn_data.shape
        if A == target_dim: syn_data = syn_data[:, :, -1] 
        elif B == target_dim: syn_data = syn_data[:, -1, :]
        else: syn_data = syn_data.reshape(N, -1)
    return real_data, syn_data

class MLPDiscriminator(nn.Module):
    def __init__(self, input_dim, hidden_dim=64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim), nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim // 2), nn.ReLU(),
            nn.Linear(hidden_dim // 2, 1), nn.Sigmoid()
        )
    def forward(self, x): return self.net(x)

def evaluate_discriminative_score(real_data, fake_data, epochs=20, device='cpu'):
    real_data, fake_data = align_data_dimensions(real_data, fake_data)
    real_tensor = torch.from_numpy(real_data).float().to(device)
    fake_tensor = torch.from_numpy(fake_data).float().to(device)
    labels = torch.cat([torch.ones(len(real_tensor), 1), torch.zeros(len(fake_tensor), 1)], dim=0).to(device)
    data = torch.cat([real_tensor, fake_tensor], dim=0)
    disc = MLPDiscriminator(input_dim=real_tensor.shape[1]).to(device)
    optimizer = torch.optim.Adam(disc.parameters(), lr=0.001)
    criterion = nn.BCELoss()
    loader = DataLoader(TensorDataset(data, labels), batch_size=64, shuffle=True)
    print(f"Training Discriminator...")
    for _ in range(epochs):
        for x, y in loader:
            optimizer.zero_grad(); criterion(disc(x), y).backward(); optimizer.step()
    with torch.no_grad():
        preds = disc(data).cpu().numpy() > 0.5
        acc = accuracy_score(labels.cpu().numpy(), preds)
    print(f"Discriminator Accuracy: {acc:.4f}")
    return abs(0.5 - acc)

def get_statistics(data, scaler=None):
    if data.ndim > 2: data = data.reshape(data.shape[0], -1)
    if scaler is None:
        mean_val = np.mean(data, axis=0)
        std_val = np.std(data, axis=0) + 1e-6
        scaler = (mean_val, std_val)
    mean_ref, std_ref = scaler
    data_norm = (data - mean_ref) / std_ref
    mu = np.mean(data_norm, axis=0)
    sigma = np.cov(data_norm, rowvar=False) 
    if sigma.ndim == 0: sigma = np.atleast_2d(sigma)
    return mu, sigma, scaler

def calculate_frechet_distance(mu1, sigma1, mu2, sigma2, eps=1e-6):
    mu1, mu2 = np.atleast_1d(mu1), np.atleast_1d(mu2)
    sigma1, sigma2 = np.atleast_2d(sigma1), np.atleast_2d(sigma2)
    diff = mu1 - mu2
    covmean, _ = sqrtm(sigma1.dot(sigma2), disp=False)
    if not np.isfinite(covmean).all():
        offset = np.eye(sigma1.shape[0]) * eps
        covmean = sqrtm((sigma1 + offset).dot(sigma2 + offset))
    if np.iscomplexobj(covmean): covmean = covmean.real
    fid = diff.dot(diff) + np.trace(sigma1) + np.trace(sigma2) - 2 * np.trace(covmean)
    return np.sqrt(max(0, fid))

def evaluate_statistical_metrics(real_data, syn_data, feature_names=None):
    real_data, syn_data = align_data_dimensions(real_data, syn_data)
    print("Evaluating Statistical Metrics...")
    wd_list = []
    N, D = real_data.shape
    for i in range(D):
        wd = wasserstein_distance(real_data[:, i], syn_data[:, i])
        wd_list.append(wd)
    avg_wd = np.mean(wd_list)
    mu1, sigma1, scaler = get_statistics(real_data, scaler=None)
    mu2, sigma2, _ = get_statistics(syn_data, scaler=scaler)
    fd_score = calculate_frechet_distance(mu1, sigma1, mu2, sigma2)
    print(f"1. Avg WD: {avg_wd:.4f}")
    print(f"2. FD Score: {fd_score:.4f}")
    return avg_wd, fd_score

# ==========================================
# 4. 可视化分析 (无边距、无留白版)
# ==========================================
def evaluate_multivariate_data(real_data, syn_data, feature_names=None, string_date=None, save_dir=None):
    real_data, syn_data = align_data_dimensions(real_data, syn_data)
    N, D = real_data.shape
    abbr_names = [COLUMN_MAPPING.get(name, name) for name in feature_names] if feature_names else [f'F{i}' for i in range(D)]

    # --- Plot 1: 相关性矩阵对比 ---
    corr_real = np.nan_to_num(np.corrcoef(real_data, rowvar=False))
    corr_syn = np.nan_to_num(np.corrcoef(syn_data, rowvar=False))
    corr_real, corr_syn = np.atleast_2d(corr_real), np.atleast_2d(corr_syn)
    
    fig, ax = plt.subplots(1, 3, figsize=(FULL_WIDTH_INCH, 6 / 2.54))
    heatmap_opts = {'cmap': 'coolwarm', 'vmin': -1, 'vmax': 1, 'xticklabels': abbr_names, 'cbar_kws': {"shrink": .8}}
    
    sns.heatmap(corr_real, ax=ax[0], yticklabels=abbr_names, **heatmap_opts)
    ax[0].set_title("真实数据相关性", fontweight='bold')
    sns.heatmap(corr_syn, ax=ax[1], yticklabels=False, **heatmap_opts)
    ax[1].set_title("生成数据相关性", fontweight='bold')
    
    diff = np.abs(corr_real - corr_syn)
    sns.heatmap(diff, ax=ax[2], cmap='Reds', vmin=0, vmax=0.5, xticklabels=abbr_names, yticklabels=False, cbar_kws={"shrink": .8})
    ax[2].set_title(f"差异 (Norm: {np.linalg.norm(diff):.2f})", fontweight='bold')
    
    for a in ax:
        plt.setp(a.get_xticklabels(), rotation=90, fontsize=6) 
        plt.setp(a.get_yticklabels(), fontsize=6)
    
    # 【优化点】：pad=0.2 极小内边距，pad_inches=0 移除外边距
    plt.tight_layout(pad=0.2)
    if save_dir:
        plt.savefig(os.path.join(save_dir, f'{string_date}_Correlation.tif'), dpi=600, bbox_inches='tight', pad_inches=0)
    plt.close()

    # --- Plot 2: KDE 分布对比 ---
    selected_feats = np.random.choice(range(D), min(D, 4), replace=False)
    fig, axes = plt.subplots(1, 4, figsize=(FULL_WIDTH_INCH, 4.8 / 2.54)) 
    
    idx_r = np.random.choice(len(real_data), min(len(real_data), 5000), replace=False)
    idx_s = np.random.choice(len(syn_data), min(len(syn_data), 5000), replace=False)
    
    handles = []
    
    for i, feat_idx in enumerate(selected_feats):
        sns.kdeplot(real_data[idx_r, feat_idx], ax=axes[i], color='blue', fill=True, alpha=0.1, linewidth=1.5)
        sns.kdeplot(syn_data[idx_s, feat_idx], ax=axes[i], color='red', linestyle='--', linewidth=1.5)
        
        fname = abbr_names[feat_idx]
        axes[i].set_xlabel(fname, fontweight='bold')
        axes[i].set_ylabel("密度" if i == 0 else "")
        
        if i == 0:
            from matplotlib.lines import Line2D
            handles = [
                Line2D([0], [0], color='blue', lw=1.5, label='真实数据'),
                Line2D([0], [0], color='red', lw=1.5, linestyle='--', label='生成数据')
            ]

    # 图例贴顶
    fig.legend(handles=handles, loc='upper center', bbox_to_anchor=(0.5, 1.05), 
               ncol=2, frameon=False, fontsize=8)
    
    # 【优化点】：pad_inches=0
    plt.tight_layout(pad=0.2)
    if save_dir:
        plt.savefig(os.path.join(save_dir, f'{string_date}_KDE.tif'), dpi=600, bbox_inches='tight', pad_inches=0)
    plt.close()

    # --- Plot 3: t-SNE ---
    print("Calculating t-SNE...")
    num_samples = min(len(real_data), len(syn_data), 1000)
    X_comb = np.concatenate([
        real_data[np.random.choice(len(real_data), num_samples, replace=False)], 
        syn_data[np.random.choice(len(syn_data), num_samples, replace=False)]
    ], axis=0)
    labels_tsne = ['真实数据'] * num_samples + ['生成数据'] * num_samples
    
    tsne = TSNE(n_components=2, perplexity=30, random_state=42, init='pca', learning_rate='auto')
    X_emb = tsne.fit_transform(X_comb)
    
    fig, ax = plt.subplots(figsize=(FULL_WIDTH_INCH * 0.6, 7.5 / 2.54))
    
    sns.scatterplot(x=X_emb[:,0], y=X_emb[:,1], hue=labels_tsne, ax=ax,
                    palette={'真实数据':'blue', '生成数据':'red'}, 
                    alpha=0.6, s=15, edgecolor='none')
    
    ax.legend(title=None, loc='lower center', bbox_to_anchor=(0.5, 1.02), 
              ncol=2, frameon=False, fontsize=8)
    
    ax.set_xlabel("维度 1", fontweight='bold')
    ax.set_ylabel("维度 2", fontweight='bold')
    
    # 【优化点】：pad_inches=0
    plt.tight_layout(pad=0.2)
    if save_dir:
        plt.savefig(os.path.join(save_dir, f'{string_date}_TSNE.tif'), dpi=600, bbox_inches='tight', pad_inches=0)
    plt.close()

# ==========================================
# 5. 数据加载 (保持不变)
# ==========================================
def load_2d_data(csv_path, npz_path, col_names=None):
    if npz_path.endswith('.npz'):
        syn_pack = np.load(npz_path, allow_pickle=True)
        if 'DM_MTS' in npz_path or npz_path.endswith('generate_dataset.npz'):
            syn_data = syn_pack['data'][:, np.random.randint(0, syn_pack['data'].shape[1]), :]
        elif npz_path.endswith('WT_feat21.npz') or npz_path.endswith('WT_feat19.npz') or npz_path.endswith('WT_feat19v2.npz') or npz_path.endswith('WT_feat16.npz') or npz_path.endswith('WT_feat17.npz'):
            syn_data = syn_pack['data'][:, :, np.random.randint(0, syn_pack['data'].shape[2])]
            # 2. 检查特征维度，如果是 17 维，则剔除最后一列（时间戳）
            if syn_data.shape[1] == 17:
                syn_data = syn_data[:, :16]  # 仅保留前 16 个物理特征
                print("-> [Info] Detected 17 features. Dropped the last timestep feature. Now shape is:", syn_data.shape)
        elif npz_path.endswith('.npz') and not npz_path.endswith('generated_result.npz'):
            syn_data = syn_pack['data'][:, 4:]
            num_cols = syn_data.shape[1]
            mask = np.ones(num_cols, dtype=bool)
            mask[12:14] = False 
            syn_data = syn_data[:, mask]
        elif npz_path.endswith('generated_result.npz'):
            syn_data = syn_pack['data'][:, 7:]
        else:
            syn_data = syn_pack[:, 4:]
    elif npz_path.endswith('2025-05-22-20_N2_WindTurbine.csv'):
        raw_data = pd.read_csv(npz_path, header=0).values.astype(np.float32)
        syn_data = raw_data[:, 8:]
        num_cols = syn_data.shape[1]
        mask = np.ones(num_cols, dtype=bool)
        mask[13:18] = False
        syn_data = syn_data[:, mask]
    
    if syn_data.ndim == 3:
        if syn_data.shape[2] == 1: syn_data = syn_data.squeeze(2)
        elif syn_data.shape[1] == 1: syn_data = syn_data.squeeze(1)
            
    print(f"Synthetic Data Shape (Loaded): {syn_data.shape}")
    
    df = pd.read_csv(csv_path, header=0, engine='python', encoding='utf-8-sig')
    if col_names:
        real_data = df[col_names].sample(n=len(syn_data), replace=False, random_state=42).values.astype(np.float32)
    else:
        real_data = df.values.sample(n=len(syn_data), replace=False, random_state=42).astype(np.float32)
    return real_data, syn_data

if __name__ == '__main__':
    real_path = r'E:\CMPASS\AMyProject\data\dap_tenmindata_7_202101_cleaned.csv'
    syn_path = r'E:\CMPASS\AGitHub\MC-CMSDM-Compared\weights\syn_data_test\syn_2026-03-18-16_WT_feat17.npz'
    try:
        base_dir = r'E:\1_Study\文章撰写\【202512】EI\Paper_plt\result'
        if not os.path.exists(base_dir): os.makedirs(base_dir)
        save_dir = base_dir
    except:
        save_dir = os.getcwd()

    file_name = os.path.basename(syn_path)
    match = re.search(r'syn_(.*?)_WT_feat16', file_name)
    base_string = match.group(1) if match else os.path.splitext(file_name)[0]
    final_string = base_string
    counter = 1
    while os.path.exists(os.path.join(save_dir, f'{final_string}_Correlation.tif')):
        final_string = f"{base_string}_v{counter}"
        counter += 1

    print(f"Processing: {final_string}")
    csv_columns = [
        'MainBearingSpeedMean', 'GeneratorSpeedMean', 'MainBearingTempFrontMean', 'MainBearingTempBackMean', 
        'GearboxDEBearingTempMean', 'GearboxNDEBearingTempMean', 'GearboxOilSumpTempMean', 'GeneratorDEBearingTempMean', 
        'GeneratorNDEBearingTempMean', 'GeneratorWindingTempUMean', 'GeneratorWindingTempVMean', 'GeneratorWindingTempWMean', 
        'YawErrorMean', 'GridPhaseCurrentABMean', 'GridPhaseCurrentBCMean', 'GridPhaseCurrentCAMean'
    ]
    try:
        real_data, syn_data = load_2d_data(real_path, syn_path, csv_columns)
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
        score = evaluate_discriminative_score(real_data, syn_data, epochs=20, device=device)
        wd_score, fd_score = evaluate_statistical_metrics(real_data, syn_data, csv_columns)
        evaluate_multivariate_data(real_data, syn_data, csv_columns, string_date=final_string, save_dir=save_dir)
        print(f"Success! Output saved to: {save_dir}")
    except Exception as e:
        print(f"Error occurred: {e}")
        import traceback
        traceback.print_exc()