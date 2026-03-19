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
# 0. 全局绘图风格设置 (满足论文要求)
# ==========================================
# 设置中文字体为宋体 (SimSun)
plt.rcParams['font.sans-serif'] = ['SimSun'] 
plt.rcParams['axes.unicode_minus'] = False # 解决负号显示问题
sns.set_style("whitegrid", {"font.sans-serif": ['SimSun']}) # 确保seaborn也使用宋体

# 定义中文列名映射字典 (用于将英文变量名转换为中文)
COLUMN_MAPPING = {
    'MainBearingSpeedMean': '主轴转速均值',
    'GeneratorSpeedMean': '发电机转速均值',
    'MainBearingTempFrontMean': '主轴前轴承温度均值',
    'MainBearingTempBackMean': '主轴后轴承温度均值',
    'GearboxDEBearingTempMean': '齿轮箱驱动端轴承温度均值',
    'GearboxNDEBearingTempMean': '齿轮箱非驱动端轴承温度均值',
    'GearboxOilSumpTempMean': '齿轮箱油槽温度均值',
    'GeneratorDEBearingTempMean': '发电机驱动端轴承温度均值',
    'GeneratorNDEBearingTempMean': '发电机非驱动端轴承温度均值',
    'GeneratorWindingTempUMean': '发电机绕组温度U均值',
    'GeneratorWindingTempVMean': '发电机绕组温度V均值',
    'GeneratorWindingTempWMean': '发电机绕组温度W均值',
    'YawErrorMean': '偏航误差均值',
    'GridPhaseCurrentABMean': '电网相电流AB均值',
    'GridPhaseCurrentBCMean': '电网相电流BC均值',
    'GridPhaseCurrentCAMean': '电网相电流CA均值'
}

now = datetime.now().strftime("%Y-%m-%d-%H")

# ==========================================
# 1. MLP 判别器 (保持不变)
# ==========================================
class MLPDiscriminator(nn.Module):
    def __init__(self, input_dim, hidden_dim=64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Linear(hidden_dim // 2, 1),
            nn.Sigmoid()
        )

    def forward(self, x):
        return self.net(x)

def evaluate_discriminative_score(real_data, fake_data, epochs=20, device='cpu'):
    real_tensor = torch.from_numpy(real_data).float().to(device)
    fake_tensor = torch.from_numpy(fake_data).float().to(device)
    labels_real = torch.ones(len(real_tensor), 1).to(device)
    labels_fake = torch.zeros(len(fake_tensor), 1).to(device)
    data = torch.cat([real_tensor, fake_tensor], dim=0)
    labels = torch.cat([labels_real, labels_fake], dim=0)
    
    disc = MLPDiscriminator(input_dim=real_tensor.shape[1]).to(device)
    optimizer = torch.optim.Adam(disc.parameters(), lr=0.001)
    criterion = nn.BCELoss()
    
    dataset = TensorDataset(data, labels)
    loader = DataLoader(dataset, batch_size=64, shuffle=True)
    
    print(f"Training MLP Discriminator for {epochs} epochs...")
    for _ in range(epochs):
        for x, y in loader:
            optimizer.zero_grad()
            pred = disc(x)
            loss = criterion(pred, y)
            loss.backward()
            optimizer.step()
    
    with torch.no_grad():
        preds = disc(data).cpu().numpy() > 0.5
        y_true = labels.cpu().numpy()
        acc = accuracy_score(y_true, preds)
        
    print(f"Discriminator Accuracy: {acc:.4f}")
    return abs(0.5 - acc)

# ==========================================
# 统计距离计算 (保持不变)
# ==========================================
def get_statistics(data, scaler=None):
    if data.ndim > 2:
        data = data.reshape(data.shape[0], -1)
    if scaler is None:
        mean_val = np.mean(data, axis=0)
        std_val = np.std(data, axis=0) + 1e-6
        scaler = (mean_val, std_val)
    mean_ref, std_ref = scaler
    data_norm = (data - mean_ref) / std_ref
    mu = np.mean(data_norm, axis=0)
    sigma = np.cov(data_norm, rowvar=False)
    return mu, sigma, scaler

def calculate_frechet_distance(mu1, sigma1, mu2, sigma2, eps=1e-6):
    mu1 = np.atleast_1d(mu1)
    mu2 = np.atleast_1d(mu2)
    sigma1 = np.atleast_2d(sigma1)
    sigma2 = np.atleast_2d(sigma2)
    diff = mu1 - mu2
    covmean, _ = sqrtm(sigma1.dot(sigma2), disp=False)
    if not np.isfinite(covmean).all():
        offset = np.eye(sigma1.shape[0]) * eps
        covmean = sqrtm((sigma1 + offset).dot(sigma2 + offset))
    if np.iscomplexobj(covmean):
        covmean = covmean.real
    tr_covmean = np.trace(covmean)
    fid_squared = diff.dot(diff) + np.trace(sigma1) + np.trace(sigma2) - 2 * tr_covmean
    if fid_squared < 0: fid_squared = 0
    return np.sqrt(fid_squared)

def evaluate_statistical_metrics(real_data, syn_data, feature_names=None):
    print("-" * 30)
    print("Evaluating Statistical Metrics...")
    if real_data.ndim > 2: real_data = real_data.reshape(real_data.shape[0], -1)
    if syn_data.ndim > 2: syn_data = syn_data.reshape(syn_data.shape[0], -1)

    wd_list = []
    N, D = real_data.shape
    real_mean = np.mean(real_data, axis=0)
    real_std = np.std(real_data, axis=0) + 1e-6
    
    for i in range(D):
        r_norm = (real_data[:, i] - real_mean[i]) / real_std[i]
        s_norm = (syn_data[:, i] - real_mean[i]) / real_std[i]
        wd = wasserstein_distance(r_norm, s_norm)
        wd_list.append(wd)
    
    avg_wd = np.mean(wd_list)
    mu1, sigma1, scaler = get_statistics(real_data, scaler=None)
    mu2, sigma2, _ = get_statistics(syn_data, scaler=scaler)
    fd_score = calculate_frechet_distance(mu1, sigma1, mu2, sigma2)
    
    print(f"1. Avg Wasserstein Dist (Normalized): {avg_wd:.4f}")
    print(f"2. Fréchet Distance (FD):             {fd_score:.4f}")
    return avg_wd, fd_score

# ==========================================
# 2. 可视化分析 (重点修改部分)
# ==========================================
def evaluate_multivariate_data(real_data, syn_data, feature_names=None, string_date=None, save_dir=None):
    """
    修改说明：
    1. 移除所有标题 (set_title)。
    2. 图例和标签替换为中文。
    3. savefig 使用 bbox_inches='tight', pad_inches=0 去除留白。
    """
    N, D = real_data.shape
    
    # 将英文列名转换为中文，如果找不到则使用 "特征_i"
    if feature_names is None:
        cn_feature_names = [f'特征_{i}' for i in range(D)]
    else:
        cn_feature_names = [COLUMN_MAPPING.get(name, name) for name in feature_names]

    # --- 1. 相关性矩阵对比 ---
    corr_real = np.corrcoef(real_data.T)
    corr_syn = np.corrcoef(syn_data.T)
    corr_real = np.nan_to_num(corr_real)
    corr_syn = np.nan_to_num(corr_syn)
    
    fig, ax = plt.subplots(1, 3, figsize=(24, 6))
    
    # 真实数据热力图
    sns.heatmap(corr_real, ax=ax[0], cmap='coolwarm', vmin=-1, vmax=1, 
                xticklabels=cn_feature_names, yticklabels=cn_feature_names)
    # ax[0].set_title("真实数据相关性") # 论文要求移除标题
    ax[0].set_xlabel("真实数据相关性", fontsize=14, fontweight='bold') # 可选：用x轴标签代替标题，或者直接留空
    
    # 生成数据热力图
    sns.heatmap(corr_syn, ax=ax[1], cmap='coolwarm', vmin=-1, vmax=1,
                xticklabels=cn_feature_names, yticklabels=False) # 中间图不显示Y轴标签以节省空间
    # ax[1].set_title("生成数据相关性") # 移除标题
    ax[1].set_xlabel("生成数据相关性", fontsize=14, fontweight='bold')

    # 差值图
    diff = np.abs(corr_real - corr_syn)
    sns.heatmap(diff, ax=ax[2], cmap='Reds', vmin=0, vmax=0.5,
                xticklabels=cn_feature_names, yticklabels=False)
    # ax[2].set_title(f"差异 (Frobenius范数: {np.linalg.norm(diff):.4f})") # 移除标题
    ax[2].set_xlabel(f"差异矩阵 (范数: {np.linalg.norm(diff):.2f})", fontsize=14, fontweight='bold')
    
    # 旋转X轴标签以防重叠
    for a in ax:
        plt.setp(a.get_xticklabels(), rotation=90)

    # 保存图片：去留白，高DPI
    if save_dir:
        save_path = os.path.join(save_dir, f'{string_date}_Correlation_Comparison.tif')
        plt.savefig(save_path, dpi=300, bbox_inches='tight', pad_inches=0)
        print(f"Plot saved: {save_path}")
    # plt.show()
    plt.close() # 关闭图形释放内存
    
    # --- 2. 逐特征分布对比 (KDE) ---
    # 随机选 4 个特征展示
    selected_feats = np.random.choice(range(D), min(D, 4), replace=False)
    fig, axes = plt.subplots(1, 4, figsize=(20, 4))
    
    idx_r = np.random.choice(len(real_data), min(len(real_data), 5000), replace=False)
    idx_s = np.random.choice(len(syn_data), min(len(syn_data), 5000), replace=False)
    
    for i, feat_idx in enumerate(selected_feats):
        # 绘图：注意 label 使用中文
        sns.kdeplot(real_data[idx_r, feat_idx], ax=axes[i], color='blue', label='真实数据', fill=True, alpha=0.1)
        sns.kdeplot(syn_data[idx_s, feat_idx], ax=axes[i], color='red', label='生成数据', linestyle='--')
        
        # 获取中文特征名
        fname = cn_feature_names[feat_idx]
        
        # 论文要求无标题，我们将特征名设为 X 轴标签
        # axes[i].set_title(fname) # 移除
        axes[i].set_xlabel(fname, fontsize=12) 
        axes[i].set_ylabel("密度", fontsize=12) # Y轴改为中文 "密度"
        
        # 只在第一个图显示图例，避免杂乱
        if i == 0: 
            axes[i].legend(loc='best', frameon=True)
        
    if save_dir:
        save_path = os.path.join(save_dir, f'{string_date}_KDE_Comparison.tif')
        plt.savefig(save_path, dpi=300, bbox_inches='tight', pad_inches=0)
        print(f"Plot saved: {save_path}")
    # plt.show()
    plt.close()

    # --- 3. t-SNE 可视化 ---
    print("Calculating t-SNE...")
    num_samples = min(len(real_data), len(syn_data), 1000)
    
    idx_real = np.random.choice(len(real_data), num_samples, replace=False)
    idx_syn = np.random.choice(len(syn_data), num_samples, replace=False)
    
    X_combined = np.concatenate([real_data[idx_real], syn_data[idx_syn]], axis=0)
    
    # 标签改为中文
    labels = np.concatenate([['真实数据'] * num_samples, ['生成数据'] * num_samples])
    
    tsne = TSNE(n_components=2, perplexity=30, random_state=42, init='pca', learning_rate='auto')
    X_emb = tsne.fit_transform(X_combined)
    
    plt.figure(figsize=(8, 6))
    
    # palette 的键改为对应的中文
    sns.scatterplot(x=X_emb[:,0], y=X_emb[:,1], hue=labels, 
                    palette={'真实数据':'blue', '生成数据':'red'}, 
                    alpha=0.6, s=20)
    
    # 图例设置
    plt.legend(title='数据类型')
    
    # 移除标题
    # plt.title("t-SNE Comparison") 
    
    # 设置坐标轴标签 (因为 t-SNE 轴没有物理意义，可以用 '维度 1', '维度 2' 或留空)
    plt.xlabel("维度 1")
    plt.ylabel("维度 2")
    
    if save_dir:
        save_path = os.path.join(save_dir, f'{string_date}_TSNE_2D.tif')
        plt.savefig(save_path, dpi=300, bbox_inches='tight', pad_inches=0)
        print(f"Plot saved: {save_path}")
    # plt.show()
    plt.close()

# ==========================================
# 3. 数据加载 (保持不变)
# ==========================================
def load_2d_data(csv_path, npz_path, col_names=None):
    # 1. 加载生成数据
    if npz_path.endswith('.npz'):
        syn_pack = np.load(npz_path)
        if 'DM_MTS' in npz_path or npz_path.endswith('generate_dataset.npz'):
            syn_data = syn_pack['data'][:, np.random.randint(0, syn_pack['data'].shape[1]), :]
        elif npz_path.endswith('WT_feat21.npz') or npz_path.endswith('WT_feat19.npz') or npz_path.endswith('WT_feat19v2.npz') or npz_path.endswith('WT_feat16.npz'):
            syn_data = syn_pack['data'][:, :, np.random.randint(0, syn_pack['data'].shape[2])]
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
            
    print(f"Synthetic Data Shape: {syn_data.shape}")
    
    # 2. 加载真实数据
    df = pd.read_csv(csv_path, header=0)
    if col_names:
        real_data = df[col_names].sample(n=len(syn_data), replace=False, random_state=42).values.astype(np.float32)
    else:
        real_data = df.values.sample(n=len(syn_data), replace=False, random_state=42).astype(np.float32)
        
    print(f"Real Data Shape: {real_data.shape}")
    if syn_data.shape[1] != real_data.shape[1]:
        raise ValueError(f"Feature dimension mismatch! Real: {real_data.shape[1]}, Syn: {syn_data.shape[1]}")
        
    return real_data, syn_data

if __name__ == '__main__':
    real_path = r'E:\CMPASS\AMyProject\data\dap_tenmindata_7_202101_cleaned.csv'
    syn_path = r'E:\CMPASS\AMyProject\Z_DIFF_ANA\2025-05-22-20_N2_WindTurbine.csv'
    
    # 路径健壮性处理：如果在Jupyter中，__file__可能报错，改用getcwd
    try:
        base_dir = r'E:\1_Study\文章撰写\【202512】EI\Paper_plt\result' # 固定你想要的保存路径
        if not os.path.exists(base_dir):
            os.makedirs(base_dir)
        save_dir = base_dir
    except:
        save_dir = os.getcwd()

    file_name = os.path.basename(syn_path)
    match = re.search(r'syn_(.*?)_WT_feat16', file_name)
    base_string = match.group(1) if match else os.path.splitext(file_name)[0]

    final_string = base_string
    counter = 1
    # 检查重名逻辑
    while os.path.exists(os.path.join(save_dir, f'{final_string}_Correlation_Comparison.tif')):
        final_string = f"{base_string}_v{counter}"
        counter += 1

    print(f"Final unique ID: {final_string}")
    print(f"Images will be saved to: {save_dir}")

    csv_columns = [
        'MainBearingSpeedMean', 'GeneratorSpeedMean', 'MainBearingTempFrontMean', 'MainBearingTempBackMean', 
        'GearboxDEBearingTempMean', 'GearboxNDEBearingTempMean', 'GearboxOilSumpTempMean', 'GeneratorDEBearingTempMean', 
        'GeneratorNDEBearingTempMean', 'GeneratorWindingTempUMean', 'GeneratorWindingTempVMean', 'GeneratorWindingTempWMean', 
        'YawErrorMean', 'GridPhaseCurrentABMean', 'GridPhaseCurrentBCMean', 'GridPhaseCurrentCAMean'
    ]
    
    try:
        real_data, syn_data = load_2d_data(real_path, syn_path, csv_columns)
        
        # 1. 判别器
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
        score = evaluate_discriminative_score(real_data, syn_data, epochs=20, device=device)
        
        # 2. 统计指标
        wd_score, fd_score = evaluate_statistical_metrics(real_data, syn_data, csv_columns)
        
        # 3. 绘图 (传入 save_dir)
        evaluate_multivariate_data(real_data, syn_data, csv_columns, string_date=final_string, save_dir=save_dir)
        
        print("Success! All metrics calculated and plots saved.")
        
    except Exception as e:
        print(f"Error occurred: {e}")
        import traceback
        traceback.print_exc()