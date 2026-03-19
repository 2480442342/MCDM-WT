import os
import torch
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.manifold import TSNE
import glob
import re
import pandas as pd

# 导入配置和模块
from args import args
import data.dap_tenmindata as DAPTenMindata
from DiffusionFreeGuidence.TrainCondition import sample

# 1. 必须先执行这句
sns.set_style("whitegrid")

# 2. 再执行字体设置 (覆盖 Seaborn 的默认字体)
plt.rcParams['font.sans-serif'] = ['SimHei']  # 用来正常显示中文标签
plt.rcParams['axes.unicode_minus'] = False  # 用来正常显示负号

# =============================================================================
# 1. 环境与参数补全
# =============================================================================
def setup_args():
    default_data_path = os.path.join('data', 'dap_tenmindata_7_202101_cleaned.csv')
    if not hasattr(args, 'test_file_path') or args.test_file_path is None:
        args.test_file_path = default_data_path
    
    defaults = {
        'window_size': 30,
        'id_num': 46,
        'input_size': 16, 
        'output_size': 7,
        'state': 'sample',
        'device': torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    }
    for k, v in defaults.items():
        if not hasattr(args, k):
            setattr(args, k, v)
    args.device = defaults['device']

# =============================================================================
# 2. 核心辅助函数
# =============================================================================

def find_all_models(base_dir):
    """自动查找所有 ratio_*.pth 模型"""
    search_pattern = os.path.join(base_dir, "ratio_*.pth")
    files = glob.glob(search_pattern)
    model_map = {}
    print(f"🔍 Scanning models in {base_dir}...")
    for f in files:
        match = re.search(r'ratio_([0-9\.]+)_', os.path.basename(f))
        if match:
            try:
                ratio = float(match.group(1))
                if ratio not in model_map or os.path.getmtime(f) > os.path.getmtime(model_map[ratio]):
                    model_map[ratio] = f
            except ValueError: continue
    
    # 按 Ratio 从大到小排序 (1.0 -> 0.01)
    sorted_map = dict(sorted(model_map.items(), key=lambda item: item[0], reverse=True))
    print(f"✅ Found {len(sorted_map)} models: {list(sorted_map.keys())}")
    return sorted_map

def generate_sample(model_path, labels_tensor):
    """生成样本"""
    args.model_path = model_path
    args.syndata_path = os.path.join(os.path.dirname(model_path), "temp_viz_gen.npz")
    try:
        print(f"⚡ Generating with {os.path.basename(model_path)}...")
        gen_data = sample(args, train_label=labels_tensor)
        return gen_data
    except Exception as e:
        print(f"❌ Error: {e}")
        return None

# =============================================================================
# 3. 主 t-SNE 分析流程
# =============================================================================

def visualize_boundary_tsne():
    setup_args()
    
    # --- A. 加载真实数据 ---
    print("\n📦 Loading Real Dataset...")
    try:
        datasets = DAPTenMindata.DAPTenMindata(sequence_length=args.window_size, data_path=args.test_file_path)
    except Exception as e:
        print(f"Error loading data: {e}")
        return

    # 1. 更新参数 & 维度修复
    feat_len = len(datasets.feature_columns) 
    lbl_len = len(datasets.setting_columns)  
    args.feature_columns_length = feat_len
    args.settings_length = lbl_len
    args.input_size = feat_len
    args.output_size = lbl_len
    
    if not isinstance(args.max_normal, np.ndarray): args.max_normal = np.array(args.max_normal)
    if not isinstance(args.min_normal, np.ndarray): args.min_normal = np.array(args.min_normal)

    # 2. 获取测试集
    test_data_dict = datasets.get_test_data(test_id=args.id_num)
    real_features_norm = datasets.get_feature_slice(test_data_dict).numpy()
    
    # 确保维度为 (Batch, Features, Length)
    if real_features_norm.shape[2] == feat_len:
        real_features_norm = real_features_norm.transpose(0, 2, 1)

    real_labels = datasets.get_test_label_slice(test_data_dict)

    # 3. 反归一化真实数据 (Ground Truth)
    max_val = args.max_normal.reshape(1, -1, 1)
    min_val = args.min_normal.reshape(1, -1, 1)
    real_data = real_features_norm * (max_val - min_val) + min_val

    # --- B. 准备 t-SNE 数据容器 ---
    # 为了速度和可视化清晰度，每个类别随机采样 N 个点
    N_SAMPLES = 600 
    
    # 1. 处理真实数据
    indices_real = np.random.choice(len(real_data), min(len(real_data), N_SAMPLES), replace=False)
    # 展平: (Batch, Feat, Len) -> (Batch, Feat*Len)
    X_real_flat = real_data[indices_real].reshape(len(indices_real), -1)
    
    combined_data = [X_real_flat]
    combined_labels = ['Real Data'] * len(X_real_flat)
    ratio_labels_map = {} # 记录每个 Ratio 对应的索引范围，用于后续绘图
    
    # --- C. 遍历模型并生成 ---
    base_save_dir = os.path.join('weights', 'boundary_exp')
    model_map = find_all_models(base_save_dir)
    
    if not model_map:
        print("❌ No models found.")
        return

    print("\n🚀 Starting Batch Generation & Data Preparation...")
    for ratio, path in model_map.items():
        gen_data = generate_sample(path, real_labels) # 使用全部 labels 生成
        
        if gen_data is not None:
            # 维度修正
            if gen_data.ndim == 3 and gen_data.shape[2] == feat_len:
                 gen_data = gen_data.transpose(0, 2, 1)
            
            # 采样
            indices_gen = np.random.choice(len(gen_data), min(len(gen_data), N_SAMPLES), replace=False)
            X_gen_flat = gen_data[indices_gen].reshape(len(indices_gen), -1)
            
            # 添加到集合
            start_idx = sum([len(x) for x in combined_data])
            combined_data.append(X_gen_flat)
            combined_labels.extend([f'Ratio {ratio}'] * len(X_gen_flat))
            
            # 记录位置信息
            ratio_labels_map[ratio] = (start_idx, start_idx + len(X_gen_flat))

    # --- D. 运行 t-SNE ---
    print(f"\n🧠 Running t-SNE on {len(combined_labels)} total samples...")
    X_all = np.concatenate(combined_data, axis=0)
    
    # t-SNE 计算
    tsne = TSNE(n_components=2, perplexity=40, random_state=42, init='pca', learning_rate='auto')
    X_embedded = tsne.fit_transform(X_all)
    print("✅ t-SNE Computed.")

    # --- E. 分子图绘制 (Grid Plot) ---
    print("🎨 Plotting Boundary Analysis...")
    
    # 提取真实数据的 Embedding (通常在最前面)
    real_len = len(X_real_flat)
    emb_real = X_embedded[:real_len]
    
    ratios = sorted(model_map.keys(), reverse=True) # 1.0 -> 0.01
    num_plots = len(ratios)
    cols = 3
    rows = (num_plots + cols - 1) // cols
    
    fig, axes = plt.subplots(rows, cols, figsize=(18, 6 * rows))
    axes = axes.flatten()
    
    for i, ratio in enumerate(ratios):
        ax = axes[i]
        
        # 1. 画真实数据背景 (蓝色，半透明)
        # alpha=0.3 稍微淡一点，作为背景基准
        ax.scatter(emb_real[:, 0], emb_real[:, 1], 
                   c='blue',           # 设置为蓝色
                   label='Real Data', 
                   alpha=0.3,          # 透明度
                   s=20, 
                   edgecolors='none')
        
        # 2. 画当前 Ratio 的生成数据 (红色，半透明)
        if ratio in ratio_labels_map:
            start, end = ratio_labels_map[ratio]
            emb_gen = X_embedded[start:end]
            
            # 移除之前的动态颜色逻辑，统一固定为红色
            ax.scatter(emb_gen[:, 0], emb_gen[:, 1], 
                       c='red',            # 设置为红色
                       label=f'Gen (Ratio {ratio})', 
                       alpha=0.4,          # 透明度，设为0.4以便观察重叠效果(变紫)
                       s=20,
                       edgecolors='none')
        
        ax.set_title(f"边界测试: 真实 vs 比率 {ratio}", fontsize=14, fontweight='bold')
        ax.legend(loc='upper right', fontsize='small')
        ax.set_xticks([])
        ax.set_yticks([])
        ax.grid(False) # 去除网格

    # 隐藏多余的子图
    for j in range(i + 1, len(axes)):
        axes[j].axis('off')

    plt.tight_layout()
    save_path = os.path.join(base_save_dir, 'boundary_tsne_comparison.tif')
    plt.savefig(save_path, dpi=300)
    print(f"\n✅ Plot saved to: {save_path}")
    print("Interpretation:\n - Good Overlap = Model Learned Well.\n - Separation/Clusters = Model Collapse (Boundary Found).")

if __name__ == '__main__':
    visualize_boundary_tsne()