import os
import torch
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.manifold import TSNE
import glob
import re
import pandas as pd

# 导入配置和模块 (保持原有的引用)
from args import args
import data.dap_tenmindata as DAPTenMindata
from DiffusionFreeGuidence.TrainCondition import sample

# =============================================================================
# 0. 全局绘图风格设置 (单栏 8cm 标准)
# =============================================================================
def config_plot_style():
    plt.rcdefaults()
    
    # 字体设置：中文幼圆，英文Arial (符合之前的优化要求)
    plt.rcParams['font.sans-serif'] = ['YouYuan', 'Arial', 'SimHei', 'sans-serif']
    plt.rcParams['axes.unicode_minus'] = False 
    
    # 字号设置：单栏图较小，基准字号 7pt 
    base_size = 7
    plt.rcParams['font.size'] = base_size
    plt.rcParams['axes.labelsize'] = base_size + 1 # 8pt
    plt.rcParams['axes.titlesize'] = base_size + 1 # 8pt
    plt.rcParams['xtick.labelsize'] = base_size
    plt.rcParams['ytick.labelsize'] = base_size
    plt.rcParams['legend.fontsize'] = 6.5 # 图例稍微小一点以适应单栏
    
    # 线条与网格
    plt.rcParams['axes.linewidth'] = 0.8
    plt.rcParams['lines.linewidth'] = 1.0
    plt.rcParams['grid.linestyle'] = ':'
    plt.rcParams['grid.alpha'] = 0.5
    
    # 去除自动布局留白
    plt.rcParams['figure.autolayout'] = False 
    
    sns.set_style("whitegrid", {"font.sans-serif": ['YouYuan', 'Arial']})

config_plot_style()

# 【关键修改】单栏宽度设定 (8cm)
SINGLE_WIDTH_INCH = 8 / 2.54 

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
# 3. 主 t-SNE 分析流程 (单栏优化版)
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
    
    if real_features_norm.shape[2] == feat_len:
        real_features_norm = real_features_norm.transpose(0, 2, 1)

    real_labels = datasets.get_test_label_slice(test_data_dict)

    # 3. 反归一化
    max_val = args.max_normal.reshape(1, -1, 1)
    min_val = args.min_normal.reshape(1, -1, 1)
    real_data = real_features_norm * (max_val - min_val) + min_val

    # --- B. 准备 t-SNE 数据容器 ---
    N_SAMPLES = 600 
    
    indices_real = np.random.choice(len(real_data), min(len(real_data), N_SAMPLES), replace=False)
    X_real_flat = real_data[indices_real].reshape(len(indices_real), -1)
    
    combined_data = [X_real_flat]
    combined_labels_dummy = ['Real'] * len(X_real_flat) 
    
    ratio_labels_map = {} 
    
    # --- C. 遍历模型并生成 ---
    base_save_dir = os.path.join('weights', 'boundary_exp')
    if not os.path.exists(base_save_dir):
        os.makedirs(base_save_dir)
        
    model_map = find_all_models(base_save_dir)
    if not model_map:
        print("❌ No models found.")
        return

    print("\n🚀 Starting Batch Generation & Data Preparation...")
    for ratio, path in model_map.items():
        gen_data = generate_sample(path, real_labels) 
        
        if gen_data is not None:
            if gen_data.ndim == 3 and gen_data.shape[2] == feat_len:
                 gen_data = gen_data.transpose(0, 2, 1)
            
            indices_gen = np.random.choice(len(gen_data), min(len(gen_data), N_SAMPLES), replace=False)
            X_gen_flat = gen_data[indices_gen].reshape(len(indices_gen), -1)
            
            start_idx = sum([len(x) for x in combined_data])
            combined_data.append(X_gen_flat)
            combined_labels_dummy.extend([f'Ratio_{ratio}'] * len(X_gen_flat))
            
            ratio_labels_map[ratio] = (start_idx, start_idx + len(X_gen_flat))

    # --- D. 运行 t-SNE ---
    print(f"\n🧠 Running t-SNE on {len(combined_labels_dummy)} total samples...")
    X_all = np.concatenate(combined_data, axis=0)
    
    tsne = TSNE(n_components=2, perplexity=40, random_state=42, init='pca', learning_rate='auto')
    X_embedded = tsne.fit_transform(X_all)
    print("✅ t-SNE Computed.")

    # --- E. 独立绘图循环 (单栏布局) ---
    print("🎨 Saving individual plots...")
    
    real_len = len(X_real_flat)
    emb_real = X_embedded[:real_len]
    ratios = sorted(model_map.keys(), reverse=True)
    
    for ratio in ratios:
        if ratio not in ratio_labels_map:
            continue

        # 【布局优化】 
        # 宽度：8cm (SINGLE_WIDTH_INCH)
        # 高度：7cm (接近方形，留出顶部图例空间)
        fig, ax = plt.subplots(figsize=(SINGLE_WIDTH_INCH, 7 / 2.54))
        
        # 1. 画真实数据 (深蓝)
        sns.scatterplot(x=emb_real[:, 0], y=emb_real[:, 1], ax=ax,
                        color='#003366', label='真实数据', 
                        alpha=0.5, s=10, edgecolor='none') # 单栏图 s=10 比较合适
        
        # 2. 画生成数据 (深红)
        start, end = ratio_labels_map[ratio]
        emb_gen = X_embedded[start:end]
        
        sns.scatterplot(x=emb_gen[:, 0], y=emb_gen[:, 1], ax=ax,
                        color='#990000', label=f'生成 (比率 {ratio})', 
                        alpha=0.5, s=10, edgecolor='none')
        
        # 3. 格式化
        ax.set_xlabel("维度 1", fontweight='bold')
        ax.set_ylabel("维度 2", fontweight='bold')
        
        # 图例优化：单栏图例字体需更小，位置更紧凑
        # bbox_to_anchor=(0.5, 1.02) 紧贴上边框
        ax.legend(title=None, loc='lower center', bbox_to_anchor=(0.5, 1.02), 
                  ncol=2, frameon=False, fontsize=6.5, handletextpad=0.2, columnspacing=1.0)
        
        # 4. 保存文件 (600 DPI, 无留白, TIF格式)
        file_name = f'boundary_tsne_ratio_{ratio}_single_col.tif'
        save_path = os.path.join(base_save_dir, file_name)
        
        # 极小内边距 + 无外边距
        plt.tight_layout(pad=0.2)
        plt.savefig(save_path, dpi=600, bbox_inches='tight', pad_inches=0)
        print(f"   -> Saved: {file_name}")
        
        plt.close()

    print("\n✅ All plots saved successfully.")

if __name__ == '__main__':
    visualize_boundary_tsne()