import os
import torch
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.cm as cm
import glob
import re

# 导入配置和模块
from args import args
import data.dap_tenmindata as DAPTenMindata
from DiffusionFreeGuidence.TrainCondition import sample

# =============================================================================
# 1. 环境与参数补全 (针对项目结构的特殊处理)
# =============================================================================
def setup_args():
    default_data_path = os.path.join('data', 'dap_tenmindata_7_202101_cleaned.csv')
    
    # 路径补全
    if not hasattr(args, 'test_file_path') or args.test_file_path is None:
        args.test_file_path = default_data_path
    
    # 基础参数补全
    defaults = {
        'window_size': 30,
        'id_num': 46,
        'input_size': 16, # 预设值，稍后会根据数据覆盖
        'output_size': 7,
        'state': 'sample',
        'device': torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    }
    
    for k, v in defaults.items():
        if not hasattr(args, k):
            setattr(args, k, v)
    
    # 确保 device 正确
    args.device = defaults['device']

# =============================================================================
# 2. 核心辅助函数
# =============================================================================

def find_all_models(base_dir):
    """
    自动查找文件夹下所有 ratio_*.pth 模型
    返回: {ratio (float): file_path (str)}，按 ratio 从大到小排序
    """
    search_pattern = os.path.join(base_dir, "ratio_*.pth")
    files = glob.glob(search_pattern)
    
    model_map = {}
    print(f"🔍 Scanning models in {base_dir}...")
    
    for f in files:
        # 正则提取文件名中的数字 (支持小数，如 0.01)
        match = re.search(r'ratio_([0-9\.]+)_', os.path.basename(f))
        if match:
            try:
                ratio = float(match.group(1))
                # 如果存在多个同ratio文件，保留修改时间最新的
                if ratio not in model_map or os.path.getmtime(f) > os.path.getmtime(model_map[ratio]):
                    model_map[ratio] = f
            except ValueError:
                continue
    
    # 按 Ratio 从大到小排序 (1.0 -> 0.01)
    sorted_map = dict(sorted(model_map.items(), key=lambda item: item[0], reverse=True))
    print(f"✅ Found {len(sorted_map)} models: {list(sorted_map.keys())}")
    return sorted_map

def generate_sample(model_path, labels_tensor):
    """
    加载指定模型并生成样本
    """
    # 更新 args 路径
    args.model_path = model_path
    # 临时文件路径，避免冲突
    args.syndata_path = os.path.join(os.path.dirname(model_path), "temp_viz_gen.npz")
    
    try:
        # sample 函数通常返回 (Batch, Features, Length) 或 (Batch, Length, Features)
        # 且通常是反归一化后的数据，或者 normalized 数据
        # 根据之前的调试，sample 返回的是 Denormalized (反归一化) 的数据
        # 但为了保险，我们假设它返回的是 Normalized，在外部统一反归一化 (取决于 sample 内部实现)
        # **修正**：根据查看你的 TrainCondition.py，sample 内部已经做了 denorm。
        # 但是为了对比严谨，我们这里获取生成结果后，将在主函数统一处理。
        
        print(f"⚡ Generating with {os.path.basename(model_path)}...")
        gen_data = sample(args, train_label=labels_tensor)
        return gen_data
    except Exception as e:
        print(f"❌ Error with {os.path.basename(model_path)}: {e}")
        return None

# =============================================================================
# 3. 主可视化流程
# =============================================================================

def visualize_waveforms():
    setup_args()
    
    # --- A. 加载真实数据 (Ground Truth) ---
    print("\n📦 Loading Dataset...")
    try:
        datasets = DAPTenMindata.DAPTenMindata(
            sequence_length=args.window_size, 
            data_path=args.test_file_path
        )
    except Exception as e:
        print(f"Error loading data: {e}")
        return

    # 强制更新 args 维度信息 (关键！防止模型加载 shape mismatch)
    feat_len = len(datasets.feature_columns) 
    lbl_len = len(datasets.setting_columns)  
    args.feature_columns_length = feat_len
    args.settings_length = lbl_len
    args.input_size = feat_len
    args.output_size = lbl_len
    
    # 确保 max/min 是 numpy 数组
    if not isinstance(args.max_normal, np.ndarray): args.max_normal = np.array(args.max_normal)
    if not isinstance(args.min_normal, np.ndarray): args.min_normal = np.array(args.min_normal)

    # 获取测试集数据
    test_data_dict = datasets.get_test_data(test_id=args.id_num)
    
    # Real Features (Raw Normalized): (Batch, Length, Features)
    real_features_norm = datasets.get_feature_slice(test_data_dict).numpy()
    
    # 【核心修复】转置为 (Batch, Features, Length) 以匹配 PyTorch 通道优先习惯
    if real_features_norm.shape[2] == feat_len:
        real_features_norm = real_features_norm.transpose(0, 2, 1) # (B, L, F) -> (B, F, L)
    
    real_labels = datasets.get_test_label_slice(test_data_dict)
    
    # 准备反归一化参数: Reshape to (1, Features, 1)
    max_val = args.max_normal.reshape(1, -1, 1)
    min_val = args.min_normal.reshape(1, -1, 1)
    
    # 计算真实值的反归一化结果 (Ground Truth)
    real_features_denorm = real_features_norm * (max_val - min_val) + min_val

    # --- B. 获取所有模型并生成 ---
    base_save_dir = os.path.join('weights', 'boundary_exp')
    model_map = find_all_models(base_save_dir)
    
    if not model_map:
        print(f"❌ No models found in {base_save_dir}")
        return

    # 存储生成结果
    results_map = {} # {ratio: gen_data_denorm}
    
    for ratio, path in model_map.items():
        # 生成数据
        gen_data = generate_sample(path, real_labels)
        
        if gen_data is not None:
            # 维度检查与转置
            if gen_data.ndim == 3 and gen_data.shape[2] == feat_len:
                 gen_data = gen_data.transpose(0, 2, 1)
            
            # 【注意】你的 sample 函数在 TrainCondition.py 里似乎已经做了反归一化
            # 为了防止重复反归一化，我们需要确认 sample 的输出范围。
            # 如果生成的数据在 [0, 1] 之间，说明是 Normalized。
            # 如果生成的数据在 [10, 1000] 这种物理范围，说明是 Denormalized。
            # 这里我们假设 sample 返回的是 Denormalized (基于之前的代码逻辑)。
            
            results_map[ratio] = gen_data

    # --- C. 绘图 (Visualization) ---
    print("\n🎨 Plotting results...")
    
    # 选择要展示的样本 ID 和特征维度
    sample_idx = 0 
    # 挑选 3 个最具代表性的特征 (例如: 转速、温度、偏航误差)
    # 确保索引不越界
    feature_indices = [0, 5, 12] 
    feature_indices = [i for i in feature_indices if i < feat_len]
    feature_names = [datasets.feature_columns[i] for i in feature_indices]
    
    fig, axes = plt.subplots(len(feature_indices), 1, figsize=(12, 12), sharex=True)
    if len(feature_indices) == 1: axes = [axes]
    
    time_steps = np.arange(args.window_size)
    
    # 设置颜色映射：从 红(Bad) -> 蓝(Good)
    # ratios 是从大到小 (1.0 -> 0.01)
    ratios = sorted(results_map.keys(), reverse=True) 
    # 使用 plasma colormap，截取 0.2 到 0.9 的区间以避免颜色太淡
    colors = cm.plasma(np.linspace(0.9, 0.2, len(ratios)))
    
    for ax_idx, feat_idx in enumerate(feature_indices):
        ax = axes[ax_idx]
        fname = feature_names[ax_idx]
        
        # 1. 画真实值 (Ground Truth) - 黑色加粗
        y_real = real_features_denorm[sample_idx, feat_idx, :]
        ax.plot(time_steps, y_real, color='black', linewidth=3, label='Ground Truth', zorder=100)
        
        # 2. 画生成值
        for r_idx, ratio in enumerate(ratios):
            if ratio not in results_map: continue
            
            y_gen = results_map[ratio][sample_idx, feat_idx, :]
            
            # 样式设置
            color = colors[r_idx]
            label = f'Ratio {ratio}'
            linewidth = 1.5
            alpha = 0.7
            linestyle = '-'
            
            # 特殊高亮
            if ratio == 1.0:
                label += " (Full Data)"
                linestyle = '-'
            elif ratio <= 0.01:
                label += " (Boundary)"
                color = 'red' # 强制最差的为红色
                linewidth = 2
                linestyle = '--'
                alpha = 0.9
            
            ax.plot(time_steps, y_gen, color=color, linewidth=linewidth, linestyle=linestyle, alpha=alpha, label=label)
        
        ax.set_ylabel(f"{fname}", fontsize=11, fontweight='bold')
        ax.grid(True, linestyle='--', alpha=0.3)
        
        # 仅在第一张图显示图例
        if ax_idx == 0:
            ax.legend(loc='upper left', bbox_to_anchor=(1.01, 1), fontsize=9, title="Training Ratio")
            ax.set_title(f"Waveform Degradation Analysis (Sample #{sample_idx})", fontsize=14)

    plt.xlabel("Time Steps (10-min intervals)", fontsize=12)
    plt.tight_layout()
    
    save_path = os.path.join(base_save_dir, 'boundary_waveform_comparison.png')
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"\n✅ Plot saved to: {save_path}")
    print("Interpretation: 'Ground Truth' is black. As lines turn red/dashed, the model fails due to low data.")

if __name__ == '__main__':
    visualize_waveforms()