import os
import torch
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import linalg
from args import args
import data.dap_tenmindata as DAPTenMindata
from DiffusionFreeGuidence.TrainCondition import sample

# =============================================================================
# 0. 全局绘图风格设置 (满足论文要求：宋体、无负号问题、高DPI)
# =============================================================================
plt.rcParams['font.sans-serif'] = ['SimSun']  # 设置宋体
plt.rcParams['axes.unicode_minus'] = False    # 解决负号显示问题
plt.rcParams['savefig.dpi'] = 300             # 全局默认 DPI

# =============================================================================
# 1. 定义评估指标计算函数 (Fréchet Distance)
# =============================================================================

def calculate_frechet_distance(mu1, sigma1, mu2, sigma2, eps=1e-6):
    """Numpy implementation of the Frechet Distance."""
    mu1 = np.atleast_1d(mu1)
    mu2 = np.atleast_1d(mu2)
    sigma1 = np.atleast_2d(sigma1)
    sigma2 = np.atleast_2d(sigma2)

    assert mu1.shape == mu2.shape, "Training and test mean vectors have different lengths"
    assert sigma1.shape == sigma2.shape, "Training and test covariances have different dimensions"

    diff = mu1 - mu2
    
    covmean, _ = linalg.sqrtm(sigma1.dot(sigma2), disp=False)
    if not np.isfinite(covmean).all():
        offset = np.eye(sigma1.shape[0]) * eps
        covmean = linalg.sqrtm((sigma1 + offset).dot(sigma2 + offset))

    if np.iscomplexobj(covmean):
        if not np.isclose(np.diagonal(covmean).imag, 0, atol=1e-3).all():
            return np.float64(float('nan'))
        covmean = covmean.real

    tr_covmean = np.trace(covmean)

    return (diff.dot(diff) + np.trace(sigma1) + np.trace(sigma2) - 2 * tr_covmean)

def get_statistics(data):
    data = data.reshape(data.shape[0], -1) 
    mu = np.mean(data, axis=0)
    sigma = np.cov(data, rowvar=False)
    return mu, sigma

# =============================================================================
# 2. 补全参数
# =============================================================================
default_data_path = os.path.join('data', 'dap_tenmindata_7_202101_cleaned.csv')
if not hasattr(args, 'test_file_path') or args.test_file_path is None:
    args.test_file_path = default_data_path
if not hasattr(args, 'window_size'): args.window_size = 30
if not hasattr(args, 'id_num'): args.id_num = 46
args.state = 'sample'
args.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# =============================================================================
# 3. 主评估流程
# =============================================================================

def evaluate_boundary():
    # 读取实验记录
    exp_csv_path = os.path.join('weights', 'boundary_exp', 'experiment_summary.csv')
    if not os.path.exists(exp_csv_path):
        print(f"Error: {exp_csv_path} not found.")
        return
    
    df = pd.read_csv(exp_csv_path)
    print("Experiment records loaded.")
    
    # 准备真实测试集
    if not os.path.exists(args.test_file_path):
        print(f"Error: Data file not found at {args.test_file_path}")
        return

    print("Loading Ground Truth Test Data...")
    try:
        datasets = DAPTenMindata.DAPTenMindata(sequence_length=args.window_size, data_path=args.test_file_path)
    except Exception as e:
        print(f"Error loading datasets: {e}")
        return

    # =========================================================================
    # 强制更新 args 维度参数
    # =========================================================================
    print("Updating model architecture arguments from dataset...")
    feat_len = len(datasets.feature_columns) 
    lbl_len = len(datasets.setting_columns)  
    
    args.feature_columns_length = feat_len
    args.settings_length = lbl_len
    args.input_size = feat_len
    args.output_size = lbl_len
    
    print(f"--> Args Updated: Input Size={args.input_size}, Output Size={args.output_size}")
    # =========================================================================
    
    test_data_dict = datasets.get_test_data(test_id=args.id_num)
    if test_data_dict is None:
         print(f"Error: Test ID {args.id_num} not found in data.")
         return

    real_test_features = datasets.get_feature_slice(test_data_dict).numpy()
    real_test_labels = datasets.get_test_label_slice(test_data_dict)
    
    mu_real, sigma_real = get_statistics(real_test_features)
    print(f"Real Data Stats Calculated. Shape: {real_test_features.shape}")
    
    evaluation_results = []
    
    for index, row in df.iterrows():
        ratio = row['ratio']
        model_path = row['model_path']
        samples_num = row['samples']
        
        print(f"\n--- Evaluating Ratio: {ratio} (Samples: {samples_num}) ---")
        
        model_path = model_path.replace('\\', '/')
        if not os.path.exists(model_path):
            abs_path = os.path.abspath(model_path)
            if os.path.exists(abs_path):
                model_path = abs_path
            else:
                print(f"❌ Skipping: Model file missing at {model_path}")
                continue
            
        args.model_path = model_path
        args.syndata_path = model_path.replace('.pth', '_eval.npz')
        
        try:
            print(f"Sampling from model: {os.path.basename(model_path)}...")
            
            # 调用 sample 函数 (返回的是反归一化数据)
            generated_data = sample(args, train_label=real_test_labels)
            
            # =================== 【核心修复点】 ===================
            # 1. 确保 args.max_normal 是 numpy 数组
            if not isinstance(args.max_normal, np.ndarray):
                args.max_normal = np.array(args.max_normal)
            if not isinstance(args.min_normal, np.ndarray):
                args.min_normal = np.array(args.min_normal)
                
            # 2. 重塑维度以便广播 (Features,) -> (1, Features, 1)
            # 目标形状: (Batch, Features, Time)
            max_val = args.max_normal.reshape(1, -1, 1)
            min_val = args.min_normal.reshape(1, -1, 1)
            
            # 3. 再次归一化 (Input: Denormalized -> Output: Normalized)
            gen_norm = (generated_data - min_val) / (max_val - min_val + 1e-8)
            # =====================================================
            
            mu_gen, sigma_gen = get_statistics(gen_norm)
            fd_score = calculate_frechet_distance(mu_real, sigma_real, mu_gen, sigma_gen)
            
            print(f"✅ FD Score: {fd_score:.4f}")
            
            evaluation_results.append({
                "ratio": ratio,
                "samples": samples_num,
                "FD": fd_score
            })
            
        except Exception as e:
            print(f"❌ Generation failed for ratio {ratio}. Reason: {e}")
            continue

    if not evaluation_results:
        print("\n❌ Error: No models were evaluated successfully. Check the error logs above.")
        return

    eval_df = pd.DataFrame(evaluation_results)
    
    if 'samples' not in eval_df.columns:
        print("Error: 'samples' column missing in results dataframe.")
        return

    eval_df = eval_df.sort_values(by='samples')
    
    print("\nEvaluation Results:")
    print(eval_df)
    
    # 保存 CSV
    eval_df.to_csv(os.path.join('weights', 'boundary_exp', 'evaluation_metrics.csv'), index=False)
    
    # =========================================================================
    # 4. 绘图 (严格按照论文格式要求)
    # =========================================================================
    plt.figure(figsize=(10, 6))
    
    # 绘制曲线
    plt.plot(eval_df['samples'], eval_df['FD'], marker='o', linewidth=2, linestyle='-', color='b')
    
    # 设置对数坐标
    plt.xscale('log')
    
    # 移除标题 (论文要求)
    # plt.title(...) 
    
    # 全中文标签 (宋体)
    plt.xlabel('训练样本数量 (对数坐标)', fontsize=14, fontname='SimSun')
    plt.ylabel('Fréchet 距离 (越低越好)', fontsize=14, fontname='SimSun')
    
    # 网格线
    plt.grid(True, which="both", ls="-", alpha=0.5)
    
    # 标注每个点对应的 Ratio 值
    for i, txt in enumerate(eval_df['ratio']):
        plt.annotate(f"{txt}", 
                     (eval_df['samples'].iloc[i], eval_df['FD'].iloc[i]), 
                     xytext=(0, 10), 
                     textcoords='offset points', 
                     ha='center',
                     fontsize=10,
                     fontname='SimSun') # 确保标注也是宋体

    # 保存图片：去白边 (bbox_inches='tight', pad_inches=0)，高DPI (300)，格式 (.tif)
    save_plot_path = os.path.join('weights', 'boundary_exp', 'boundary_curve.tif')
    plt.savefig(save_plot_path, dpi=300, bbox_inches='tight', pad_inches=0)
    
    print(f"Plot saved to {save_plot_path} (Format: TIF, DPI: 300, No Margins, SimSun)")

    # 如果需要显示
    # plt.show()
    plt.close()

if __name__ == '__main__':
    evaluate_boundary()