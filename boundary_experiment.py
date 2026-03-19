import os
import sys

os.environ["WANDB_MODE"] = "offline"  # 强制离线模式，不再询问登录
import torch
import numpy as np
import pandas as pd
import wandb
from datetime import datetime

# 1. 导入 args
from args import args

# =============================================================================
# 【核心修复】手动补全 Maincondition.py 中动态定义的参数
# 必须在导入数据模块前完成配置，以防模块内部初始化依赖这些参数
# =============================================================================

# 设置默认数据路径 (请根据您的实际文件位置确认，这里假设在 data 目录下)
# 如果您的文件在 e:\CMPASS\AMyProject\data\... 请确保路径正确
default_data_path = os.path.join('data', 'dap_tenmindata_7_202101_cleaned.csv')

# 检查并赋值 test_file_path
if not hasattr(args, 'test_file_path') or args.test_file_path is None:
    if os.path.exists(default_data_path):
        args.test_file_path = default_data_path
    else:
        # 如果相对路径找不到，您可以在这里填入绝对路径作为备选
        # args.test_file_path = r"e:\CMPASS\AMyProject\data\dap_tenmindata_7_202101_cleaned.csv"
        print(f"Warning: Default data file not found at {default_data_path}, setting anyway.")
        args.test_file_path = default_data_path

# 补全其他可能缺失的参数 (参考 Maincondition.py 的默认值)
if not hasattr(args, 'window_size'):
    args.window_size = 30  # 默认窗口大小
    
if not hasattr(args, 'id_num'):
    args.id_num = 46       # 默认测试ID

if not hasattr(args, 'input_size'):
    args.input_size = 1    # 默认输入维度占位

if not hasattr(args, 'output_size'):
    args.output_size = 7   # 默认输出维度占位

# 强制状态为训练
args.state = 'train'

# =============================================================================

# 2. 导入依赖模块
# 注意：务必在补全 args 参数后再实例化数据集
import data.dap_tenmindata as DAPTenMindata
from DiffusionFreeGuidence.TrainCondition import train

def run_boundary_experiment():
    # 定义要探索的比例列表
    # 梯度建议：100% -> 50% -> 20% -> 10% -> 5% -> 1%
    ratios = [1.0, 0.5, 0.2, 0.1, 0.05, 0.01] 
    
    results = []
    
    # 确保保存目录存在
    base_save_dir = os.path.join('weights', 'boundary_exp')
    if not os.path.exists(base_save_dir):
        os.makedirs(base_save_dir)

    for ratio in ratios:
        print(f"\n{'='*40}")
        print(f"Running Experiment with Train Ratio: {ratio}")
        print(f"{'='*40}")
        
        # --- A. 动态更新参数 ---
        args.train_subset_ratio = ratio
        # 为了实验快速验证，可以适当减少 epoch (正式跑时建议保持 200)
        # args.epoch = 50 
        
        current_date = datetime.now().strftime(r"%Y-%m-%d-%H-%M")
        args.model_path = os.path.join(base_save_dir, f"ratio_{ratio}_{current_date}.pth")
        args.syndata_path = os.path.join(base_save_dir, f"syn_ratio_{ratio}.npz")
        
        # --- B. 数据加载 ---
        # 每次循环重新加载数据，触发 DAPTenMindata 内部的随机切分逻辑
        print(f"Loading data from: {args.test_file_path}")
        try:
            datasets = DAPTenMindata.DAPTenMindata(
                sequence_length=args.window_size,
                data_path=args.test_file_path
            )
        except Exception as e:
            print(f"Error loading data: {e}")
            # 如果加载失败可能是路径不对，直接返回
            return

        # 更新维度参数 (防止不同数据集维度不一致)
        args.feature_columns_length = len(datasets.feature_columns)
        args.settings_length = len(datasets.setting_columns)
        args.input_size = args.feature_columns_length
        args.output_size = args.settings_length
        
        # 获取切分后的数据
        train_data_flag = datasets.get_train_data()
        train_tensor = datasets.get_feature_slice(train_data_flag)
        train_label_tensor = datasets.get_label_slice(train_data_flag)
        
        sample_count = train_tensor.shape[0]
        print(f"--> Actual Training Samples: {sample_count}")
        
        if sample_count == 0:
            print(f"Error: 0 samples selected for ratio {ratio}. Skipping.")
            continue

        # --- C. WandB 初始化 ---
        # 使用 reinit=True 允许在一个脚本中记录多次实验
        try:
            run = wandb.init(
                project="MC_WTDM_Boundary",
                name=f"Ratio_{ratio}_Samples_{sample_count}",
                config=args,
                reinit=True,
                tags=['Boundary-Analysis']
            )
        except Exception:
            # 如果 wandb 连接失败，不中断实验
            print("WandB init failed, continuing without logging...")
            run = None

        # --- D. 训练 ---
        try:
            # 执行训练
            train(args, train_tensor, train_label_tensor)
            
            results.append({
                "ratio": ratio,
                "samples": sample_count,
                "status": "Success",
                "model_path": args.model_path
            })
            
        except Exception as e:
            print(f"Experiment failed at ratio {ratio}: {e}")
            import traceback
            traceback.print_exc()
            results.append({
                "ratio": ratio,
                "samples": sample_count,
                "status": "Failed",
                "error": str(e)
            })
        
        if run:
            run.finish()

    # --- E. 保存结果摘要 ---
    df = pd.DataFrame(results)
    summary_path = os.path.join(base_save_dir, "experiment_summary.csv")
    df.to_csv(summary_path, index=False)
    print(f"\nBoundary Experiment Completed. Summary saved to {summary_path}")

if __name__ == '__main__':
    run_boundary_experiment()