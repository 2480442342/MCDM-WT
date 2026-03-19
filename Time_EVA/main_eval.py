import pandas as pd
import numpy as np
# 导入上面的类和你的 load_2d_data 函数
from eval_temporal import TemporalConsistencyEvaluator

import re
import os

def load_2d_data_sequential(npz_path, csv_path, col_names=None):
    """
    修改版：保证时间连续性，不做随机 shuffle
    """
    # 1. 加载生成数据 (保持你的原始逻辑)
    if npz_path.endswith('.npz'):
        syn_pack = np.load(npz_path)
        # 假设 'data' 里的数据。注意：如果原来是 (N, C, 1) 或者 (N, 1, C)，需要压缩维度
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
        # 1. 读取 CSV 并直接转换为 Numpy 数组 (float32)
        # 注意：这里先把 df 变成 numpy array，后续逻辑才通顺
        raw_data = pd.read_csv(npz_path, header=0).values.astype(np.float32)
        
        # 2. 修改变量名：使用 raw_data 而不是 syn_pack
        syn_data = raw_data[:, 8:]  # 去掉前4列
        
        # 3. 后续逻辑保持不变
        num_cols = syn_data.shape[1]
        mask = np.ones(num_cols, dtype=bool)
        mask[13:18] = False  # 去掉切片后的第12、13列
    
        # 应用掩码
        syn_data = syn_data[:, mask]
    
    # 挤压维度：(N, C, 1) -> (N, C)
    if syn_data.ndim == 3:
        # 如果是 (N, 21, 1)，去掉最后一维
        if syn_data.shape[2] == 1:
            syn_data = syn_data.squeeze(2)
        # 如果是 (N, 1, 21)，去掉中间维
        elif syn_data.shape[1] == 1:
            syn_data = syn_data.squeeze(1)
            
    print(f"Synthetic Data Shape: {syn_data.shape}") # 期望是 (N, 21)
    
    # 2. 加载真实数据 (关键修改！！！)
    if csv_path.endswith('.csv'):
        df = pd.read_csv(csv_path, header=0)
        if col_names:
            # 提取前50%的特征列数据
            real_data = df[col_names].iloc[:int(len(df) * 0.5)].values.astype(np.float32)
        else:
            # 提取前50%的所有列数据
            real_data = df.iloc[:int(len(df) * 0.5)].values.astype(np.float32)
        # N_syn = syn_data.shape[0]
    
        # # 方案 A: 取真实数据的前 N 行
        # # real_data = df.iloc[:N_syn].values.astype(np.float32)
        
        # # 方案 B: 随机选一个起始点，取连续的 N 行 (推荐)
        # max_start = len(df) - N_syn
        # start_idx = np.random.randint(0, max_start) if max_start > 0 else 0
        # real_data = df.iloc[start_idx : start_idx + N_syn].values.astype(np.float32)
    elif csv_path.endswith('.npz'):
        real_npz = np.load(csv_path)
        real_data = real_npz['data'].reshape(-1, 16)

    print(f"Real Data Shape: {real_data.shape}") # 期望是 (M, 16)
    
    return real_data, syn_data

# ==========================================
# 主执行逻辑
# ==========================================
if __name__ == '__main__':
    real_path = r'E:\CMPASS\AMyProject\data\dap_tenmindata_7_202101_cleaned.csv'
    syn_path = r'E:\CMPASS\AGitHub\MC-CMSDM-Compared\weights\syn_data_test\syn_2026-03-18-14_WT_feat16.npz'
    csv_columns = [
        'MainBearingSpeedMean', 'GeneratorSpeedMean', 'MainBearingTempFrontMean', 'MainBearingTempBackMean', 
        'GearboxDEBearingTempMean', 'GearboxNDEBearingTempMean', 'GearboxOilSumpTempMean', 'GeneratorDEBearingTempMean', 
        'GeneratorNDEBearingTempMean', 'GeneratorWindingTempUMean', 'GeneratorWindingTempVMean', 'GeneratorWindingTempWMean', 
        'YawErrorMean', 'GridPhaseCurrentABMean', 'GridPhaseCurrentBCMean', 'GridPhaseCurrentCAMean'
    ]

    # 1. 获取基础文件名和保存目录
    file_name = os.path.basename(syn_path)
    save_dir = os.path.dirname(__file__)

    # 2. 提取核心标识符 (增加异常处理防止正则匹配失败)
    match = re.search(r'syn_(.*?)_WT_feat16', file_name)
    if match:
        base_string = match.group(1)
    else:
        # 如果正则没匹配到，兜底使用文件名去掉后缀
        base_string = os.path.splitext(file_name)[0]

     # 3. 自动递增标号逻辑
    final_string = base_string
    counter = 1

    # 检查文件是否存在，如果存在则循环尝试 v1, v2, v3...
    # 这里以 '_Correlation_Comparison.png' 为检测锚点
    while os.path.exists(os.path.join(save_dir, f'{final_string}_Correlation_Comparison.tif')):
        print(f"File with ID '{final_string}' exists. Incrementing version...")
        final_string = f"{base_string}_v{counter}"
        counter += 1
    
    # 4. 最终结果
    print(f"Final unique ID to use: {final_string}")

    # 1. 加载数据
    # 注意：请务必检查 load_2d_data 里的逻辑，确保 syn_data 是 (TimeSteps, Features) 形状
    real_data, syn_data = load_2d_data_sequential(syn_path, real_path, col_names=csv_columns)
    
    # 再次检查：如果是用原来的 .sample() 加载的，这里会发出警告
    print("Warning: Ensure 'real_data' is NOT randomly sampled rows if calculating ACF/Diff.")
        

    # 2. 执行评估
    evaluator = TemporalConsistencyEvaluator(real_data, syn_data, feature_names=csv_columns, string_date=final_string)
    evaluator.run_all()