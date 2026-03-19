import numpy as np
import matplotlib.pyplot as plt
import statsmodels.api as sm
from scipy.spatial.distance import euclidean
from fastdtw import fastdtw
from scipy.stats import wasserstein_distance
from sklearn.preprocessing import StandardScaler

import os

class TemporalConsistencyEvaluator:
    def __init__(self, real_data, syn_data, feature_names=None, string_date=None):
        """
        初始化评估器
        :param real_data: 真实数据 (N, D) - N为时间步/样本数, D为特征维度
        :param syn_data: 生成数据 (N, D)
        :param feature_names: 特征列名列表 (可选)
        """
        scaler = StandardScaler()
        # 使用真实数据的统计量来标准化两者
        self.real_data = scaler.fit_transform(real_data)
        self.syn_data = scaler.transform(syn_data)
        self.N, self.D = real_data.shape
        self.string_date = string_date
        self.feature_names = feature_names if feature_names else [f'Feat_{i}' for i in range(self.D)]
        
        # 确保数据长度一致，如果不一致截断到最小长度
        min_len = min(len(real_data), len(syn_data))
        self.real_data = self.real_data[:min_len]
        self.syn_data = self.syn_data[:min_len]

    def calc_acf_score(self, nlags=50, plot=True):
        """
        1. 自相关系数 (ACF) 评估
        衡量数据与其自身滞后版本的相关性，反映长程依赖。
        指标: 真实ACF曲线与生成ACF曲线的均方误差 (MSE)
        """
        print(f"\n[1/3] Calculating Autocorrelation (ACF) (Lags={nlags})...")
        acf_errors = []
        
        if plot:
            fig, axes = plt.subplots(self.D, 1, figsize=(10, 3 * self.D), constrained_layout=True)
            if self.D == 1: axes = [axes]

        for i in range(self.D):
            # 计算 ACF
            acf_real = sm.tsa.acf(self.real_data[:, i], nlags=nlags, fft=True)
            acf_syn = sm.tsa.acf(self.syn_data[:, i], nlags=nlags, fft=True)
            
            # 计算 ACF 曲线之间的 MSE (忽略 lag=0，因为恒为1)
            mse = np.mean((acf_real[1:] - acf_syn[1:]) ** 2)
            acf_errors.append(mse)
            
            if plot:
                ax = axes[i]
                ax.plot(acf_real, label='Real', color='blue', alpha=0.7)
                ax.plot(acf_syn, label='Synthetic', color='red', linestyle='--', alpha=0.7)
                ax.set_title(f"{self.feature_names[i]} - ACF MSE: {mse:.6f}")
                ax.legend()
                ax.grid(True, alpha=0.3)

        mean_acf_error = np.mean(acf_errors)
        print(f"   >>> Average ACF MSE: {mean_acf_error:.6f} (Lower is better)")
        
        if plot:
            plt.savefig(os.path.join(os.path.dirname(__file__), f'{self.string_date}_ACF.tif'), dpi=300)
            plt.close()
            print("   >>> ACF Plot saved to 'temporal_acf_comparison.tif'")
            
        return mean_acf_error

    def calc_dtw_score(self, max_samples=1000):
        """
        2. 动态时间规整 (DTW) 评估
        """
        print(f"\n[2/3] Calculating Dynamic Time Warping (DTW)...")
        dtw_distances = []
        
        # 限制计算长度
        real_subset = self.real_data[:max_samples]
        syn_subset = self.syn_data[:max_samples]
        
        # ================== 【修改开始】 ==================
        # 定义一个简单的距离函数，用于处理标量
        def scalar_dist(x, y):
            return np.abs(x - y)
            
        for i in range(self.D):
            # 方案 A (推荐): 使用自定义的标量距离函数
            # fastdtw 会传入标量值，np.abs 可以完美处理
            distance, path = fastdtw(real_subset[:, i], syn_subset[:, i], dist=scalar_dist)
            
            # 方案 B (备选): 如果非要用 euclidean，必须将数据 reshape 为 (N, 1)
            # col_real = real_subset[:, i].reshape(-1, 1)
            # col_syn = syn_subset[:, i].reshape(-1, 1)
            # distance, path = fastdtw(col_real, col_syn, dist=euclidean)
            
            # 归一化距离
            norm_distance = distance / len(path)
            dtw_distances.append(norm_distance)
        # ================== 【修改结束】 ==================

        mean_dtw = np.mean(dtw_distances)
        print(f"   >>> Average DTW Distance: {mean_dtw:.4f} (Lower is better)")
        return mean_dtw

    def calc_difference_distribution(self, plot=True):
        """
        3. 差分分布 (Difference Distribution)
        衡量序列的波动性（Volatility）和局部变化模式。
        计算一阶差分 (x_t - x_{t-1}) 的分布，并计算 Wasserstein 距离。
        """
        print(f"\n[3/3] Calculating Step-wise Difference Distribution...")
        
        # 计算一阶差分
        diff_real = np.diff(self.real_data, axis=0)
        diff_syn = np.diff(self.syn_data, axis=0)
        
        ws_distances = []
        
        if plot:
            fig, axes = plt.subplots(self.D, 1, figsize=(10, 3 * self.D), constrained_layout=True)
            if self.D == 1: axes = [axes]

        for i in range(self.D):
            # 计算差分分布的 Wasserstein 距离 (Earth Mover's Distance)
            wd = wasserstein_distance(diff_real[:, i], diff_syn[:, i])
            ws_distances.append(wd)
            
            if plot:
                ax = axes[i]
                # 绘制差分的直方图/KDE
                bins = 50
                ax.hist(diff_real[:, i], bins=bins, density=True, alpha=0.5, color='blue', label='Real Diff')
                ax.hist(diff_syn[:, i], bins=bins, density=True, alpha=0.5, color='red', label='Syn Diff')
                ax.set_title(f"{self.feature_names[i]} - Diff WD: {wd:.4f}")
                ax.legend()
                ax.grid(True, alpha=0.3)
        
        mean_wd = np.mean(ws_distances)
        print(f"   >>> Average Difference Wasserstein Dist: {mean_wd:.4f} (Lower is better)")
        
        if plot:
            plt.savefig(os.path.join(os.path.dirname(__file__), f'{self.string_date}_temporal_diff_dist.tif'), dpi=300)
            plt.close()
            print("   >>> Difference Plot saved to 'temporal_diff_dist.tif'")
            
        return mean_wd

    def run_all(self):
        print("="*40)
        print("Starting Temporal Consistency Evaluation")
        print("="*40)
        
        s1 = self.calc_acf_score()
        s2 = self.calc_dtw_score()
        s3 = self.calc_difference_distribution()
        
        print("\n" + "="*40)
        print("Summary:")
        print(f"1. ACF Error (Long-term dep): {s1:.4f}")
        print(f"2. DTW Dist  (Shape align):   {s2:.4f}")
        print(f"3. Diff WD   (Volatility):    {s3:.4f}")
        print("="*40)