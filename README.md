# CMAPSS 剩余使用寿命预测项目

## 项目概述
本项目基于CMAPSS数据集，使用扩散模型和LSTM网络进行剩余使用寿命（RUL）预测。项目包含数据预处理、模型训练、评估等完整流程。

## 主要模块说明

### 1. 扩散模型模块 (DiffusionFreeGuidence/)
- 实现多种扩散模型架构
- 支持条件扩散过程
- 提供训练和采样接口

### 2. 评估模块
- 分类评估 (eva_classifier.py)
- 回归评估 (eva_regressor.py) 
- 距离度量 (eva_distance.py)

### 3. 数据模块 (data/)
- CMAPSS数据集加载
- 数据预处理
- 序列数据生成

### 4. 模型模块 (models/)
- LSTM网络实现

### 5. 工具模块 (utils.py)
- 数据迭代器
- 学习率调整
- 评估指标计算

## 代码文件功能说明

### 核心文件
- MainCondition.py (主条件模块)
  - 输入：模型配置参数、训练数据
  - 输出：训练好的模型、评估结果
  - 功能：主程序入口，协调训练和评估流程

- Scheduler.py (调度器模块)
  - 输入：优化器、学习率参数
  - 输出：调整后的学习率
  - 功能：实现学习率warmup和衰减策略

- args.py (参数配置模块)
  - 输入：命令行参数
  - 输出：配置对象
  - 功能：统一管理模型和训练参数

### 数据相关
- data/CMAPSSDataset.py (CMAPSS数据集模块)
  - 输入：原始CMAPSS数据文件
  - 输出：预处理后的训练/测试数据
  - 功能：加载和预处理CMAPSS数据集

- data/data_process.py (数据处理模块)
  - 输入：原始数据文件
  - 输出：序列化数据
  - 功能：将原始数据转换为模型可用的序列格式

### 模型相关  
- models/LSTM.py (LSTM模型模块)
  - 输入：时间序列数据
  - 输出：预测结果
  - 功能：实现LSTM网络结构

- DiffusionFreeGuidence/ (扩散模型模块)
  - 输入：噪声数据、条件信息
  - 输出：去噪后的数据
  - 功能：实现多种扩散模型架构

### 评估相关
- eva_classifier.py (分类评估模块)
  - 输入：真实标签、预测结果
  - 输出：分类准确率
  - 功能：评估生成数据的分类性能

- eva_regressor.py (回归评估模块)
  - 输入：真实值、预测值
  - 输出：RMSE等回归指标
  - 功能：评估生成数据的回归性能

- eva_distance.py (距离评估模块)
  - 输入：两组时间序列数据
  - 输出：DTW/FD距离
  - 功能：计算时间序列之间的距离度量

## 自定义运行配置

1. 修改args.py中的参数：
   - dataset: 选择数据集 (FD001-FD004)
   - sequence_length: 序列长度
   - batch_size: 批大小
   - learning_rate: 学习率
   - epochs: 训练轮数

2. 修改训练脚本script/train_FD0013.sh：
   - 调整GPU设置
   - 修改模型参数

3. 数据准备：
   - 将CMAPSS数据集放入data/目录
   - 确保数据文件命名正确：
     - train_FD00x.txt
     - test_FD00x.txt
     - RUL_FD00x.txt

## 训练和评估

1. 训练模型：
```bash
bash script/train_FD0013.sh
```

2. 评估模型：
- 分类性能: python eva_classifier.py
- 回归性能: python eva_regressor.py
- 距离度量: python eva_distance.py

3. 可视化：
- 使用Wandb查看训练曲线
- 结果保存在wandb/目录

## 注意事项
1. 确保安装所有依赖：
```bash
pip install -r requirements.txt
```

2. 首次运行前需要准备数据：
```bash
python data/data_process.py
```

3. 推荐使用GPU训练，可在args.py中设置device参数
