# eva_regressor.py 说明文档

## 文件概述
该文件实现了一个基于LSTM的回归模型训练和评估框架，主要用于时间序列数据的预测任务。主要功能包括模型训练、评估和预测评分。

## 主要功能

### 1. train(config, model, train_iter, dev_iter, test_iter=None)
- 功能：训练回归模型
- 参数：
  - config: 配置对象，包含模型训练参数
  - model: 要训练的模型
  - train_iter: 训练数据迭代器
  - dev_iter: 验证数据迭代器
  - test_iter: 测试数据迭代器（可选）
- 返回值：最佳测试集损失值和评分

### 2. evaluate(model, data_iter)
- 功能：评估模型性能
- 参数：
  - model: 要评估的模型
  - data_iter: 数据迭代器
- 返回值：RMSE值和评分

### 3. predictive_score_metrics(config, ori_data, generated_data)
- 功能：计算预测评分指标
- 参数：
  - config: 配置对象
  - ori_data: 原始数据
  - generated_data: 生成的数据
- 返回值：最佳测试集损失值和评分

## 主要流程
1. 数据预处理：对输入数据进行特征选择和维度调整
2. 数据集划分：将数据划分为训练集、验证集和测试集
3. 模型训练：使用Adam优化器训练LSTM模型
4. 模型评估：在验证集和测试集上评估模型性能
5. 结果记录：使用wandb记录训练过程指标

## 依赖项
- torch
- numpy
- data.CMAPSSDataset
- utils模块中的工具函数
- models.LSTM模块中的LSTM模型
- args模块中的配置参数
- wandb（用于实验跟踪）

## 使用方法
1. 配置模型参数（通过args.py）
2. 准备数据（使用CMAPSSDataset）
3. 调用predictive_score_metrics函数进行模型训练和评估

## 注意事项
- 训练过程中会自动保存最佳模型
- 使用early stopping机制防止过拟合
- 学习率会随着训练过程衰减
