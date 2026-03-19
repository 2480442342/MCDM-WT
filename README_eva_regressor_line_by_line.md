# eva_regressor.py 逐行代码说明

## 导入模块
```python
import torch  # 导入PyTorch深度学习框架
import data.CMAPSSDataset as CMAPSSDataset  # 导入CMAPSS数据集处理模块
from torch.utils.data import DataLoader,TensorDataset,random_split  # 导入数据加载和处理工具
import numpy as np  # 导入科学计算库
from utils import get_time_dif,score_calculate,adjust_learning_rate,adjust_learning_rate_decay,rmse  # 导入自定义工具函数
import time  # 导入时间模块
import torch.nn.functional as F  # 导入PyTorch的神经网络函数
from models.LSTM  import Config,LSTM  # 导入LSTM模型配置和实现
from args import args  # 导入参数配置
import wandb  # 导入实验跟踪工具
```

## train函数
```python
def train(config, model, train_iter, dev_iter, test_iter=None):
    # 打印模型配置信息
    print('model_name:{}  learning_rate:{}  window_size:{}  embedding:{}  '.format(
        config.model_name, config.lr, config.window_size, config.embedding)) 
    
    start_time = time.time()  # 记录训练开始时间
    best_epoch = 15  # 初始化最佳epoch
    best_loss = float('inf')  # 初始化最佳损失值为正无穷
    
    # 定义Adam优化器
    optimizer = torch.optim.Adam(model.parameters(), lr = config.lr)
    
    # 开始训练循环
    for epoch in range(config.eva_epoch):
        model.train()  # 设置模型为训练模式
        count,train_loss,dev_loss = 0,0,0  # 初始化计数器、训练损失和验证损失
        
        # 调整学习率
        lr = adjust_learning_rate_decay(optimizer,optimizer, epoch, config.lr)
        
        # 打印当前epoch信息
        print('\nEpoch [{}/{}]'.format(epoch + 1, config.eva_epoch))
        
        # 遍历训练数据
        for i, (trains, labels) in enumerate(train_iter):
            model.train()  # 确保模型处于训练模式
            outputs = model(trains)  # 前向传播
            model.zero_grad()  # 清空梯度
            loss = F.mse_loss(outputs, labels)  # 计算MSE损失
            train_loss += loss  # 累加训练损失
            loss.backward()  # 反向传播
            optimizer.step()  # 更新参数
            count += 1  # 更新计数器
            
            # 每训练1/5个epoch进行一次评估
            if count % (len(train_iter) // 5) == 0:                
                train_loss = train_loss.detach().cpu()/(len(train_iter) // 5)  # 计算平均训练损失
                dev_loss, _ =  evaluate( model, dev_iter)  # 评估验证集
                test_loss, score_total = evaluate( model, test_iter)  # 评估测试集
                time_dif = get_time_dif(start_time)  # 计算时间差
                
                # 打印训练信息
                print('Learning Rate:{:.3e}   Train_Loss:{:.3f}   Dev_loss:{:.3f}   Test_Loss:{:.3f}   Score:{:.3f}   Time:{}'.format(lr, np.sqrt(train_loss),\
                                                                                                            dev_loss, test_loss, score_total, time_dif) )
                # 记录训练指标
                wandb.log({"Reg_train_Loss":train_loss, "Reg_test_Loss":test_loss})
                train_loss = 0  # 重置训练损失
                
                # 如果测试损失改善且epoch大于5，保存最佳模型
                if test_loss < best_loss and epoch > 5:
                    best_loss = test_loss
                    best_epoch = epoch
                    best_test_loss,best_score = test_loss, score_total 
                    torch.save(model, config.save_path)  # 保存模型
                    print('*******imporove!!!********')
        
        # 早停机制：如果连续10个epoch没有改进，停止训练
        if epoch - best_epoch >= 10:
            print('*******STOP!!!********')
            break      
    
    # 打印最佳结果
    print('best_test_loss:{}  best_score:{}  '.format(best_test_loss,best_score)) 
    return best_test_loss, best_score
```

## evaluate函数
```python
def evaluate(model, data_iter):
    model.eval()  # 设置模型为评估模式
    loss_total,score = 0, 0  # 初始化总损失和评分
    predict_all = np.array([], dtype=int)  # 初始化预测结果数组
    labels_all = np.array([], dtype=int)  # 初始化标签数组
    
    # 禁用梯度计算
    with torch.no_grad():
        # 遍历数据
        for texts, labels in data_iter:
            outputs = model(texts)  # 前向传播
            loss = F.mse_loss(outputs, labels)  # 计算MSE损失
            loss_total += loss  # 累加损失
            labels = labels.detach().cpu()  # 将标签移到CPU
            predic = outputs.cpu()  # 将预测结果移到CPU
            labels_all = np.append(labels_all, labels)  # 收集标签
            predict_all = np.append(predict_all, predic)  # 收集预测结果
    
    # 计算评分和RMSE
    score = score_calculate(predict_all, labels_all)
    rmse1 = rmse(predict_all,labels_all)
    return rmse1, score / len(predict_all)   
```

## predictive_score_metrics函数
```python
def predictive_score_metrics(config, ori_data, generated_data):
    # 准备训练和测试数据
    train_data,train_label =  torch.tensor(generated_data['data']),  torch.tensor(generated_data['label'])
    test_data,test_label = ori_data['data'].clone().detach(),  ori_data['label'].clone().detach()

    # 打印数据形状
    print("train_data.shape",train_data.shape)
    print("test_data.shape",test_data.shape)  

    # 特征选择
    if train_data.shape[-1] == 21:
        train_data = train_data[:,:,[1, 2, 3, 6, 7, 8, 10, 11, 12, 13, 14, 16, 19, 20]]
    if test_data.shape[-1] == 21:
        test_data = test_data[:,:,[1, 2, 3, 6, 7, 8, 10, 11, 12, 13, 14, 16, 19, 20]]
    
    # 创建数据集
    train_dataset = TensorDataset(train_data.to(config.device), train_label.to(config.device))
    data_len = len(train_dataset)
    train_dataset, dev_dataset = random_split(train_dataset, [int(data_len*0.8), data_len - int(data_len*0.8)])

    # 创建数据加载器
    train_iter = DataLoader(dataset=train_dataset, batch_size=256, shuffle=True)
    dev_iter = DataLoader(dataset=dev_dataset, batch_size=64, shuffle=True)
    test_dataset = TensorDataset(test_data.to(config.device), test_label.to(config.device))
    test_iter = DataLoader(dataset=test_dataset, batch_size=2048, shuffle=False)    
    
    # 配置模型参数
    config.input_size = 14
    config.output_size = 1
    
    # 创建并训练LSTM模型
    model = LSTM(config).to(config.device)
    best_test_loss, best_score = train(config, model, train_iter, dev_iter, test_iter)
    return best_test_loss, best_score
```

## 主程序
```python
if __name__ == '__main__':
    # 设置数据集
    args.dataset = 'FD001'
    
    # 加载生成的数据
    loaded_data = np.load('./weights/syn_data/syn_'+ args.dataset+'_'+ args.model_name+'_'+str(48) +'.npz')
    
    # 加载CMAPSS数据集
    datasets = CMAPSSDataset.CMAPSSDataset(fd_number=args.dataset, sequence_length=48,deleted_engine=[1000])
    
    # 获取训练数据
    train_data = datasets.get_train_data()
    train_data,train_label = datasets.get_feature_slice(train_data), datasets.get_label_slice(train_data)
    
    # 计算预测评分指标
    predictive_score_metrics(args, {'data':train_data,'label':train_label}, loaded_data)
