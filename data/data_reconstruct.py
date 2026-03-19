import numpy as np
import pandas as pd

train_fd002_file_path = r'E:\CMPASS\AMyProject\data\train_FD002.txt'

# 原始数据数据重构
fd002_train_data = pd.read_csv(train_fd002_file_path, delimiter='\s+', header=None)
# fd002_train_data.columns = ['数据集序号', '时间记录（间隔数）', '飞行高度H', '马赫数Ma', '油门杆角度TRA', '风扇进口温度T2', '低压压气机出口温度T24', 
#                             '高压压气机出口 温度T30', '低压涡轮出口总温度T50', '风扇入口压力P2', '外涵道总压力P15', '高压压气机出口总压P30', 
#                             '未修正风扇转速NF', '未修正的核心发动机转速NC', '发动机压力比EPR', '高压压气机出口静压PS30', '燃油流量与（P30）的比值PHI', 
#                             '风扇修正转速NRF', '核心机修正转速NRC', '涵道比BPR', '燃烧室燃气比FARB', '引气焓值HT_BLEED', '风扇转速指令值NF_DMD', 
#                             '风扇修正量转速指令值PCNFR_DMD', '高压涡轮冷却空气流量W31', '低压涡轮冷却空气流量W32']

fd002_train_data.columns = ['id', 'cycle', 'setting1', 'setting2', 'setting3', 's1', 's2', 's3','s4', 's5', 's6', 's7', 's8', 's9', 's10', 's11', 's12', 's13', 's14', 's15', 's16', 's17', 's18', 's19', 's20', 's21']
feature_columns = ['id', 's2', 's3','s4', 's7', 's8', 's9',  's11', 's12', 's13', 's14', 's15', 's17', 's20', 's21']
fd002_recontruct_data = fd002_train_data[feature_columns]
fd002_recontruct_data.to_excel(r'E:\CMPASS\AMyProject\data\train_FD002_reconstruct.xlsx', index=False)
print('原始数据重构完成！')

# 生成数据重构
sys_fd002_file_path = r'E:\CMPASS\AMyProject\weights\syn_data\syn_FD002_DiffUnet_48ddpm.npz'
sys_fd002_data = np.load(sys_fd002_file_path)
sys_fd002_df = pd.DataFrame(sys_fd002_data['data'][0, :, :])
sys_fd002_df.columns = [col for col in feature_columns if col != 'id']
sys_fd002_df.to_excel(r'E:\CMPASS\AMyProject\data\Health_fd002_reconstruct.xlsx', index=False)
print('生成数据输出完成！')
