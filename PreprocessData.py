import pandas as pd
import numpy as np

from args import args
import data.CMAPSSinLossRUL as CMAPSSDataset  # 导入CMAPSS数据集模块

def read_label(file_path, id_num):
    # 读取数据文件，使用空格作为分隔符
    label_data = pd.read_csv(file_path, sep=r'\s+', header=None, index_col=False)
    label_data.columns = args.columns  # 设置列名

    # 初始化CMAPSS数据集
    CMAPSSDataset.CMAPSSDataset(fd_number=args.dataset, sequence_length=args.window_size, deleted_engine=[1000])

    # 选择特定id的数据并进行归一化
    selected_label_data = label_data[label_data['id'] == id_num][args.settings_columns].values
    selected_label_data = (selected_label_data - args.min_label) / (args.max_label - args.min_label + 1e-6)
    print('max_label', args.max_label)  # [ 42.008   0.842 100.   ]
    print('min_label', args.min_label)  # [ 0.  0. 60.]

    # 将数据转换为numpy数组 
    label_array = selected_label_data.astype(np.float32)

    return label_array



if __name__ == "__main__":
    file_path = r'E:\CMPASS\AMyProject\data\train_FD002.txt'
    id_num = 1
    label_id_1 = read_label(file_path, id_num)
    # print('label_id_1.shape', label_id_1.shape)  # Print the shape of the label data    
    # print('label_id_1', label_id_1)  # Print the label data
    label_id_1_df = pd.DataFrame(label_id_1)
    label_id_1_df.to_csv(r'E:\CMPASS\AMyProject\data\label_id_1.csv', index=False, header=args.settings_columns)  # Save the label data to a CSV file
