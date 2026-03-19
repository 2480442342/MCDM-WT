import pandas as pd

def extract_columns(input_file, output_file=None):
    # 定义列名
    columns = ['id', 'cycle', 'setting1', 'setting2', 'setting3', 's1', 's2', 's3',
               's4', 's5', 's6', 's7', 's8', 's9', 's10', 's11', 's12', 's13', 
               's14', 's15', 's16', 's17', 's18', 's19', 's20', 's21']
    
    # 读取数据文件
    df = pd.read_csv(input_file, sep=' ', header=None, index_col=False, names=columns)
    # print(df.head())  # 打印前5行数据
    
    # 按id分组并提取每组前5%的cycle记录
    extracted = df.groupby('id').apply(lambda group: group.head(int(len(group) * 0.1))).reset_index(drop=True)
    extracted.set_index('id', inplace=True, drop=False)  # 将'id'列设置为索引
    
    # 输出结果
    if output_file:
        extracted.to_csv(output_file, index=False, header=True)
    return extracted

if __name__ == "__main__":
    # 示例用法
    input_file = r"E:\CMPASS\AMyProject\data\train_FD002.txt"
    # output_file = "extracted_columns.csv"
    
    result = extract_columns(input_file)
    print(f"提取了每个id组前5%的cycle记录:")
    print(result)
