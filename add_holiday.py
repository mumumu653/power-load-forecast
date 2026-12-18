import pandas as pd

# ==========================================
# 1. 定义节假日（2016年7月-2018年7月）
# ==========================================
holiday_list = [
    ('2016-09-15', '2016-09-17'),  # 中秋
    ('2016-10-01', '2016-10-07'),  # 国庆
    ('2016-12-31', '2017-01-02'),  # 元旦
    ('2017-01-27', '2017-02-02'),  # 春节
    ('2017-04-02', '2017-04-04'),  # 清明
    ('2017-04-29', '2017-05-01'),  # 劳动节
    ('2017-05-28', '2017-05-30'),  # 端午
    ('2017-10-01', '2017-10-08'),  # 国庆+中秋
    ('2017-12-30', '2018-01-01'),  # 元旦
    ('2018-02-15', '2018-02-21'),  # 春节
    ('2018-04-05', '2018-04-07'),  # 清明
    ('2018-04-29', '2018-05-01'),  # 劳动节
    ('2018-06-16', '2018-06-18'),  # 端午
]
holiday_list = [(pd.to_datetime(start), pd.to_datetime(end)) 
                for start, end in holiday_list]

# ==========================================
# 2. 计算"到最近节假日的天数"（连续值）
# ==========================================
def get_holiday_distance(date):
    """返回该日期到最近节假日的天数：0=当天是节假日，负=节前，正=节后"""
    min_dist = 999
    for start, end in holiday_list:
        if start <= date <= end:
            return 0  # 当天是节假日
        
        # 计算到该节假日区间的距离
        if date < start:  # 节假日还没到（节前）
            dist = (start - date).days
        else:  # 节假日已经过了（节后）
            dist = (date - end).days
        
        if abs(dist) < abs(min_dist):
            min_dist = dist if date < start else dist
    return min_dist if min_dist != 999 else 0

# ==========================================
# 3. 批量循环处理所有的数据集
# ==========================================
datasets = ['ETTh1', 'ETTh2', 'ETTm1', 'ETTm2']

for dataset_name in datasets:
    try:
        file_path = f'./dataset/ETT-small/{dataset_name}.csv'
        print(f"\n 正在处理: {dataset_name}.csv ...")
        
        # 读取原始数据
        df = pd.read_csv(file_path)
        df['date'] = pd.to_datetime(df['date'])
        
        # 应用函数生成新列
        df['holiday_distance'] = df['date'].apply(get_holiday_distance)
        
        # 保存到正确位置
        save_path = f'./dataset/ETT-small/{dataset_name}_holiday_distance.csv'
        df.to_csv(save_path, index=False)
        print(f" 新文件已保存：{save_path}")
        
    except FileNotFoundError:
        print(f" 找不到文件: {file_path}，跳过。")
    except Exception as e:
        print(f" 处理 {dataset_name} 时出错: {e}")

print("\n 所有数据集处理完毕！")