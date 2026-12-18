import numpy as np
import matplotlib.pyplot as plt
import os

# ============================================================
# 0. 设置中文字体（解决中文乱码）
# ============================================================
# Windows 系统字体路径
plt.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei', 'Arial Unicode MS']
plt.rcParams['axes.unicode_minus'] = False  # 解决负号显示问题

# ============================================================
# 1. 文件夹名配置（已根据你的截图填好）
# ============================================================
# 新数据（引入节假日距离特征）—— 对应论文表4-2
new_folders = {
    'DLinear': 'long_term_forecast_ETTh1_96_96_DLinear_ETTh1_ftMS_sl96_ll48_pl96_dm512_nh8_el1_dl1_df2048_expand2_dc4_fc1_ebtimeF_dtTrue_Exp_0',
    'PatchTST': 'long_term_forecast_ETTh1_96_96_PatchTST_ETTh1_ftMS_sl96_ll48_pl96_dm512_nh16_el3_dl1_df2048_expand2_dc4_fc1_ebtimeF_dtTrue_Exp_0',
    'Transformer': 'long_term_forecast_ETTh1_96_96_Transformer_ETTh1_ftMS_sl96_ll48_pl96_dm512_nh8_el3_dl1_df2048_expand2_dc4_fc1_ebtimeF_dtTrue_Exp_0'
}

# 旧数据（原始ETTh1）—— 对应论文表4-1
old_folders = {
    'DLinear': 'long_term_forecast_test_DLinear_ETTh1_ftM_sl96_ll48_pl96_dm512_nh8_el2_dl1_df2048_expand2_dc4_fc1_ebtimeF_dtTrue_Exp_0',
    'PatchTST': 'long_term_forecast_test_PatchTST_ETTh1_ftM_sl96_ll48_pl96_dm512_nh8_el2_dl1_df2048_expand2_dc4_fc1_ebtimeF_dtTrue_Exp_0',
    'Transformer': 'long_term_forecast_test_Transformer_ETTh1_ftM_sl96_ll48_pl96_dm512_nh8_el3_dl1_df2048_expand2_dc4_fc1_ebtimeF_dtTrue_Exp_0'
}

# ============================================================
# 2. 读取数据函数
# ============================================================
def load_pred_true(folder_name):
    """从results目录下读取pred.npy和true.npy"""
    pred_path = os.path.join('results', folder_name, 'pred.npy')
    true_path = os.path.join('results', folder_name, 'true.npy')
    
    if not os.path.exists(pred_path):
        raise FileNotFoundError(f"找不到文件: {pred_path}")
    if not os.path.exists(true_path):
        raise FileNotFoundError(f"找不到文件: {true_path}")
    
    pred = np.load(pred_path)
    true = np.load(true_path)
    return pred, true

def get_first_sample(pred, true):
    """取第一个测试样本的第一个预测维度"""
    if pred.ndim == 3:
        pred_sample = pred[0, :, 0]
    else:
        pred_sample = pred[0, :]
    
    if true.ndim == 3:
        true_sample = true[0, :, 0]
    else:
        true_sample = true[0, :]
    
    return pred_sample, true_sample

# ============================================================
# 3. 画图函数
# ============================================================
def plot_comparison(all_preds, true_values, model_names, title, save_name, colors=None):
    """绘制多模型预测曲线对比图"""
    plt.figure(figsize=(12, 5))
    
    # 默认颜色
    if colors is None:
        colors = ['#1f77b4', '#ff7f0e', '#2ca02c']  # 蓝、橙、绿
    
    # 画真实值（黑色粗线）
    plt.plot(true_values[0], 'k-', linewidth=2.5, label='真实值')
    
    # 画各模型预测值
    for i, (name, pred) in enumerate(zip(model_names, all_preds)):
        plt.plot(pred, '--', linewidth=1.8, color=colors[i], label=name)
    
    plt.xlabel('时间步 (小时)', fontsize=12)
    plt.ylabel('负荷值 (归一化后)', fontsize=12)
    plt.title(title, fontsize=14)
    plt.legend(loc='best', fontsize=11)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    
    plt.savefig(save_name, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"✅ 已保存: {save_name}")

# ============================================================
# 4. 主程序：生成两张图
# ============================================================
def main():
    model_names = ['DLinear', 'Transformer', 'PatchTST']
    
    # ---- 图1：原始数据 ----
    print("📊 正在读取原始数据...")
    preds_old = []
    true_old = None
    for name in model_names:
        try:
            pred, true = load_pred_true(old_folders[name])
            pred_sample, true_sample = get_first_sample(pred, true)
            preds_old.append(pred_sample)
            if true_old is None:
                true_old = true_sample
        except FileNotFoundError as e:
            print(f"⚠️ 跳过 {name}（原始数据文件夹不存在）")
    
    if len(preds_old) == 3 and true_old is not None:
        plot_comparison(
            preds_old, 
            [true_old] * 3, 
            model_names, 
            '各模型预测曲线对比 (原始ETTh1数据)',
            'prediction_original.png'
        )
    else:
        print("❌ 原始数据不足，无法生成图1")
    
    # ---- 图2：引入节假日距离特征 ----
    print("📊 正在读取节假日特征数据...")
    preds_new = []
    true_new = None
    for name in model_names:
        try:
            pred, true = load_pred_true(new_folders[name])
            pred_sample, true_sample = get_first_sample(pred, true)
            preds_new.append(pred_sample)
            if true_new is None:
                true_new = true_sample
        except FileNotFoundError as e:
            print(f"⚠️ 跳过 {name}（节假日特征数据文件夹不存在）")
    
    if len(preds_new) == 3 and true_new is not None:
        plot_comparison(
            preds_new, 
            [true_new] * 3, 
            model_names, 
            '各模型预测曲线对比 (引入节假日距离特征)',
            'prediction_holiday.png'
        )
    else:
        print("❌ 节假日特征数据不足，无法生成图2")
    
    print("\n🎉 绘图完成！生成的文件：")
    print("  - prediction_original.png   ← 对应论文表4-1")
    print("  - prediction_holiday.png    ← 对应论文表4-2")

if __name__ == '__main__':
    main()