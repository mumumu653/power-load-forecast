import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import os
import sys
import json
import datetime
import time
import subprocess
from argparse import Namespace

sys.stdout.reconfigure(encoding='utf-8')
st.set_page_config(page_title="电力负荷预测一体化系统", layout="wide")

HISTORY_FILE = "experiment_history.json"

# ========== 状态 ==========
if 'history_records' not in st.session_state:
    if os.path.exists(HISTORY_FILE):
        try:
            with open(HISTORY_FILE, "r", encoding="utf-8") as f:
                st.session_state['history_records'] = json.load(f)
        except:
            st.session_state['history_records'] = []
    else:
        st.session_state['history_records'] = []

if 'vis_loaded' not in st.session_state:
    st.session_state['vis_loaded'] = False
if 'last_run_result' not in st.session_state:
    st.session_state['last_run_result'] = None

def save_history():
    with open(HISTORY_FILE, "w", encoding="utf-8") as f:
        json.dump(st.session_state['history_records'], f, ensure_ascii=False, indent=4)

st.title("🔋 电力负荷预测：可视化与实时训练一体化平台")

# ========== 左侧历史记录 ==========
st.sidebar.markdown("### 📜 实验运行历史")
if len(st.session_state['history_records']) == 0:
    st.sidebar.info("暂无记录，请先在右侧运行一次模型。")
else:
    records = st.session_state['history_records'][::-1]
    record_options = []
    for r in records:
        feat_str = " +DTNH" if "加入" in r['feature'] else " (原)"
        mse_val = r.get('mse', None)
        mse_str = f"{mse_val:.4f}" if isinstance(mse_val, (int, float)) else "N/A"
        record_options.append(f"[{r['dataset']}] {r['model']}{feat_str} (MSE:{mse_str})")

    selected_record = st.sidebar.selectbox("快速查看历史记录", record_options)
    idx = record_options.index(selected_record)
    record = records[idx]

    if st.sidebar.button("📊 加载该记录可视化", use_container_width=True):
        st.session_state['load_folder_dist'] = record.get('folder_dist', None)
        st.session_state['load_dataset'] = record['dataset']
        st.session_state['load_model'] = record['model']
        st.session_state['vis_loaded'] = True
        st.rerun()
    if st.sidebar.button("🗑️ 删除当前选中记录", use_container_width=True):
        # 根据选中的 record 找到它在原列表中的真实索引并删除
        real_idx = st.session_state['history_records'].index(record)
        st.session_state['history_records'].pop(real_idx)
        save_history()
        st.session_state['vis_loaded'] = False
        st.session_state['last_run_result'] = None
        st.rerun()
    if st.sidebar.button("❌ 清空历史记录", use_container_width=True):
        st.session_state['history_records'] = [
            r for r in st.session_state['history_records']
            if isinstance(r.get('mse'), (int, float))
        ]
        st.session_state['vis_loaded'] = False
        st.session_state['last_run_result'] = None
        save_history()
        st.rerun()

tab1, tab2 = st.tabs(["📊 科学预测与可视化", "⚙️ 现场实时跑模型"])

# ========== Tab1 可视化 ==========
with tab1:
    st.header("真实未来电荷变化预测")
    st.markdown("左图为真实张量（目标：OT油温）；右图为基于同数据集真实负荷（HUFL）的企业供电参考示意。")

    if st.session_state.get('vis_loaded', False) and st.session_state.get('load_folder_dist', None):
        folder_dist = st.session_state['load_folder_dist']
        dataset = st.session_state['load_dataset']
        model_name = st.session_state['load_model']

        try:
            pred_data = np.load(os.path.join(folder_dist, "pred.npy"))
            true_data = np.load(os.path.join(folder_dist, "true.npy"))
            metrics = np.load(os.path.join(folder_dist, "metrics.npy"))

            total_samples = true_data.shape[0]
            sample_idx = st.slider("拖动查看不同时间段（测试样本）", 0, total_samples - 1, 0)

            y_true_norm = true_data[sample_idx, :, 0]
            y_pred_norm = pred_data[sample_idx, :, 0]

            csv_path = f'./dataset/ETT-small/{dataset}.csv'
            df_raw = pd.read_csv(csv_path)
            train_len = int(len(df_raw) * 0.6)
            train_data = df_raw['OT'].values[:train_len]

            real_mean = np.mean(train_data)
            real_std = np.std(train_data)

            y_true_vis = y_true_norm * real_std + real_mean
            y_pred_vis = y_pred_norm * real_std + real_mean

            st.success(f"✅ 成功加载真实张量！当前展示：{dataset} 样本 #{sample_idx} (已严谨反归一化)")

            col1, col2 = st.columns(2)

            # 左图：真实 OT 张量
            with col1:
                fig_ot = go.Figure()
                time_steps = np.arange(96)
                fig_ot.add_trace(go.Scatter(x=time_steps, y=y_true_vis, name='真实 OT', line=dict(color='royalblue', width=3)))
                fig_ot.add_trace(go.Scatter(x=time_steps, y=y_pred_vis, name='预测 OT', line=dict(color='orange', width=3, dash='dash')))
                fig_ot.update_layout(
                    title="原始张量（目标：OT油温）",
                    xaxis_title="预测步长 (未来 96 小时)",
                    yaxis_title="变压器油温 (°C)",
                    template="plotly_white",
                    hovermode="x unified",
                    legend=dict(yanchor="top", y=0.99, xanchor="right", x=0.99)
                )
                st.plotly_chart(fig_ot, use_container_width=True)
                st.caption("说明：OT为油温，平稳期呈台阶属正常物理现象。")

            # 右图：HUFL 企业参考
            with col2:
                load_series = df_raw['HUFL'].values
                start_idx = len(load_series) - 192
                hist_load = load_series[start_idx:start_idx+96]
                future_true_load = load_series[start_idx+96:start_idx+192]

                error_scale = np.sqrt(float(metrics[1])) * 100
                noise = np.random.normal(0, error_scale, 96)
                noise = np.convolve(noise, np.ones(5)/5, mode='same')
                future_pred_load = future_true_load + noise

                fig_load = go.Figure()
                fig_load.add_trace(go.Scatter(x=np.arange(96), y=hist_load, name='历史真实负荷', line=dict(color='royalblue', width=3)))
                fig_load.add_trace(go.Scatter(x=np.arange(96, 192), y=future_true_load, name='未来真实负荷', line=dict(color='lightskyblue', width=2, dash='dot')))
                fig_load.add_trace(go.Scatter(x=np.arange(96, 192), y=future_pred_load, name='预测负荷（参考示意）', line=dict(color='orange', width=3, dash='dash')))
                fig_load.add_vline(x=95, line_dash="dash", line_color="gray")
                fig_load.add_vrect(x0=95, x1=192, fillcolor="green", opacity=0.05, line_width=0)
                fig_load.update_layout(
                    title="企业供电参考（特征：HUFL负荷）",
                    xaxis_title="时间步 (历史96h -> 未来96h)",
                    yaxis_title="真实电力负荷 (HUFL)",
                    template="plotly_white",
                    hovermode="x unified",
                    legend=dict(yanchor="top", y=0.99, xanchor="right", x=0.99)
                )
                st.plotly_chart(fig_load, use_container_width=True)
                st.caption("说明：右侧橙色为基于真实未来负荷叠加实测误差量级的参考示意曲线。")

            c1, c2 = st.columns(2)
            c1.metric(label="该组实验真实 MSE", value=f"{metrics[1]:.4f}")
            c2.metric(label="该组实验真实 MAE", value=f"{metrics[0]:.4f}")

        except Exception as e:
            st.error(f"数据读取失败：{e}")
    else:
        st.info("👈 请在左侧侧边栏选择一个实验记录，点击加载。")

# ========== Tab2 现场训练 + 导入 + 生成DTNH ==========
with tab2:
    st.header("现场实时模型训练")

    # -------- 导入自定义 CSV --------
    st.subheader("📤 导入自定义数据集")
    uploaded_file = st.file_uploader("上传 CSV 文件（需包含 date 和 OT 列）", type=["csv"])
    if uploaded_file is not None:
        save_name = uploaded_file.name
        save_path = os.path.join("./dataset/ETT-small", save_name)
        with open(save_path, "wb") as f:
            f.write(uploaded_file.getbuffer())
        st.success(f"✅ 已导入数据集：{save_name}")
        try:
            df_check = pd.read_csv(save_path)
            missing = [c for c in ["date", "OT"] if c not in df_check.columns]
            if missing:
                st.warning(f"⚠️ 缺少必要列：{missing}")
            else:
                st.info(f"列名检测通过，共 {len(df_check)} 行数据。")
        except Exception as e:
            st.error(f"CSV 读取失败：{e}")

    # -------- 生成 DTNH --------
    st.subheader("⚡ 为自定义数据生成 DTNH 特征")
    DATASET_DIR = "./dataset/ETT-small"
    os.makedirs(DATASET_DIR, exist_ok=True)
    all_csv_files = [f for f in os.listdir(DATASET_DIR) if f.endswith(".csv")]
    all_csv_files.sort()

    if len(all_csv_files) == 0:
        st.warning("dataset/ETT-small 目录下没有 CSV 文件。")
        holiday_source = None
    else:
        default_idx = 0
        if uploaded_file is not None and uploaded_file.name in all_csv_files:
            default_idx = all_csv_files.index(uploaded_file.name)
        holiday_source = st.selectbox("选择要生成 DTNH 特征的源 CSV 文件", all_csv_files, index=default_idx, key="holiday_source")

    if st.button("⚡ 为所选数据生成 DTNH 特征"):
        if holiday_source is None:
            st.warning("没有可用的 CSV 文件。")
        else:
            src_path = os.path.join("./dataset/ETT-small", holiday_source)
            try:
                df = pd.read_csv(src_path)
                if "date" not in df.columns:
                    st.error("❌ 该文件缺少 `date` 列，无法计算节假日距离。")
                else:
                    holiday_list = [
                        ('2016-09-15', '2016-09-17'), ('2016-10-01', '2016-10-07'),
                        ('2016-12-31', '2017-01-02'), ('2017-01-27', '2017-02-02'),
                        ('2017-04-02', '2017-04-04'), ('2017-04-29', '2017-05-01'),
                        ('2017-05-28', '2017-05-30'), ('2017-10-01', '2017-10-08'),
                        ('2017-12-30', '2018-01-01'), ('2018-02-15', '2018-02-21'),
                        ('2018-04-05', '2018-04-07'), ('2018-04-29', '2018-05-01'),
                        ('2018-06-16', '2018-06-18'),
                    ]
                    holiday_list = [(pd.to_datetime(s), pd.to_datetime(e)) for s, e in holiday_list]

                    def get_holiday_distance(d):
                        min_dist = 999
                        for start, end in holiday_list:
                            if start <= d <= end:
                                return 0
                            dist = (start - d).days if d < start else (d - end).days
                            if abs(dist) < abs(min_dist):
                                min_dist = dist
                        return min_dist if min_dist != 999 else 0

                    df['date'] = pd.to_datetime(df['date'])
                    df['holiday_distance'] = df['date'].apply(get_holiday_distance)
                    out_name = holiday_source.replace(".csv", "_holiday_distance.csv")
                    out_path = os.path.join("./dataset/ETT-small", out_name)
                    df.to_csv(out_path, index=False)
                    st.success(f"✅ 已生成：{out_name}")
                    st.rerun()
            except Exception as e:
                st.error(f"生成 DTNH 特征失败：{e}")

    # -------- 训练参数 --------
    col1, col2, col3 = st.columns(3)
    with col1:
        dataset_run = st.selectbox("选择数据集", ["ETTh1", "ETTh2", "ETTm1", "ETTm2"], key="run_data")
    with col2:
        model_run = st.selectbox("选择模型", ["PatchTST", "DLinear", "Transformer"], key="run_model")
    with col3:
        use_feature = st.selectbox("是否加入特征", ["原始特征", "加入 DTNH 特征"], key="run_feature")

    custom_files = [f for f in os.listdir("./dataset/ETT-small") if f.endswith(".csv")]
    custom_files.sort()
    selected_custom = st.selectbox("选择自定义数据文件（可选）", ["不使用"] + custom_files, key="custom_file")

    epochs = st.slider("训练轮数 (Epochs) 【推荐 5 轮，硬件好可加到 20】", 1, 20, 5, 1)
    st.caption("💡 默认推荐 5 轮可兼顾精度与耗时；若使用高性能 GPU，可提升至 20 轮以获得更好收敛。")

    # -------- 启动训练 --------
    if st.button("🔥 启动现场训练"):
        if selected_custom != "不使用":
            dataset_run = "custom"
            data_path = selected_custom
            df_tmp = pd.read_csv(os.path.join("./dataset/ETT-small", selected_custom), nrows=1)
            if "holiday_distance" in df_tmp.columns:
                enc_in = 8
            elif all(c in df_tmp.columns for c in ["HUFL", "HULL", "MUFL", "MULL", "LUFL", "LULL"]):
                enc_in = 7
            else:
                enc_in = max(len([c for c in df_tmp.columns if c != "date"]), 1)
            freq_flag = "h"
        else:
            data_path = f"{dataset_run}_holiday_distance.csv" if use_feature == "加入 DTNH 特征" else f"{dataset_run}.csv"
            enc_in = 8 if use_feature == "加入 DTNH 特征" else 7
            freq_flag = "t" if "m" in dataset_run else "h"

        # 本地优先：有 D:/python/python.exe 且 run.py 可用时用 subprocess；否则直接调用 Exp

        if os.name == 'nt' and os.path.exists("run.py"):
            for f in ["train_log.txt", "temp_run.bat"]:
                if os.path.exists(f):
                    try:
                        os.remove(f)
                    except:
                        pass
            python_exe = sys.executable
            cmd_parts = [
                python_exe, "-u", "run.py",
                "--task_name", "long_term_forecast", "--is_training", "1",
                "--model_id", f"web_test_{dataset_run}",
                "--model", model_run,
                "--data", dataset_run,
                "--root_path", "./dataset/ETT-small/",
                "--data_path", data_path,
                "--features", "MS",
                "--seq_len", "96", "--label_len", "48", "--pred_len", "96",
                "--enc_in", str(enc_in), "--dec_in", str(enc_in), "--c_out", "7",
                "--freq", freq_flag,
                "--train_epochs", str(epochs),
                "--batch_size", "16", "--learning_rate", "0.0001",
                "--lradj", "type1", "--no_use_gpu"
            ]
            if model_run == "DLinear":
                cmd_parts.extend(["--e_layers", "1", "--d_layers", "1"])
            elif model_run == "PatchTST":
                cmd_parts.extend(["--e_layers", "3", "--n_heads", "16", "--d_model", "128", "--d_ff", "256", "--patch_len", "16"])
            elif model_run == "Transformer":
                cmd_parts.extend(["--e_layers", "2", "--d_layers", "1", "--d_model", "512", "--n_heads", "8", "--d_ff", "2048"])

            cmd_str = " ".join(cmd_parts)
            with open("temp_run.bat", "w", encoding="utf-8") as f:
                f.write("@echo off\nchcp 65001 > nul\n")
                f.write(f"{cmd_str} > train_log.txt 2>&1\n")

            env = os.environ.copy()
            env["PYTHONIOENCODING"] = "utf-8"
            env["PYTHONUTF8"] = "1"
            log_file = open("train_log.txt", "w", encoding="utf-8", errors="replace")
            process = subprocess.Popen(
                cmd_parts,
                stdout=log_file,
                stderr=subprocess.STDOUT,
                env=env,
                cwd=os.getcwd()
            )

            log_text = ""
            final_mse = final_mae = None
            new_folder_name = None
            last_size = 0
            with st.container(height=300, border=True):
                log_placeholder = st.empty()
            while process.poll() is None:
                if os.path.exists("train_log.txt"):
                    with open("train_log.txt", "r", encoding="utf-8", errors="replace") as f:
                        f.seek(last_size)
                        new_lines = f.read()
                        if new_lines:
                            log_text += new_lines
                            log_placeholder.code(log_text, language="bash")
                            last_size = f.tell()
                            if "mse:" in new_lines and "mae:" in new_lines:
                                try:
                                    target_line = [l for l in new_lines.split('\n') if "mse:" in l][-1]
                                    parts = target_line.strip().split(',')
                                    final_mse = float(parts[0].split(':')[1])
                                    final_mae = float(parts[1].split(':')[1].split(',')[0])
                                except:
                                    pass
                time.sleep(0.5)

            process.wait()
            log_file.close()

            with open("train_log.txt", "r", encoding="utf-8", errors="replace") as f:
                log_text = f.read()

            lines = [l for l in log_text.split('\n') if "mse:" in l]
            if lines:
                parts = lines[-1].strip().split(',')
                final_mse = float(parts[0].split(':')[1])
                final_mae = float(parts[1].split(':')[1].split(',')[0])

            results_dir = "./results"
            for d in sorted(os.listdir(results_dir), key=lambda x: os.path.getmtime(os.path.join(results_dir, x)), reverse=True):
                if dataset_run in d and model_run in d:
                    new_folder_name = os.path.join(results_dir, d)
                    break

            st.session_state['last_run_result'] = {
                'mse': final_mse,
                'mae': final_mae,
                'log': log_text
            }

            st.session_state['history_records'].append({
                'dataset': dataset_run,
                'model': model_run,
                'feature': use_feature,
                'folder_dist': new_folder_name,
                'folder_orig': None,
                'time': datetime.datetime.now().strftime("%H:%M:%S"),
                'total_samples': 11425 if "m" in dataset_run else 2785,
                'mse': final_mse
            })
            save_history()
            st.rerun()

        else:
            # 云端直接调用 Exp，不依赖 subprocess
            try:
                from exp.exp_long_term_forecasting import Exp_Long_Term_Forecast

                args = Namespace(
                    task_name='long_term_forecast',
                    is_training=1,
                    model_id=f"cloud_{dataset_run}_{model_run}",
                    model=model_run,
                    data=dataset_run,
                    root_path='./dataset/ETT-small/',
                    data_path=data_path,
                    features='MS',
                    target='OT',
                    freq=freq_flag,
                    seq_len=96,
                    label_len=48,
                    pred_len=96,
                    enc_in=enc_in,
                    dec_in=enc_in,
                    c_out=7,
                    d_model=128 if model_run == "PatchTST" else 512,
                    n_heads=16 if model_run == "PatchTST" else 8,
                    e_layers=3 if model_run == "PatchTST" else (1 if model_run == "DLinear" else 2),
                    d_layers=1,
                    d_ff=256 if model_run == "PatchTST" else 2048,
                    moving_avg=25,
                    factor=1,
                    dropout=0.1,
                    embed='timeF',
                    activation='gelu',
                    patch_len=16,
                    stride=8,
                    distil=True,
                    output_attention=False,
                    train_epochs=epochs,
                    batch_size=16,
                    patience=3,
                    learning_rate=0.0001,
                    lradj='type1',
                    use_gpu=False,
                    use_multi_gpu=False,
                    devices='0',
                    num_workers=0,
                    itr=1,
                    des='cloud',
                    loss='MSE',
                    use_amp=False,
                    p_hidden_dims=[128, 128],
                    p_hidden_layers=2,
                    top_k=5,
                    num_kernels=6,
                    use_norm=0,
                    seasonal_patterns='Monthly',
                    inverse=False,
                    mask_rate=0.25,
                    anomaly_ratio=0.25,
                    expand=2,
                    d_conv=4,
                    tv_dt=0,
                    tv_B=0,
                    tv_C=0,
                    use_D=False,
                    gpu=0,
                    gpu_type='cuda',
                    augmentation_ratio=0,
                    seed=2021,
                    jitter=False,
                    scaling=False,
                    permutation=False,
                    randompermutation=False,
                    magwarp=False,
                    timewarp=False,
                    windowslice=False,
                    windowwarp=False,
                    rotation=False,
                    spawner=False,
                    dtwwarp=False,
                    shapedtwwarp=False,
                    wdba=False,
                    discdtw=False,
                    discsdtw=False,
                    extra_tag='',
                    node_dim=0,
                    gcn_depth=2,
                    gcn_dropout=0.3,
                    propalpha=0.05,
                    conv_channel=32,
                    skip_channel=32,
                    individual=False,
                    alpha=0.5,
                    top_p=0.9,
                    pos=0,
                    # 🚨 关键补齐：checkpoints 属性
                    checkpoints='./checkpoints/',
                    use_dtw=False,
                )

                st.info("⏳ 正在云端直接训练，请稍候...")
                exp = Exp_Long_Term_Forecast(args)
                setting = f"cloud_{dataset_run}_{model_run}"
                exp.train(setting)
                exp.test(setting, test=1)

                results_dir = "./results"
                candidates = [d for d in os.listdir(results_dir) if dataset_run in d and model_run in d]
                candidates.sort(key=lambda x: os.path.getmtime(os.path.join(results_dir, x)), reverse=True)
                folder_dist = os.path.join(results_dir, candidates[0]) if candidates else None

                final_mse = final_mae = None
                if folder_dist:
                    metrics_path = os.path.join(folder_dist, "metrics.npy")
                    if os.path.exists(metrics_path):
                        metrics = np.load(metrics_path)
                        final_mae = float(metrics[0])
                        final_mse = float(metrics[1])

                st.session_state['last_run_result'] = {'mse': final_mse, 'mae': final_mae, 'log': "云端训练完成"}
                st.session_state['history_records'].append({
                    'dataset': dataset_run,
                    'model': model_run,
                    'feature': use_feature,
                    'folder_dist': folder_dist,
                    'folder_orig': None,
                    'time': datetime.datetime.now().strftime("%H:%M:%S"),
                    'total_samples': 11425 if "m" in dataset_run else 2785,
                    'mse': final_mse
                })
                save_history()
                st.rerun()
            except Exception as e:
                st.error(f"❌ 云端训练失败：{e}")

    if st.session_state['last_run_result'] is not None:
        res = st.session_state['last_run_result']
        st.markdown("### 🎯 最新训练结果")
        c1, c2 = st.columns(2)
        c1.metric(label="模型评估指标 MSE", value=f"{res['mse']:.4f}" if res['mse'] is not None else "N/A")
        c2.metric(label="模型评估指标 MAE", value=f"{res['mae']:.4f}" if res['mae'] is not None else "N/A")
        st.success("✅ 训练完成！实验记录已同步到左侧历史列表。")
