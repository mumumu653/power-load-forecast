@echo off
chcp 65001 > nul
D:/python/python.exe -u run.py --task_name long_term_forecast --is_training 1 --model_id web_test_ETTh1 --model Transformer --data ETTh1 --root_path ./dataset/ETT-small/ --data_path ETTh1_holiday_distance.csv --features MS --seq_len 96 --label_len 48 --pred_len 96 --enc_in 8 --dec_in 8 --c_out 7 --freq h --train_epochs 5 --batch_size 16 --learning_rate 0.0001 --lradj type1 --no_use_gpu --e_layers 2 --d_layers 1 --d_model 512 --n_heads 8 --d_ff 2048
exit
