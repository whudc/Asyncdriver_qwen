python train_script/train_gameformer.py --train_set ./data/stage1_train_180k_processed.json --valid_set ./data/stage1_val_20k_processed.json

export PYTHONPATH=/data/DC/AsyncDriver:$PYTHONPATH
bash train_script/train_qa/train_driveqa.sh 0,1,2,3,4,5,6,7

bash train_script/train_qa/train_mixed_desion_qa.sh 0,1,2,3,4,5,6,7

bash train_script/train_from_scratch/llm_load_pretrain_lora_gameformer.sh 0,1,2,3,4,5,6,7

exec("""
for key, value in raw_map_vector.items():
    print(f"Key: {key}, Type: {type(value)}")
    if torch.is_tensor(value):
        print(f"  Shape: {value.shape}")
        print(f"  Contains NaN: {torch.isnan(value).any()}")
        print("---")
""")
