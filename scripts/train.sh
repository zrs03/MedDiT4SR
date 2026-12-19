accelerate launch --config_file multi-gpu.yaml train.py \
--pretrained_model_name_or_path="./pretrained/stable-diffusion-3.5-medium" \
--output_dir="./Outputs/ACDC" \
--tra_data_dir="dataset/ACDC/Tra" \
--val_data_dir="dataset/ACDC/Val" \
--mixed_precision="fp16" \
--learning_rate=5e-5 \
--train_batch_size=4 \
--gradient_accumulation_steps=1 \
--null_text_ratio=0.2 \
--dataloader_num_workers=0

python train.py \
--pretrained_model_name_or_path="./pretrained/stable-diffusion-3.5-medium" \
--output_dir="./Outputs/ACDC" \
--tra_data_dir="dataset/ACDC/Tra" \
--val_data_dir="dataset/ACDC/Val" \
--mixed_precision="fp16" \
--learning_rate=5e-5 \
--train_batch_size=4 \
--gradient_accumulation_steps=1 \
--null_text_ratio=0.2 \
--dataloader_num_workers=0

python train.py \
--pretrained_model_name_or_path="./pretrained/stable-diffusion-3.5-medium" \
--output_dir="./Outputs/REFUGE2" \
--tra_data_dir="dataset/REFUGE2/Tra" \
--val_data_dir="dataset/REFUGE2/Val" \
--mixed_precision="fp16" \
--learning_rate=5e-5 \
--train_batch_size=4 \
--gradient_accumulation_steps=1 \
--null_text_ratio=0.2 \
--dataloader_num_workers=0

python train.py \
--pretrained_model_name_or_path="./pretrained/stable-diffusion-3.5-medium" \
--output_dir="./Outputs/BUSI" \
--tra_data_dir="dataset/BUSI/Tra" \
--val_data_dir="dataset/BUSI/Val" \
--mixed_precision="fp16" \
--learning_rate=5e-5 \
--train_batch_size=4 \
--gradient_accumulation_steps=1 \
--null_text_ratio=0.2 \
--dataloader_num_workers=0

python train.py \
--pretrained_model_name_or_path="./pretrained/stable-diffusion-3.5-medium" \
--output_dir="./Outputs/BTCV" \
--tra_data_dir="dataset/BTCV/Tra" \
--val_data_dir="dataset/BTCV/Val" \
--mixed_precision="fp16" \
--learning_rate=5e-5 \
--train_batch_size=4 \
--gradient_accumulation_steps=1 \
--null_text_ratio=0.2 \
--dataloader_num_workers=0 \
--num_train_epochs=30 \
--visualization_epochs=1 \
--val_save_images=10

python train.py \
--pretrained_model_name_or_path="./pretrained/stable-diffusion-3.5-medium" \
--output_dir="./Outputs/GlaS" \
--tra_data_dir="dataset/GlaS/Tra" \
--val_data_dir="dataset/GlaS/Val" \
--mixed_precision="fp16" \
--learning_rate=5e-5 \
--train_batch_size=4 \
--gradient_accumulation_steps=1 \
--null_text_ratio=0.2 \
--dataloader_num_workers=0 \
--num_train_epochs=60 \
--visualization_epochs=2

python test.py \
    --pretrained_model_name_or_path="./pretrained/stable-diffusion-3.5-medium" \
    --transformer_model_name_or_path="./Outputs/ACDC_4_times/best_model/transformer" \
    --test_data_dir="./dataset/ACDC/Test" \
    --output_dir="./Outputs/test_ACDC" \
    --save_images

python test.py \
    --pretrained_model_name_or_path="./pretrained/stable-diffusion-3.5-medium" \
    --transformer_model_name_or_path="./Outputs/BTCV/best_model/transformer" \
    --test_data_dir="./dataset/BTCV/Test" \
    --output_dir="./Outputs/test_BTCV" \
    --save_images

python test.py \
    --pretrained_model_name_or_path="./pretrained/stable-diffusion-3.5-medium" \
    --transformer_model_name_or_path="./Outputs/REFUGE2/best_model/transformer" \
    --test_data_dir="./dataset/REFUGE2/Test" \
    --output_dir="./Outputs/test_REFUGE2" \
    --save_images

python test.py \
    --pretrained_model_name_or_path="./pretrained/stable-diffusion-3.5-medium" \
    --transformer_model_name_or_path="./Outputs/GlaS/best_model/transformer" \
    --test_data_dir="./dataset/GlaS/Test" \
    --output_dir="./Outputs/test_GlaS" \
    --save_images