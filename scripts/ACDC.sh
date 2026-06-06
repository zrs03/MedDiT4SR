huggingface-cli download stabilityai/stable-diffusion-3.5-medium --local-dir ./pretrained/stable-diffusion-3.5-medium

python preprocess/ACDC.py

python preprocess/make_latents.py \
--root_path dataset/ACDC/Tra/gt \
--save_path dataset/ACDC/Tra/latent_hr \
--start_num 0 \
--end_num -1

python preprocess/make_latents.py \
--root_path dataset/ACDC/Val/gt \
--save_path dataset/ACDC/Val/latent_hr \
--start_num 0 \
--end_num -1

python preprocess/make_latents.py \
--root_path dataset/ACDC/Test/gt \
--save_path dataset/ACDC/Test/latent_hr \
--start_num 0 \
--end_num -1

python preprocess/make_embedding.py \
--pretrained_model_name_or_path="pretrained/stable-diffusion-3.5-medium" \
--root_path dataset/ACDC/Tra/ \
--start_num 0 \
--end_num -1

