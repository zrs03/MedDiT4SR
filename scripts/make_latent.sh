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