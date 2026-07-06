#!/bin/bash

huggingface-cli download stabilityai/stable-diffusion-3.5-medium --local-dir ./pretrained/stable-diffusion-3.5-medium

python preprocess/GlaS.py

python preprocess/make_latents.py \
--root_path dataset/GlaS/Tra/sr_bicubic \
--save_path dataset/GlaS/Tra/latent_lr 

python preprocess/make_latents.py \
--root_path dataset/GlaS/Val/sr_bicubic \
--save_path dataset/GlaS/Val/latent_lr 

python preprocess/make_latents.py \
--root_path dataset/GlaS/Test/sr_bicubic \
--save_path dataset/GlaS/Test/latent_lr 

python preprocess/make_latents.py \
--root_path dataset/GlaS/Tra/gt \
--save_path dataset/GlaS/Tra/latent_hr 

python preprocess/make_latents.py \
--root_path dataset/GlaS/Val/gt \
--save_path dataset/GlaS/Val/latent_hr 

python preprocess/make_latents.py \
--root_path dataset/GlaS/Test/gt \
--save_path dataset/GlaS/Test/latent_hr 

python preprocess/make_embedding.py \
--pretrained_model_name_or_path="pretrained/stable-diffusion-3.5-medium" \
--root_path dataset/GlaS/Tra/ 

python preprocess/make_embedding.py \
--pretrained_model_name_or_path="pretrained/stable-diffusion-3.5-medium" \
--root_path dataset/GlaS/Val/ 

python preprocess/make_embedding.py \
--pretrained_model_name_or_path="pretrained/stable-diffusion-3.5-medium" \
--root_path dataset/GlaS/Test/ 