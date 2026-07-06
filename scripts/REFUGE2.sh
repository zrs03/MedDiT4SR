#!/bin/bash

huggingface-cli download stabilityai/stable-diffusion-3.5-medium --local-dir ./pretrained/stable-diffusion-3.5-medium

python preprocess/REFUGE2.py

python preprocess/make_latents.py \
--root_path dataset/REFUGE2/Tra/sr_bicubic \
--save_path dataset/REFUGE2/Tra/latent_lr 

python preprocess/make_latents.py \
--root_path dataset/REFUGE2/Val/sr_bicubic \
--save_path dataset/REFUGE2/Val/latent_lr 

python preprocess/make_latents.py \
--root_path dataset/REFUGE2/Test/sr_bicubic \
--save_path dataset/REFUGE2/Test/latent_lr 

python preprocess/make_latents.py \
--root_path dataset/REFUGE2/Tra/gt \
--save_path dataset/REFUGE2/Tra/latent_hr 

python preprocess/make_latents.py \
--root_path dataset/REFUGE2/Val/gt \
--save_path dataset/REFUGE2/Val/latent_hr 

python preprocess/make_latents.py \
--root_path dataset/REFUGE2/Test/gt \
--save_path dataset/REFUGE2/Test/latent_hr 

python preprocess/make_embedding.py \
--pretrained_model_name_or_path="pretrained/stable-diffusion-3.5-medium" \
--root_path dataset/REFUGE2/Tra/ 

python preprocess/make_embedding.py \
--pretrained_model_name_or_path="pretrained/stable-diffusion-3.5-medium" \
--root_path dataset/REFUGE2/Val/ 

python preprocess/make_embedding.py \
--pretrained_model_name_or_path="pretrained/stable-diffusion-3.5-medium" \
--root_path dataset/REFUGE2/Test/ 