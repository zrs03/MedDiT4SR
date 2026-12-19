#!/bin/bash

python preprocess/BUSI.py

python preprocess/make_latents.py \
--root_path dataset/BUSI/Tra/sr_bicubic \
--save_path dataset/BUSI/Tra/latent_lr 

python preprocess/make_latents.py \
--root_path dataset/BUSI/Val/sr_bicubic \
--save_path dataset/BUSI/Val/latent_lr 

python preprocess/make_latents.py \
--root_path dataset/BUSI/Test/sr_bicubic \
--save_path dataset/BUSI/Test/latent_lr 

python preprocess/make_latents.py \
--root_path dataset/BUSI/Tra/gt \
--save_path dataset/BUSI/Tra/latent_hr 

python preprocess/make_latents.py \
--root_path dataset/BUSI/Val/gt \
--save_path dataset/BUSI/Val/latent_hr 

python preprocess/make_latents.py \
--root_path dataset/BUSI/Test/gt \
--save_path dataset/BUSI/Test/latent_hr 

python preprocess/make_embedding.py \
--pretrained_model_name_or_path="pretrained/stable-diffusion-3.5-medium" \
--root_path dataset/BUSI/Tra/ 

python preprocess/make_embedding.py \
--pretrained_model_name_or_path="pretrained/stable-diffusion-3.5-medium" \
--root_path dataset/BUSI/Val/ 

python preprocess/make_embedding.py \
--pretrained_model_name_or_path="pretrained/stable-diffusion-3.5-medium" \
--root_path dataset/BUSI/Test/ 