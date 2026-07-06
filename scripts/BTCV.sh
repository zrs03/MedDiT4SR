#!/bin/bash

huggingface-cli download stabilityai/stable-diffusion-3.5-medium --local-dir ./pretrained/stable-diffusion-3.5-medium

python preprocess/BTCV.py

python preprocess/make_latents.py \
--root_path dataset/BTCV/Tra/sr_bicubic \
--save_path dataset/BTCV/Tra/latent_lr 

python preprocess/make_latents.py \
--root_path dataset/BTCV/Val/sr_bicubic \
--save_path dataset/BTCV/Val/latent_lr 

python preprocess/make_latents.py \
--root_path dataset/BTCV/Test/sr_bicubic \
--save_path dataset/BTCV/Test/latent_lr 

python preprocess/make_latents.py \
--root_path dataset/BTCV/Tra/gt \
--save_path dataset/BTCV/Tra/latent_hr 

python preprocess/make_latents.py \
--root_path dataset/BTCV/Val/gt \
--save_path dataset/BTCV/Val/latent_hr 

python preprocess/make_latents.py \
--root_path dataset/BTCV/Test/gt \
--save_path dataset/BTCV/Test/latent_hr 

python preprocess/make_embedding.py \
--pretrained_model_name_or_path="pretrained/stable-diffusion-3.5-medium" \
--root_path dataset/BTCV/Tra/ 

python preprocess/make_embedding.py \
--pretrained_model_name_or_path="pretrained/stable-diffusion-3.5-medium" \
--root_path dataset/BTCV/Val/ 

python preprocess/make_embedding.py \
--pretrained_model_name_or_path="pretrained/stable-diffusion-3.5-medium" \
--root_path dataset/BTCV/Test/ 