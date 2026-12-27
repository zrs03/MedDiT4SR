#!/usr/bin/env python
# coding=utf-8

import argparse
import copy
import logging
import os
import sys
from pathlib import Path

sys.path.append(os.getcwd())

import torch
from accelerate import Accelerator
from accelerate.logging import get_logger
from accelerate.utils import set_seed
from tqdm.auto import tqdm

import diffusers
from diffusers import AutoencoderKL, FlowMatchEulerDiscreteScheduler
from diffusers.utils import check_min_version
from torchvision.utils import save_image

from torchmetrics.image import StructuralSimilarityIndexMeasure, PeakSignalNoiseRatio
from torchmetrics.image.fid import FrechetInceptionDistance

from models.transformer_sd3 import SD3Transformer2DModel
from utils.paired_dataset_sd3_latent import ValPairedCaptionDataset

check_min_version("0.30.0.dev0")

logger = get_logger(__name__)


def parse_args():
    parser = argparse.ArgumentParser(description="Testing script for SD3/DiT4SR SR model.")

    parser.add_argument(
        "--pretrained_model_name_or_path",
        type=str,
        required=True,
        help="Path to pretrained SD3 model (used for VAE and Scheduler).",
    )
    parser.add_argument(
        "--transformer_model_name_or_path",
        type=str,
        required=True,
        help="Path to the fine-tuned transformer checkpoint (e.g. output_dir/best_model/transformer).",
    )
    parser.add_argument("--test_data_dir", type=str, required=True, help="Directory for test dataset.")
    parser.add_argument("--output_dir", type=str, default="test_results", help="Where to save results and logs.")
    parser.add_argument("--seed", type=int, default=42)
    
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--dataloader_num_workers", type=int, default=2)
    parser.add_argument("--inference_steps", type=int, default=50, help="Number of steps for flow-matching sampling.")
    parser.add_argument("--start_point", type=str, choices=["lr", "noise"], default="noise")
    parser.add_argument("--mixed_precision", type=str, default="fp16", choices=["no", "fp16", "bf16"])
    
    parser.add_argument("--save_images", action="store_true", help="Save the generated images to output_dir/images.")
    parser.add_argument("--max_test_samples", type=int, default=100, help="Limit number of test samples if set.")

    args = parser.parse_args()
    return args


def main(args):
    accelerator = Accelerator(mixed_precision=args.mixed_precision)
    
    # Setup logging
    logging.basicConfig(
        format="%(asctime)s - %(levelname)s - %(name)s - %(message)s",
        datefmt="%m/%d/%Y %H:%M:%S",
        level=logging.INFO,
    )
    logger.info(accelerator.state, main_process_only=False)

    if args.seed is not None:
        set_seed(args.seed)

    if accelerator.is_main_process:
        os.makedirs(args.output_dir, exist_ok=True)
        if args.save_images:
            os.makedirs(os.path.join(args.output_dir, "images"), exist_ok=True)

    weight_dtype = torch.float32
    if accelerator.mixed_precision == "fp16":
        weight_dtype = torch.float16
    elif accelerator.mixed_precision == "bf16":
        weight_dtype = torch.bfloat16

    # Load Scheduler
    noise_scheduler = FlowMatchEulerDiscreteScheduler.from_pretrained(
        args.pretrained_model_name_or_path,
        subfolder="scheduler",
    )

    # Load VAE
    logger.info("Loading VAE...")
    vae = AutoencoderKL.from_pretrained(
        args.pretrained_model_name_or_path,
        subfolder="vae",
    ).to(accelerator.device, dtype=weight_dtype)
    vae.requires_grad_(False)
    vae.eval()

    # Load Transformer
    logger.info(f"Loading Fine-Tuned Transformer from {args.transformer_model_name_or_path}...")
    transformer = SD3Transformer2DModel.from_pretrained(
        args.transformer_model_name_or_path,
        low_cpu_mem_usage=False,
        ignore_mismatched_sizes=True,
    ).to(accelerator.device, dtype=weight_dtype)
    transformer.requires_grad_(False)
    transformer.eval()

    # Dataset & Dataloader
    logger.info("Loading Test Dataset...")
    test_dataset = ValPairedCaptionDataset(root_folder=args.test_data_dir, null_text_ratio=0.0)
    if args.max_test_samples is not None:
        test_dataset = torch.utils.data.Subset(test_dataset, range(min(len(test_dataset), args.max_test_samples)))
    
    test_dataloader = torch.utils.data.DataLoader(
        test_dataset,
        shuffle=False,
        batch_size=args.batch_size,
        num_workers=args.dataloader_num_workers,
    )

    test_dataloader = accelerator.prepare(test_dataloader)

    # Metrics Initialization
    logger.info("Initializing Metrics...")
    ssim_metric = StructuralSimilarityIndexMeasure(data_range=1.0).to(accelerator.device)
    psnr_metric = PeakSignalNoiseRatio(data_range=1.0).to(accelerator.device)
    # FID expects uint8 [0, 255] by default in TorchMetrics
    fid_metric = FrechetInceptionDistance(feature=2048, normalize=False).to(accelerator.device)

    # Utility Functions (copied & adapted from train.py)
    def get_sigmas(timesteps, n_dim=4, dtype=torch.float32):
        sigmas = noise_scheduler.sigmas.to(device=accelerator.device, dtype=dtype)
        schedule_timesteps = noise_scheduler.timesteps.to(accelerator.device)
        timesteps = timesteps.to(accelerator.device)
        step_indices = [(schedule_timesteps == t).nonzero().item() for t in timesteps]
        sigma = sigmas[step_indices].flatten()
        while len(sigma.shape) < n_dim:
            sigma = sigma.unsqueeze(-1)
        return sigma

    def get_validation_timesteps(num_steps):
        timesteps = noise_scheduler.timesteps.to(accelerator.device)
        if num_steps is None or num_steps >= len(timesteps):
            return timesteps
        if num_steps <= 1:
            return timesteps[-1:]
        indices = torch.linspace(0, len(timesteps) - 1, steps=num_steps, device=accelerator.device).long()
        return timesteps[indices]

    def decode_latents_to_images(latents):
        latents = latents.to(device=accelerator.device, dtype=weight_dtype)
        scaling_factor = getattr(vae.config, "scaling_factor", None)
        shift_factor = getattr(vae.config, "shift_factor", None)
        if scaling_factor is not None:
            latents = latents / scaling_factor
        if shift_factor is not None:
            latents = latents + shift_factor
        images = vae.decode(latents, return_dict=False)[0]
        images = (images / 2 + 0.5).clamp(0, 1)
        return images

    def image_tensor_to_bchw(image_tensor, reference_size=None):
        if image_tensor is None:
            return None
        image_tensor = image_tensor.to(accelerator.device, dtype=torch.float32)
        if image_tensor.ndim == 3:
            if image_tensor.shape[0] in (1, 3):
                image_tensor = image_tensor.unsqueeze(0)
            elif image_tensor.shape[-1] in (1, 3):
                image_tensor = image_tensor.permute(2, 0, 1).unsqueeze(0)
        elif image_tensor.ndim == 4:
            if image_tensor.shape[-1] in (1, 3):
                image_tensor = image_tensor.permute(0, 3, 1, 2)
        if image_tensor.max() > 2.0:
            image_tensor = image_tensor / 255.0
        if image_tensor.min() < 0.0:
            image_tensor = image_tensor * 0.5 + 0.5
        image_tensor = image_tensor.clamp(0, 1)
        if reference_size is not None and image_tensor.shape[-2:] != reference_size:
            image_tensor = torch.nn.functional.interpolate(
                image_tensor, size=reference_size, mode="bilinear", align_corners=False
            )
        return image_tensor

    def sample_latents(condition_latents, prompt_embeds, pooled_prompt_embeds, target_latents):
        if args.start_point == "lr" and condition_latents.shape == target_latents.shape:
            sample_latents = condition_latents.clone()
        else:
            sample_latents = torch.randn_like(target_latents)

        sample_timesteps = get_validation_timesteps(args.inference_steps)
        control_cache = {}
        for i, timestep_value in enumerate(sample_timesteps):
            timestep = timestep_value.expand(sample_latents.shape[0])
            sigma = get_sigmas(timestep, n_dim=sample_latents.ndim, dtype=sample_latents.dtype)

            pred_velocity = transformer(
                hidden_states=sample_latents,
                controlnet_image=condition_latents,
                timestep=timestep,
                encoder_hidden_states=prompt_embeds,
                pooled_projections=pooled_prompt_embeds,
                control_cache=control_cache,
                return_dict=False,
            )[0]

            if i + 1 < len(sample_timesteps):
                next_timestep = sample_timesteps[i + 1].expand(sample_latents.shape[0])
                next_sigma = get_sigmas(next_timestep, n_dim=sample_latents.ndim, dtype=sample_latents.dtype)
            else:
                next_sigma = torch.zeros_like(sigma)

            sample_latents = sample_latents + (next_sigma - sigma) * pred_velocity

        return sample_latents

    logger.info("***** Starting Evaluation *****")
    logger.info(f"  Num examples = {len(test_dataset)}")
    logger.info(f"  Batch size = {args.batch_size}")
    logger.info(f"  Inference steps = {args.inference_steps}")

    progress_bar = tqdm(total=len(test_dataloader), desc="Testing", disable=not accelerator.is_local_main_process)
    
    global_idx = 0
    with torch.no_grad():
        for batch in test_dataloader:
            target_latents = batch["gt_latent"].to(accelerator.device, dtype=weight_dtype)
            condition_latents = batch["lr_latent"].to(accelerator.device, dtype=weight_dtype)
            prompt_embeds = batch["prompt_embeds"].to(accelerator.device, dtype=weight_dtype)
            pooled_prompt_embeds = batch["pooled_prompt_embeds"].to(accelerator.device, dtype=weight_dtype)

            # 1. 采样生成 Pred Latents
            pred_latents = sample_latents(
                condition_latents=condition_latents,
                prompt_embeds=prompt_embeds,
                pooled_prompt_embeds=pooled_prompt_embeds,
                target_latents=target_latents,
            )

            # 2. 解码到图像 [0, 1]
            pred_images = decode_latents_to_images(pred_latents).float()

            # 3. 处理 Ground Truth 图像用于比较
            if "gt" in batch:
                gt_images = image_tensor_to_bchw(batch["gt"], reference_size=pred_images.shape[-2:])
            else:
                gt_images = decode_latents_to_images(target_latents).float()
                if gt_images.shape[-2:] != pred_images.shape[-2:]:
                    gt_images = torch.nn.functional.interpolate(
                        gt_images, size=pred_images.shape[-2:], mode="bilinear", align_corners=False
                    )

            # 4. 更新 SSIM & PSNR
            ssim_metric.update(pred_images, gt_images)
            psnr_metric.update(pred_images, gt_images)

            # 5. 更新 FID (FID 需要 [0, 255] uint8 格式)
            pred_images_uint8 = (pred_images * 255).clamp(0, 255).to(torch.uint8)
            gt_images_uint8 = (gt_images * 255).clamp(0, 255).to(torch.uint8)
            fid_metric.update(gt_images_uint8, real=True)
            fid_metric.update(pred_images_uint8, real=False)

            # 6. 保存生成的图像（可选）
            if args.save_images and accelerator.is_main_process:
                for i in range(pred_images.shape[0]):
                    pred_path = os.path.join(args.output_dir, "images", f"sample_{global_idx:05d}_pred.png")
                    gt_path = os.path.join(args.output_dir, "images", f"sample_{global_idx:05d}_gt.png")
                    save_image(pred_images[i].detach().cpu(), pred_path)
                    save_image(gt_images[i].detach().cpu(), gt_path)
                    global_idx += 1

            progress_bar.update(1)

    progress_bar.close()

    # 汇总计算所有指标
    logger.info("Computing final metrics (this might take a few moments for FID)...")
    final_ssim = ssim_metric.compute().item()
    final_psnr = psnr_metric.compute().item()
    final_fid = fid_metric.compute().item()

    if accelerator.is_main_process:
        result_str = (
            f"\n{'='*40}\n"
            f"Test Results:\n"
            f"{'-'*40}\n"
            f"  SSIM: {final_ssim:.4f}\n"
            f"  PSNR: {final_psnr:.4f} dB\n"
            f"  FID : {final_fid:.4f}\n"
            f"{'='*40}\n"
        )
        logger.info(result_str)

        # 保存结果到文本文件
        with open(os.path.join(args.output_dir, "test_metrics.txt"), "w") as f:
            f.write(result_str)

if __name__ == "__main__":
    args = parse_args()
    main(args)
