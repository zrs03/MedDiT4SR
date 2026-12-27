#!/usr/bin/env python
# coding=utf-8

import argparse
import copy
import logging
import math
import os
import shutil
import sys
from pathlib import Path

sys.path.append(os.getcwd())

import accelerate
import torch
import transformers
from accelerate import Accelerator
from accelerate.logging import get_logger
from accelerate.utils import DistributedDataParallelKwargs, ProjectConfiguration, set_seed
from huggingface_hub import create_repo
from packaging import version
from tqdm.auto import tqdm

import diffusers
from diffusers import AutoencoderKL, FlowMatchEulerDiscreteScheduler
from diffusers.optimization import get_scheduler
from diffusers.training_utils import (
    EMAModel,
    cast_training_params,
    compute_density_for_timestep_sampling,
    compute_loss_weighting_for_sd3,
    free_memory,
)
from diffusers.utils import check_min_version, is_wandb_available
from diffusers.utils.torch_utils import is_compiled_module
from torchmetrics.image import StructuralSimilarityIndexMeasure
from torchvision.utils import save_image

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from models.transformer_sd3 import SD3Transformer2DModel
from utils.paired_dataset_sd3_latent import TrainPairedCaptionDataset, ValPairedCaptionDataset

check_min_version("0.30.0.dev0")

logger = get_logger(__name__)


def parse_args(input_args=None):
    parser = argparse.ArgumentParser(description="Epoch-based SD3/DiT4SR training script for paired image/latent SR dataset.")

    parser.add_argument(
        "--pretrained_model_name_or_path",
        type=str,
        required=True,
        help="Path to pretrained SD3 model.",
    )
    parser.add_argument(
        "--transformer_model_name_or_path",
        type=str,
        default=None,
        help="Optional path to an existing transformer checkpoint. If omitted, load transformer from pretrained model.",
    )
    parser.add_argument("--revision", type=str, default=None)
    parser.add_argument("--variant", type=str, default=None)
    parser.add_argument("--output_dir", type=str, default="controlnet-model")
    parser.add_argument("--cache_dir", type=str, default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--resolution", type=int, default=512)

    # Pure epoch-based training.
    parser.add_argument("--num_train_epochs", type=int, default=60)
    parser.add_argument("--checkpointing_epochs", type=int, default=10)
    parser.add_argument("--validation_epochs", type=int, default=1)
    parser.add_argument("--visualization_epochs", type=int, default=10)
    parser.add_argument("--save_final_model", action="store_true", help="Save final transformer at output_dir/final_model.")

    parser.add_argument("--train_batch_size", type=int, default=4)
    parser.add_argument("--gradient_accumulation_steps", type=int, default=1)
    parser.add_argument("--gradient_checkpointing", action="store_true")
    parser.add_argument("--learning_rate", type=float, default=5e-6)
    parser.add_argument("--scale_lr", action="store_true", default=False)
    parser.add_argument(
        "--lr_scheduler",
        type=str,
        default="constant",
        help='Choose between ["linear", "cosine", "cosine_with_restarts", "polynomial", "constant", "constant_with_warmup"].',
    )
    parser.add_argument("--lr_warmup_epochs", type=int, default=0)
    parser.add_argument("--lr_num_cycles", type=int, default=1)
    parser.add_argument("--lr_power", type=float, default=1.0)

    parser.add_argument("--use_8bit_adam", action="store_true")
    parser.add_argument("--dataloader_num_workers", type=int, default=0)
    parser.add_argument(
        "--weighting_scheme",
        type=str,
        default="logit_normal",
        choices=["sigma_sqrt", "logit_normal", "mode", "cosmap"],
    )
    parser.add_argument("--logit_mean", type=float, default=0.0)
    parser.add_argument("--logit_std", type=float, default=1.0)
    parser.add_argument("--mode_scale", type=float, default=1.29)
    parser.add_argument("--precondition_outputs", type=int, default=1)
    parser.add_argument("--adam_beta1", type=float, default=0.9)
    parser.add_argument("--adam_beta2", type=float, default=0.999)
    parser.add_argument("--adam_weight_decay", type=float, default=1e-2)
    parser.add_argument("--adam_epsilon", type=float, default=1e-8)
    parser.add_argument("--max_grad_norm", type=float, default=1.0)

    parser.add_argument("--push_to_hub", action="store_true")
    parser.add_argument("--hub_token", type=str, default=None)
    parser.add_argument("--hub_model_id", type=str, default=None)
    parser.add_argument("--logging_dir", type=str, default="logs")
    parser.add_argument("--allow_tf32", action="store_true")
    parser.add_argument(
        "--report_to",
        type=str,
        default="tensorboard",
        help='Supported: "tensorboard", "wandb", "comet_ml", or "all".',
    )
    parser.add_argument("--mixed_precision", type=str, default=None, choices=["no", "fp16", "bf16"])
    parser.add_argument("--set_grads_to_none", action="store_true")

    parser.add_argument("--tra_data_dir", type=str, required=True)
    parser.add_argument("--val_data_dir", type=str, default=None)
    parser.add_argument("--val_max_samples", type=int, default=10)
    parser.add_argument("--val_save_images", type=int, default=4)
    parser.add_argument("--use_ema", action="store_true")
    parser.add_argument("--ema_decay", type=float, default=0.9999)

    parser.add_argument("--validation_num_inference_steps", type=int, default=20)
    parser.add_argument("--start_point", type=str, choices=["lr", "noise"], default="noise")

    parser.add_argument("--null_text_ratio", type=float, default=0.5)
    parser.add_argument("--trainable_modules", nargs="*", type=str, default=["control", "ADD"])
    parser.add_argument(
        "--resume_from_checkpoint",
        type=str,
        default=None,
        help='Use "latest" or a checkpoint folder such as checkpoint-epoch-20.',
    )
    parser.add_argument("--tracker_project_name", type=str, default="train_controlnet")

    args = parser.parse_args(input_args) if input_args is not None else parser.parse_args()

    if args.tra_data_dir is None:
        raise ValueError("Specify `--tra_data_dir`.")
    if args.resolution % 8 != 0:
        raise ValueError("`--resolution` must be divisible by 8.")
    if args.checkpointing_epochs <= 0:
        raise ValueError("`--checkpointing_epochs` must be > 0.")
    if args.validation_epochs <= 0:
        raise ValueError("`--validation_epochs` must be > 0.")
    if args.visualization_epochs <= 0:
        raise ValueError("`--visualization_epochs` must be > 0.")

    return args


def parse_epoch_from_checkpoint_name(name: str):
    """Parse checkpoint-epoch-10 or checkpoint-10 for backward tolerance."""
    base = os.path.basename(name.rstrip("/"))
    if base.startswith("checkpoint-epoch-"):
        return int(base.split("-")[-1])
    if base.startswith("checkpoint-"):
        return int(base.split("-")[-1])
    raise ValueError(f"Cannot parse epoch from checkpoint name: {name}")


def list_epoch_checkpoints(output_dir: str):
    if not os.path.isdir(output_dir):
        return []
    checkpoints = []
    for name in os.listdir(output_dir):
        path = os.path.join(output_dir, name)
        if not os.path.isdir(path):
            continue
        if name.startswith("checkpoint-epoch-") or name.startswith("checkpoint-"):
            try:
                checkpoints.append((parse_epoch_from_checkpoint_name(name), name))
            except Exception:
                pass
    checkpoints.sort(key=lambda item: item[0])
    return checkpoints


def main(args):
    if args.report_to == "wandb" and args.hub_token is not None:
        raise ValueError("Do not use --report_to=wandb and --hub_token together.")
    if torch.backends.mps.is_available() and args.mixed_precision == "bf16":
        raise ValueError("Mixed precision bf16 is not supported on MPS.")

    logging_dir = Path(args.output_dir, args.logging_dir)
    accelerator_project_config = ProjectConfiguration(project_dir=args.output_dir, logging_dir=logging_dir)
    kwargs = DistributedDataParallelKwargs(find_unused_parameters=True)
    accelerator = Accelerator(
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        mixed_precision=args.mixed_precision,
        log_with=args.report_to,
        project_config=accelerator_project_config,
        kwargs_handlers=[kwargs],
    )

    if torch.backends.mps.is_available():
        accelerator.native_amp = False
    if args.report_to == "wandb" and not is_wandb_available():
        raise ImportError("Please install wandb if you want to use wandb logging.")

    log_file = os.path.join(args.output_dir, "train.log")

    if accelerator.is_main_process:
        os.makedirs(args.output_dir, exist_ok=True)

    handlers = [logging.StreamHandler(sys.stdout)]

    if accelerator.is_main_process:
        handlers.append(logging.FileHandler(log_file, mode="a", encoding="utf-8"))

    logging.basicConfig(
        format="%(asctime)s - %(levelname)s - %(name)s - %(message)s",
        datefmt="%m/%d/%Y %H:%M:%S",
        level=logging.INFO,
        handlers=handlers,
        force=True,
    )
    
    logger.info(accelerator.state, main_process_only=False)
    if accelerator.is_local_main_process:
        transformers.utils.logging.set_verbosity_warning()
        diffusers.utils.logging.set_verbosity_info()
    else:
        transformers.utils.logging.set_verbosity_error()
        diffusers.utils.logging.set_verbosity_error()

    if args.seed is not None:
        set_seed(args.seed)

    if accelerator.is_main_process:
        os.makedirs(args.output_dir, exist_ok=True)
        os.makedirs(os.path.join(args.output_dir, "visualizations"), exist_ok=True)
        if args.push_to_hub:
            create_repo(repo_id=args.hub_model_id or Path(args.output_dir).name, exist_ok=True, token=args.hub_token)

    noise_scheduler = FlowMatchEulerDiscreteScheduler.from_pretrained(
        args.pretrained_model_name_or_path,
        subfolder="scheduler",
    )
    noise_scheduler_copy = copy.deepcopy(noise_scheduler)

    vae = AutoencoderKL.from_pretrained(
        args.pretrained_model_name_or_path,
        subfolder="vae",
        revision=args.revision,
        variant=args.variant,
    )
    vae.requires_grad_(False)

    transformer_path = args.transformer_model_name_or_path or args.pretrained_model_name_or_path
    transformer = SD3Transformer2DModel.from_pretrained_local(
        transformer_path,
        subfolder="transformer",
        revision=args.revision,
        variant=args.variant,
    )

    transformer.requires_grad_(False)
    for name, params in transformer.named_parameters():
        if any(trainable_module in name for trainable_module in tuple(args.trainable_modules)):
            print(f"{name} in <transformer> will be optimized.")
            params.requires_grad = True

    def unwrap_model(model):
        model = accelerator.unwrap_model(model)
        model = model._orig_mod if is_compiled_module(model) else model
        return model

    if version.parse(accelerate.__version__) >= version.parse("0.16.0"):
        def save_model_hook(models, weights, output_dir):
            if accelerator.is_main_process:
                i = len(weights) - 1
                while len(weights) > 0:
                    weights.pop()
                    model = models[i]
                    model.save_pretrained(os.path.join(output_dir, "transformer"))
                    i -= 1

        def load_model_hook(models, input_dir):
            model = models.pop()
            load_model = SD3Transformer2DModel.from_pretrained(
                input_dir,
                subfolder="transformer",
                low_cpu_mem_usage=False,
                ignore_mismatched_sizes=True,
            )
            model.register_to_config(**load_model.config)
            model.load_state_dict(load_model.state_dict())
            del load_model

        accelerator.register_save_state_pre_hook(save_model_hook)
        accelerator.register_load_state_pre_hook(load_model_hook)

    if args.allow_tf32:
        torch.backends.cuda.matmul.allow_tf32 = True

    if args.scale_lr:
        args.learning_rate = (
            args.learning_rate
            * args.gradient_accumulation_steps
            * args.train_batch_size
            * accelerator.num_processes
        )

    if args.use_8bit_adam:
        try:
            import bitsandbytes as bnb
        except ImportError as exc:
            raise ImportError("Install bitsandbytes to use --use_8bit_adam.") from exc
        optimizer_class = bnb.optim.AdamW8bit
    else:
        optimizer_class = torch.optim.AdamW

    params_to_optimize = list(filter(lambda p: p.requires_grad, transformer.parameters()))
    optimizer = optimizer_class(
        params_to_optimize,
        lr=args.learning_rate,
        betas=(args.adam_beta1, args.adam_beta2),
        weight_decay=args.adam_weight_decay,
        eps=args.adam_epsilon,
    )

    weight_dtype = torch.float32
    if accelerator.mixed_precision == "fp16":
        weight_dtype = torch.float16
    elif accelerator.mixed_precision == "bf16":
        weight_dtype = torch.bfloat16

    transformer.to(accelerator.device, dtype=weight_dtype)
    vae.to(accelerator.device, dtype=weight_dtype)

    if args.use_ema:
        ema_model = EMAModel(
            transformer.parameters(),
            decay=args.ema_decay,
            model_cls=SD3Transformer2DModel,
            model_config=transformer.config,
        )
        ema_model.to(accelerator.device)
    else:
        ema_model = None

    if args.mixed_precision == "fp16":
        cast_training_params([transformer], dtype=torch.float32)

    train_dataset = TrainPairedCaptionDataset(root_folder=args.tra_data_dir, null_text_ratio=args.null_text_ratio)
    train_dataloader = torch.utils.data.DataLoader(
        train_dataset,
        shuffle=True,
        batch_size=args.train_batch_size,
        num_workers=args.dataloader_num_workers,
    )

    val_dataloader = None
    if args.val_data_dir is not None:
        val_dataset = ValPairedCaptionDataset(root_folder=args.val_data_dir, null_text_ratio=0.0)
        max_samples = min(len(val_dataset), args.val_max_samples)
        val_subset = torch.utils.data.Subset(val_dataset, range(max_samples))
        val_dataloader = torch.utils.data.DataLoader(
            val_subset,
            shuffle=False,
            batch_size=1,
            num_workers=0,
        )

    num_update_steps_per_epoch = math.ceil(len(train_dataloader) / args.gradient_accumulation_steps)
    total_training_steps = args.num_train_epochs * num_update_steps_per_epoch
    warmup_steps = args.lr_warmup_epochs * num_update_steps_per_epoch

    lr_scheduler = get_scheduler(
        args.lr_scheduler,
        optimizer=optimizer,
        num_warmup_steps=warmup_steps * accelerator.num_processes,
        num_training_steps=total_training_steps * accelerator.num_processes,
        num_cycles=args.lr_num_cycles,
        power=args.lr_power,
    )

    transformer, optimizer, train_dataloader, lr_scheduler = accelerator.prepare(
        transformer,
        optimizer,
        train_dataloader,
        lr_scheduler,
    )

    num_update_steps_per_epoch = math.ceil(len(train_dataloader) / args.gradient_accumulation_steps)

    if accelerator.is_main_process:
        tracker_config = dict(vars(args))
        accelerator.init_trackers(args.tracker_project_name, config=tracker_config)

    ssim_metric = StructuralSimilarityIndexMeasure(data_range=1.0).to(accelerator.device)
    best_ssim = -1.0
    first_epoch = 0

    if args.resume_from_checkpoint:
        if args.resume_from_checkpoint == "latest":
            checkpoints = list_epoch_checkpoints(args.output_dir)
            path = checkpoints[-1][1] if checkpoints else None
        else:
            path = os.path.basename(args.resume_from_checkpoint.rstrip("/"))

        if path is None:
            accelerator.print(f"Checkpoint '{args.resume_from_checkpoint}' does not exist. Starting a new run.")
            args.resume_from_checkpoint = None
            first_epoch = 0
        else:
            accelerator.print(f"Resuming from checkpoint {path}")
            accelerator.load_state(os.path.join(args.output_dir, path))
            completed_epoch = parse_epoch_from_checkpoint_name(path)
            first_epoch = completed_epoch

    def get_sigmas(timesteps, n_dim=4, dtype=torch.float32):
        sigmas = noise_scheduler_copy.sigmas.to(device=accelerator.device, dtype=dtype)
        schedule_timesteps = noise_scheduler_copy.timesteps.to(accelerator.device)
        timesteps = timesteps.to(accelerator.device)
        step_indices = [(schedule_timesteps == t).nonzero().item() for t in timesteps]
        sigma = sigmas[step_indices].flatten()
        while len(sigma.shape) < n_dim:
            sigma = sigma.unsqueeze(-1)
        return sigma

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

    def get_validation_timesteps(num_steps):
        timesteps = noise_scheduler_copy.timesteps.to(accelerator.device)
        if num_steps is None or num_steps >= len(timesteps):
            return timesteps
        if num_steps <= 1:
            return timesteps[-1:]
        indices = torch.linspace(0, len(timesteps) - 1, steps=num_steps, device=accelerator.device).long()
        return timesteps[indices]

    def sample_latents_without_pipeline(condition_latents, prompt_embeds, pooled_prompt_embeds, target_latents):
        """Simple Euler flow-matching sampler that calls transformer directly.

        Args:
            condition_latents: LR-condition latents from batch["lr_latent"].
            prompt_embeds: precomputed SD3 prompt embeddings.
            pooled_prompt_embeds: precomputed pooled prompt embeddings.
            target_latents: HR target latents from batch["gt_latent"], used only for shape.
        """
        if args.start_point == "lr" and condition_latents.shape == target_latents.shape:
            sample_latents = condition_latents.clone()
        else:
            sample_latents = torch.randn_like(target_latents)

        sample_timesteps = get_validation_timesteps(args.validation_num_inference_steps)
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

    def compute_batch_loss(batch):
        """Training/validation loss on latent pairs.

        New dataset keys:
            batch["gt_latent"] -> HR target latent x0
            batch["lr_latent"] -> LR condition latent
        """
        target_latents = batch["gt_latent"].to(accelerator.device, dtype=weight_dtype)
        condition_latents = batch["lr_latent"].to(accelerator.device, dtype=weight_dtype)
        prompt_embeds = batch["prompt_embeds"].to(accelerator.device, dtype=target_latents.dtype)
        pooled_prompt_embeds = batch["pooled_prompt_embeds"].to(accelerator.device, dtype=target_latents.dtype)

        noise = torch.randn_like(target_latents)
        batch_size = target_latents.shape[0]
        u = compute_density_for_timestep_sampling(
            weighting_scheme=args.weighting_scheme,
            batch_size=batch_size,
            logit_mean=args.logit_mean,
            logit_std=args.logit_std,
            mode_scale=args.mode_scale,
        )
        indices = (u * noise_scheduler_copy.config.num_train_timesteps).long()
        timesteps = noise_scheduler_copy.timesteps[indices].to(device=target_latents.device)
        sigmas = get_sigmas(timesteps, n_dim=target_latents.ndim, dtype=target_latents.dtype)
        noisy_target_latents = (1.0 - sigmas) * target_latents + sigmas * noise

        model_pred = transformer(
            hidden_states=noisy_target_latents,
            controlnet_image=condition_latents,
            timestep=timesteps,
            encoder_hidden_states=prompt_embeds,
            pooled_projections=pooled_prompt_embeds,
            return_dict=False,
        )[0]

        if args.precondition_outputs:
            model_pred = model_pred * (-sigmas) + noisy_target_latents
            target = target_latents
        else:
            target = noise - target_latents

        weighting = compute_loss_weighting_for_sd3(weighting_scheme=args.weighting_scheme, sigmas=sigmas)
        loss = torch.mean(
            (weighting.float() * (model_pred.float() - target.float()) ** 2).reshape(target.shape[0], -1),
            dim=1,
        ).mean()
        return loss

    def image_tensor_to_bchw(image_tensor, reference_size=None):
        """Convert dataset image tensors to Bx3xHxW float tensors in [0, 1].

        New dataset image keys are expected to be tensors from:
            batch["lr"], batch["sr_bicubic"], batch["gt"]
        This helper accepts CHW/BCHW/NHWC tensors, grayscale/RGB tensors,
        and values in [0, 1], [-1, 1], or [0, 255].
        """
        if image_tensor is None:
            return None
        image_tensor = image_tensor.to(accelerator.device, dtype=torch.float32)

        if image_tensor.ndim == 2:
            image_tensor = image_tensor.unsqueeze(0).unsqueeze(0)
        elif image_tensor.ndim == 3:
            # CHW or HWC -> BCHW
            if image_tensor.shape[0] in (1, 3):
                image_tensor = image_tensor.unsqueeze(0)
            elif image_tensor.shape[-1] in (1, 3):
                image_tensor = image_tensor.permute(2, 0, 1).unsqueeze(0)
            else:
                raise ValueError(f"Unsupported image tensor shape: {tuple(image_tensor.shape)}")
        elif image_tensor.ndim == 4:
            # BCHW or BHWC
            if image_tensor.shape[1] in (1, 3):
                pass
            elif image_tensor.shape[-1] in (1, 3):
                image_tensor = image_tensor.permute(0, 3, 1, 2)
            else:
                raise ValueError(f"Unsupported batched image tensor shape: {tuple(image_tensor.shape)}")
        else:
            raise ValueError(f"Unsupported image tensor ndim: {image_tensor.ndim}")

        if image_tensor.max() > 2.0:
            image_tensor = image_tensor / 255.0
        if image_tensor.min() < 0.0:
            image_tensor = image_tensor * 0.5 + 0.5
        image_tensor = image_tensor.clamp(0, 1)

        if image_tensor.shape[1] == 1:
            image_tensor = image_tensor.repeat(1, 3, 1, 1)
        elif image_tensor.shape[1] > 3:
            image_tensor = image_tensor[:, :3]

        if reference_size is not None and image_tensor.shape[-2:] != reference_size:
            image_tensor = torch.nn.functional.interpolate(
                image_tensor,
                size=reference_size,
                mode="bilinear",
                align_corners=False,
            )
        return image_tensor

    def make_comparison_row(*images):
        valid_images = [img for img in images if img is not None]
        if not valid_images:
            return None
        reference_size = valid_images[0].shape[-2:]
        aligned = []
        for img in valid_images:
            if img.shape[-2:] != reference_size:
                img = torch.nn.functional.interpolate(img, size=reference_size, mode="bilinear", align_corners=False)
            aligned.append(img)
        return torch.cat([img[0].detach().float().cpu() for img in aligned], dim=-1)

    def compute_residual_map(image_a, image_b):
        """
        Compute residual map between two images.
        Input:
            image_a, image_b: BCHW or CHW tensors in [0, 1]
        Output:
            residual_map: HxW numpy array (mean absolute error over channels)
            stats: dict of MAE / MaxAE / RMSE
        """
        if image_a is None or image_b is None:
            return None, None

        if image_a.ndim == 4:
            image_a = image_a[0]
        if image_b.ndim == 4:
            image_b = image_b[0]

        image_a = image_a.detach().float().cpu()
        image_b = image_b.detach().float().cpu()

        if image_a.shape != image_b.shape:
            raise ValueError(f"Residual map input shape mismatch: {image_a.shape} vs {image_b.shape}")

        diff = image_a - image_b
        abs_diff = diff.abs()

        # H x W
        residual_map = abs_diff.mean(dim=0).numpy()

        stats = {
            "mae": abs_diff.mean().item(),
            "max_ae": abs_diff.max().item(),
            "rmse": torch.sqrt((diff ** 2).mean()).item(),
        }
        return residual_map, stats

    def save_single_residual_map(residual_map, stats, save_path, title, cmap="inferno", vmin=0.0, vmax=None):
        """
        Save a single residual heatmap with numeric colorbar.
        """
        if residual_map is None:
            return

        if vmax is None:
            vmax = float(np.max(residual_map))
            if vmax <= 0:
                vmax = 1e-8

        fig, ax = plt.subplots(figsize=(6, 5), dpi=150)
        im = ax.imshow(residual_map, cmap=cmap, vmin=vmin, vmax=vmax)
        ax.set_title(
            f"{title}\nMAE={stats['mae']:.6f}, RMSE={stats['rmse']:.6f}, MaxAE={stats['max_ae']:.6f}",
            fontsize=10
        )
        ax.axis("off")

        cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        cbar.set_label("Mean Absolute Error", rotation=90)

        fig.tight_layout()
        fig.savefig(save_path, bbox_inches="tight")
        plt.close(fig)

    def save_dual_residual_maps(
        residual_map_1,
        stats_1,
        title_1,
        residual_map_2,
        stats_2,
        title_2,
        save_path,
        cmap="inferno",
    ):
        """
        Save two residual heatmaps in one figure, each with its own numeric colorbar.
        """
        if residual_map_1 is None and residual_map_2 is None:
            return

        vmax_candidates = []
        if residual_map_1 is not None:
            vmax_candidates.append(float(np.max(residual_map_1)))
        if residual_map_2 is not None:
            vmax_candidates.append(float(np.max(residual_map_2)))
        vmax = max(vmax_candidates) if len(vmax_candidates) > 0 else 1e-8
        if vmax <= 0:
            vmax = 1e-8

        fig, axes = plt.subplots(1, 2, figsize=(12, 5), dpi=150)

        entries = [
            (axes[0], residual_map_1, stats_1, title_1),
            (axes[1], residual_map_2, stats_2, title_2),
        ]

        for ax, residual_map, stats, title in entries:
            if residual_map is None:
                ax.axis("off")
                continue

            im = ax.imshow(residual_map, cmap=cmap, vmin=0.0, vmax=vmax)
            ax.set_title(
                f"{title}\nMAE={stats['mae']:.6f}, RMSE={stats['rmse']:.6f}, MaxAE={stats['max_ae']:.6f}",
                fontsize=10
            )
            ax.axis("off")
            cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
            cbar.set_label("Mean Absolute Error", rotation=90)

        fig.tight_layout()
        fig.savefig(save_path, bbox_inches="tight")
        plt.close(fig)

    def run_validation_and_save_png(epoch_number: int, save_png: bool):
        if val_dataloader is None:
            return None, None

        if ema_model is not None:
            ema_model.store(transformer.parameters())
            ema_model.copy_to(transformer.parameters())

        transformer.eval()
        vae.eval()

        total_val_loss = 0.0
        total_ssim = 0.0
        num_val_batches = 0
        saved_images = []

        vis_dir = os.path.join(args.output_dir, "visualizations", f"epoch_{epoch_number:03d}")
        if save_png and accelerator.is_main_process:
            os.makedirs(vis_dir, exist_ok=True)

        with torch.no_grad():
            for idx, val_batch in enumerate(val_dataloader):
                target_latents = val_batch["gt_latent"].to(accelerator.device, dtype=weight_dtype)
                condition_latents = val_batch["lr_latent"].to(accelerator.device, dtype=weight_dtype)
                prompt_embeds = val_batch["prompt_embeds"].to(accelerator.device, dtype=weight_dtype)
                pooled_prompt_embeds = val_batch["pooled_prompt_embeds"].to(accelerator.device, dtype=weight_dtype)

                val_loss = compute_batch_loss(val_batch)
                total_val_loss += val_loss.detach().item()

                pred_latents = sample_latents_without_pipeline(
                    condition_latents=condition_latents,
                    prompt_embeds=prompt_embeds,
                    pooled_prompt_embeds=pooled_prompt_embeds,
                    target_latents=target_latents,
                )
                pred_images = decode_latents_to_images(pred_latents).float()

                # Prefer real GT images from the new dataset for SSIM. If absent,
                # fall back to decoding gt_latent.
                if "gt" in val_batch:
                    gt_images = image_tensor_to_bchw(val_batch["gt"], reference_size=pred_images.shape[-2:])
                else:
                    gt_images = decode_latents_to_images(target_latents).float()
                    if gt_images.shape[-2:] != pred_images.shape[-2:]:
                        gt_images = torch.nn.functional.interpolate(
                            gt_images,
                            size=pred_images.shape[-2:],
                            mode="bilinear",
                            align_corners=False,
                        )

                ssim_score = ssim_metric(pred_images.float(), gt_images.float()).item()
                total_ssim += ssim_score
                num_val_batches += 1

                if save_png and accelerator.is_main_process and idx < args.val_save_images:
                    lr_images = image_tensor_to_bchw(val_batch.get("lr"), reference_size=pred_images.shape[-2:])
                    bicubic_images = image_tensor_to_bchw(val_batch.get("sr_bicubic"), reference_size=pred_images.shape[-2:])
                    comparison = make_comparison_row(lr_images, bicubic_images, pred_images, gt_images)

                    pred_path = os.path.join(vis_dir, f"sample_{idx:03d}_pred.png")
                    gt_path = os.path.join(vis_dir, f"sample_{idx:03d}_gt.png")
                    save_image(pred_images[0].detach().float().cpu(), pred_path)
                    save_image(gt_images[0].detach().float().cpu(), gt_path)

                    if bicubic_images is not None:
                        bicubic_path = os.path.join(vis_dir, f"sample_{idx:03d}_bicubic.png")
                        save_image(bicubic_images[0].detach().float().cpu(), bicubic_path)

                    if lr_images is not None:
                        lr_path = os.path.join(vis_dir, f"sample_{idx:03d}_lr.png")
                        save_image(lr_images[0].detach().float().cpu(), lr_path)

                    if comparison is not None:
                        cmp_path = os.path.join(vis_dir, f"sample_{idx:03d}_lr_bicubic_pred_gt.png")
                        save_image(comparison, cmp_path)
                        saved_images.append((comparison, ssim_score))

                    # -----------------------------
                    # Save residual maps:
                    # 1) sr_bicubic vs gt
                    # 2) pred vs gt
                    # with numeric colorbars
                    # -----------------------------
                    bicubic_residual_map, bicubic_stats = compute_residual_map(bicubic_images, gt_images)
                    pred_residual_map, pred_stats = compute_residual_map(pred_images, gt_images)

                    # individual residual maps
                    if bicubic_residual_map is not None:
                        bicubic_residual_path = os.path.join(
                            vis_dir, f"sample_{idx:03d}_residual_bicubic_vs_gt.png"
                        )
                        save_single_residual_map(
                            bicubic_residual_map,
                            bicubic_stats,
                            bicubic_residual_path,
                            title="Residual Map: SR Bicubic vs GT",
                        )

                    if pred_residual_map is not None:
                        pred_residual_path = os.path.join(
                            vis_dir, f"sample_{idx:03d}_residual_pred_vs_gt.png"
                        )
                        save_single_residual_map(
                            pred_residual_map,
                            pred_stats,
                            pred_residual_path,
                            title="Residual Map: Prediction vs GT",
                        )

                    # combined residual figure
                    combined_residual_path = os.path.join(
                        vis_dir, f"sample_{idx:03d}_residual_maps.png"
                    )
                    save_dual_residual_maps(
                        bicubic_residual_map,
                        bicubic_stats,
                        "SR Bicubic vs GT",
                        pred_residual_map,
                        pred_stats,
                        "Prediction vs GT",
                        combined_residual_path,
                    )

        avg_val_loss = total_val_loss / max(num_val_batches, 1)
        avg_ssim = total_ssim / max(num_val_batches, 1)

        if accelerator.is_main_process:
            logger.info(
                f"Epoch {epoch_number} - Validation loss: {avg_val_loss:.6f}, Average SSIM: {avg_ssim:.4f}"
            )
            accelerator.log({"val/loss": avg_val_loss, "val/ssim": avg_ssim}, step=epoch_number)

            for tracker in accelerator.trackers:
                if tracker.name == "tensorboard":
                    for log_idx, (image, score) in enumerate(saved_images):
                        tracker.writer.add_image(
                            f"Val_Epoch_{epoch_number}/sample_{log_idx}_lr_bicubic_pred_gt_ssim_{score:.3f}",
                            image,
                            epoch_number,
                        )
                elif tracker.name == "wandb":
                    import wandb
                    wandb_images = [
                        wandb.Image(image.permute(1, 2, 0).numpy(), caption=f"SSIM: {score:.3f}")
                        for image, score in saved_images
                    ]
                    tracker.log({"Validation PNG Comparisons": wandb_images}, step=epoch_number)

        transformer.train()
        if ema_model is not None:
            ema_model.restore(transformer.parameters())

        return avg_val_loss, avg_ssim

    free_memory()

    logger.info("***** Running epoch-based training *****")
    logger.info(f"  Num examples = {len(train_dataset)}")
    logger.info(f"  Num batches each epoch = {len(train_dataloader)}")
    logger.info(f"  Num Epochs = {args.num_train_epochs}")
    logger.info(f"  Gradient Accumulation steps = {args.gradient_accumulation_steps}")
    logger.info(f"  Validation every {args.validation_epochs} epochs")
    logger.info(f"  PNG visualization every {args.visualization_epochs} epochs")
    logger.info(f"  Checkpoint every {args.checkpointing_epochs} epochs")

    for epoch in range(first_epoch, args.num_train_epochs):
        epoch_number = epoch + 1
        transformer.train()

        progress_bar = tqdm(
            total=num_update_steps_per_epoch,
            desc=f"Epoch {epoch_number}/{args.num_train_epochs}",
            disable=not accelerator.is_local_main_process,
        )

        running_loss = 0.0
        running_updates = 0

        for step, batch in enumerate(train_dataloader):
            with accelerator.accumulate(transformer):
                loss = compute_batch_loss(batch)
                accelerator.backward(loss)

                if accelerator.sync_gradients:
                    accelerator.clip_grad_norm_(transformer.parameters(), args.max_grad_norm)

                optimizer.step()
                lr_scheduler.step()
                optimizer.zero_grad(set_to_none=args.set_grads_to_none)

                if ema_model is not None and accelerator.sync_gradients:
                    ema_model.step(transformer.parameters())

            if accelerator.sync_gradients:
                progress_bar.update(1)
                running_loss += loss.detach().item()
                running_updates += 1
                progress_bar.set_postfix(loss=loss.detach().item(), lr=lr_scheduler.get_last_lr()[0])

        progress_bar.close()

        avg_train_loss = running_loss / max(running_updates, 1)
        if accelerator.is_main_process:
            logger.info(f"Epoch {epoch_number} - Train loss: {avg_train_loss:.6f}")
            accelerator.log(
                {"train/loss": avg_train_loss, "lr": lr_scheduler.get_last_lr()[0]},
                step=epoch_number,
            )

        accelerator.wait_for_everyone()

        should_validate = (val_dataloader is not None) and (epoch_number % args.validation_epochs == 0)
        should_save_png = (val_dataloader is not None) and (epoch_number % args.visualization_epochs == 0)
        if should_validate or should_save_png:
            _, avg_ssim = run_validation_and_save_png(epoch_number, save_png=should_save_png)
            if accelerator.is_main_process and avg_ssim is not None and avg_ssim > best_ssim:
                best_ssim = avg_ssim
                logger.info(f"New best SSIM found: {best_ssim:.4f}. Saving best model...")
                best_model_path = os.path.join(args.output_dir, "best_model")
                if os.path.exists(best_model_path):
                    shutil.rmtree(best_model_path)
                unwrap_model(transformer).save_pretrained(os.path.join(best_model_path, "transformer"))

        accelerator.wait_for_everyone()

        if epoch_number % args.checkpointing_epochs == 0:
            save_path = os.path.join(args.output_dir, f"checkpoint-epoch-{epoch_number}")
            if accelerator.is_main_process:
                if ema_model is not None:
                    ema_model.store(transformer.parameters())
                    ema_model.copy_to(transformer.parameters())
                accelerator.save_state(save_path)
                logger.info(f"Saved checkpoint to {save_path}")
                if ema_model is not None:
                    ema_model.restore(transformer.parameters())
            accelerator.wait_for_everyone()

    accelerator.wait_for_everyone()

    if args.save_final_model and accelerator.is_main_process:
        final_model_path = os.path.join(args.output_dir, "final_model", "transformer")
        os.makedirs(os.path.dirname(final_model_path), exist_ok=True)
        unwrap_model(transformer).save_pretrained(final_model_path)
        logger.info(f"Saved final model to {final_model_path}")

    accelerator.end_training()


if __name__ == "__main__":
    args = parse_args()
    main(args)
