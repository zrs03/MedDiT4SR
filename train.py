#!/usr/bin/env python
# coding=utf-8
# Copyright 2024 The HuggingFace Inc. team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and

import argparse
import copy
import logging
import math
import os
import shutil
import sys
sys.path.append(os.getcwd())
from pathlib import Path

import accelerate
import torch
import torchvision.transforms as transforms
import transformers
from accelerate import Accelerator
from accelerate.logging import get_logger
from accelerate.utils import DistributedDataParallelKwargs, ProjectConfiguration, set_seed
from huggingface_hub import create_repo, upload_folder
from packaging import version
from tqdm.auto import tqdm

import diffusers
from diffusers import (
    AutoencoderKL,
    FlowMatchEulerDiscreteScheduler,
    StableDiffusion3Pipeline,
)
from models.transformer_sd3 import SD3Transformer2DModel
from diffusers.optimization import get_scheduler
from diffusers.training_utils import compute_density_for_timestep_sampling, compute_loss_weighting_for_sd3, free_memory, cast_training_params, EMAModel
from diffusers.utils import check_min_version, is_wandb_available
from diffusers.utils.torch_utils import is_compiled_module

from utils.paired_dataset_sd3_latent import TrainPairedCaptionDataset, ValPairedCaptionDataset

# 引入 SSIM 评价指标
from torchmetrics.image import StructuralSimilarityIndexMeasure

# Will error if the minimal version of diffusers is not installed. Remove at your own risks.
check_min_version("0.30.0.dev0")

logger = get_logger(__name__)

def parse_args(input_args=None):
    parser = argparse.ArgumentParser(description="Simple example of a ControlNet training script.")
    parser.add_argument(
        "--pretrained_model_name_or_path",
        type=str,
        default=None,
        required=True,
        help="Path to pretrained model or model identifier from huggingface.co/models.",
    )
    parser.add_argument(
        "--transformer_model_name_or_path",
        type=str,
        default=None,
        help="Path to pretrained controlnet model or model identifier from huggingface.co/models."
        " If not specified controlnet weights are initialized from unet.",
    )
    parser.add_argument(
        "--revision",
        type=str,
        default=None,
        required=False,
        help="Revision of pretrained model identifier from huggingface.co/models.",
    )
    parser.add_argument(
        "--variant",
        type=str,
        default=None,
        help="Variant of the model files of the pretrained model identifier from huggingface.co/models, 'e.g.' fp16",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default="controlnet-model",
        help="The output directory where the model predictions and checkpoints will be written.",
    )
    parser.add_argument(
        "--cache_dir",
        type=str,
        default=None,
        help="The directory where the downloaded models and datasets will be stored.",
    )
    parser.add_argument("--seed", type=int, default=None, help="A seed for reproducible training.")
    parser.add_argument(
        "--resolution",
        type=int,
        default=512,
        help=(
            "The resolution for input images, all the images in the train/validation dataset will be resized to this"
            " resolution"
        ),
    )
    parser.add_argument(
        "--train_batch_size", type=int, default=4, help="Batch size (per device) for the training dataloader."
    )
    parser.add_argument("--num_train_epochs", type=int, default=1000)
    parser.add_argument(
        "--max_train_steps",
        type=int,
        default=None,
        help="Total number of training steps to perform.  If provided, overrides num_train_epochs.",
    )
    parser.add_argument(
        "--checkpointing_steps",
        type=int,
        default=500,
        help=(
            "Save a checkpoint of the training state every X updates. Checkpoints can be used for resuming training via `--resume_from_checkpoint`. "
            "In the case that the checkpoint is better than the final trained model, the checkpoint can also be used for inference."
            "Using a checkpoint for inference requires separate loading of the original pipeline and the individual checkpointed model components."
            "See https://huggingface.co/docs/diffusers/main/en/training/dreambooth#performing-inference-using-a-saved-checkpoint for step by step"
            "instructions."
        ),
    )
    parser.add_argument(
        "--checkpoints_total_limit",
        type=int,
        default=None,
        help=("Max number of checkpoints to store."),
    )
    parser.add_argument(
        "--resume_from_checkpoint",
        type=str,
        default=None,
        help=(
            "Whether training should be resumed from a previous checkpoint. Use a path saved by"
            ' `--checkpointing_steps`, or `"latest"` to automatically select the last available checkpoint.'
        ),
    )
    parser.add_argument(
        "--gradient_accumulation_steps",
        type=int,
        default=1,
        help="Number of updates steps to accumulate before performing a backward/update pass.",
    )
    parser.add_argument(
        "--gradient_checkpointing",
        action="store_true",
        help="Whether or not to use gradient checkpointing to save memory at the expense of slower backward pass.",
    )
    parser.add_argument(
        "--learning_rate",
        type=float,
        default=5e-6,
        help="Initial learning rate (after the potential warmup period) to use.",
    )
    parser.add_argument(
        "--scale_lr",
        action="store_true",
        default=False,
        help="Scale the learning rate by the number of GPUs, gradient accumulation steps, and batch size.",
    )
    parser.add_argument(
        "--lr_scheduler",
        type=str,
        default="constant",
        help=(
            'The scheduler type to use. Choose between ["linear", "cosine", "cosine_with_restarts", "polynomial",'
            ' "constant", "constant_with_warmup"]'
        ),
    )
    parser.add_argument(
        "--lr_warmup_steps", type=int, default=500, help="Number of steps for the warmup in the lr scheduler."
    )
    parser.add_argument(
        "--lr_num_cycles",
        type=int,
        default=1,
        help="Number of hard resets of the lr in cosine_with_restarts scheduler.",
    )
    parser.add_argument("--lr_power", type=float, default=1.0, help="Power factor of the polynomial scheduler.")
    parser.add_argument(
        "--use_8bit_adam", action="store_true", help="Whether or not to use 8-bit Adam from bitsandbytes."
    )
    parser.add_argument(
        "--dataloader_num_workers",
        type=int,
        default=0,
        help=(
            "Number of subprocesses to use for data loading. 0 means that the data will be loaded in the main process."
        ),
    )
    parser.add_argument(
        "--weighting_scheme",
        type=str,
        default="logit_normal",
        choices=["sigma_sqrt", "logit_normal", "mode", "cosmap"],
    )
    parser.add_argument(
        "--logit_mean", type=float, default=0.0, help="mean to use when using the `'logit_normal'` weighting scheme."
    )
    parser.add_argument(
        "--logit_std", type=float, default=1.0, help="std to use when using the `'logit_normal'` weighting scheme."
    )
    parser.add_argument(
        "--mode_scale",
        type=float,
        default=1.29,
        help="Scale of mode weighting scheme. Only effective when using the `'mode'` as the `weighting_scheme`.",
    )
    parser.add_argument(
        "--precondition_outputs",
        type=int,
        default=1,
        help="Flag indicating if we are preconditioning the model outputs or not as done in EDM. This affects how "
        "model `target` is calculated.",
    )
    parser.add_argument("--adam_beta1", type=float, default=0.9, help="The beta1 parameter for the Adam optimizer.")
    parser.add_argument("--adam_beta2", type=float, default=0.999, help="The beta2 parameter for the Adam optimizer.")
    parser.add_argument("--adam_weight_decay", type=float, default=1e-2, help="Weight decay to use.")
    parser.add_argument("--adam_epsilon", type=float, default=1e-08, help="Epsilon value for the Adam optimizer")
    parser.add_argument("--max_grad_norm", default=1.0, type=float, help="Max gradient norm.")
    parser.add_argument("--push_to_hub", action="store_true", help="Whether or not to push the model to the Hub.")
    parser.add_argument("--hub_token", type=str, default=None, help="The token to use to push to the Model Hub.")
    parser.add_argument(
        "--hub_model_id",
        type=str,
        default=None,
        help="The name of the repository to keep in sync with the local `output_dir`.",
    )
    parser.add_argument(
        "--logging_dir",
        type=str,
        default="logs",
        help=(
            "[TensorBoard](https://www.tensorflow.org/tensorboard) log directory. Will default to"
            " *output_dir/runs/**CURRENT_DATETIME_HOSTNAME***."
        ),
    )
    parser.add_argument(
        "--allow_tf32",
        action="store_true",
        help=(
            "Whether or not to allow TF32 on Ampere GPUs. Can be used to speed up training. For more information, see"
            " https://pytorch.org/docs/stable/notes/cuda.html#tensorfloat-32-tf32-on-ampere-devices"
        ),
    )
    parser.add_argument(
        "--report_to",
        type=str,
        default="tensorboard",
        help=(
            'The integration to report the results and logs to. Supported platforms are `"tensorboard"`'
            ' (default), `"wandb"` and `"comet_ml"`. Use `"all"` to report to all integrations.'
        ),
    )
    parser.add_argument(
        "--mixed_precision",
        type=str,
        default=None,
        choices=["no", "fp16", "bf16"],
        help=(
            "Whether to use mixed precision. Choose between fp16 and bf16 (bfloat16). Bf16 requires PyTorch >="
            " 1.10.and an Nvidia Ampere GPU.  Default to the value of accelerate config of the current system or the"
            " flag passed with the `accelerate.launch` command. Use this argument to override the accelerate config."
        ),
    )
    parser.add_argument(
        "--set_grads_to_none",
        action="store_true",
        help=(
            "Save more memory by using setting grads to None instead of zero. Be aware, that this changes certain"
            " behaviors, so disable this argument if it causes any problems. More info:"
            " https://pytorch.org/docs/stable/generated/torch.optim.Optimizer.zero_grad.html"
        ),
    )
    
    # ------------------ 修改：统一的训练与验证集参数 ------------------
    parser.add_argument(
        "--tra_data_dir",
        type=str,
        required=True,
        help="A folder containing the training data."
    )
    parser.add_argument(
        "--val_data_dir", 
        type=str, 
        default=None, 
        help="A folder containing the validation data."
    )
    parser.add_argument(
        "--val_max_samples", 
        type=int, 
        default=10, 
        help="Max number of samples to generate during each validation run."
    )
    parser.add_argument(
        "--use_ema", 
        action="store_true", 
        help="Whether to use Exponential Moving Average (EMA)."
    )
    parser.add_argument(
        "--ema_decay", 
        type=float, 
        default=0.9999, 
        help="EMA decay rate."
    )
    # ------------------------------------------------------------------

    parser.add_argument(
        "--image_column", type=str, default="image", help="The column of the dataset containing the target image."
    )
    parser.add_argument(
        "--conditioning_image_column",
        type=str,
        default="conditioning_image",
        help="The column of the dataset containing the controlnet conditioning image.",
    )
    parser.add_argument(
        "--caption_column",
        type=str,
        default="text",
        help="The column of the dataset containing a caption or a list of captions.",
    )
    parser.add_argument(
        "--max_train_samples",
        type=int,
        default=None,
        help=(
            "For debugging purposes or quicker training, truncate the number of training examples to this "
            "value if set."
        ),
    )
    parser.add_argument(
        "--proportion_empty_prompts",
        type=float,
        default=0,
        help="Proportion of image prompts to be replaced with empty strings. Defaults to 0 (no prompt replacement).",
    )
    parser.add_argument(
        "--max_sequence_length",
        type=int,
        default=77,
        help="Maximum sequence length to use with with the T5 text encoder",
    )
    parser.add_argument(
        "--validation_prompt",
        type=str,
        default=None,
        nargs="+",
        help=(
            "A set of prompts evaluated every `--validation_steps` and logged to `--report_to`."
        ),
    )
    parser.add_argument(
        "--validation_image",
        type=str,
        default=None,
        nargs="+",
        help=(
            "A set of paths to the controlnet conditioning image be evaluated every `--validation_steps`"
            " and logged to `--report_to`."
        ),
    )
    parser.add_argument(
        "--num_validation_images",
        type=int,
        default=4,
        help="Number of images to be generated for each `--validation_image`, `--validation_prompt` pair",
    )
    parser.add_argument(
        "--validation_steps",
        type=int,
        default=1000,
        help=(
            "Run validation every X steps. Validation consists of computing SSIM on validation set."
        ),
    )
    parser.add_argument("--validation_num_inference_steps", type=int, default=20)
    parser.add_argument("--validation_guidance_scale", type=float, default=7.0)
    parser.add_argument("--negative_prompt", type=str, default="")
    parser.add_argument("--start_point", type=str, choices=["lr", "noise"], default="noise")
    parser.add_argument("--latent_tiled_size", type=int, default=64)
    parser.add_argument("--latent_tiled_overlap", type=int, default=24)
    parser.add_argument(
        "--tracker_project_name",
        type=str,
        default="train_controlnet",
        help=(
            "The `project_name` argument passed to Accelerator.init_trackers"
        ),
    )

    parser.add_argument("--null_text_ratio", type=float, default=0.5)
    parser.add_argument('--trainable_modules', nargs='*', type=str, default=["control", "ADD"])
    
    if input_args is not None:
        args = parser.parse_args(input_args)
    else:
        args = parser.parse_args()

    if args.tra_data_dir is None:
        raise ValueError("Specify `--tra_data_dir`")

    if args.proportion_empty_prompts < 0 or args.proportion_empty_prompts > 1:
        raise ValueError("`--proportion_empty_prompts` must be in the range [0, 1].")

    if args.resolution % 8 != 0:
        raise ValueError(
            "`--resolution` must be divisible by 8 for consistently sized encoded images between the VAE and the controlnet encoder."
        )

    return args



# Copied from dreambooth sd3 example
def _encode_prompt_with_t5(
    text_encoder,
    tokenizer,
    max_sequence_length,
    prompt=None,
    num_images_per_prompt=1,
    device=None,
):
    prompt = [prompt] if isinstance(prompt, str) else prompt
    batch_size = len(prompt)

    text_inputs = tokenizer(
        prompt,
        padding="max_length",
        max_length=max_sequence_length,
        truncation=True,
        add_special_tokens=True,
        return_tensors="pt",
    )
    text_input_ids = text_inputs.input_ids
    prompt_embeds = text_encoder(text_input_ids.to(device))[0]

    dtype = text_encoder.dtype
    prompt_embeds = prompt_embeds.to(dtype=dtype, device=device)

    _, seq_len, _ = prompt_embeds.shape

    # duplicate text embeddings and attention mask for each generation per prompt, using mps friendly method
    prompt_embeds = prompt_embeds.repeat(1, num_images_per_prompt, 1)
    prompt_embeds = prompt_embeds.view(batch_size * num_images_per_prompt, seq_len, -1)

    return prompt_embeds


# Copied from dreambooth sd3 example
def _encode_prompt_with_clip(
    text_encoder,
    tokenizer,
    prompt: str,
    device=None,
    num_images_per_prompt: int = 1,
):
    prompt = [prompt] if isinstance(prompt, str) else prompt
    batch_size = len(prompt)

    text_inputs = tokenizer(
        prompt,
        padding="max_length",
        max_length=77,
        truncation=True,
        return_tensors="pt",
    )

    text_input_ids = text_inputs.input_ids
    prompt_embeds = text_encoder(text_input_ids.to(device), output_hidden_states=True)

    pooled_prompt_embeds = prompt_embeds[0]
    prompt_embeds = prompt_embeds.hidden_states[-2]
    prompt_embeds = prompt_embeds.to(dtype=text_encoder.dtype, device=device)

    _, seq_len, _ = prompt_embeds.shape
    # duplicate text embeddings for each generation per prompt, using mps friendly method
    prompt_embeds = prompt_embeds.repeat(1, num_images_per_prompt, 1)
    prompt_embeds = prompt_embeds.view(batch_size * num_images_per_prompt, seq_len, -1)

    return prompt_embeds, pooled_prompt_embeds


# Copied from dreambooth sd3 example
def encode_prompt(
    text_encoders,
    tokenizers,
    prompt: str,
    max_sequence_length,
    device=None,
    num_images_per_prompt: int = 1,
):
    prompt = [prompt] if isinstance(prompt, str) else prompt

    clip_tokenizers = tokenizers[:2]
    clip_text_encoders = text_encoders[:2]

    clip_prompt_embeds_list = []
    clip_pooled_prompt_embeds_list = []
    for tokenizer, text_encoder in zip(clip_tokenizers, clip_text_encoders):
        prompt_embeds, pooled_prompt_embeds = _encode_prompt_with_clip(
            text_encoder=text_encoder,
            tokenizer=tokenizer,
            prompt=prompt,
            device=device if device is not None else text_encoder.device,
            num_images_per_prompt=num_images_per_prompt,
        )
        clip_prompt_embeds_list.append(prompt_embeds)
        clip_pooled_prompt_embeds_list.append(pooled_prompt_embeds)

    clip_prompt_embeds = torch.cat(clip_prompt_embeds_list, dim=-1)
    pooled_prompt_embeds = torch.cat(clip_pooled_prompt_embeds_list, dim=-1)

    t5_prompt_embed = _encode_prompt_with_t5(
        text_encoders[-1],
        tokenizers[-1],
        max_sequence_length,
        prompt=prompt,
        num_images_per_prompt=num_images_per_prompt,
        device=device if device is not None else text_encoders[-1].device,
    )

    clip_prompt_embeds = torch.nn.functional.pad(
        clip_prompt_embeds, (0, t5_prompt_embed.shape[-1] - clip_prompt_embeds.shape[-1])
    )
    prompt_embeds = torch.cat([clip_prompt_embeds, t5_prompt_embed], dim=-2)
    # prompt_embeds = clip_prompt_embeds


    return prompt_embeds, pooled_prompt_embeds


def main(args):
    if args.report_to == "wandb" and args.hub_token is not None:
        raise ValueError(
            "You cannot use both --report_to=wandb and --hub_token due to a security risk of exposing your token."
            " Please use `huggingface-cli login` to authenticate with the Hub."
        )

    if torch.backends.mps.is_available() and args.mixed_precision == "bf16":
        # due to pytorch#99272, MPS does not yet support bfloat16.
        raise ValueError(
            "Mixed precision training with bfloat16 is not supported on MPS. Please use fp16 (recommended) or fp32 instead."
        )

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

    # Disable AMP for MPS.
    if torch.backends.mps.is_available():
        accelerator.native_amp = False

    if args.report_to == "wandb":
        if not is_wandb_available():
            raise ImportError("Make sure to install wandb if you want to use it for logging during training.")

    # Make one log on every process with the configuration for debugging.
    logging.basicConfig(
        format="%(asctime)s - %(levelname)s - %(name)s - %(message)s",
        datefmt="%m/%d/%Y %H:%M:%S",
        level=logging.INFO,
    )
    logger.info(accelerator.state, main_process_only=False)
    if accelerator.is_local_main_process:
        transformers.utils.logging.set_verbosity_warning()
        diffusers.utils.logging.set_verbosity_info()
    else:
        transformers.utils.logging.set_verbosity_error()
        diffusers.utils.logging.set_verbosity_error()

    # If passed along, set the training seed now.
    if args.seed is not None:
        set_seed(args.seed)

    # Handle the repository creation
    if accelerator.is_main_process:
        if args.output_dir is not None:
            os.makedirs(args.output_dir, exist_ok=True)

        if args.push_to_hub:
            repo_id = create_repo(
                repo_id=args.hub_model_id or Path(args.output_dir).name, exist_ok=True, token=args.hub_token
            ).repo_id

    # Load scheduler and models
    noise_scheduler = FlowMatchEulerDiscreteScheduler.from_pretrained(
        args.pretrained_model_name_or_path, subfolder="scheduler"
    )
    noise_scheduler_copy = copy.deepcopy(noise_scheduler)

    # VAE is only used for validation SSIM: decode predicted/GT latents to RGB images.
    # We do not call any pipeline during validation.
    vae = AutoencoderKL.from_pretrained(
        args.pretrained_model_name_or_path,
        subfolder="vae",
        revision=args.revision,
        variant=args.variant,
    )
    vae.requires_grad_(False)

    if args.transformer_model_name_or_path is not None:
        transformer = SD3Transformer2DModel.from_pretrained_local(
            args.transformer_model_name_or_path, subfolder="transformer", revision=args.revision, variant=args.variant
        )
    else:
        transformer = SD3Transformer2DModel.from_pretrained_local(
            args.pretrained_model_name_or_path, subfolder="transformer", revision=args.revision, variant=args.variant
        )
    # ---------------------------------------------------------------

    transformer.requires_grad_(False)

    # release the cross-attention part in the unet.
    for name, params in transformer.named_parameters():
        if any(trainable_modules in name for trainable_modules in tuple(args.trainable_modules)):
            print(f'{name} in <transformer> will be optimized.' )
            params.requires_grad = True
    

    # Taken from [Sayak Paul's Diffusers PR #6511](https://github.com/huggingface/diffusers/pull/6511/files)
    def unwrap_model(model):
        model = accelerator.unwrap_model(model)
        model = model._orig_mod if is_compiled_module(model) else model
        return model

    # `accelerate` 0.16.0 will have better support for customized saving
    if version.parse(accelerate.__version__) >= version.parse("0.16.0"):
        # create custom saving & loading hooks so that `accelerator.save_state(...)` serializes in a nice format
        def save_model_hook(models, weights, output_dir):
            if accelerator.is_main_process:
                i = len(weights) - 1

                while len(weights) > 0:
                    weights.pop()
                    model = models[i]

                    sub_dir = "transformer"
                    model.save_pretrained(os.path.join(output_dir, sub_dir))

                    i -= 1

        def load_model_hook(models, input_dir):
            model = models.pop()
            load_model = SD3Transformer2DModel.from_pretrained(
                input_dir, 
                subfolder="transformer", 
                low_cpu_mem_usage=False, 
                ignore_mismatched_sizes=True
            ) 

            # load diffusers style into model
            model.register_to_config(**load_model.config)

            model.load_state_dict(load_model.state_dict())
            del load_model

        accelerator.register_save_state_pre_hook(save_model_hook)
        accelerator.register_load_state_pre_hook(load_model_hook)


    # Check that all trainable models are in full precision
    low_precision_error_string = (
        " Please make sure to always have all model weights in full float32 precision when starting training - even if"
        " doing mixed precision training, copy of the weights should still be float32."
    )

    # Enable TF32 for faster training on Ampere GPUs
    if args.allow_tf32:
        torch.backends.cuda.matmul.allow_tf32 = True

    if args.scale_lr:
        args.learning_rate = (
            args.learning_rate * args.gradient_accumulation_steps * args.train_batch_size * accelerator.num_processes
        )

    # Use 8-bit Adam for lower memory usage or to fine-tune the model in 16GB GPUs
    if args.use_8bit_adam:
        try:
            import bitsandbytes as bnb
        except ImportError:
            raise ImportError(
                "To use 8-bit Adam, please install the bitsandbytes library: `pip install bitsandbytes`."
            )
        optimizer_class = bnb.optim.AdamW8bit
    else:
        optimizer_class = torch.optim.AdamW

    # Optimizer creation
    params_to_optimize = list(filter(lambda p: p.requires_grad, transformer.parameters()))
    optimizer = optimizer_class(
        params_to_optimize,
        lr=args.learning_rate,
        betas=(args.adam_beta1, args.adam_beta2),
        weight_decay=args.adam_weight_decay,
        eps=args.adam_epsilon,
    )

    # For mixed precision training we cast the text_encoder and vae weights to half-precision
    weight_dtype = torch.float32
    if accelerator.mixed_precision == "fp16":
        weight_dtype = torch.float16
    elif accelerator.mixed_precision == "bf16":
        weight_dtype = torch.bfloat16

    # Move transformer and VAE to device and cast to weight_dtype
    transformer.to(accelerator.device, dtype=weight_dtype)
    vae.to(accelerator.device, dtype=weight_dtype)

    # ------------------ 初始化 EMA ------------------
    if args.use_ema:
        ema_model = EMAModel(
            transformer.parameters(),
            decay=args.ema_decay,
            model_cls=SD3Transformer2DModel,
            model_config=transformer.config
        )
        ema_model.to(accelerator.device)
    # -----------------------------------------------

    # Make sure the trainable params are in float32.
    if args.mixed_precision == "fp16":
        models = [transformer]
        # only upcast trainable parameters (LoRA) into fp32
        cast_training_params(models, dtype=torch.float32)

    # ------------------ 数据集定义 ------------------
    train_dataset = TrainPairedCaptionDataset(
        root_folder=args.tra_data_dir, 
        null_text_ratio=args.null_text_ratio,
    )

    if args.val_data_dir is not None:
        val_dataset = ValPairedCaptionDataset(
            root_folder=args.val_data_dir,
            null_text_ratio=0.0 # 验证阶段不作 null text drop
        )
        # 截取最多 max_samples 个用于测试
        max_samples = min(len(val_dataset), args.val_max_samples)
        val_subset = torch.utils.data.Subset(val_dataset, range(max_samples))
        val_dataloader = torch.utils.data.DataLoader(
            val_subset,
            shuffle=False,
            batch_size=1, # 验证建议 bs=1 方便评价和出图
            num_workers=0
        )
    # -----------------------------------------------

    def compute_text_embeddings(batch, text_encoders, tokenizers):
        with torch.no_grad():
            prompt = batch["prompts"]
            prompt_embeds, pooled_prompt_embeds = encode_prompt(
                text_encoders, tokenizers, prompt, args.max_sequence_length
            )
            prompt_embeds = prompt_embeds.to(accelerator.device)
            pooled_prompt_embeds = pooled_prompt_embeds.to(accelerator.device)
        return {"prompt_embeds": prompt_embeds, "pooled_prompt_embeds": pooled_prompt_embeds}

    train_dataloader = torch.utils.data.DataLoader(
        train_dataset,
        shuffle=True,
        batch_size=args.train_batch_size,
        num_workers=args.dataloader_num_workers,
    )

    # Scheduler and math around the number of training steps.
    overrode_max_train_steps = False
    num_update_steps_per_epoch = math.ceil(len(train_dataloader) / args.gradient_accumulation_steps)
    if args.max_train_steps is None:
        args.max_train_steps = args.num_train_epochs * num_update_steps_per_epoch
        overrode_max_train_steps = True

    lr_scheduler = get_scheduler(
        args.lr_scheduler,
        optimizer=optimizer,
        num_warmup_steps=args.lr_warmup_steps * accelerator.num_processes,
        num_training_steps=args.max_train_steps * accelerator.num_processes,
        num_cycles=args.lr_num_cycles,
        power=args.lr_power,
    )

    # Prepare everything with our `accelerator`.
    transformer, optimizer, train_dataloader, lr_scheduler = accelerator.prepare(
        transformer, optimizer, train_dataloader, lr_scheduler
    )

    # We need to recalculate our total training steps as the size of the training dataloader may have changed.
    num_update_steps_per_epoch = math.ceil(len(train_dataloader) / args.gradient_accumulation_steps)
    if overrode_max_train_steps:
        args.max_train_steps = args.num_train_epochs * num_update_steps_per_epoch
    # Afterwards we recalculate our number of training epochs
    args.num_train_epochs = math.ceil(args.max_train_steps / num_update_steps_per_epoch)

    # We need to initialize the trackers we use, and also store our configuration.
    # The trackers initializes automatically on the main process.
    if accelerator.is_main_process:
        tracker_config = dict(vars(args))
        tracker_config.pop("validation_prompt", None)
        tracker_config.pop("validation_image", None)
        accelerator.init_trackers(args.tracker_project_name, config=tracker_config)

    # ------------------ 初始化评价指标 ------------------
    if accelerator.is_main_process:
        ssim_metric = StructuralSimilarityIndexMeasure(data_range=1.0).to(accelerator.device)
        best_ssim = -1.0
    # ---------------------------------------------------

    # Train!
    total_batch_size = args.train_batch_size * accelerator.num_processes * args.gradient_accumulation_steps

    logger.info("***** Running training *****")
    logger.info(f"  Num examples = {len(train_dataset)}")
    logger.info(f"  Num batches each epoch = {len(train_dataloader)}")
    logger.info(f"  Num Epochs = {args.num_train_epochs}")
    logger.info(f"  Instantaneous batch size per device = {args.train_batch_size}")
    logger.info(f"  Total train batch size (w. parallel, distributed & accumulation) = {total_batch_size}")
    logger.info(f"  Gradient Accumulation steps = {args.gradient_accumulation_steps}")
    logger.info(f"  Total optimization steps = {args.max_train_steps}")
    global_step = 0
    first_epoch = 0

    # Potentially load in the weights and states from a previous save
    if args.resume_from_checkpoint:
        if args.resume_from_checkpoint != "latest":
            path = os.path.basename(args.resume_from_checkpoint)
        else:
            dirs = os.listdir(args.output_dir)
            dirs = [d for d in dirs if d.startswith("checkpoint")]
            dirs = sorted(dirs, key=lambda x: int(x.split("-")[1]))
            path = dirs[-1] if len(dirs) > 0 else None

        if path is None:
            accelerator.print(
                f"Checkpoint '{args.resume_from_checkpoint}' does not exist. Starting a new training run."
            )
            args.resume_from_checkpoint = None
            initial_global_step = 0
        else:
            accelerator.print(f"Resuming from checkpoint {path}")
            accelerator.load_state(os.path.join(args.output_dir, path))
            global_step = int(path.split("-")[1])
            initial_global_step = global_step
            first_epoch = global_step // num_update_steps_per_epoch
    else:
        initial_global_step = 0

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
        """Decode SD3 latents to RGB tensors in [0, 1] for SSIM.

        The dataset stores latents, not RGB images. Therefore validation SSIM must
        decode both predicted latents and ground-truth latents with the VAE.
        This function is the inverse of the usual SD3 latent normalization:
            latent = (latent - shift_factor) * scaling_factor
        """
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
        """Select evenly spaced scheduler timesteps, including first and last."""
        timesteps = noise_scheduler_copy.timesteps.to(accelerator.device)
        if num_steps is None or num_steps >= len(timesteps):
            return timesteps
        if num_steps <= 1:
            return timesteps[-1:]
        indices = torch.linspace(0, len(timesteps) - 1, steps=num_steps, device=accelerator.device).long()
        return timesteps[indices]

    def sample_latents_without_pipeline(
        controlnet_image,
        prompt_embeds,
        pooled_prompt_embeds,
        latent_shape_source,
    ):
        """Simple Euler flow-matching sampler that calls transformer directly.

        This replaces validation-time pipeline inference. It uses the same custom
        transformer call signature as training and returns predicted HR latents.
        """
        if args.start_point == "lr" and controlnet_image.shape == latent_shape_source.shape:
            sample = controlnet_image.clone()
        else:
            sample = torch.randn_like(latent_shape_source)

        sample_timesteps = get_validation_timesteps(args.validation_num_inference_steps)

        for i, t in enumerate(sample_timesteps):
            timestep = t.expand(sample.shape[0])
            sigma = get_sigmas(timestep, n_dim=sample.ndim, dtype=sample.dtype)

            pred_velocity = transformer(
                hidden_states=sample,
                controlnet_image=controlnet_image,
                timestep=timestep,
                encoder_hidden_states=prompt_embeds,
                pooled_projections=pooled_prompt_embeds,
                return_dict=False,
            )[0]

            if i + 1 < len(sample_timesteps):
                next_timestep = sample_timesteps[i + 1].expand(sample.shape[0])
                next_sigma = get_sigmas(next_timestep, n_dim=sample.ndim, dtype=sample.dtype)
            else:
                next_sigma = torch.zeros_like(sigma)

            # x_{sigma_next} = x_sigma + (sigma_next - sigma) * v_theta(x_sigma, sigma)
            dt = next_sigma - sigma
            sample = sample + dt * pred_velocity

        return sample

    free_memory()

    for epoch in range(first_epoch, args.num_train_epochs):
        
        # ------------------ 修改：每个 Epoch 的进度条 ------------------
        progress_bar = tqdm(
            total=len(train_dataloader),
            desc=f"Epoch {epoch}/{args.num_train_epochs}",
            disable=not accelerator.is_local_main_process,
        )
        
        for step, batch in enumerate(train_dataloader):
            with accelerator.accumulate(transformer):
                model_input = batch["pixel_values"].to(dtype=weight_dtype)
                controlnet_image = batch["conditioning_pixel_values"].to(dtype=weight_dtype)

                noise = torch.randn_like(model_input)
                bsz = model_input.shape[0]

                u = compute_density_for_timestep_sampling(
                    weighting_scheme=args.weighting_scheme,
                    batch_size=bsz,
                    logit_mean=args.logit_mean,
                    logit_std=args.logit_std,
                    mode_scale=args.mode_scale,
                )
                indices = (u * noise_scheduler_copy.config.num_train_timesteps).long()
                timesteps = noise_scheduler_copy.timesteps[indices].to(device=model_input.device)

                sigmas = get_sigmas(timesteps, n_dim=model_input.ndim, dtype=model_input.dtype)
                noisy_model_input = (1.0 - sigmas) * model_input + sigmas * noise

                prompt_embeds = batch["prompt_embeds"].to(dtype=model_input.dtype)
                pooled_prompt_embeds = batch["pooled_prompt_embeds"].to(dtype=model_input.dtype)

                model_pred = transformer(
                    hidden_states=noisy_model_input,
                    controlnet_image=controlnet_image,
                    timestep=timesteps,
                    encoder_hidden_states=prompt_embeds,
                    pooled_projections=pooled_prompt_embeds,
                    return_dict=False,
                )[0]

                if args.precondition_outputs:
                    model_pred = model_pred * (-sigmas) + noisy_model_input

                weighting = compute_loss_weighting_for_sd3(weighting_scheme=args.weighting_scheme, sigmas=sigmas)

                if args.precondition_outputs:
                    target = model_input
                else:
                    target = noise - model_input

                loss = torch.mean(
                    (weighting.float() * (model_pred.float() - target.float()) ** 2).reshape(target.shape[0], -1),
                    1,
                )
                loss = loss.mean()

                accelerator.backward(loss)
                if accelerator.sync_gradients:
                    params_to_clip = transformer.parameters()
                    accelerator.clip_grad_norm_(params_to_clip, args.max_grad_norm)
                
                optimizer.step()
                lr_scheduler.step()
                optimizer.zero_grad(set_to_none=args.set_grads_to_none)
                
                # ------------------ 更新 EMA ------------------
                if args.use_ema and accelerator.sync_gradients:
                    ema_model.step(transformer.parameters())
                # ---------------------------------------------

            if accelerator.sync_gradients:
                progress_bar.update(1)
                global_step += 1

                if accelerator.is_main_process:
                    # 1. 保存常规 Checkpoint
                    if global_step % args.checkpointing_steps == 0:
                        if args.checkpoints_total_limit is not None:
                            checkpoints = os.listdir(args.output_dir)
                            checkpoints = [d for d in checkpoints if d.startswith("checkpoint")]
                            checkpoints = sorted(checkpoints, key=lambda x: int(x.split("-")[1]))

                            if len(checkpoints) >= args.checkpoints_total_limit:
                                num_to_remove = len(checkpoints) - args.checkpoints_total_limit + 1
                                removing_checkpoints = checkpoints[0:num_to_remove]
                                for removing_checkpoint in removing_checkpoints:
                                    removing_checkpoint = os.path.join(args.output_dir, removing_checkpoint)
                                    shutil.rmtree(removing_checkpoint)

                        # 在保存常规 Checkpoint 时同步保存 EMA 权重
                        if args.use_ema:
                            ema_model.store(transformer.parameters())
                            ema_model.copy_to(transformer.parameters())
                            
                        save_path = os.path.join(args.output_dir, f"checkpoint-{global_step}")
                        accelerator.save_state(save_path)
                        logger.info(f"Saved state to {save_path}")
                        
                        if args.use_ema:
                            ema_model.restore(transformer.parameters())

                    # ======================================================================
                    # 2. 验证阶段：不调用 pipeline，直接 transformer 采样 + VAE decode + SSIM
                    # ======================================================================
                    if args.val_data_dir is not None and global_step % args.validation_steps == 0:
                        logger.info(f"Running validation at step {global_step}...")

                        if args.use_ema:
                            ema_model.store(transformer.parameters())
                            ema_model.copy_to(transformer.parameters())

                        transformer.eval()
                        vae.eval()

                        total_ssim = 0.0
                        total_val_loss = 0.0
                        num_val_batches = 0
                        image_logs = []

                        with torch.no_grad():
                            for idx, val_batch in enumerate(val_dataloader):
                                model_input = val_batch["pixel_values"].to(
                                    accelerator.device, dtype=weight_dtype
                                )
                                controlnet_image = val_batch["conditioning_pixel_values"].to(
                                    accelerator.device, dtype=weight_dtype
                                )
                                prompt_embeds = val_batch["prompt_embeds"].to(
                                    accelerator.device, dtype=weight_dtype
                                )
                                pooled_prompt_embeds = val_batch["pooled_prompt_embeds"].to(
                                    accelerator.device, dtype=weight_dtype
                                )

                                # ----------------------------------------------------------
                                # 2.1 Validation loss: same objective as training, no backward
                                # ----------------------------------------------------------
                                noise = torch.randn_like(model_input)
                                bsz = model_input.shape[0]

                                u = compute_density_for_timestep_sampling(
                                    weighting_scheme=args.weighting_scheme,
                                    batch_size=bsz,
                                    logit_mean=args.logit_mean,
                                    logit_std=args.logit_std,
                                    mode_scale=args.mode_scale,
                                )
                                indices = (u * noise_scheduler_copy.config.num_train_timesteps).long()
                                timesteps = noise_scheduler_copy.timesteps[indices].to(device=model_input.device)

                                sigmas = get_sigmas(timesteps, n_dim=model_input.ndim, dtype=model_input.dtype)
                                noisy_model_input = (1.0 - sigmas) * model_input + sigmas * noise

                                model_pred = transformer(
                                    hidden_states=noisy_model_input,
                                    controlnet_image=controlnet_image,
                                    timestep=timesteps,
                                    encoder_hidden_states=prompt_embeds,
                                    pooled_projections=pooled_prompt_embeds,
                                    return_dict=False,
                                )[0]

                                if args.precondition_outputs:
                                    pred_for_loss = model_pred * (-sigmas) + noisy_model_input
                                    target = model_input
                                else:
                                    pred_for_loss = model_pred
                                    target = noise - model_input

                                weighting = compute_loss_weighting_for_sd3(
                                    weighting_scheme=args.weighting_scheme,
                                    sigmas=sigmas,
                                )

                                val_loss = torch.mean(
                                    (
                                        weighting.float()
                                        * (pred_for_loss.float() - target.float()) ** 2
                                    ).reshape(target.shape[0], -1),
                                    dim=1,
                                ).mean()
                                total_val_loss += val_loss.detach().item()

                                # ----------------------------------------------------------
                                # 2.2 SSIM: direct sampling without pipeline, then VAE decode
                                # ----------------------------------------------------------
                                pred_latents = sample_latents_without_pipeline(
                                    controlnet_image=controlnet_image,
                                    prompt_embeds=prompt_embeds,
                                    pooled_prompt_embeds=pooled_prompt_embeds,
                                    latent_shape_source=model_input,
                                )

                                pred_images = decode_latents_to_images(pred_latents)
                                gt_images = decode_latents_to_images(model_input)

                                if pred_images.shape[-2:] != gt_images.shape[-2:]:
                                    gt_images = torch.nn.functional.interpolate(
                                        gt_images,
                                        size=pred_images.shape[-2:],
                                        mode="bilinear",
                                        align_corners=False,
                                    )

                                ssim_score = ssim_metric(
                                    pred_images.float(),
                                    gt_images.float(),
                                ).item()
                                total_ssim += ssim_score
                                num_val_batches += 1

                                if idx < 4:
                                    image_logs.append({
                                        "generated_image": pred_images[0].detach().float().cpu(),
                                        "ground_truth": gt_images[0].detach().float().cpu(),
                                        "ssim": ssim_score,
                                    })

                        avg_val_loss = total_val_loss / max(num_val_batches, 1)
                        avg_ssim = total_ssim / max(num_val_batches, 1)

                        logger.info(
                            f"Step {global_step} - Validation loss: {avg_val_loss:.6f}, "
                            f"Average SSIM: {avg_ssim:.4f}"
                        )
                        accelerator.log(
                            {
                                "val/loss": avg_val_loss,
                                "val/ssim": avg_ssim,
                            },
                            step=global_step,
                        )

                        # 记录可视化图像
                        for tracker in accelerator.trackers:
                            if tracker.name == "tensorboard":
                                for log_idx, log_data in enumerate(image_logs):
                                    tracker.writer.add_images(
                                        f"Val_Step_{global_step}/sample_{log_idx}",
                                        torch.stack([
                                            log_data["generated_image"],
                                            log_data["ground_truth"],
                                        ]),
                                        global_step,
                                    )
                            elif tracker.name == "wandb":
                                import wandb
                                wandb_images = [
                                    wandb.Image(
                                        log_data["generated_image"].permute(1, 2, 0).numpy(),
                                        caption=f"SSIM: {log_data['ssim']:.3f}",
                                    )
                                    for log_data in image_logs
                                ]
                                tracker.log({"Validation Generations": wandb_images}, step=global_step)

                        # 依据 SSIM 决定是否保存最优模型
                        if avg_ssim > best_ssim:
                            best_ssim = avg_ssim
                            logger.info(f"New best SSIM found: {best_ssim:.4f}! Saving best model...")
                            best_model_path = os.path.join(args.output_dir, "best_model")
                            if os.path.exists(best_model_path):
                                shutil.rmtree(best_model_path)
                            accelerator.unwrap_model(transformer).save_pretrained(
                                os.path.join(best_model_path, "transformer")
                            )

                        transformer.train()

                        if args.use_ema:
                            ema_model.restore(transformer.parameters())
                    # ======================================================================

            logs = {"loss": loss.detach().item(), "lr": lr_scheduler.get_last_lr()[0]}
            progress_bar.set_postfix(**logs)
            accelerator.log(logs, step=global_step)

            if global_step >= args.max_train_steps:
                break
        
        # Epoch 结束，关闭进度条
        progress_bar.close()

        if global_step >= args.max_train_steps:
            break

    # 结束训练
    accelerator.wait_for_everyone()
    accelerator.end_training()

if __name__ == "__main__":
    args = parse_args()
    main(args)
