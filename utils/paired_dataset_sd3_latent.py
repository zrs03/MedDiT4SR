import glob
import os
import random
import torch
from PIL import Image
from torchvision import transforms
from torch.utils import data as data


class BasePairedCaptionDataset(data.Dataset):
    def __init__(self, root_folder, null_text_ratio=0.0):
        super(BasePairedCaptionDataset, self).__init__()
        self.null_text_ratio = null_text_ratio

        lr_path = os.path.join(root_folder, "lr")
        sr_bicubic_path = os.path.join(root_folder, "sr_bicubic")
        gt_path = os.path.join(root_folder, "gt")
        latent_lr_path = os.path.join(root_folder, "latent_lr")
        latent_gt_path = os.path.join(root_folder, "latent_hr")
        prompt_embeds_path = os.path.join(root_folder, "prompt_embeds")
        pooled_prompt_embeds_path = os.path.join(root_folder, "pooled_prompt_embeds")

        self.lr_list = sorted(glob.glob(os.path.join(lr_path, "*.png")))
        self.sr_bicubic_list = sorted(glob.glob(os.path.join(sr_bicubic_path, "*.png")))
        self.gt_list = sorted(glob.glob(os.path.join(gt_path, "*.png")))

        self.latent_lr_list = sorted(glob.glob(os.path.join(latent_lr_path, "*.pt")))
        self.latent_gt_list = sorted(glob.glob(os.path.join(latent_gt_path, "*.pt")))
        self.prompt_embeds_path_list = sorted(glob.glob(os.path.join(prompt_embeds_path, "*.pt")))
        self.pooled_prompt_embeds_path_list = sorted(glob.glob(os.path.join(pooled_prompt_embeds_path, "*.pt")))

        self.null_pooled_prompt_embeds_path = os.path.join(
            pooled_prompt_embeds_path, "NULL_pooled_prompt_embeds.pt"
        )
        self.null_prompt_embeds_path = os.path.join(
            prompt_embeds_path, "NULL_prompt_embeds.pt"
        )

        self.image_transform = transforms.ToTensor()

    def _load_image(self, path):
        image = Image.open(path).convert("RGB")
        return self.image_transform(image)

    def __getitem__(self, index):
        lr = self._load_image(self.lr_list[index])
        sr_bicubic = self._load_image(self.sr_bicubic_list[index])
        gt = self._load_image(self.gt_list[index])

        gt_latent = torch.load(self.latent_gt_list[index])
        lr_latent = torch.load(self.latent_lr_list[index])

        if self.null_text_ratio > 0 and random.random() < self.null_text_ratio:
            prompt_embeds = torch.load(self.null_prompt_embeds_path)
            pooled_prompt_embeds = torch.load(self.null_pooled_prompt_embeds_path)
        else:
            prompt_embeds = torch.load(self.prompt_embeds_path_list[index])
            pooled_prompt_embeds = torch.load(self.pooled_prompt_embeds_path_list[index])

        return {
            "lr": lr,
            "sr_bicubic": sr_bicubic,
            "gt": gt,
            "lr_latent": lr_latent.squeeze(0),
            "gt_latent": gt_latent.squeeze(0),
            "prompt_embeds": prompt_embeds.squeeze(0),
            "pooled_prompt_embeds": pooled_prompt_embeds.squeeze(0),
        }

    def __len__(self):
        return len(self.latent_gt_list)


class TrainPairedCaptionDataset(BasePairedCaptionDataset):
    def __init__(self, root_folder, null_text_ratio=0.2):
        super().__init__(root_folder, null_text_ratio)

        if self.null_prompt_embeds_path in self.prompt_embeds_path_list:
            self.prompt_embeds_path_list.remove(self.null_prompt_embeds_path)
        if self.null_pooled_prompt_embeds_path in self.pooled_prompt_embeds_path_list:
            self.pooled_prompt_embeds_path_list.remove(self.null_pooled_prompt_embeds_path)

        assert len(self.latent_lr_list) == len(self.latent_gt_list)
        assert len(self.latent_lr_list) == len(self.prompt_embeds_path_list)
        assert len(self.latent_lr_list) == len(self.pooled_prompt_embeds_path_list)

        assert len(self.lr_list) == len(self.latent_lr_list)
        assert len(self.sr_bicubic_list) == len(self.latent_lr_list)
        assert len(self.gt_list) == len(self.latent_gt_list)


class ValPairedCaptionDataset(BasePairedCaptionDataset):
    def __init__(self, root_folder, null_text_ratio=0.0):
        super().__init__(root_folder, null_text_ratio=null_text_ratio)

        assert len(self.latent_lr_list) == len(self.latent_gt_list)
        assert len(self.latent_lr_list) == len(self.prompt_embeds_path_list)
        assert len(self.latent_lr_list) == len(self.pooled_prompt_embeds_path_list)

        assert len(self.lr_list) == len(self.latent_lr_list)
        assert len(self.sr_bicubic_list) == len(self.latent_lr_list)
        assert len(self.gt_list) == len(self.latent_gt_list)