import glob
import os
import random
import torch
from torchvision import transforms
from torch.utils import data as data

class BasePairedCaptionDataset(data.Dataset):
    def __init__(self, root_folder, null_text_ratio=0.0):
        super(BasePairedCaptionDataset, self).__init__()
        self.null_text_ratio = null_text_ratio
        
        # 路径定义
        lr_path = os.path.join(root_folder, 'latent_lr')
        gt_path = os.path.join(root_folder, 'latent_hr')
        prompt_embeds_path = os.path.join(root_folder, 'prompt_embeds')
        pooled_prompt_embeds_path = os.path.join(root_folder, 'pooled_prompt_embeds')

        # 扫描文件
        self.lr_list = sorted(glob.glob(os.path.join(lr_path, '*.pt')))
        self.gt_list = sorted(glob.glob(os.path.join(gt_path, '*.pt')))
        self.prompt_embeds_path_list = sorted(glob.glob(os.path.join(prompt_embeds_path, '*.pt')))
        self.pooled_prompt_embeds_path_list = sorted(glob.glob(os.path.join(pooled_prompt_embeds_path, '*.pt')))

        # 定义 Null 特征路径
        self.null_pooled_prompt_embeds_path = os.path.join(pooled_prompt_embeds_path, 'NULL_pooled_prompt_embeds.pt')
        self.null_prompt_embeds_path = os.path.join(prompt_embeds_path, 'NULL_prompt_embeds.pt')

    def __getitem__(self, index):
        gt_latent = torch.load(self.gt_list[index])
        lq_latent = torch.load(self.lr_list[index])

        # 如果 ratio > 0 且随机触发，加载 Null 特征
        if self.null_text_ratio > 0 and random.random() < self.null_text_ratio:
            prompt_embeds = torch.load(self.null_prompt_embeds_path)
            pooled_prompt_embeds = torch.load(self.null_pooled_prompt_embeds_path)
        else:
            prompt_embeds = torch.load(self.prompt_embeds_path_list[index])
            pooled_prompt_embeds = torch.load(self.pooled_prompt_embeds_path_list[index])

        return {
            "conditioning_pixel_values": lq_latent.squeeze(0),
            "pixel_values": gt_latent.squeeze(0),
            "prompt_embeds": prompt_embeds.squeeze(0),
            "pooled_prompt_embeds": pooled_prompt_embeds.squeeze(0)
        }

    def __len__(self):
        return len(self.gt_list)

class TrainPairedCaptionDataset(BasePairedCaptionDataset):
    def __init__(self, root_folder, null_text_ratio=0.2):
        super().__init__(root_folder, null_text_ratio)
        if self.null_prompt_embeds_path in self.prompt_embeds_path_list:
            self.prompt_embeds_path_list.remove(self.null_prompt_embeds_path)
        if self.null_pooled_prompt_embeds_path in self.pooled_prompt_embeds_path_list:
            self.pooled_prompt_embeds_path_list.remove(self.null_pooled_prompt_embeds_path)
            
        assert len(self.lr_list) == len(self.gt_list)
        assert len(self.lr_list) == len(self.prompt_embeds_path_list)

class ValPairedCaptionDataset(BasePairedCaptionDataset):
    def __init__(self, root_folder, null_text_ratio=0.0):
        super().__init__(root_folder, null_text_ratio=null_text_ratio)
        
        print(len(self.lr_list), len(self.gt_list), len(self.prompt_embeds_path_list))
        assert len(self.lr_list) == len(self.gt_list)
        assert len(self.lr_list) == len(self.prompt_embeds_path_list)