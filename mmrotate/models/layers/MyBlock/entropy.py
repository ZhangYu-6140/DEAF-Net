import torch
import torch.nn as nn
import numpy as np
from typing import Tuple
from scipy.stats import entropy
from mmrotate.registry import MODELS
import cv2

@MODELS.register_module()
class ImageEntropyCalculator(nn.Module):
    """基于您现有逻辑的PyTorch信息熵计算器"""
    
    def __init__(self, bins: int = 256, eps: float = 1e-10):
        super().__init__()
        self.bins = bins
        self.eps = eps
    
    def calculate_entropy_weight_torch(self, image: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        完全基于PyTorch的信息熵计算
        """
        if len(image.shape) == 3:
            image = image.unsqueeze(0)
            squeeze_output = True
        else:
            squeeze_output = False
            
        B, C, H, W = image.shape
        entropies = []
        raw_entropies = []
        
        for b in range(B):
            # 转换为灰度图
            if C == 3:
                gray = 0.299 * image[b, 2] + 0.587 * image[b, 1] + 0.114 * image[b, 0]
            else:
                gray = image[b, 0]
            
            # 将像素值缩放到 [0, 255] 范围并转换为整数
            gray_scaled = (gray * 255).clamp(0, 255).long()
            
            # 使用 PyTorch 计算直方图
            hist = torch.histc(gray_scaled.float(), bins=256, min=0, max=255)
            
            # 归一化直方图
            hist = hist / (hist.sum() + self.eps)
            
            # 使用 PyTorch 计算熵
            # 添加小值避免 log(0)
            hist_safe = hist + self.eps
            img_entropy = -(hist_safe * torch.log(hist_safe)).sum()
            
            # 归一化到0-1范围
            normalized_entropy = img_entropy / 8.0
            normalized_entropy = torch.clamp(normalized_entropy, 0.0, 1.0)
            
            entropies.append(normalized_entropy)
            raw_entropies.append(img_entropy)
        
        entropies = torch.stack(entropies)
        raw_entropies = torch.stack(raw_entropies)
        
        if squeeze_output:
            entropies = entropies.squeeze(0)
            raw_entropies = raw_entropies.squeeze(0)
            
        return entropies, raw_entropies
    
    def calculate_relative_entropy_weights_torch(self, ir_image: torch.Tensor, rgb_image: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        PyTorch版本的相对熵权重计算，完全基于您的逻辑
        Args:
            ir_image: 红外图像 (B, C, H, W)
            rgb_image: RGB图像 (B, C, H, W)
        Returns:
            w_ir: 红外权重 (B, 1, 1, 1)
            w_rgb: RGB权重 (B, 1, 1, 1)
            ir_raw: 红外原始熵值 (B,)
            rgb_raw: RGB原始熵值 (B,)
        """
        ir_entropy, ir_raw = self.calculate_entropy_weight_torch(ir_image)
        rgb_entropy, rgb_raw = self.calculate_entropy_weight_torch(rgb_image)
        
        # 相对权重归一化（与您的逻辑完全一致）
        total_entropy = ir_entropy + rgb_entropy
        
        # 处理总熵为0的情况
        mask = total_entropy > 0
        w_ir = torch.where(mask, ir_entropy / total_entropy, torch.tensor(0.5, device=ir_image.device))
        w_rgb = torch.where(mask, rgb_entropy / total_entropy, torch.tensor(0.5, device=ir_image.device))
        
        # 调整形状以便广播
        w_ir = w_ir.view(-1, 1, 1, 1)
        w_rgb = w_rgb.view(-1, 1, 1, 1)
        
        return w_ir, w_rgb, ir_raw, rgb_raw
    
    def forward(self, img_ir: torch.Tensor, img_vi: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """前向传播，返回权重用于模型融合"""
        w_ir, w_rgb, _, _ = self.calculate_relative_entropy_weights_torch(img_ir, img_vi)
        return w_ir, w_rgb
    
    

