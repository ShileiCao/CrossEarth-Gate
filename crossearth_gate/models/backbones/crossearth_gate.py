# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the Apache License, Version 2.0
# found in the LICENSE file in the root directory of this source tree.

# References:
#   https://github.com/facebookresearch/dino/blob/main/vision_transformer.py
#   https://github.com/rwightman/pytorch-image-models/tree/master/timm/models/vision_transformer.py
from typing import Dict, List, Optional, Tuple
from mmseg.models.builder import BACKBONES, MODELS
from .dino_v2 import DinoVisionTransformer
from .utils import set_requires_grad, set_train
from torch import nn
from mmengine.model import BaseModule
import torch.nn.functional as F
import math
from .dino_layers import NestedTensorBlock as OriginalBlock, MemEffAttention
from functools import partial
import torch
from torch import Tensor
from .lora_layers import MergedLinear
import re

class Adaptformer(BaseModule):
    """
    A small bottleneck module inserted into a Transformer block for parameter-efficient fine-tuning.
    This module follows the classic "Houlsby" adapter design.
    """
    def __init__(self, in_dim: int, adapter_dim: int = 64, scale=0.1, dropout: float = 0.1, init_cfg=None):
        super().__init__(init_cfg)
        self.project_down = nn.Linear(in_dim, adapter_dim)
        self.nonlinear = nn.GELU()
        self.project_up = nn.Linear(adapter_dim, in_dim)
        self.dropout = nn.Dropout(p=dropout)
        # self.scale = scale
        self.scale = self.scale = nn.Parameter(torch.tensor(scale))
        # Initialize weights for stable training:
        # Down-projection with Kaiming initialization.
        nn.init.kaiming_uniform_(self.project_down.weight, a=math.sqrt(5))
        nn.init.zeros_(self.project_down.bias)
        # Up-projection with zero initialization, so the adapter starts as an identity function.
        nn.init.zeros_(self.project_up.weight)
        nn.init.zeros_(self.project_up.bias)

    def forward(self, x):
        h = self.project_down(x)
        h = self.nonlinear(h)
        h = self.dropout(h)
        h = self.project_up(h)
        h = h*self.scale
        return h

class Adapter(BaseModule):
    """
    A small bottleneck module inserted into a Transformer block for parameter-efficient fine-tuning.
    This module follows the classic "Houlsby" adapter design.
    """
    def __init__(self, in_dim: int, adapter_dim: int = 64, scale=0.1, init_cfg=None):
        super().__init__(init_cfg)
        self.project_down = nn.Linear(in_dim, adapter_dim)
        self.nonlinear = nn.ReLU()
        self.project_up = nn.Linear(adapter_dim, in_dim)

        # Initialize weights for stable training:
        # Down-projection with Kaiming initialization.
        nn.init.kaiming_uniform_(self.project_down.weight, a=math.sqrt(5))
        nn.init.zeros_(self.project_down.bias)
        # Up-projection with zero initialization, so the adapter starts as an identity function.
        nn.init.zeros_(self.project_up.weight)
        nn.init.zeros_(self.project_up.bias)


    def forward(self, x):
        h = self.project_down(x)
        h = self.nonlinear(h)
        h = self.project_up(h)
        return h

class DinoBlockWithAdapter(OriginalBlock):
    """
    Inherits from the original DINOv2 Block and cleanly inserts adapters
    into the forward pass.
    """
    def __init__(self, *args, adapter_dim = 64, earth_dim: int = 64, scale=0.1, cutoff_ratio = 0.3, **kwargs):
        # First, initialize the original block with all its arguments
        super().__init__(*args, **kwargs)

        # Now, add the adapters. The embedding dimension can be inferred from the norm layer.
        embed_dim = self.norm1.normalized_shape[0]
        self.adapter1 = Adaptformer(in_dim=embed_dim, adapter_dim=adapter_dim, scale=scale)
        
        self.adapter2 = Adapter(in_dim=embed_dim, adapter_dim=earth_dim, scale=scale)
        self.adapter3 = Adapter(in_dim=embed_dim, adapter_dim=earth_dim, scale=scale)
        self.adapter23 = Adapter(in_dim=embed_dim, adapter_dim=earth_dim, scale=scale)
        self.adapter23_router = nn.Linear(embed_dim, 3)
        self.adapter23_scale = nn.Parameter(torch.tensor(scale))
        self.cutoff_ratio = cutoff_ratio

    def decompose_fft(self, feats: Tensor) -> Tensor:
        H = int(math.sqrt(feats.shape[0]))
        feats = feats.permute(1, 2, 0).reshape(feats.shape[1], feats.shape[2], H, H)

        assert feats.dim() == 4, "(batch_size, channels, height, width)"
        
        fft = torch.fft.fft2(feats, norm='ortho') 
        fft_shifted = torch.fft.fftshift(fft, dim=(-2, -1))  

        batch_size, channels, H, W = fft_shifted.shape
        cutoff = int(min(H, W) * self.cutoff_ratio // 2) 
        mask_low = torch.zeros_like(fft_shifted)
        cx, cy = H // 2, W // 2
        mask_low[:, :, cx - cutoff:cx + cutoff, cy - cutoff:cy + cutoff] = 1  
        mask_high = 1 - mask_low  

        fft_low = fft_shifted * mask_low
        fft_high = fft_shifted * mask_high
        feats_low = torch.fft.ifft2(torch.fft.ifftshift(fft_low, dim=(-2, -1)), norm='ortho').real
        feats_high = torch.fft.ifft2(torch.fft.ifftshift(fft_high, dim=(-2, -1)), norm='ortho').real
        return feats_low, feats_high

    def forward(self, x):
        """
        This forward pass replicates the original logic but injects adapter calls.
        """
        def attn_residual_func(x_):
            return self.ls1(self.attn(self.norm1(x_)))
        
        def ffn_residual_func(x_):
            return self.ls2(self.mlp(self.norm2(x_)))
        
        # Apply attention, then the first adapter
        attn_output = attn_residual_func(x)
        x = x + self.drop_path1(attn_output)
        
        adapt_x = self.adapter1(x)
        # Apply MLP, then the second adapter
        mlp_output = ffn_residual_func(x)
        x = x + self.drop_path2(mlp_output) + adapt_x
        
        feats = x
        feats = feats.permute(1, 0, 2)
        cls_token, feats = torch.tensor_split(feats, [1], dim=0)  
        combined_feats = feats
        low_freq,high_freq = self.decompose_fft(feats)
        
        batch_size, channels, height, width = low_freq.shape
        low_freq = low_freq.reshape(batch_size, channels,-1).permute(2,0,1)
        high_freq = high_freq.reshape(batch_size, channels,-1).permute(2,0,1)

        delta_feat1 = self.adapter23(combined_feats)
        delta_feat2 = self.adapter2(low_freq)
        delta_feat3 = self.adapter3(high_freq)
        router_weights = self.adapter23_router(feats)  
        router_weights = torch.softmax(router_weights, dim=-1)  
        delta_feat = router_weights[:,:, 0].unsqueeze(-1) * delta_feat1 + \
                        router_weights[:,:, 1].unsqueeze(-1) * delta_feat2 + \
                        router_weights[:,:, 2].unsqueeze(-1) * delta_feat3
        feats = feats + delta_feat * self.adapter23_scale
        feats = torch.cat([cls_token, feats], dim=0)
        feats = feats.permute(1, 0, 2)
        
        return feats


@BACKBONES.register_module()
class CrossEarthGateDinoVisionTransformer(DinoVisionTransformer):
    def __init__(
        self,
        use_lora: bool = True,
        adapter_dim: int = 64,
        lora_alpha: int = 1.,
        lora_dropout: float = 0.,
        earth_dim: int = 32,
        cutoff_ratio = 0.3,
        scale = 0.05,
        winners = None,
        keys = [['lora', 'qkv.bias'], ['adapter1'], ['adapter2', 'adapter3'] ],
        component_names: List[str] = ['LoRA/Bias', 'Adapter', "Frequency"], 
        **kwargs,
    ):
        # 1. Create a partial function for our new block, pre-filling its adapter-specific arguments.
        block_fn = partial(DinoBlockWithAdapter,attn_class=MemEffAttention, adapter_dim = adapter_dim, earth_dim=earth_dim, cutoff_ratio = cutoff_ratio, scale = scale)

        # 2. Update the `kwargs` dictionary to pass our custom block class to the parent.
        kwargs['block_fn'] = block_fn
        
        # 3. Call the parent's __init__ method. It will now construct the model
        #    using our `DinoBlockWithAdapter` without needing any changes to its own code.
        super().__init__(**kwargs)
        self.winners = set()
        self.keys = keys
        self.component_names = component_names 
        self.keywords = [k for sublist in self.keys for k in sublist]
        self.save_key = ['lora','adapter',"qkv.bias"]
        self.all_winners = set()
        for i in range(kwargs["depth"]):
            for j in range(len(self.save_key)):
                self.all_winners.add((i, j))
        self.winners = self.all_winners
        if use_lora:
            self.apply_lora(adapter_dim, lora_alpha, lora_dropout)
            
    def _get_component_info(self, name: str) -> Optional[Tuple[int, int]]:
        """Parses parameter name to find layer index and component type index."""
        # Extract layer index using regex (assuming 'blocks.N.' pattern)
        match = re.search(r'blocks\.(\d+)\.', name)
        if not match:
            return None # Not part of a standard block layer we track
        layer_idx = int(match.group(1))

        # Determine component type index based on keywords
        for type_idx, keywords in enumerate(self.keys):
            if any(k in name for k in keywords):
                return layer_idx, type_idx
        
    def apply_lora(self, r, alpha, dropout):
        """
        Applies LoRA to specified modules.
        """
        # First, freeze everything.
        
        # Find and replace layers
        for name, module in self.named_modules():
            # We target nn.Linear layers inside attention and MLP blocks
            if isinstance(module, nn.Linear):
                # Check if the module name contains any of the target substrings
                if 'qkv' in name:
                    # Extract parent module and the name of the layer
                    parent_name, child_name = name.rsplit('.', 1)
                    parent_module = self.get_submodule(parent_name)
                    
                    # Create and substitute the LoRALinear layer
                    lora_layer = MergedLinear(
                        in_features=module.in_features,
                        out_features=module.out_features,
                        r=r,
                        lora_alpha=alpha,
                        lora_dropout=dropout,
                        enable_lora=[True, False, True],
                        bias=module.bias is not None
                    )
                    # Copy original weights and bias
                    lora_layer.weight.data = module.weight.data
                    if module.bias is not None:
                        lora_layer.bias.data = module.bias.data
                        
                    # Replace the original layer
                    setattr(parent_module, child_name, lora_layer)
                    
                    
    def train(self, mode: bool = True):
        if not mode:
            return super().train(mode)#评估模式
        # set_requires_grad(self, ["lora","qkv.bias",'adapter'])

        for name, param in self.named_parameters():
            if any(k in name for k in self.keywords):
                component_info = self._get_component_info(name)
                if component_info:
                    is_winner = component_info in self.winners
                    param.requires_grad_(is_winner)
                else:
                    # Freeze if it matched keywords but couldn't be parsed (shouldn't happen often)
                    param.requires_grad_(False) 
            else:
                param.requires_grad_(False) 
                
        set_train(self, ["qkv",'adapter'])

    