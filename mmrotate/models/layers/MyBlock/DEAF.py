from functools import partial
from typing import Callable, Any

import torch
import torch.nn as nn
import torch.utils.checkpoint as checkpoint

from timm.models.layers import DropPath

from mmengine.model import BaseModule
from mmrotate.models.layers.MyBlock.vmamba import SS2D
from mmrotate.models.layers.MyBlock.vmamba import LayerNorm2d
from mmrotate.registry import MODELS
from plugs import MSGI_FCM
from plugs import HFP_FSRA

class Fuse(nn.Module):
    def __init__(
        self,
        hidden_dim: int = 0,
        drop_path: float = 0,
        norm_layer: Callable[..., torch.nn.Module] = partial(LayerNorm2d, eps=1e-6),
        ssm_ratio=2.0,
        use_checkpoint: bool = False,
        act_layer=nn.GELU,
        d_state: int = 16, 
        dt_rank: Any = "auto",
        SHSF = False,
        PDAM = False,
        **kwargs,
    ):
        super().__init__()
        self.use_checkpoint = use_checkpoint
        self.norm1_vi = norm_layer(hidden_dim)
        self.norm1_ir = norm_layer(hidden_dim)

        self.drop_path = DropPath(drop_path)
        self.SHSF = SHSF
        self.PDAM = PDAM

        if self.PDAM == True:
            self.PDAM_vi = MSGI_FCM(hidden_dim,hidden_dim)
            self.PDAM_ir = MSGI_FCM(hidden_dim,hidden_dim)
            self.SS2D_add = SS2D(
                d_model=hidden_dim,
                d_state=d_state, 
                ssm_ratio=ssm_ratio,
                dt_rank=dt_rank, 
                act_layer=nn.SiLU,  
                d_conv=3,  
                conv_bias=True,  
                dropout=0.0,  
                initialize="v0",  
                forward_type="v2",
                channel_first=True,
                **kwargs,
                )
            self.SS2D_dif = SS2D(
                    d_model=hidden_dim,
                    d_state=d_state,  
                    ssm_ratio=ssm_ratio,
                    dt_rank=dt_rank,  
                    act_layer=nn.SiLU,  
                    d_conv=3,  
                    conv_bias=True,  
                    dropout=0.0,  
                    initialize="v0",  
                    forward_type="v2",
                    channel_first=True,
                    **kwargs,
                )
            self.spa_weight = nn.Sequential(
                nn.Conv2d(hidden_dim * 2, hidden_dim // 4, 1),
                nn.ReLU(inplace=True),
                nn.Conv2d(hidden_dim // 4, 1, 1),
                nn.Sigmoid() 
            )
        if self.SHSF == True: 
            self.SHSF_vi = HFP_FSRA(hidden_dim,init_alpha=(0.05, 0.05),init_beta=12.0,dw_kernel=7,dw_dilation=1)    
            self.SHSF_ir = HFP_FSRA(hidden_dim,init_alpha=(0.65, 0.65),init_beta=12.0,dw_kernel=7,dw_dilation=1)


 
    def _forward(self, x_vi: torch.Tensor, x_ir: torch.Tensor,vi_w=None,ir_w=None):
        fuse = (x_vi+x_ir) * 0
        if self.SHSF or self.PDAM :
            x_vi = self.norm1_vi(x_vi)
            x_ir = self.norm1_ir(x_ir)
        if self.SHSF == True:
            x_vi = self.SHSF_vi(x_vi)
            x_ir = self.SHSF_ir(x_ir)
        if self.PDAM == True:
            x_vi = self.PDAM_vi(x_vi)
            x_ir = self.PDAM_ir(x_ir)
            x_add = x_vi + x_ir
            x_dif = torch.abs(x_vi - x_ir)
            x_add = self.SS2D_add(x_add) + x_add 
            x_dif = self.SS2D_dif(x_dif) + x_dif
            fuse = torch.cat([x_add, x_dif], dim=1)
            weight = self.spa_weight(fuse)
            fuse = x_vi * weight + x_ir * (1 - weight)

        if vi_w is not None and ir_w is not None:
            x = vi_w * x_vi + ir_w * x_ir + self.drop_path(fuse)
        else:
             x = x_vi + x_ir + self.drop_path(fuse)
        return x

    def forward(self, x_vi: torch.Tensor, x_ir: torch.Tensor, vi_w=None, ir_w=None):
        if self.use_checkpoint:
            return checkpoint.checkpoint(self._forward, x_vi, x_ir, vi_w, ir_w)
        else:
            return self._forward(x_vi, x_ir, vi_w, ir_w)


@MODELS.register_module()
class DEAF(BaseModule):
    def __init__(
        self,
        in_channels,
        drop_path: float = 0.1,
        mlp_ratio=4.0,
        norm_layer: Callable[..., torch.nn.Module] = partial(LayerNorm2d, eps=1e-6),
        attn_drop_rate: float = 0,
        d_state: int = 1,
        dt_rank: Any = "auto",
        ssm_ratio=2.0,
        act_layer=nn.GELU,
        mlp_drop: float = 0.1,
        init_cfg: dict | checkpoint.List[dict] | None = None,
        SHSF = False,
        PDAM = False,
        start_level: int = 0, 
    ):
        super().__init__(init_cfg)
        assert isinstance(in_channels, list)
        self.num_ins = len(in_channels)
        self.start_level = start_level 
        self.crossModalFusBlock = nn.ModuleList()

        for i in range(self.num_ins):
            if i < self.start_level:
                self.crossModalFusBlock.append(
                    nn.Identity()
                )
            else:
                self.crossModalFusBlock.append(
                    Fuse(
                        hidden_dim=in_channels[i],
                        drop_path=drop_path,
                        mlp_ratio=mlp_ratio,
                        norm_layer=norm_layer,
                        d_state=d_state,
                        dt_rank=dt_rank,
                        ssm_ratio=ssm_ratio,
                        act_layer=act_layer,
                        mlp_drop=mlp_drop,
                        SHSF = SHSF,
                        PDAM = PDAM,
                    )
            )

    def forward(self, x_vi: torch.Tensor, x_ir: torch.Tensor, vi_w=None, ir_w=None):
        outs = []
        for i in range(self.num_ins):
            if i < self.start_level:
                if vi_w is not None and ir_w is not None:
                    out = x_ir[i] * ir_w + x_vi[i] * vi_w
                else:
                    out = (x_ir[i] + x_vi[i])/2
            else:
                if vi_w is not None and ir_w is not None:
                    out = self.crossModalFusBlock[i](x_vi[i], x_ir[i], vi_w, ir_w)
                else:
                    out = self.crossModalFusBlock[i](x_vi[i], x_ir[i])
            outs.append(out.contiguous())
        return tuple(outs)
