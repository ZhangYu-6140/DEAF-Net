import torch
import torch.nn as nn
import torch.nn.functional as F
from functools import lru_cache


def _dct_mat(N: int, device=None, dtype=None):
    n = torch.arange(N, device=device, dtype=dtype).unsqueeze(0)  
    k = torch.arange(N, device=device, dtype=dtype).unsqueeze(1)  
    mat = torch.cos((torch.pi / N) * (n + 0.5) * k)              
    mat *= torch.sqrt(torch.tensor(2.0 / N, device=device, dtype=dtype))
    mat[0, :] *= 1.0 / torch.sqrt(torch.tensor(2.0, device=device, dtype=dtype))
    return mat 

def dct2(x: torch.Tensor) -> torch.Tensor:

    B, C, H, W = x.shape
    device, dtype = x.device, x.dtype
    CH = _dct_mat(H, device, dtype)   
    CW = _dct_mat(W, device, dtype)  
    y = x.reshape(B * C, H, W)
    y = torch.matmul(CH, y)                         
    y = torch.matmul(y, CW.T) 
    return y.reshape(B, C, H, W)

def idct2(X: torch.Tensor) -> torch.Tensor:

    B, C, H, W = X.shape
    device, dtype = X.device, X.dtype
    CH = _dct_mat(H, device, dtype)  
    CW = _dct_mat(W, device, dtype)  
    y = X.reshape(B * C, H, W)
    y = torch.matmul(y, CW)     
    y = torch.matmul(CH.T, y)                                   
    return y.reshape(B, C, H, W)


class SoftHighPass(nn.Module):
    def __init__(self, init_alpha=(0.25, 0.25), init_beta=12.0):
        super().__init__()
        ah, aw = init_alpha
        self.alpha_h = nn.Parameter(torch.tensor(float(ah)).clamp(1e-4, 1-1e-4))
        self.alpha_w = nn.Parameter(torch.tensor(float(aw)).clamp(1e-4, 1-1e-4))
        self.log_beta = nn.Parameter(torch.log(torch.tensor(float(init_beta))))

    def forward(self, H: int, W: int, device, dtype):
        # normalized coords in [0,1)
        u = torch.arange(H, device=device, dtype=dtype) / H  
        v = torch.arange(W, device=device, dtype=dtype) / W  
        Uh = u.unsqueeze(1)                                  
        Vw = v.unsqueeze(0)                                 

        beta = torch.exp(self.log_beta) + 1e-6

        low_h = torch.sigmoid(beta * (self.alpha_h - Uh))    
        low_w = torch.sigmoid(beta * (self.alpha_w - Vw))    
        low_rect = low_h * low_w                             
        mask = 1.0 - low_rect                                
        return mask  


class FSRA(nn.Module):
    def __init__(self,
                 in_channels: int,
                 groups: int = 32,
                 dw_kernel: int = 5,
                 dw_dilation: int = 1,
                 init_alpha=(0.25, 0.25),
                 init_beta=12.0):
        super().__init__()
        self.in_channels = in_channels
        self.groups = max(1, min(groups, in_channels))  
        while in_channels % self.groups != 0 and self.groups > 1:
            self.groups //= 2
        self.soft_hp = SoftHighPass(init_alpha=init_alpha, init_beta=init_beta)


        self.spec_channel_gate = nn.Sequential(
            nn.Conv2d(in_channels, in_channels, kernel_size=1, groups=self.groups, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(in_channels, in_channels, kernel_size=1, groups=self.groups, bias=False),
            nn.Sigmoid()
        )


        padding = ((dw_kernel - 1) // 2) * dw_dilation
        self.spatial_branch = nn.Sequential(
            nn.Conv2d(in_channels, in_channels, kernel_size=dw_kernel,
                      padding=padding, dilation=dw_dilation, groups=in_channels, bias=False),
            nn.Conv2d(in_channels, in_channels, kernel_size=1, bias=False),
            nn.GELU()
        )


        self.freq_refine = nn.Sequential(
            nn.Conv2d(in_channels, in_channels, kernel_size=1, groups=self.groups, bias=False),
            nn.GELU()
        )


        self.out = nn.Sequential(
            nn.Conv2d(in_channels, in_channels, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(num_groups=min(self.groups, in_channels), num_channels=in_channels)
        )

    def forward(self, x):
        """
        x: [B, C, H, W]
        """
        identity = x


        Xf = dct2(x)                                  
        mask = self.soft_hp(H=Xf.size(-2), W=Xf.size(-1), device=Xf.device, dtype=Xf.dtype)
        mask = mask.view(1, 1, Xf.size(-2), Xf.size(-1)).expand_as(Xf)  
        Xf = Xf * mask                                 


        spec_pool = F.adaptive_avg_pool2d(Xf, output_size=(1, 1))  
        spec_gate = self.spec_channel_gate(spec_pool)              
        Xf = Xf * spec_gate                                         

        x_freq = idct2(Xf)                                          
        x_freq = self.freq_refine(x_freq)                           


        x_spa = self.spatial_branch(x)


        out = self.out(x_freq + x_spa)
        return identity + out

class HFP_FSRA(nn.Module):
    def __init__(self,
                 in_channels: int,
                 init_alpha=(0.25, 0.25),
                 init_beta=12.0,
                 groups=32,
                 dw_kernel=5,
                 dw_dilation=1):
        super().__init__()
        self.block = FSRA(in_channels=in_channels,
                          groups=groups,
                          dw_kernel=dw_kernel,
                          dw_dilation=dw_dilation,
                          init_alpha=init_alpha,
                          init_beta=init_beta)

    def forward(self, x):
        return self.block(x)

