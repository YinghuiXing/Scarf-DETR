

from typing import List, Tuple, Union
import torch
import torch.nn as nn
from mmcv.cnn import ConvModule
from mmengine.model import BaseModule
from torch import Tensor
from mmdet.registry import MODELS
from mmdet.utils import OptConfigType, OptMultiConfig
import numpy as np
import torch.nn.functional as F
import torch.utils.checkpoint as checkpoint



from flash_attn.modules.mha import FlashSelfAttention

class FlashAttentionTransformerEncoderLayer(nn.Module):
    def __init__(self, d_model, nhead):
        super(FlashAttentionTransformerEncoderLayer, self).__init__()
        self.num_heads = nhead
        self.d_model = d_model
        self.head_dim = d_model // nhead
        self.self_attn = FlashSelfAttention(causal=False)
        self.linear1 = nn.Linear(d_model, 4 * d_model)
        self.dropout = nn.Dropout(0.1)
        self.linear2 = nn.Linear(4 * d_model, d_model)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.dropout1 = nn.Dropout(0.1)
        self.dropout2 = nn.Dropout(0.1)
        
    def forward(self, src):
        # Assuming src is of shape (B, S, D) where:
        # B = batch size, S = sequence length, D = embedding dimension
        
        # Ensure src is of float16 or bfloat16
        if src.dtype not in [torch.float16, torch.bfloat16]:
            src = src.to(torch.float16)

        B, S, D = src.shape
        assert D == self.d_model, "src embedding dimension must match d_model"
        
        H = self.num_heads
        head_dim = self.head_dim
        assert head_dim * H == D, "embedding dimension must be divisible by number of heads"
        
        # Reshape src to (B, S, H, head_dim)
        src = src.view(B, S, H, head_dim)

        # Create qkv tensor (B, S, 3, H, head_dim)
        qkv = torch.stack([src, src, src], dim=2)

        # Pass through FlashSelfAttention
        src2 = self.self_attn(qkv)

        # Reshape back to (B, S, D)
        src2 = src2.view(B, S, D)

        # Apply dropout and add residual connection
        src = src + self.dropout1(src2)
        src = self.norm1(src)
        
        # Apply feed-forward network
        src2 = self.linear2(self.dropout(F.relu(self.linear1(src))))
        src = src + self.dropout2(src2)
        src = self.norm2(src)
        
        return src

class FlashAttentionTransformerEncoder(nn.Module):
    def __init__(self, d_model, nhead, num_layers):
        super(FlashAttentionTransformerEncoder, self).__init__()
        self.layers = nn.ModuleList([FlashAttentionTransformerEncoderLayer(d_model, nhead) for _ in range(num_layers)])
        self.norm = nn.LayerNorm(d_model)

    def forward(self, src):
        output = src
        for layer in self.layers:
            output = layer(output)
        output = self.norm(output)
        return output

class FlashAttentionTransformerEncoder(nn.Module):
    def __init__(self, d_model, nhead, num_layers):
        super(FlashAttentionTransformerEncoder, self).__init__()
        self.layers = nn.ModuleList([FlashAttentionTransformerEncoderLayer(d_model, nhead) for _ in range(num_layers)])
        self.norm = nn.LayerNorm(d_model)

    def forward(self, src):
        output = src
        for layer in self.layers:
            output = layer(output)
        output = self.norm(output)
        return output

# # Use FlashAttentionTransformerEncoderLayer and FlashAttentionTransformerEncoder in your model
# hidden_dim = 512  # Example dimension, replace with your actual dimension
# num_heads = 8  # Example number of heads, replace with your actual number
# num_layers = 6  # Example number of layers, replace with your actual number

# encoder_layer = FlashAttentionTransformerEncoderLayer(d_model=hidden_dim, nhead=num_heads)
# self.transformer_encoder = FlashAttentionTransformerEncoder(encoder_layer, num_layers=num_layers)






@MODELS.register_module()
class RGBT_Flash_Scarf(BaseModule):
    """
    Scarf: Neck module for RGBT Detection
    """
    def __init__(
        self,
        in_channels: List[int],
        # hidden_dim : int , 
        out_channels: int,
        # kernel_size: int = 3,
        # conv_cfg: OptConfigType = None,
        # norm_cfg: OptConfigType = None,
        # act_cfg: OptConfigType = dict(type='ReLU'),
        # bias: Union[bool, str] = 'auto',
        num_outs: int = None,
        init_cfg: OptMultiConfig = dict(
            type='Xavier', layer='Conv2d', distribution='uniform')
    ) -> None:
        super().__init__(init_cfg=init_cfg)
        assert isinstance(in_channels, list)
        self.extra_convs = None
        if num_outs is None:
            num_outs = len(in_channels)
        self.scarfs = nn.ModuleList()
        for in_channel in in_channels:
            self.scarfs.append(
                RGBT_ScarfModule(
                    in_channels=in_channel,
                    hidden_dim=256  , 
                    output_dim=out_channels))

    def forward(self, inputs: List[Tuple[Tensor]]) -> Tuple[Tensor]:   # 生成和rgb（t）一样大小的二值mask，然后进行相乘 在空间维度上进行拼接
        """Forward function."""
        assert len(inputs[0]) == len(self.scarfs)  # 这个断言无论对健全模态还是缺失模态都适用
        
        outs = []
        if len(inputs) == 2 :  # 说明传递过来的是[[rgb的四个阶段特征], [t的四个阶段特征]] 
            for  i , x in enumerate(zip(inputs[0] , inputs[1])) :
                outs.append(self.scarfs[i](x))
        elif len(inputs) == 1  :  # 单模态
            for i , x in enumerate(inputs[0]) :
                outs.append(self.scarfs[i]([x]))
        return tuple(outs)         


class RGBT_ScarfModule(BaseModule):
    def __init__(self , in_channels , hidden_dim , output_dim) :
        super(RGBT_ScarfModule, self).__init__()
        self.complex_submodule = RGBT_ComplexSubScarfModule(in_channels , hidden_dim) 
        self.simple_submodule = RGBT_SimpleSubScarfModule(in_channels , hidden_dim) 
        self.output_conv = nn.Conv2d( 2 * hidden_dim, output_dim , kernel_size=3, stride=1, padding=1)

    def forward(self, x):  # x 应该是一个列表[某个scale的rgb特征，相同scale的t特征] 
        if len(x) == 2 : 
            bs = x[0].shape[0]
            rgb , t = x  # shape of rgb or t is [bs , c , h , w]
            simple_f = rgb + t 
            complex_f = torch.cat([rgb,t] , dim=0) 
            simple_f = self.simple_submodule(simple_f) 
            complex_f = self.complex_submodule(complex_f) 
            complex_f = complex_f[:bs] + complex_f[bs:] 
            output = torch.cat([simple_f , complex_f] , dim = 1) # c dim 
            output = F.relu(self.output_conv(output))
            return output
        elif len(x) == 1 :
            x = x[0] 
            simple_f = self.simple_submodule(x) 
            complex_f = self.complex_submodule(x) 
            output = torch.cat([simple_f , complex_f] , dim= 1) 
            output = F.relu(self.output_conv(output))
            return output
        else :
            raise ValueError("x should be [feature of rgb , feature of t] or [feature of rgb or t]")
            

class RGBT_ComplexSubScarfModule(BaseModule):
    
    def __init__(self, in_channels, hidden_dim, num_heads=4, num_layers=1):
        super(RGBT_ComplexSubScarfModule, self).__init__()
        
        # 卷积层，确保输入和输出的形状一致
        self.conv1 = nn.Conv2d(in_channels, hidden_dim, kernel_size=3, stride=1, padding=1)
        self.conv2 = nn.Conv2d(hidden_dim, hidden_dim, kernel_size=3, stride=1, padding=1)
        
        # Transformer Encoder Layer
        # encoder_layer = FlashAttentionTransformerEncoderLayer(d_model=hidden_dim, nhead=num_heads)
        self.transformer_encoder = FlashAttentionTransformerEncoder(hidden_dim , num_heads , num_layers=num_layers)
        
        # 输出卷积层（可选）
        # self.output_conv = nn.Conv2d(hidden_dim, out_channels, kernel_size=3, stride=1, padding=1) if hidden_dim != out_channels else None
        
    def forward(self, x):
        # 第一个卷积层
        x = F.relu(self.conv1(x))
        
        # 第二个卷积层
        x = F.relu(self.conv2(x))
        
        # 将卷积输出展平以适应 Transformer
        batch_size, hidden_dim, h, w = x.shape
        x = x.view(batch_size, hidden_dim, -1)  # [batch_size, hidden_dim, h * w]
        x = x.permute(2, 0, 1)  # [h * w, batch_size, hidden_dim]
        
        # 使用梯度检查点包装 Transformer Encoder 层
        x = checkpoint.checkpoint(self.transformer_encoder, x)  # recommend
        # x = self.transformer_encoder(x)
        
        # 恢复原来的维度
        x = x.permute(1, 2, 0)  # [batch_size, hidden_dim, h * w]
        x = x.view(batch_size, hidden_dim, h, w)
        # # 输出卷积层（如果需要）
        # if self.output_conv:
        #     x = F.relu(self.output_conv(x))
        
        return x

class RGBT_SimpleSubScarfModule(BaseModule):
    
    def __init__(self, in_channels, hidden_dim , num_heads=4, num_layers=1):
        super(RGBT_SimpleSubScarfModule, self).__init__()
        
        self.conv = nn.Conv2d(in_channels, hidden_dim, kernel_size=3, stride=1, padding=1)
    
        # 输出卷积层（可选）
        # self.output_conv = nn.Conv2d(hidden_dim, out_channels, kernel_size=3, stride=1, padding=1) if hidden_dim != out_channels else None
        
    def forward(self, x):
        # 卷积层
        x = F.relu(self.conv(x))
    
        # # 输出卷积层（如果需要）
        # if self.output_conv:
        #     x = F.relu(self.output_conv(x))

        return x 