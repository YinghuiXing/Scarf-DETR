
import types
from typing import List, Tuple, Union
from typing import Dict, Optional
import torch
from copy import deepcopy
import torch.nn as nn
import torch.utils.checkpoint as cp
from mmcv.cnn import ConvModule, build_activation_layer, build_norm_layer
from mmengine.model import BaseModule,ModuleList
from torch import Tensor
from mmdet.registry import MODELS
from mmdet.utils import ConfigType , OptConfigType , OptMultiConfig
import numpy as np
import torch.nn.functional as F
from mmcv.cnn import ConvModule, DepthwiseSeparableConvModule
from mmengine.model.weight_init import (constant_init, trunc_normal_,
                                        trunc_normal_init)
from mmengine.utils import to_2tuple
from mmcv.cnn.bricks.transformer import FFN, build_dropout

from mmdet.models.layers import PatchMerging

# implement in mmdet , copy from mmpose
class RepVGGBlock(BaseModule):
    """A block in RepVGG architecture, supporting optional normalization in the
    identity branch.

    This block consists of 3x3 and 1x1 convolutions, with an optional identity
    shortcut branch that includes normalization.

    Args:
        in_channels (int): The input channels of the block.
        out_channels (int): The output channels of the block.
        stride (int): The stride of the block. Defaults to 1.
        padding (int): The padding of the block. Defaults to 1.
        dilation (int): The dilation of the block. Defaults to 1.
        groups (int): The groups of the block. Defaults to 1.
        padding_mode (str): The padding mode of the block. Defaults to 'zeros'.
        norm_cfg (dict): The config dict for normalization layers.
            Defaults to dict(type='BN').
        act_cfg (dict): The config dict for activation layers.
            Defaults to dict(type='ReLU').
        without_branch_norm (bool): Whether to skip branch_norm.
            Defaults to True.
        init_cfg (dict): The config dict for initialization. Defaults to None.
    """

    def __init__(self,
                 in_channels: int,
                 out_channels: int,
                 stride: int = 1,
                 padding: int = 1,
                 dilation: int = 1,
                 groups: int = 1,
                 norm_cfg: OptConfigType = dict(type='BN'),
                 act_cfg: OptConfigType = dict(type='ReLU'),
                 without_branch_norm: bool = True,
                 init_cfg: OptConfigType = None):
        super(RepVGGBlock, self).__init__(init_cfg)

        self.in_channels = in_channels
        self.out_channels = out_channels
        self.stride = stride
        self.padding = padding
        self.dilation = dilation
        self.groups = groups
        self.norm_cfg = norm_cfg
        self.act_cfg = act_cfg

        # judge if input shape and output shape are the same.
        # If true, add a normalized identity shortcut.
        self.branch_norm = None
        if out_channels == in_channels and stride == 1 and \
                padding == dilation and not without_branch_norm:
            self.branch_norm = build_norm_layer(norm_cfg, in_channels)[1]

        self.branch_3x3 = ConvModule(
            self.in_channels,
            self.out_channels,
            3,
            stride=self.stride,
            padding=self.padding,
            groups=self.groups,
            dilation=self.dilation,
            norm_cfg=self.norm_cfg,
            act_cfg=None)

        self.branch_1x1 = ConvModule(
            self.in_channels,
            self.out_channels,
            1,
            groups=self.groups,
            norm_cfg=self.norm_cfg,
            act_cfg=None)

        self.act = build_activation_layer(act_cfg)

    def forward(self, x: Tensor) -> Tensor:
        """Forward pass through the RepVGG block.

        The output is the sum of 3x3 and 1x1 convolution outputs,
        along with the normalized identity branch output, followed by
        activation.

        Args:
            x (Tensor): The input tensor.

        Returns:
            Tensor: The output tensor.
        """

        if self.branch_norm is None:
            branch_norm_out = 0
        else:
            branch_norm_out = self.branch_norm(x)

        out = self.branch_3x3(x) + self.branch_1x1(x) + branch_norm_out

        out = self.act(out)

        return out

    def _pad_1x1_to_3x3_tensor(self, kernel1x1):
        """Pad 1x1 tensor to 3x3.
        Args:
            kernel1x1 (Tensor): The input 1x1 kernel need to be padded.

        Returns:
            Tensor: 3x3 kernel after padded.
        """
        if kernel1x1 is None:
            return 0
        else:
            return torch.nn.functional.pad(kernel1x1, [1, 1, 1, 1])

    def _fuse_bn_tensor(self, branch: nn.Module) -> Tensor:
        """Derives the equivalent kernel and bias of a specific branch layer.

        Args:
            branch (nn.Module): The layer that needs to be equivalently
                transformed, which can be nn.Sequential or nn.Batchnorm2d

        Returns:
            tuple: Equivalent kernel and bias
        """
        if branch is None:
            return 0, 0

        if isinstance(branch, ConvModule):
            kernel = branch.conv.weight
            running_mean = branch.bn.running_mean
            running_var = branch.bn.running_var
            gamma = branch.bn.weight
            beta = branch.bn.bias
            eps = branch.bn.eps
        else:
            assert isinstance(branch, (nn.SyncBatchNorm, nn.BatchNorm2d))
            if not hasattr(self, 'id_tensor'):
                input_dim = self.in_channels // self.groups
                kernel_value = np.zeros((self.in_channels, input_dim, 3, 3),
                                        dtype=np.float32)
                for i in range(self.in_channels):
                    kernel_value[i, i % input_dim, 1, 1] = 1
                self.id_tensor = torch.from_numpy(kernel_value).to(
                    branch.weight.device)
            kernel = self.id_tensor
            running_mean = branch.running_mean
            running_var = branch.running_var
            gamma = branch.weight
            beta = branch.bias
            eps = branch.eps

        std = (running_var + eps).sqrt()
        t = (gamma / std).reshape(-1, 1, 1, 1)
        return kernel * t, beta - running_mean * gamma / std

    def get_equivalent_kernel_bias(self):
        """Derives the equivalent kernel and bias in a differentiable way.

        Returns:
            tuple: Equivalent kernel and bias
        """
        kernel3x3, bias3x3 = self._fuse_bn_tensor(self.branch_3x3)
        kernel1x1, bias1x1 = self._fuse_bn_tensor(self.branch_1x1)
        kernelid, biasid = (0, 0) if self.branch_norm is None else \
            self._fuse_bn_tensor(self.branch_norm)

        return (kernel3x3 + self._pad_1x1_to_3x3_tensor(kernel1x1) + kernelid,
                bias3x3 + bias1x1 + biasid)

    def switch_to_deploy(self, test_cfg: Optional[Dict] = None):
        """Switches the block to deployment mode.

        In deployment mode, the block uses a single convolution operation
        derived from the equivalent kernel and bias, replacing the original
        branches. This reduces computational complexity during inference.
        """
        if getattr(self, 'deploy', False):
            return

        kernel, bias = self.get_equivalent_kernel_bias()
        self.conv_reparam = nn.Conv2d(
            in_channels=self.branch_3x3.conv.in_channels,
            out_channels=self.branch_3x3.conv.out_channels,
            kernel_size=self.branch_3x3.conv.kernel_size,
            stride=self.branch_3x3.conv.stride,
            padding=self.branch_3x3.conv.padding,
            dilation=self.branch_3x3.conv.dilation,
            groups=self.branch_3x3.conv.groups,
            bias=True)
        self.conv_reparam.weight.data = kernel
        self.conv_reparam.bias.data = bias
        for para in self.parameters():
            para.detach_()
        self.__delattr__('branch_3x3')
        self.__delattr__('branch_1x1')
        if hasattr(self, 'branch_norm'):
            self.__delattr__('branch_norm')

        def _forward(self, x):
            return self.act(self.conv_reparam(x))

        self.forward = types.MethodType(_forward, self)

        self.deploy = True

# implement in mmdet , copy from mmpose
class CSPRepLayer(BaseModule):
    """CSPRepLayer, a layer that combines Cross Stage Partial Networks with
    RepVGG Blocks.

    Args:
        in_channels (int): Number of input channels to the layer.
        out_channels (int): Number of output channels from the layer.
        num_blocks (int): The number of RepVGG blocks to be used in the layer.
            Defaults to 3.
        widen_factor (float): Expansion factor for intermediate channels.
            Determines the hidden channel size based on out_channels.
            Defaults to 1.0.
        norm_cfg (dict): Configuration for normalization layers.
            Defaults to Batch Normalization with trainable parameters.
        act_cfg (dict): Configuration for activation layers.
            Defaults to SiLU (Swish) with in-place operation.
    """

    def __init__(self,
                 in_channels: int,
                 out_channels: int,
                 num_blocks: int = 3,
                 widen_factor: float = 1.0,
                 norm_cfg: OptConfigType = dict(type='BN', requires_grad=True),
                 act_cfg: OptConfigType = dict(type='SiLU', inplace=True)):
        super(CSPRepLayer, self).__init__()
        hidden_channels = int(out_channels * widen_factor)
        self.conv1 = ConvModule(
            in_channels,
            hidden_channels,
            kernel_size=1,
            norm_cfg=norm_cfg,
            act_cfg=act_cfg)
        self.conv2 = ConvModule(
            in_channels,
            hidden_channels,
            kernel_size=1,
            norm_cfg=norm_cfg,
            act_cfg=act_cfg)

        self.bottlenecks = nn.Sequential(*[
            RepVGGBlock(hidden_channels, hidden_channels, act_cfg=act_cfg)
            for _ in range(num_blocks)
        ])
        if hidden_channels != out_channels:
            self.conv3 = ConvModule(
                hidden_channels,
                out_channels,
                kernel_size=1,
                norm_cfg=norm_cfg,
                act_cfg=act_cfg)
        else:
            self.conv3 = nn.Identity()

    def forward(self, x: Tensor) -> Tensor:
        """Forward function.

        Args:
            x (Tensor): The input tensor.

        Returns:
            Tensor: The output tensor.
        """
        x_1 = self.conv1(x)
        x_1 = self.bottlenecks(x_1)
        x_2 = self.conv2(x)
        return self.conv3(x_1 + x_2)

# copy from swin 
class WindowMSA(BaseModule):
    """Window based multi-head self-attention (W-MSA) module with relative
    position bias.

    Args:
        embed_dims (int): Number of input channels.
        num_heads (int): Number of attention heads.
        window_size (tuple[int]): The height and width of the window.
        qkv_bias (bool, optional):  If True, add a learnable bias to q, k, v.
            Default: True.
        qk_scale (float | None, optional): Override default qk scale of
            head_dim ** -0.5 if set. Default: None.
        attn_drop_rate (float, optional): Dropout ratio of attention weight.
            Default: 0.0
        proj_drop_rate (float, optional): Dropout ratio of output. Default: 0.
        init_cfg (dict | None, optional): The Config for initialization.
            Default: None.
    """

    def __init__(self,
                 embed_dims,
                 num_heads,
                 window_size,
                 qkv_bias=True,
                 qk_scale=None,
                 attn_drop_rate=0.,
                 proj_drop_rate=0.,
                 init_cfg=None):

        super().__init__()
        self.embed_dims = embed_dims
        self.window_size = window_size  # Wh, Ww
        self.num_heads = num_heads
        head_embed_dims = embed_dims // num_heads
        self.scale = qk_scale or head_embed_dims**-0.5
        self.init_cfg = init_cfg

        # define a parameter table of relative position bias
        self.relative_position_bias_table = nn.Parameter(
            torch.zeros((2 * window_size[0] - 1) * (2 * window_size[1] - 1),
                        num_heads))  # 2*Wh-1 * 2*Ww-1, nH

        # About 2x faster than original impl
        Wh, Ww = self.window_size
        rel_index_coords = self.double_step_seq(2 * Ww - 1, Wh, 1, Ww)
        rel_position_index = rel_index_coords + rel_index_coords.T
        rel_position_index = rel_position_index.flip(1).contiguous()
        self.register_buffer('relative_position_index', rel_position_index)

        self.qkv = nn.Linear(embed_dims, embed_dims * 3, bias=qkv_bias)
        self.attn_drop = nn.Dropout(attn_drop_rate)
        self.proj = nn.Linear(embed_dims, embed_dims)
        self.proj_drop = nn.Dropout(proj_drop_rate)

        self.softmax = nn.Softmax(dim=-1)

    def init_weights(self):
        trunc_normal_(self.relative_position_bias_table, std=0.02)

    def forward(self, x, mask=None):
        """
        Args:

            x (tensor): input features with shape of (num_windows*B, N, C)
            mask (tensor | None, Optional): mask with shape of (num_windows,
                Wh*Ww, Wh*Ww), value should be between (-inf, 0].
        """
        B, N, C = x.shape
        qkv = self.qkv(x).reshape(B, N, 3, self.num_heads,
                                  C // self.num_heads).permute(2, 0, 3, 1, 4)
        # make torchscript happy (cannot use tensor as tuple)
        q, k, v = qkv[0], qkv[1], qkv[2]

        q = q * self.scale
        attn = (q @ k.transpose(-2, -1))

        relative_position_bias = self.relative_position_bias_table[
            self.relative_position_index.view(-1)].view(
                self.window_size[0] * self.window_size[1],
                self.window_size[0] * self.window_size[1],
                -1)  # Wh*Ww,Wh*Ww,nH
        relative_position_bias = relative_position_bias.permute(
            2, 0, 1).contiguous()  # nH, Wh*Ww, Wh*Ww
        attn = attn + relative_position_bias.unsqueeze(0)

        if mask is not None:
            nW = mask.shape[0]
            attn = attn.view(B // nW, nW, self.num_heads, N,
                             N) + mask.unsqueeze(1).unsqueeze(0)
            attn = attn.view(-1, self.num_heads, N, N)
        attn = self.softmax(attn)

        attn = self.attn_drop(attn)

        x = (attn @ v).transpose(1, 2).reshape(B, N, C)
        x = self.proj(x)
        x = self.proj_drop(x)
        return x
    @staticmethod
    def double_step_seq(step1, len1, step2, len2):
        seq1 = torch.arange(0, step1 * len1, step1)
        seq2 = torch.arange(0, step2 * len2, step2)
        return (seq1[:, None] + seq2[None, :]).reshape(1, -1)
    
# copy from swin 
class ShiftWindowMSA(BaseModule):
    """Shifted Window Multihead Self-Attention Module.

    Args:
        embed_dims (int): Number of input channels.
        num_heads (int): Number of attention heads.
        window_size (int): The height and width of the window.
        shift_size (int, optional): The shift step of each window towards
            right-bottom. If zero, act as regular window-msa. Defaults to 0.
        qkv_bias (bool, optional): If True, add a learnable bias to q, k, v.
            Default: True
        qk_scale (float | None, optional): Override default qk scale of
            head_dim ** -0.5 if set. Defaults: None.
        attn_drop_rate (float, optional): Dropout ratio of attention weight.
            Defaults: 0.
        proj_drop_rate (float, optional): Dropout ratio of output.
            Defaults: 0.
        dropout_layer (dict, optional): The dropout_layer used before output.
            Defaults: dict(type='DropPath', drop_prob=0.).
        init_cfg (dict, optional): The extra config for initialization.
            Default: None.
    """

    def __init__(self,
                 embed_dims,
                 num_heads,
                 window_size,
                 shift_size=0,
                 qkv_bias=True,
                 qk_scale=None,
                 attn_drop_rate=0,
                 proj_drop_rate=0,
                 dropout_layer=dict(type='DropPath', drop_prob=0.),
                 init_cfg=None):
        super().__init__(init_cfg)

        self.window_size = window_size
        self.shift_size = shift_size
        assert 0 <= self.shift_size < self.window_size

        self.w_msa = WindowMSA(
            embed_dims=embed_dims,
            num_heads=num_heads,
            window_size=to_2tuple(window_size),
            qkv_bias=qkv_bias,
            qk_scale=qk_scale,
            attn_drop_rate=attn_drop_rate,
            proj_drop_rate=proj_drop_rate,
            init_cfg=None)

        self.drop = build_dropout(dropout_layer)

    def forward(self, query, hw_shape):
        B, L, C = query.shape
        H, W = hw_shape
        assert L == H * W, 'input feature has wrong size'
        query = query.view(B, H, W, C)

        # pad feature maps to multiples of window size
        pad_r = (self.window_size - W % self.window_size) % self.window_size
        pad_b = (self.window_size - H % self.window_size) % self.window_size
        query = F.pad(query, (0, 0, 0, pad_r, 0, pad_b))
        H_pad, W_pad = query.shape[1], query.shape[2]

        # cyclic shift
        if self.shift_size > 0:
            shifted_query = torch.roll(
                query,
                shifts=(-self.shift_size, -self.shift_size),
                dims=(1, 2))

            # calculate attention mask for SW-MSA
            img_mask = torch.zeros((1, H_pad, W_pad, 1), device=query.device)
            h_slices = (slice(0, -self.window_size),
                        slice(-self.window_size,
                              -self.shift_size), slice(-self.shift_size, None))
            w_slices = (slice(0, -self.window_size),
                        slice(-self.window_size,
                              -self.shift_size), slice(-self.shift_size, None))
            cnt = 0
            for h in h_slices:
                for w in w_slices:
                    img_mask[:, h, w, :] = cnt
                    cnt += 1

            # nW, window_size, window_size, 1
            mask_windows = self.window_partition(img_mask)
            mask_windows = mask_windows.view(
                -1, self.window_size * self.window_size)
            attn_mask = mask_windows.unsqueeze(1) - mask_windows.unsqueeze(2)
            attn_mask = attn_mask.masked_fill(attn_mask != 0,
                                              float(-100.0)).masked_fill(
                                                  attn_mask == 0, float(0.0))
        else:
            shifted_query = query
            attn_mask = None

        # nW*B, window_size, window_size, C
        query_windows = self.window_partition(shifted_query)
        # nW*B, window_size*window_size, C
        query_windows = query_windows.view(-1, self.window_size**2, C)

        # W-MSA/SW-MSA (nW*B, window_size*window_size, C)
        attn_windows = self.w_msa(query_windows, mask=attn_mask)

        # merge windows
        attn_windows = attn_windows.view(-1, self.window_size,
                                         self.window_size, C)

        # B H' W' C
        shifted_x = self.window_reverse(attn_windows, H_pad, W_pad)
        # reverse cyclic shift
        if self.shift_size > 0:
            x = torch.roll(
                shifted_x,
                shifts=(self.shift_size, self.shift_size),
                dims=(1, 2))
        else:
            x = shifted_x

        if pad_r > 0 or pad_b:
            x = x[:, :H, :W, :].contiguous()

        x = x.view(B, H * W, C)

        x = self.drop(x)
        return x

    def window_reverse(self, windows, H, W):
        """
        Args:
            windows: (num_windows*B, window_size, window_size, C)
            H (int): Height of image
            W (int): Width of image
        Returns:
            x: (B, H, W, C)
        """
        window_size = self.window_size
        B = int(windows.shape[0] / (H * W / window_size / window_size))
        x = windows.view(B, H // window_size, W // window_size, window_size,
                         window_size, -1)
        x = x.permute(0, 1, 3, 2, 4, 5).contiguous().view(B, H, W, -1)
        return x

    def window_partition(self, x):
        """
        Args:
            x: (B, H, W, C)
        Returns:
            windows: (num_windows*B, window_size, window_size, C)
        """
        B, H, W, C = x.shape
        window_size = self.window_size
        x = x.view(B, H // window_size, window_size, W // window_size,
                   window_size, C)
        windows = x.permute(0, 1, 3, 2, 4, 5).contiguous()
        windows = windows.view(-1, window_size, window_size, C)
        return windows

# copy from swin 
class SwinBlock(BaseModule):
    """"
    Args:
        embed_dims (int): The feature dimension.
        num_heads (int): Parallel attention heads.
        feedforward_channels (int): The hidden dimension for FFNs.
        window_size (int, optional): The local window scale. Default: 7.
        shift (bool, optional): whether to shift window or not. Default False.
        qkv_bias (bool, optional): enable bias for qkv if True. Default: True.
        qk_scale (float | None, optional): Override default qk scale of
            head_dim ** -0.5 if set. Default: None.
        drop_rate (float, optional): Dropout rate. Default: 0.
        attn_drop_rate (float, optional): Attention dropout rate. Default: 0.
        drop_path_rate (float, optional): Stochastic depth rate. Default: 0.
        act_cfg (dict, optional): The config dict of activation function.
            Default: dict(type='GELU').
        norm_cfg (dict, optional): The config dict of normalization.
            Default: dict(type='LN').
        with_cp (bool, optional): Use checkpoint or not. Using checkpoint
            will save some memory while slowing down the training speed.
            Default: False.
        init_cfg (dict | list | None, optional): The init config.
            Default: None.
    """

    def __init__(self,
                 embed_dims,
                 num_heads,
                 feedforward_channels,
                 window_size=7,
                 shift=False,
                 qkv_bias=True,
                 qk_scale=None,
                 drop_rate=0.,
                 attn_drop_rate=0.,
                 drop_path_rate=0.,
                 act_cfg=dict(type='GELU'),
                 norm_cfg=dict(type='LN'),
                 with_cp=False,
                 init_cfg=None):

        super(SwinBlock, self).__init__()

        self.init_cfg = init_cfg
        self.with_cp = with_cp

        self.norm1 = build_norm_layer(norm_cfg, embed_dims)[1]
        self.attn = ShiftWindowMSA(
            embed_dims=embed_dims,
            num_heads=num_heads,
            window_size=window_size,
            shift_size=window_size // 2 if shift else 0,
            qkv_bias=qkv_bias,
            qk_scale=qk_scale,
            attn_drop_rate=attn_drop_rate,
            proj_drop_rate=drop_rate,
            dropout_layer=dict(type='DropPath', drop_prob=drop_path_rate),
            init_cfg=None)

        self.norm2 = build_norm_layer(norm_cfg, embed_dims)[1]
        self.ffn = FFN(
            embed_dims=embed_dims,
            feedforward_channels=feedforward_channels,
            num_fcs=2,
            ffn_drop=drop_rate,
            dropout_layer=dict(type='DropPath', drop_prob=drop_path_rate),
            act_cfg=act_cfg,
            add_identity=True,
            init_cfg=None)

    def forward(self, x, hw_shape):

        def _inner_forward(x):
            identity = x
            x = self.norm1(x)
            x = self.attn(x, hw_shape)

            x = x + identity

            identity = x
            x = self.norm2(x)
            x = self.ffn(x, identity=identity)

            return x

        if self.with_cp and x.requires_grad:
            x = cp.checkpoint(_inner_forward, x)
        else:
            x = _inner_forward(x)

        return x

# copy from swin 
class SwinBlockSequence(BaseModule):
    """Implements one stage in Swin Transformer.

    Args:
        embed_dims (int): The feature dimension.
        num_heads (int): Parallel attention heads.
        feedforward_channels (int): The hidden dimension for FFNs.
        depth (int): The number of blocks in this stage.
        window_size (int, optional): The local window scale. Default: 7.
        qkv_bias (bool, optional): enable bias for qkv if True. Default: True.
        qk_scale (float | None, optional): Override default qk scale of
            head_dim ** -0.5 if set. Default: None.
        drop_rate (float, optional): Dropout rate. Default: 0.
        attn_drop_rate (float, optional): Attention dropout rate. Default: 0.
        drop_path_rate (float | list[float], optional): Stochastic depth
            rate. Default: 0.
        downsample (BaseModule | None, optional): The downsample operation
            module. Default: None.
        act_cfg (dict, optional): The config dict of activation function.
            Default: dict(type='GELU').
        norm_cfg (dict, optional): The config dict of normalization.
            Default: dict(type='LN').
        with_cp (bool, optional): Use checkpoint or not. Using checkpoint
            will save some memory while slowing down the training speed.
            Default: False.
        init_cfg (dict | list | None, optional): The init config.
            Default: None.
    """

    def __init__(self,
                 embed_dims,
                 num_heads,
                 feedforward_channels,
                 depth,
                 window_size=7,
                 qkv_bias=True,
                 qk_scale=None,
                 drop_rate=0.,
                 attn_drop_rate=0.,
                 drop_path_rate=0.,
                 downsample=None,
                 act_cfg=dict(type='GELU'),
                 norm_cfg=dict(type='LN'),
                 with_cp=False,
                 init_cfg=None):
        super().__init__(init_cfg=init_cfg)

        if isinstance(drop_path_rate, list):
            drop_path_rates = drop_path_rate
            assert len(drop_path_rates) == depth
        else:
            drop_path_rates = [deepcopy(drop_path_rate) for _ in range(depth)]

        self.blocks = ModuleList()
        for i in range(depth):
            block = SwinBlock(
                embed_dims=embed_dims,
                num_heads=num_heads,
                feedforward_channels=feedforward_channels,
                window_size=window_size,
                shift=False if i % 2 == 0 else True,
                qkv_bias=qkv_bias,
                qk_scale=qk_scale,
                drop_rate=drop_rate,
                attn_drop_rate=attn_drop_rate,
                drop_path_rate=drop_path_rates[i],
                act_cfg=act_cfg,
                norm_cfg=norm_cfg,
                with_cp=with_cp,
                init_cfg=None)
            self.blocks.append(block)

        self.downsample = downsample

    def forward(self, x, hw_shape):
        for block in self.blocks:
            x = block(x, hw_shape)

        if self.downsample:
            x_down, down_hw_shape = self.downsample(x, hw_shape)
            return x_down, down_hw_shape, x, hw_shape
        else:
            return x, hw_shape, x, hw_shape


@MODELS.register_module()
class RGBT_Scarf_Next2(BaseModule):
    def __init__(self,
                 in_channels: List[int] = [96, 192, 384, 768],
                 output_dim: int = 256,
                 act_cfg=dict(type='GELU'),
                 norm_cfg: OptConfigType = dict(type='BN', requires_grad=True),
                ):
        super(RGBT_Scarf_Next2, self).__init__()
        self.in_channels = in_channels
        self.output_dim = output_dim
        
        self.bimodal_adapter = RGBT_BimodalAdapter(in_channels = in_channels)  # 采用了swin的结构 双模态下隐式多尺度交互  单模态下显式多尺度交互
        
        self.unimodal_adapter = RGBT_UnimdalAdapter(in_channels = in_channels) # 纯卷积结构 
        
        self.feature_healing_projector = ModuleList()  # 负责将相加后的特征进行1x1卷积修复并且投射到model dim上
        for in_channel in self.in_channels :
            self.feature_healing_projector.append(
                ConvModule(
                    in_channel ,
                    output_dim , 
                    kernel_size=1,
                    padding=0,
                    norm_cfg=norm_cfg,
                    act_cfg=act_cfg))  # 最后的投射卷积加上了GELU激活

    def forward(self, inputs: List[Tuple[Tensor]]) -> Tuple[Tensor]: 
        """Forward function.
            inputs : shape [[bs,c,h,w] * 4 , [bs,c,h,w] * 4 ] or [[bs , c , h , w] * 4 , ]
            return : shape (bs , model_dim , h , w) * 4
        """
        
        assert len(inputs[0]) == len(self.in_channels) # 这个断言无论对健全模态还是缺失模态都适用
        
        inner_outs = []
        if len(inputs) == 2 :  # 说明传递过来的是[[rgb的四个阶段特征], [t的四个阶段特征]] 
            bs = inputs[0][0].shape[0]
            # bimodal adapter 
            fusioned = self.bimodal_adapter(inputs)  # 告诉bimodal adapter传进去的特征是不一样的 正常进行融合就行
            # unimodal adapter 
            rgbs , ts = inputs[0] , inputs[1] 
            xs = [torch.concat([rgb,t],axis=0) for rgb , t in zip(rgbs,ts)]
            refined = self.unimodal_adapter(xs)  # refined = [Tensor(2*bs,c0,h0,w0),Tensor(2*bs,c1,h1,w1),Tensor(2*bs,c2,h2,w2),Tensor(2*bs,c3,h3,w3)] 
            refined_rgbs , refined_ts = [] , [] 
            for refine_feat in refined :
                refined_rgbs.append(refine_feat[:bs,:,:,:])
                refined_ts.append(refine_feat[bs:,:,:,:])
            inner_outs = [fusion * 0.1 + refined_rgb * 0.4 + refined_t * 0.5 for fusion , refined_rgb , refined_t in zip(fusioned,refined_rgbs,refined_ts)]      
        elif len(inputs) == 1  :  # 单模态
            # bimodal adapter 
            fusioned = self.bimodal_adapter(inputs)  # 告诉bimodal_adapter传进去的是两个相同的  注意适当改变融合过程
            # unimodal adapter 
            refined = self.unimodal_adapter(inputs[0])  # refined = [Tensor(bs,c0,h0,w0),Tensor(bs,c1,h1,w1),Tensor(bs,c2,h2,w2),Tensor(bs,c3,h3,w3)] 
            inner_outs = [fusion * 0.1 + refined_x * 0.9 for fusion , refined_x in zip(fusioned,refined)]
        
        # feature healing
        outs = []
        for i , inner_out in enumerate(inner_outs) :
            outs.append(self.feature_healing_projector[i](inner_out))
        return tuple(outs)       


class RGBT_BimodalAdapter(BaseModule):
    def __init__(self, 
                in_channels: List[int] = [96, 192, 384, 768],
                depths : List[int] = [2,2,1] ,
                num_heads=(3, 6, 12),
                mlp_ratio=4,
                window_size=7,
                qkv_bias=True,
                qk_scale=None,
                drop_rate=0.,
                attn_drop_rate=0.,
                drop_path_rate=0.1,
                with_cp=False,
                patch_norm=True,
                norm_cfg=dict(type='LN'),
                act_cfg: OptConfigType = dict(type='ReLU'),
                bias: Union[bool, str] = 'auto',
                init_cfg: OptMultiConfig = dict(
                    type='Xavier', layer='Conv2d', distribution='uniform')) :
        super(RGBT_BimodalAdapter, self).__init__(init_cfg=init_cfg)
        dpr = [
            x.item() for x in torch.linspace(0, drop_path_rate, sum(depths))
        ]
        self.in_channels = in_channels
        self.stages = ModuleList()
        for i in range(len(depths)):
            downsample = PatchMerging(
                in_channels=in_channels[i],
                out_channels=2 * in_channels[i],
                stride=2,
                norm_cfg=norm_cfg if patch_norm else None,
                init_cfg=init_cfg) # init_cfg原本是None  我改成Xavier
        
            stage = SwinBlockSequence(
                embed_dims=self.in_channels[i],
                num_heads=num_heads[i],
                feedforward_channels=mlp_ratio * in_channels[i],
                depth=depths[i],
                window_size=window_size,
                qkv_bias=qkv_bias,
                qk_scale=qk_scale,
                drop_rate=drop_rate,
                attn_drop_rate=attn_drop_rate,
                drop_path_rate=dpr[sum(depths[:i]):sum(depths[:i + 1])],
                downsample=downsample,
                act_cfg=act_cfg,
                norm_cfg=norm_cfg,
                with_cp=with_cp,
                init_cfg=init_cfg)
            
            self.stages.append(stage)
        for i in range(3):
            layer = build_norm_layer(norm_cfg, self.in_channels[i+1])[1]
            layer_name = f'norm{i}'
            self.add_module(layer_name, layer)
        
    def forward(self, inputs: List[Tuple[Tensor]]): # 默认情况下is_same是false表示传进的两个模态不一样
        
        """
        Note : Bimodal Adapter distinguish modal, but inputs are not necessarily two different modes.
        May be a combination of two identical modes. The Bimodal Adapter does not check for this.
        
        inputs : [(Tensor(bs,c,h,w)],Tensor(bs,c,h,w),Tensor(bs,c,h,w),Tensor(bs,c,h,w)) , 
        (Tensor(bs,c,h,w)],Tensor(bs,c,h,w),Tensor(bs,c,h,w),Tensor(bs,c,h,w))]
        
        return outs : [Tensor(bs,c,h,w)],Tensor(bs,c,h,w),Tensor(bs,c,h,w),Tensor(bs,c,h,w)]
        """
        assert len(inputs[0]) == len(self.in_channels) , "The number of feature must be equal with the length of self.in_channels." 
        outs = []
        if len(inputs) == 2   :  # 双模态情况  
            rgbs , ts = inputs[0] , inputs[1]
            xs = [spatial_mix(rgb,t) for rgb , t in zip(rgbs[:-1],ts[:-1])] # 除了最高级特征，其余低级特征都的得到空间mix
            for i , stage in enumerate(self.stages) :
                x = xs[i] 
                bs , c , h , w = x.shape
                x = x.permute(0, 2, 3, 1).reshape(bs, h * w, c)
                x , _ , _ , _ = stage(x,(h,w)) # 此时x的形状是bs,h * w // 4 , c * 2 
                norm_layer = getattr(self, f'norm{i}')
                x = norm_layer(x)
                x = x[:,:,::2] # 通道数折半  bs, h * w // 4 , c 
                x = x.view(-1,h//2 , w//2 ,c).permute(0,3,1,2).contiguous() # bs,c,h/2,w/2  和 rgbs[i] t[i]形状一样
                outs.append(x) # 没有残差操作
            outs.append((rgbs[-1] + ts[-1])/2)
        elif len(inputs) == 1  : # 单模态情况
            xs = inputs[0]
            outs.append(xs[0].clone())  # 最低级特征不管  直接复制一份添加到outs中
            for i , stage in enumerate(self.stages) : # 处理xs0 xs1 xs2 -> xs1 xs2 xs3 
                x = xs[i]
                bs , c , h , w = x.shape
                x = x.permute(0, 2, 3, 1).reshape(bs, h * w, c)
                x , _ , _ , _ = stage(x,(h,w))  # 注意 x的尺寸减半 遵循的是上取整
                norm_layer = getattr(self, f'norm{i}')
                x = norm_layer(x)
                _ , target_c , target_h , target_w = xs[i+1].shape # 下一级特征的尺寸
                x = x.view(-1, target_h , target_w  , target_c ).permute(0,3,1,2).contiguous()
                outs.append(x + xs[i+1]) # 得到的x以残差的形式加在下一级特征上输出
        return tuple(outs)

class RGBT_UnimdalAdapter(BaseModule):
    def __init__(self, 
                in_channels: List[int] = [96, 192, 384, 768],
                widen_factor: float = 1.0,
                depths : List[int] = [2,1] ,
                window_size=7,
                qkv_bias=True,
                qk_scale=None,
                drop_rate=0.,
                attn_drop_rate=0.,
                drop_path_rate=0.1,
                mlp_ratio=4,
                num_heads=(3, 6,) , 
                teacher_feat_idx : int = 2 , 
                patch_norm=True,
                with_cp=False,
                norm_cfg=dict(type='LN'),
                act_cfg: OptConfigType = dict(type='ReLU'),
                init_cfg: OptMultiConfig = dict(
                    type='Xavier', layer='Conv2d', distribution='uniform')) :
        super(RGBT_UnimdalAdapter, self).__init__(init_cfg=init_cfg)
        self.in_channels = in_channels
        self.teacher_idx = teacher_feat_idx

        # teacher projector起到愈合teacher feature的作用 , 注意其通道的调整应该交给上一级模块
        self.teacher_projector = ConvModule(
                    in_channels[self.teacher_idx] ,  
                    in_channels[self.teacher_idx] ,  
                    kernel_size=1,
                    padding=0,
                    norm_cfg=None,
                    act_cfg=act_cfg)
        dpr = [
            x.item() for x in torch.linspace(0, drop_path_rate, sum(depths))
        ]
        # 特征重建模块组
        self.reconstruct = ModuleList()
        # 空间信息反馈模块组
        for idx , in_channel in enumerate(in_channels[:self.teacher_idx]) :
            self.reconstruct.append(CSPRepLayer(
                in_channels=  in_channel // 2 + in_channel ,
                out_channels = in_channel , 
                num_blocks = 3,
                act_cfg=act_cfg,
                widen_factor= widen_factor))
        
        
        # 特征回馈模块
        # 下采样两次和下采样一次的swin block放在feed back中 其中下采样两次的本质上就是两个swin block后面各自跟上一个patch merging
        self.feed_back = ModuleList()
        for idx , in_channel in enumerate(in_channels[:self.teacher_idx]) :
            downsample = PatchMerging(
                in_channels=in_channel,
                out_channels=2 * in_channel,
                stride=2,
                norm_cfg=norm_cfg if patch_norm else None,
                init_cfg=init_cfg)
        
            stage = SwinBlockSequence(
                embed_dims=in_channel,
                num_heads=num_heads[idx],
                feedforward_channels=mlp_ratio * in_channel,
                depth=depths[idx],
                window_size=window_size,
                qkv_bias=qkv_bias,
                qk_scale=qk_scale,
                drop_rate=drop_rate,
                attn_drop_rate=attn_drop_rate,
                drop_path_rate=dpr[sum(depths[:idx]):sum(depths[:idx + 1])],
                downsample=downsample,
                act_cfg=act_cfg,
                norm_cfg=norm_cfg,
                with_cp=with_cp,
                init_cfg=init_cfg)
            self.feed_back.append(stage)
        # 前两个是给x0->x2尺度设计的
        downsample = PatchMerging(
                in_channels=in_channels[self.teacher_idx-1], 
                out_channels=in_channels[self.teacher_idx] , # aka x2的通道数
                stride=2,
                norm_cfg=norm_cfg if patch_norm else None,
                init_cfg=init_cfg)
        
        stage = SwinBlockSequence(
            embed_dims=in_channels[self.teacher_idx-1], 
            num_heads=num_heads[-1],
            feedforward_channels=mlp_ratio * in_channels[self.teacher_idx-1],
            depth=depths[-1],
            window_size=window_size,
            qkv_bias=qkv_bias,
            qk_scale=qk_scale,
            drop_rate=drop_rate,
            attn_drop_rate=attn_drop_rate,
            drop_path_rate=dpr[sum(depths[:1]):sum(depths[:2])],
            downsample=downsample,
            act_cfg=act_cfg,
            norm_cfg=norm_cfg,
            with_cp=with_cp,
            init_cfg=init_cfg)
        self.feed_back.append(stage)
        # 额外增加一个是给x1->x2设计的
    
        # 将指导特征投射到低级特征的一半的维度
        self.teacher2student_proj = ModuleList()
        for in_channel in in_channels[:self.teacher_idx]:
            self.teacher2student_proj.append(
                ConvModule(
                    in_channels[self.teacher_idx],  # x2的输入通道数
                    in_channel // 2 ,  # 尽量确保输入通道数是2的整数倍以便进行整除  
                    kernel_size=1,
                    padding=0,
                    norm_cfg=None,
                    act_cfg=act_cfg))
        for i in range(2):
            layer = build_norm_layer(norm_cfg, self.in_channels[i+1])[1]
            layer_name = f'norm{i}'
            self.add_module(layer_name, layer)
        layer = build_norm_layer(norm_cfg, self.in_channels[2])[1]
        layer_name = f'norm2'
        self.add_module(layer_name, layer)
    def forward(self, inputs: Tuple[Tensor]):
        """
        Note : Unimodal Adapter doesn't distinguish modal.
        
        inputs : (Tensor(bs,c,h,w)],Tensor(bs,c,h,w),Tensor(bs,c,h,w),Tensor(bs,c,h,w))
        
        return x : [Tensor(bs,c,h,w)],Tensor(bs,c,h,w),Tensor(bs,c,h,w),Tensor(bs,c,h,w)]
        """
        assert len(inputs) == len(self.in_channels) , "The number of feature must be equal with the length of self.in_channels." 
        outs = []
        """
        核心思想就是用x2指导x0,x1两个特征增强式重建
        """
        feed_back = []
        for i in range(self.teacher_idx) :
            # x2指导xi 
            # 首先将x2通过插值方法调整成xi的尺寸,且通道数调制成xi的一半
            feature_i_size = (inputs[i].shape[2] , inputs[i].shape[3])
            x2_for_i = F.interpolate(inputs[self.teacher_idx], feature_i_size , mode = "bilinear") # 变成相同的大小
            x2_for_i = self.teacher2student_proj[i](x2_for_i)  # 变成其一般的通道数  目的是让低级特征信息占据主导  高级特征只起到语义指导作用
            # 然后使用x2分别指导xi进行重建
            new_feat = self.reconstruct[i](torch.concat([inputs[i] , x2_for_i] , axis = 1))  # 输出仍是inputs[i]的通道数，换言之没有改变低级特征通道数
            # feed back 首先需要conv将其下调到teacher feat的尺寸  并上调通道数和teacher feat一样   然后添加到feed back列表中
            feed_back.append(new_feat)
            # feed back done 
            outs.append(new_feat + inputs[i]) # 新特征以残差的方式添加到原本的特征上，注意通道数没有改变
        
        # 先将指导特征加入到outs中   
        outs.append(inputs[self.teacher_idx])
        target_c , target_h , target_w = inputs[self.teacher_idx].shape[1] , inputs[self.teacher_idx].shape[2] , inputs[self.teacher_idx].shape[3] 
        # feed back 加到 teacher feat上   然后调制成hidden dim  添加到outs中
        x0 = feed_back[0]
        bs , c  , x0_h , x0_w = x0.shape
        x0 = x0.permute(0 , 2 , 3 , 1).reshape(bs , x0_h * x0_w , c )
        x01, x01_shape , _ , _ = self.feed_back[0](x0 , (x0_h , x0_w) )
        x01 = getattr(self, 'norm0')(x01)
        x02 , _ , _ , _  = self.feed_back[1](x01 , x01_shape )
        x02 = getattr(self, 'norm1')(x02)
        x02 = x02.view(-1, target_h , target_w , target_c).permute(0,3,1,2).contiguous()
        outs[2] = outs[2] +  x02 
        ##########
        x1 = feed_back[1] 
        bs , c , x1_h , x1_w = x1.shape
        x1 = x1.permute(0 , 2 , 3 , 1).reshape(bs , x1_h * x1_w , c )
        x12 , _ , _ , _ = self.feed_back[-1](x1 , (x1_h , x1_w)) 
        x12 = getattr(self, 'norm2')(x12)
        x12 = x12.view(-1, target_h , target_w , target_c).permute(0,3,1,2).contiguous()
        outs[2] = outs[2] + x12 
        ##########
        outs[self.teacher_idx] = self.teacher_projector(outs[self.teacher_idx])  # 教师特征投射层没有改变教师特征的通道数 这个1x1只是为了愈合特征
        # 最后一级特征不做任何修改
        outs.append(inputs[-1])  
        return tuple(outs)
    

def spatial_mix(rgb, t):
    """
    传入的rgb和t的空间形状是一样的
    这个函数的目的是将两个模态在空间上重塑成一个tensor  高宽翻倍 但是通道数不变
    """
    bs, c, h, w = rgb.shape

    # 创建一个新的张量，其形状为 [bs, c, 2*h, 2*w]
    fused_tensor = torch.zeros(bs, c, 2*h, 2*w, device=rgb.device)

    # 索引选择的方式替换循环
    fused_tensor[:, :, 0::2, 0::2] = rgb
    fused_tensor[:, :, 1::2, 1::2] = rgb
    fused_tensor[:, :, 0::2, 1::2] = t
    fused_tensor[:, :, 1::2, 0::2] = t

    return fused_tensor