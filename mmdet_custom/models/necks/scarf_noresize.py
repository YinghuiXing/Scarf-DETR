
import types
from typing import List, Tuple, Union
from typing import Dict, Optional
import torch
import torch.nn as nn
from mmcv.cnn import ConvModule, build_activation_layer, build_norm_layer
from mmengine.model import BaseModule,ModuleList
from torch import Tensor
from mmdet.registry import MODELS
from mmdet.utils import ConfigType , OptConfigType
import numpy as np
import torch.nn.functional as F
import torch.utils.checkpoint as checkpoint
from mmcv.cnn import ConvModule, DepthwiseSeparableConvModule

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
                 padding_mode: str = 'zeros',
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


# def adjust_sizes(inputs: List[torch.Tensor]) -> List[torch.Tensor]:
#     """
#     Adjust sizes of the inputs to ensure adjacent levels have the correct 2x size relationship.
#     """
#     # Start with the smallest feature map
#     for i in range(len(inputs) - 1, 0, -1):
#         current_h, current_w = inputs[i].shape[2], inputs[i].shape[3]
#         prev_h, prev_w = inputs[i-1].shape[2], inputs[i-1].shape[3]
        
#         # Check if previous level is twice the size of the current level
#         if prev_h != 2 * current_h or prev_w != 2 * current_w:
#             new_h = 2 * current_h
#             new_w = 2 * current_w
#             inputs[i-1] = F.interpolate(inputs[i-1], size=(new_h, new_w), mode='bilinear', align_corners=False)

#     return inputs



# def adjust_sizes(inputs: List[torch.Tensor]) -> List[torch.Tensor]:
#     """
#     Adjust sizes of the inputs to ensure adjacent levels have a strict 2x size relationship.
#     """
#     h_list = [x.shape[2] for x in inputs]
#     w_list = [x.shape[3] for x in inputs]

#     def make_even_and_double(h_list):
#         for i in range(len(h_list) - 1, 0, -1):
#             if h_list[i] % 2 != 0:
#                 h_list[i] += 1
#             if h_list[i - 1] != 2 * h_list[i]:
#                 h_list[i - 1] = 2 * h_list[i]
#         return h_list

#     h1 = make_even_and_double(h_list[:])
#     w1 = make_even_and_double(w_list[:])

#     def double_only(h_list):
#         for i in range(len(h_list) - 1, 0, -1):
#             if h_list[i - 1] != 2 * h_list[i]:
#                 h_list[i - 1] = 2 * h_list[i]
#         return h_list

#     h2 = double_only(h_list[:])
#     w2 = double_only(w_list[:])

#     if abs(sum(h_list) - sum(h1)) <= abs(sum(h_list) - sum(h2)):
#         final_h = h1
#     else:
#         final_h = h2

#     if abs(sum(w_list) - sum(w1)) <= abs(sum(w_list) - sum(w2)):
#         final_w = w1
#     else:
#         final_w = w2
#     adjusted_inputs = []
#     for i, tensor in enumerate(inputs):
#         target_h, target_w = final_h[i], final_w[i]
#         if tensor.shape[2] != target_h or tensor.shape[3] != target_w:
#             tensor = F.interpolate( tensor , size=(target_h, target_w), mode='bilinear', align_corners=False)
#         adjusted_inputs.append(tensor)

#     return adjusted_inputs

@MODELS.register_module()
class RGBT_Scarf_noresize(BaseModule):
    def __init__(self,
                 projector: OptConfigType = None,
                 in_channels: List[int] = [96, 192, 384, 768],
                 hidden_dim: int = 256,
                 widen_factor: float = 1.0,
                 deepen_factor: float = 1.0,
                 norm_cfg: OptConfigType = dict(type='BN', requires_grad=True),
                 act_cfg: OptConfigType = dict(type='SiLU', inplace=True)):
        super(RGBT_Scarf_noresize, self).__init__()
        self.in_channels = in_channels
        self.hidden_dim = hidden_dim
        
        # channel projection  其实就是channel mapper的功能  把输入通道投射到hidden_dim上
        self.input_proj_rgb = ModuleList()
        for in_channel in in_channels:
            self.input_proj_rgb.append(
                ConvModule(
                    in_channel,
                    hidden_dim,
                    kernel_size=1,
                    padding=0,
                    norm_cfg=norm_cfg,
                    act_cfg=None))
            
        self.input_proj_t = ModuleList()
        for in_channel in in_channels:
            self.input_proj_t.append(
                ConvModule(
                    in_channel,
                    hidden_dim,
                    kernel_size=1,
                    padding=0,
                    norm_cfg=norm_cfg,
                    act_cfg=None))
        # channel mapper defination done  
        
        # top-down fpn
        lateral_convs = list()
        fpn_blocks = list()
        for idx in range(len(in_channels) - 1, 0 , -1): # 如果是4级特征，那么idx从[3,2,1] 
            lateral_convs.append(
                ConvModule(
                    hidden_dim,
                    hidden_dim,
                    1,
                    1,
                    norm_cfg=norm_cfg,
                    act_cfg=act_cfg))
            fpn_blocks.append(
                CSPRepLayer(
                    hidden_dim * 3,
                    hidden_dim,
                    round(3 * deepen_factor),
                    act_cfg=act_cfg,
                    widen_factor=widen_factor))
        self.lateral_convs = ModuleList(lateral_convs)
        self.fpn_blocks = ModuleList(fpn_blocks)

        # bottom-up pan
        downsample_convs = list()
        pan_blocks = list()
        for idx in range(len(in_channels) - 1): # 如果是4级别特征 那么idx是[0,1,2]
            downsample_convs.append(
                ConvModule(
                    hidden_dim,
                    hidden_dim,
                    3,
                    stride=2,
                    padding=1,
                    norm_cfg=norm_cfg,
                    act_cfg=act_cfg))
            pan_blocks.append(
                CSPRepLayer(
                    hidden_dim * 3,
                    hidden_dim,
                    round(3 * deepen_factor),
                    act_cfg=act_cfg,
                    widen_factor=widen_factor))
        self.downsample_convs = ModuleList(downsample_convs)
        self.pan_blocks = ModuleList(pan_blocks)

        if projector is not None:
            self.projector = MODELS.build(projector)
        else:
            self.projector = None


    def forward(self, inputs: List[Tuple[Tensor]]) -> Tuple[Tensor]: 
        '''
        注意严格控制输入的特征尺寸
        '''
        """Forward function.
            inputs : shape [[bs,c,h,w] * 4 , [bs,c,h,w] * 4 ] or [[bs , c , h , w] * 4 , ]
            return : shape (bs , model_dim , h , w) * 4
        """
        
        assert len(inputs[0]) == len(self.in_channels)  # 这个断言无论对健全模态还是缺失模态都适用
        
        outs = []
        if len(inputs) == 2 :  # 说明传递过来的是[[rgb的四个阶段特征], [t的四个阶段特征]] 
            rgbs = [self.input_proj_rgb[i](feat_rgb) for i , feat_rgb in enumerate(inputs[0])]
            ts = [self.input_proj_t[i]((feat_t)) for i , feat_t in enumerate(inputs[1])]
            
            # top-down fpn
            inner_outs = [ts[-1]]
            for idx in range(len(self.in_channels) - 1, 0, -1):
                feat_heigh = inner_outs[0]
                feat_low = ts[idx - 1]
                feat_low_1 = rgbs[idx - 1]
                feat_heigh = self.lateral_convs[len(self.in_channels) - 1 - idx](feat_heigh)
                inner_outs[0] = feat_heigh

                upsample_feat = F.interpolate(feat_heigh, scale_factor=2., mode="nearest")
                inner_out = self.fpn_blocks[len(self.in_channels) - 1 - idx](torch.concat([upsample_feat, feat_low, feat_low_1], axis=1))
                inner_outs.insert(0, inner_out)

            # bottom-up pan
            outs.append(inner_outs[0])
            for idx in range(len(self.in_channels) - 1):
                feat_low = outs[-1]
                feat_height_0 = inner_outs[idx + 1]
                feat_height_1 = rgbs[idx + 1]
                downsample_feat = self.downsample_convs[idx](feat_low)
                out = self.pan_blocks[idx](torch.concat([downsample_feat, feat_height_0, feat_height_1], axis=1))
                outs.append(out)

        elif len(inputs) == 1  :  # 单模态
            xs = [(self.input_proj_rgb[i]((feat_x)) + self.input_proj_t[i]((feat_x))) / 2.0  for i , feat_x in enumerate(inputs[0])]
            
            # top-down fpn
            inner_outs = [xs[-1]]
            for idx in range(len(self.in_channels) - 1, 0, -1):
                feat_heigh = inner_outs[0]
                feat_low = xs[idx - 1]
                feat_low_1 = xs[idx - 1]
                feat_heigh = self.lateral_convs[len(self.in_channels) - 1 - idx](
                    feat_heigh)
                inner_outs[0] = feat_heigh

                upsample_feat = F.interpolate(feat_heigh, scale_factor=2., mode="nearest")
                inner_out = self.fpn_blocks[len(self.in_channels) - 1 - idx](
                    torch.concat(
                        [upsample_feat, feat_low, feat_low_1], axis=1))
                inner_outs.insert(0, inner_out)

            # bottom-up pan
            outs.append(inner_outs[0])
            for idx in range(len(self.in_channels) - 1):
                feat_low = outs[-1]
                feat_height_0 = inner_outs[idx + 1]
                feat_height_1 = xs[idx + 1]
                downsample_feat = self.downsample_convs[idx](feat_low)
                out = self.pan_blocks[idx](torch.concat([downsample_feat, feat_height_0, feat_height_1], axis=1))
                outs.append(out)
        return tuple(outs)       

        proj_feats = [
            self.input_proj[i](inputs[i]) for i in range(len(inputs))
        ]
        # encoder
        if self.num_encoder_layers > 0:
            for i, enc_ind in enumerate(self.use_encoder_idx):
                h, w = proj_feats[enc_ind].shape[2:]
                # flatten [B, C, H, W] to [B, HxW, C]
                src_flatten = proj_feats[enc_ind].flatten(2).permute(
                    0, 2, 1).contiguous()

                if torch.onnx.is_in_onnx_export():
                    pos_enc = getattr(self, f'pos_enc_{i}')
                else:
                    pos_enc = self.sincos_pos_enc(size=(h, w))
                    pos_enc = pos_enc.transpose(-1, -2).reshape(1, h * w, -1)
                memory = self.encoder[i](
                    src_flatten, query_pos=pos_enc, key_padding_mask=None)

                proj_feats[enc_ind] = memory.permute(
                    0, 2, 1).contiguous().view([-1, self.hidden_dim, h, w])

        # top-down fpn
        inner_outs = [proj_feats[-1]]
        for idx in range(len(self.in_channels) - 1, 0, -1):
            feat_high = inner_outs[0]
            feat_low = proj_feats[idx - 1]
            feat_high = self.lateral_convs[len(self.in_channels) - 1 - idx](
                feat_high)
            inner_outs[0] = feat_high

            upsample_feat = F.interpolate(
                feat_high, scale_factor=2., mode='nearest')
            inner_out = self.fpn_blocks[len(self.in_channels) - 1 - idx](
                torch.cat([upsample_feat, feat_low], axis=1))
            inner_outs.insert(0, inner_out)

        # bottom-up pan
        outs = [inner_outs[0]]
        for idx in range(len(self.in_channels) - 1):
            feat_low = outs[-1]
            feat_high = inner_outs[idx + 1]
            downsample_feat = self.downsample_convs[idx](feat_low)  # Conv
            out = self.pan_blocks[idx](  # CSPRepLayer
                torch.cat([downsample_feat, feat_high], axis=1))
            outs.append(out)

        if self.output_indices is not None:
            outs = [outs[i] for i in self.output_indices]

        if self.projector is not None:
            outs = self.projector(outs)

        return tuple(outs)




# @MODELS.register_module()
# class RGBT_Scarf(BaseModule):
#     """
#     Scarf: Neck module for RGBT Detection
#     """
#     def __init__(
#         self,
#         in_channels: List[int],
#         hidden_dims : List[int],
#         out_channels: int,
#         kernel_size: int = 3,
#         conv_cfg: OptConfigType = None,
#         norm_cfg: OptConfigType = None,
#         act_cfg: OptConfigType = dict(type='ReLU'),
#         bias: Union[bool, str] = 'auto',
#         num_outs: int = None,
#         init_cfg: OptMultiConfig = dict(
#             type='Xavier', layer='Conv2d', distribution='uniform')
#     ) -> None:
#         super().__init__(init_cfg=init_cfg)
#         assert isinstance(in_channels, list)
#         self.extra_convs = None
#         if num_outs is None:
#             num_outs = len(in_channels)
#         self.scarfs = nn.ModuleList()
#         for  i , in_channel in enumerate(in_channels):
#             self.scarfs.append(
#                 RGBT_ScarfModule(
#                     in_channel = in_channel,
#                     hidden_dim = hidden_dims[i], 
#                     out_channels = out_channels ,
#                     kernel_size = kernel_size,
#                     conv_cfg=conv_cfg,
#                     norm_cfg=norm_cfg,
#                     act_cfg=act_cfg,
#                     bias=bias))

#     def forward(self, inputs: List[Tuple[Tensor]]) -> Tuple[Tensor]:   # 生成和rgb（t）一样大小的二值mask，然后进行相乘 在空间维度上进行拼接
#         """Forward function."""
#         assert len(inputs[0]) == len(self.scarfs)  # 这个断言无论对健全模态还是缺失模态都适用
        
#         outs = []
#         if len(inputs) == 2 :  # 说明传递过来的是[[rgb的四个阶段特征], [t的四个阶段特征]] 
#             for  i , x in enumerate(zip(inputs[0] , inputs[1])) :
#                 outs.append(self.scarfs[i](x))
#         elif len(inputs) == 1  :  # 单模态
#             for i , x in enumerate(inputs[0]) :
#                 outs.append(self.scarfs[i]([x]))
#         return tuple(outs)         


# class RGBT_ScarfModule(BaseModule):
#     def __init__(self , 
#                 in_channel , 
#                 hidden_dim , 
#                 out_channels , 
#                 kernel_size , 
#                 conv_cfg: OptConfigType = None,
#                 norm_cfg: OptConfigType = None,
#                 act_cfg: OptConfigType = dict(type='ReLU'),
#                 bias: Union[bool, str] = 'auto',
#                 init_cfg: OptMultiConfig = dict(
#                     type='Xavier', layer='Conv2d', distribution='uniform')
#     ):
#         super(RGBT_ScarfModule, self).__init__(init_cfg=init_cfg)
#         self.complex_submodule = RGBT_ComplexSubScarfModule(
#                                     in_channel = in_channel , 
#                                     hidden_dim = hidden_dim ,
#                                     kernel_size = kernel_size, 
#                                     conv_cfg=conv_cfg,
#                                     norm_cfg=norm_cfg,
#                                     act_cfg=act_cfg,
#                                     bias=bias)
#         self.simple_submodule = RGBT_SimpleSubScarfModule( 
#                                     in_channel = in_channel , 
#                                     hidden_dim = hidden_dim ,
#                                     kernel_size = kernel_size, 
#                                     conv_cfg=conv_cfg,
#                                     norm_cfg=norm_cfg,
#                                     act_cfg=act_cfg,
#                                     bias=bias)
#         self.output_conv = ConvModule(
#                             2 * hidden_dim,
#                             out_channels,
#                             kernel_size,
#                             padding=(kernel_size - 1) // 2,
#                             conv_cfg=conv_cfg,
#                             norm_cfg=norm_cfg,
#                             act_cfg=act_cfg,
#                             bias=bias)

#     def forward(self, x):  # x 应该是一个列表[某个scale的rgb特征，相同scale的t特征] 
#         if len(x) == 2 : 
#             bs = x[0].shape[0]
#             rgb , t = x  # shape of rgb or t is [bs , c , h , w]
#             simple_f = rgb + t 
#             complex_f = torch.cat([rgb,t] , dim=0) 
#             simple_f = self.simple_submodule(simple_f) 
#             complex_f = self.complex_submodule(complex_f) 
#             complex_f = complex_f[:bs] + complex_f[bs:] 
#             output = torch.cat([simple_f , complex_f] , dim = 1) # c dim 
#             output = F.relu(self.output_conv(output))
#             return output
#         elif len(x) == 1 :
#             x = x[0] 
#             simple_f = self.simple_submodule(x) * 0.1 
#             complex_f = self.complex_submodule(x) 
#             output = torch.cat([simple_f , complex_f] , dim= 1) 
#             output = F.relu(self.output_conv(output))
#             return output  
#         else :
#             raise ValueError("x should be [feature of rgb , feature of t] or [feature of rgb or t]")
            

# class RGBT_ComplexSubScarfModule(BaseModule):
    
#     def __init__(self, 
#                 in_channel: int,
#                 hidden_dim:int , 
#                 kernel_size: int = 3,
#                 conv_cfg: OptConfigType = None,
#                 norm_cfg: OptConfigType = None,
#                 act_cfg: OptConfigType = dict(type='ReLU'),
#                 bias: Union[bool, str] = 'auto',
#                 init_cfg: OptMultiConfig = dict(
#                     type='Xavier', layer='Conv2d', distribution='uniform')) :
#         super(RGBT_ComplexSubScarfModule, self).__init__(init_cfg=init_cfg)
        
#         # 卷积层，确保输入和输出的形状一致
#         self.conv1 = ConvModule(
#                         in_channel,
#                         hidden_dim,
#                         kernel_size,
#                         padding=(kernel_size - 1) // 2,
#                         conv_cfg=conv_cfg,
#                         norm_cfg=norm_cfg,
#                         act_cfg=act_cfg,
#                         bias=bias)
#         self.conv2 = ConvModule(
#                         in_channel,
#                         hidden_dim,
#                         kernel_size,
#                         padding=(kernel_size - 1) // 2,
#                         conv_cfg=conv_cfg,
#                         norm_cfg=norm_cfg,
#                         act_cfg=act_cfg,
#                         bias=bias)
        
#         # Transformer Encoder Layer
#         # encoder_layer = nn.TransformerEncoderLayer(d_model=hidden_dim, nhead=num_heads)
#         # self.transformer_encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        
#         # 输出卷积层（可选）
#         # self.output_conv = nn.Conv2d(hidden_dim, out_channels, kernel_size=3, stride=1, padding=1) if hidden_dim != out_channels else None
        
#     def forward(self, x):
#         # 第一个卷积层
#         x = F.relu(self.conv1(x)) + x 
        
#         # 第二个卷积层
#         x = F.relu(self.conv2(x)) + x 
        
#         # 将卷积输出展平以适应 Transformer
#         # batch_size, hidden_dim, h, w = x.shape
#         # x = x.view(batch_size, hidden_dim, -1)  # [batch_size, hidden_dim, h * w]
#         # x = x.permute(2, 0, 1)  # [h * w, batch_size, hidden_dim]
        
#         # # 使用梯度检查点包装 Transformer Encoder 层
#         # # x = checkpoint.checkpoint(self.transformer_encoder, x)  # recommend
#         # x = self.transformer_encoder(x)
        
#         # # 恢复原来的维度
#         # x = x.permute(1, 2, 0)  # [batch_size, hidden_dim, h * w]
#         # x = x.view(batch_size, hidden_dim, h, w)
#         # # 输出卷积层（如果需要）
#         # if self.output_conv:
#         #     x = F.relu(self.output_conv(x))
        
#         return x

# class RGBT_SimpleSubScarfModule(BaseModule):
    
#     def __init__(self, 
#                 in_channel: int,
#                 hidden_dim: int,
#                 kernel_size: int = 3,
#                 conv_cfg: OptConfigType = None,
#                 norm_cfg: OptConfigType = None,
#                 act_cfg: OptConfigType = dict(type='ReLU'),
#                 bias: Union[bool, str] = 'auto',
#                 init_cfg: OptMultiConfig = dict(
#                     type='Xavier', layer='Conv2d', distribution='uniform')) :
#         super(RGBT_SimpleSubScarfModule, self).__init__(init_cfg=init_cfg)
        
#         self.conv = ConvModule(
#                         in_channel,
#                         hidden_dim,
#                         kernel_size,
#                         padding=(kernel_size - 1) // 2,
#                         conv_cfg=conv_cfg,
#                         norm_cfg=norm_cfg,
#                         act_cfg=act_cfg,
#                         bias=bias)
    
#         # 输出卷积层（可选）
#         # self.output_conv = nn.Conv2d(hidden_dim, out_channels, kernel_size=3, stride=1, padding=1) if hidden_dim != out_channels else None
        
#     def forward(self, x):
#         # 卷积层
#         x = F.relu(self.conv(x)) + x
    
#         # # 输出卷积层（如果需要）
#         # if self.output_conv:
#         #     x = F.relu(self.output_conv(x))

#         return x 