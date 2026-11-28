import torch
import torch.nn as nn
import torch.nn.functional as F
from functools import partial
import pywt
import numpy as np


# ================================
# Wavelet Conv 部分（原样保留）
# ================================
def create_wavelet_filter(wave, in_size, out_size, type=torch.float):
    w = pywt.Wavelet(wave)
    dec_hi = torch.tensor(w.dec_hi[::-1], dtype=type)
    dec_lo = torch.tensor(w.dec_lo[::-1], dtype=type)
    dec_filters = torch.stack([dec_lo.unsqueeze(0) * dec_lo.unsqueeze(1),
                               dec_lo.unsqueeze(0) * dec_hi.unsqueeze(1),
                               dec_hi.unsqueeze(0) * dec_lo.unsqueeze(1),
                               dec_hi.unsqueeze(0) * dec_hi.unsqueeze(1)], dim=0)

    dec_filters = dec_filters[:, None].repeat(in_size, 1, 1, 1)

    rec_hi = torch.tensor(w.rec_hi[::-1], dtype=type).flip(dims=[0])
    rec_lo = torch.tensor(w.rec_lo[::-1], dtype=type).flip(dims=[0])
    rec_filters = torch.stack([rec_lo.unsqueeze(0) * rec_lo.unsqueeze(1),
                               rec_lo.unsqueeze(0) * rec_hi.unsqueeze(1),
                               rec_hi.unsqueeze(0) * rec_lo.unsqueeze(1),
                               rec_hi.unsqueeze(0) * rec_hi.unsqueeze(1)], dim=0)

    rec_filters = rec_filters[:, None].repeat(out_size, 1, 1, 1)

    return dec_filters, rec_filters


def wavelet_transform(x, filters):
    b, c, h, w = x.shape
    pad = (filters.shape[2] // 2 - 1, filters.shape[3] // 2 - 1)
    x = F.conv2d(x, filters, stride=2, groups=c, padding=pad)
    x = x.reshape(b, c, 4, h // 2, w // 2)
    return x


def inverse_wavelet_transform(x, filters):
    b, c, _, h_half, w_half = x.shape
    pad = (filters.shape[2] // 2 - 1, filters.shape[3] // 2 - 1)
    x = x.reshape(b, c * 4, h_half, w_half)
    x = F.conv_transpose2d(x, filters, stride=2, groups=c, padding=pad)
    return x


class _ScaleModule(nn.Module):
    def __init__(self, dims, init_scale=1.0):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(*dims) * init_scale)

    def forward(self, x):
        return self.weight * x


# Wavelet Conv 主模块
class WTConv2d(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size=3, wt_levels=1, wt_type='db1'):
        super(WTConv2d, self).__init__()

        assert in_channels == out_channels, "WTConv2d 只能做 depthwise"

        self.in_channels = in_channels
        self.wt_levels = wt_levels

        self.wt_filter, self.iwt_filter = create_wavelet_filter(wt_type, in_channels, in_channels, torch.float)
        self.wt_filter = nn.Parameter(self.wt_filter, requires_grad=False)
        self.iwt_filter = nn.Parameter(self.iwt_filter, requires_grad=False)

        self.wt_function = partial(wavelet_transform, filters=self.wt_filter)
        self.iwt_function = partial(inverse_wavelet_transform, filters=self.iwt_filter)

        self.wavelet_convs = nn.ModuleList(
            [nn.Conv2d(in_channels * 4, in_channels * 4,
                       kernel_size=kernel_size, padding=1,
                       groups=in_channels * 4, bias=False)
             for _ in range(wt_levels)]
        )
        self.wavelet_scale = nn.ModuleList(
            [_ScaleModule([1, in_channels * 4, 1, 1], init_scale=0.1)
             for _ in range(wt_levels)]
        )

        self.base_conv = nn.Conv2d(in_channels, in_channels,
                                   kernel_size=kernel_size,
                                   padding=1, groups=in_channels)
        self.base_scale = _ScaleModule([1, in_channels, 1, 1])

    def forward(self, x):

        x_ll_list, x_h_list, shapes = [], [], []
        curr_ll = x

        for i in range(self.wt_levels):
            h, w = curr_ll.shape[-2:]
            if h % 2 == 1 or w % 2 == 1:
                curr_ll = F.pad(curr_ll, (0, w % 2, 0, h % 2))

            shapes.append(curr_ll.shape)

            x_wt = self.wt_function(curr_ll)
            curr_ll = x_wt[:, :, 0]

            b, c, _, hh, ww = x_wt.shape
            x_tag = x_wt.reshape(b, c * 4, hh, ww)
            x_tag = self.wavelet_convs[i](x_tag)
            x_tag = self.wavelet_scale[i](x_tag).reshape(b, c, 4, hh, ww)

            x_ll_list.append(x_tag[:, :, 0])
            x_h_list.append(x_tag[:, :, 1:4])

        next_ll = 0

        for i in reversed(range(self.wt_levels)):
            ll = x_ll_list.pop() + next_ll
            hpart = x_h_list.pop()
            b, c, hh, ww = ll.shape

            x_wt = torch.cat([ll.unsqueeze(2), hpart], dim=2)
            next_ll = self.iwt_function(x_wt)

            H, W = shapes[i][2], shapes[i][3]
            next_ll = next_ll[:, :, :H, :W]

        x_tag = next_ll
        x_base = self.base_scale(self.base_conv(x))

        # --- 修复小波重建尺寸不一致问题 ---
        H, W = x_base.size(2), x_base.size(3)
        if x_tag.size(2) != H or x_tag.size(3) != W:
            x_tag = x_tag[:, :, :H, :W]
        # -------------------------------------

        return x_base + x_tag


# =====================================
# 原 CSPStage 中的 Block（用 WTConv 替换）
# =====================================
class W_BasicBlock(nn.Module):
    """使用 WTConv2d 替换原 Block 的 3×3 depthwise 卷积"""
    def __init__(self, ch_in, ch_hidden_ratio, ch_out, act='silu'):
        super().__init__()
        assert ch_in == ch_out
        ch_hidden = int(ch_in * ch_hidden_ratio)

        # 第一个卷积：WTConv 替换
        self.conv2 = WTConv2d(ch_in, ch_hidden, kernel_size=3)

        # 第二个卷积：标准卷积保持不变
        self.conv1 = nn.Sequential(
            nn.Conv2d(ch_hidden, ch_out, 3, padding=1, bias=False),
            nn.BatchNorm2d(ch_out),
            nn.SiLU()
        )

    def forward(self, x):
        y = self.conv2(x)
        y = self.conv1(y)
        return x + y


# =====================================
# 最终 Wavelet-CSPStage（W_CSP）
# =====================================
class W_CSP(nn.Module):
    def __init__(self, ch_in, ch_out, n=1, ch_hidden_ratio=1.0, act='silu'):
        super().__init__()

        split = 2
        ch1 = ch_out // split
        ch2 = ch_out - ch1

        self.cv1 = nn.Conv2d(ch_in, ch1, 1)
        self.cv2 = nn.Conv2d(ch_in, ch2, 1)

        self.blocks = nn.Sequential(
            *[W_BasicBlock(ch2, ch_hidden_ratio, ch2, act) for _ in range(n)]
        )

        self.cv3 = nn.Conv2d(ch1 + ch2, ch_out, 1)

    def forward(self, x):
        y1 = self.cv1(x)
        y2 = self.cv2(x)

        y2 = self.blocks(y2)

        y = torch.cat([y1, y2], dim=1)
        return self.cv3(y)
