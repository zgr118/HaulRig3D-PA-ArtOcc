"""Multimodal 3D Occupancy Baselines & Proposed PA-ArtOcc.

B4 (MM-BEVOcc):
  Fuses 8-Camera ResNet-34 FPN lifted 3D features + 3-LiDAR Sparse 3D ResUNet
  + optional 5-Radar Sparse 3D Encoder via Cross-Modal Gated Attention Fusion.

Ours (PA-ArtOcc):
  Extends MM-BEVOcc with:
    1) ATGE (Articulation-Aware Trailer Geometry Encoding): FiLM-style per-voxel
       scale/shift modulation conditioned on real-time articulated trailer OBB,
       cab-to-voxel geometric shadow cone, lateral signed distance, and rear blind zone.
    2) PAWS (Provenance-Aware Weighted Supervision) during training (in losses.py).
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
import spconv.pytorch as spconv

from haulrig3d.models.cam_bevocc import MultiViewVoxelLifter, ResNet34FPN
from haulrig3d.models.lidar_spocc import DenseResBlock3D, SparseResBlock, voxelize_point_batch
from haulrig3d.taxonomy import GRID_04_SHAPE, GRID_04_VOXEL_M, NUM_CLASSES


class CrossModalGatedFusion3D(nn.Module):
    """Dynamic channel-spatial gated fusion across Camera, LiDAR, and optional Radar volumes."""

    def __init__(self, in_ch: int, out_ch: int) -> None:
        super().__init__()
        self.proj = nn.Sequential(
            nn.Conv3d(in_ch, out_ch, 1, bias=False),
            nn.BatchNorm3d(out_ch),
            nn.ReLU(inplace=True),
        )
        self.gate = nn.Sequential(
            nn.Conv3d(in_ch, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm3d(out_ch),
            nn.Sigmoid(),
        )
        self.refine = DenseResBlock3D(out_ch, out_ch)

    def forward(self, feat_cat: torch.Tensor) -> torch.Tensor:
        p = self.proj(feat_cat)
        g = self.gate(feat_cat)
        return self.refine(p * g + p)


class ATGEFiLMBlock(nn.Module):
    """Articulation-Aware Trailer Geometry Encoding (FiLM modulation).

    Encodes the 4-channel kinematics-derived trailer prior into per-voxel
    affine modulation (gamma, beta) so the 3D completion decoder adapts
    explicitly to the trailer's real-time pose and occlusion shadow.
    """

    def __init__(self, feat_ch: int, prior_ch: int = 4) -> None:
        super().__init__()
        self.enc = nn.Sequential(
            nn.Conv3d(prior_ch, 16, 3, padding=1, bias=False),
            nn.BatchNorm3d(16),
            nn.ReLU(inplace=True),
            nn.Conv3d(16, feat_ch * 2, 1),
        )
        # Initialize close to identity modulation (gamma ~ 0, beta ~ 0) for stable training
        nn.init.zeros_(self.enc[-1].weight)
        nn.init.zeros_(self.enc[-1].bias)

    def forward(self, feat: torch.Tensor, prior: torch.Tensor) -> torch.Tensor:
        if prior.shape[2:] != feat.shape[2:]:
            prior = F.interpolate(prior, size=feat.shape[2:], mode="trilinear", align_corners=False)
        gb = self.enc(prior)
        gamma, beta = gb.chunk(2, dim=1)
        return feat * (1.0 + torch.tanh(gamma)) + beta


class MMArtOcc(nn.Module):
    def __init__(
        self,
        grid_shape: tuple[int, int, int] = GRID_04_SHAPE,
        voxel_size: float = GRID_04_VOXEL_M,
        num_classes: int = NUM_CLASSES,
        base_ch: int = 32,
        cam_ch: int = 64,
        use_radar: bool = True,
        use_atge: bool = False,
        pretrained: bool = True,
    ) -> None:
        super().__init__()
        self.grid_shape = grid_shape
        self.voxel_size = voxel_size
        self.use_radar = use_radar
        self.use_atge = use_atge
        self.half_shape = (grid_shape[0] // 2, grid_shape[1] // 2, (grid_shape[2] + 1) // 2)

        c1, c2, c3 = base_ch, base_ch * 2, base_ch * 4  # 32, 64, 128

        # 1. Camera Branch (8 heterogeneous views)
        self.img_enc = ResNet34FPN(out_ch=cam_ch, pretrained=pretrained)
        self.lifter = MultiViewVoxelLifter(vol_shape=self.half_shape)

        # 2. LiDAR Sparse 3D Branch (3 merged LiDARs)
        self.l_stem = spconv.SparseSequential(
            spconv.SubMConv3d(9, c1, 3, padding=1, bias=False, indice_key="m_subm1"),
            nn.BatchNorm1d(c1),
            nn.ReLU(inplace=True),
        )
        self.l_enc1 = SparseResBlock(c1, "m_subm1")
        self.l_down2 = spconv.SparseSequential(
            spconv.SparseConv3d(c1, c2, 3, stride=2, padding=1, bias=False, indice_key="m_sp2"),
            nn.BatchNorm1d(c2),
            nn.ReLU(inplace=True),
        )
        self.l_enc2 = SparseResBlock(c2, "m_subm2")
        self.l_down3 = spconv.SparseSequential(
            spconv.SparseConv3d(c2, c3, 3, stride=2, padding=1, bias=False, indice_key="m_sp3"),
            nn.BatchNorm1d(c3),
            nn.ReLU(inplace=True),
        )
        self.l_enc3 = SparseResBlock(c3, "m_subm3")

        # 3. Optional 5-Radar Sparse 3D Branch
        if use_radar:
            self.r_stem = spconv.SparseSequential(
                spconv.SubMConv3d(11, 16, 3, padding=1, bias=False, indice_key="mr_subm1"),
                nn.BatchNorm1d(16),
                nn.ReLU(inplace=True),
                spconv.SparseConv3d(16, 32, 3, stride=2, padding=1, bias=False, indice_key="mr_sp2"),
                nn.BatchNorm1d(32),
                nn.ReLU(inplace=True),
            )

        # 4. Cross-Modal Gated Fusion at 1/2 scale (96x64x19)
        fuse_in_ch = cam_ch + c2 + (32 if use_radar else 0)
        self.cross_fuse = CrossModalGatedFusion3D(fuse_in_ch, c2)

        # 5. Multi-Scale 3D Completion Decoder
        self.dec_bot = nn.Sequential(DenseResBlock3D(c3, c3), DenseResBlock3D(c3, c3))
        self.dec_mid = DenseResBlock3D(c3 + c2, c2)
        self.dec_full = DenseResBlock3D(c2 + c1, c1)

        if use_atge:
            self.atge_mid = ATGEFiLMBlock(c2, prior_ch=4)
            self.atge_full = ATGEFiLMBlock(c1, prior_ch=4)

        self.head = nn.Conv3d(c1, num_classes, 1)

    def forward(
        self,
        rgb: torch.Tensor,
        P_img_ego: torch.Tensor,
        lidar_list: list[torch.Tensor],
        radar_list: list[torch.Tensor] | None = None,
        articulation_prior: torch.Tensor | None = None,
    ) -> torch.Tensor:
        device = rgb.device
        B, V, C, H, W = rgb.shape

        # Camera 3D lifting
        f2d, c2d = self.img_enc(rgb.reshape(B * V, C, H, W))
        _, Cf, Hf, Wf = f2d.shape
        cam_vol = self.lifter(f2d.reshape(B, V, Cf, Hf, Wf), c2d.reshape(B, V, 1, Hf, Wf), P_img_ego)

        # LiDAR sparse 3D encoding
        lc, lf = voxelize_point_batch(lidar_list, self.grid_shape, self.voxel_size, device, is_radar=False)
        ls1 = self.l_enc1(self.l_stem(spconv.SparseConvTensor(lf, lc, list(self.grid_shape), B)))
        ls2 = self.l_enc2(self.l_down2(ls1))
        ls3 = self.l_enc3(self.l_down3(ls2))

        d1 = ls1.dense()
        d2 = ls2.dense()
        d3 = ls3.dense()
        if d2.shape[2:] != self.half_shape:
            d2 = F.interpolate(d2, size=self.half_shape, mode="trilinear", align_corners=False)

        # Fuse Camera + LiDAR + optional 5-Radar
        fuse_parts = [cam_vol, d2]
        if self.use_radar and radar_list is not None:
            rc, rf = voxelize_point_batch(radar_list, self.grid_shape, self.voxel_size, device, is_radar=True)
            rd = self.r_stem(spconv.SparseConvTensor(rf, rc, list(self.grid_shape), B)).dense()
            if rd.shape[2:] != self.half_shape:
                rd = F.interpolate(rd, size=self.half_shape, mode="trilinear", align_corners=False)
            fuse_parts.append(rd)

        fused = self.cross_fuse(torch.cat(fuse_parts, dim=1))

        # Multi-scale completion decoder with optional ATGE FiLM modulation
        bot = self.dec_bot(d3)
        u2 = F.interpolate(bot, size=self.half_shape, mode="trilinear", align_corners=False)
        m2 = self.dec_mid(torch.cat([u2, fused], dim=1))
        if self.use_atge and articulation_prior is not None:
            m2 = self.atge_mid(m2, articulation_prior)

        u1 = F.interpolate(m2, size=self.grid_shape, mode="trilinear", align_corners=False)
        m1 = self.dec_full(torch.cat([u1, d1], dim=1))
        if self.use_atge and articulation_prior is not None:
            m1 = self.atge_full(m1, articulation_prior)

        return self.head(m1)
