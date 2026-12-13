"""LiDAR-SpOcc: Sparse 3D ResUNet + Dense 3D Completion Decoder for 3D Occupancy.

Uses spconv 2.3.8 for fast sparse 3D feature extraction from merged 3-LiDAR
point clouds, followed by multi-scale dense 3D completion to predict both
directly observed and occluded surfaces. Supports both 0.4 m (192x128x37)
and 0.2 m (384x256x74) grids, plus optional Radar & ATGE articulation prior.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
import spconv.pytorch as spconv

from haulrig3d.taxonomy import GRID_MIN_M, NUM_CLASSES


class SparseResBlock(nn.Module):
    def __init__(self, channels: int, indice_key: str) -> None:
        super().__init__()
        self.conv1 = spconv.SubMConv3d(channels, channels, 3, padding=1, bias=False, indice_key=indice_key)
        self.bn1 = nn.BatchNorm1d(channels)
        self.conv2 = spconv.SubMConv3d(channels, channels, 3, padding=1, bias=False, indice_key=indice_key)
        self.bn2 = nn.BatchNorm1d(channels)
        self.act = nn.ReLU(inplace=True)

    def forward(self, x: spconv.SparseConvTensor) -> spconv.SparseConvTensor:
        identity = x.features
        out = self.conv1(x)
        out = out.replace_feature(self.act(self.bn1(out.features)))
        out = self.conv2(out)
        out = out.replace_feature(self.act(self.bn2(out.features) + identity))
        return out


class DenseResBlock3D(nn.Module):
    def __init__(self, in_ch: int, out_ch: int) -> None:
        super().__init__()
        self.conv1 = nn.Conv3d(in_ch, out_ch, 3, padding=1, bias=False)
        self.bn1 = nn.BatchNorm3d(out_ch)
        self.conv2 = nn.Conv3d(out_ch, out_ch, 3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm3d(out_ch)
        self.skip = nn.Identity() if in_ch == out_ch else nn.Sequential(
            nn.Conv3d(in_ch, out_ch, 1, bias=False), nn.BatchNorm3d(out_ch)
        )
        self.act = nn.ReLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.act(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        return self.act(out + self.skip(x))


def voxelize_point_batch(
    pts_list: list[torch.Tensor],
    grid_shape: tuple[int, int, int],
    voxel_size: float,
    device: torch.device,
    is_radar: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fast GPU dynamic voxelization of variable-length point clouds.

    Input pts per sample: (N, 5) -> [x, y, z, inten_or_vel, sid]
    Returns:
      coords: (M, 4) int32 [batch_idx, ix, iy, iz]
      feats:  (M, 9) float32 for LiDAR (or 8 for Radar)
    """
    nx, ny, nz = grid_shape
    gmin = torch.tensor(GRID_MIN_M, device=device, dtype=torch.float32)
    num_sids = 5 if is_radar else 3
    feat_dim = 6 + num_sids

    all_coords = []
    all_feats = []

    for b, pts in enumerate(pts_list):
        pts = pts.to(device, non_blocking=True).float()
        if pts.numel() == 0:
            continue
        ix = torch.floor((pts[:, 0] - gmin[0]) / voxel_size).long()
        iy = torch.floor((pts[:, 1] - gmin[1]) / voxel_size).long()
        iz = torch.floor((pts[:, 2] - gmin[2]) / voxel_size).long()
        valid = (ix >= 0) & (ix < nx) & (iy >= 0) & (iy < ny) & (iz >= 0) & (iz < nz)
        if not valid.any():
            continue

        pts = pts[valid]
        ix, iy, iz = ix[valid], iy[valid], iz[valid]
        flat = (ix * ny + iy) * nz + iz
        uniq_flat, inv = torch.unique(flat, return_inverse=True)
        n_u = uniq_flat.shape[0]

        counts = torch.zeros(n_u, device=device, dtype=torch.float32)
        counts.index_add_(0, inv, torch.ones(len(inv), device=device, dtype=torch.float32))

        # Relative xyz inside each voxel cell [-0.5, 0.5]
        cx = (pts[:, 0] - gmin[0]) / voxel_size - ix.float() - 0.5
        cy = (pts[:, 1] - gmin[1]) / voxel_size - iy.float() - 0.5
        cz = (pts[:, 2] - gmin[2]) / voxel_size - iz.float() - 0.5
        z_norm = (pts[:, 2] - gmin[2]) / (nz * voxel_size)
        val4 = pts[:, 3]  # intensity (LiDAR) or radial velocity (Radar)

        sum_f = torch.zeros((n_u, 5), device=device, dtype=torch.float32)
        src_f = torch.stack([cx, cy, cz, z_norm, val4], dim=1)
        sum_f.index_add_(0, inv, src_f)
        mean_f = sum_f / counts.unsqueeze(1).clamp_min(1.0)

        log_cnt = torch.log1p(counts).unsqueeze(1) / 4.0

        # Sensor-ID distribution inside voxel
        sid_idx = pts[:, 4].long().clamp(0, num_sids - 1)
        sid_oh = F.one_hot(sid_idx, num_classes=num_sids).float()
        sid_sum = torch.zeros((n_u, num_sids), device=device, dtype=torch.float32)
        sid_sum.index_add_(0, inv, sid_oh)
        sid_mean = sid_sum / counts.unsqueeze(1).clamp_min(1.0)

        feats = torch.cat([mean_f, log_cnt, sid_mean], dim=1)  # (n_u, 6 + num_sids)

        ux = uniq_flat // (ny * nz)
        rem = uniq_flat % (ny * nz)
        uy = rem // nz
        uz = rem % nz
        b_col = torch.full((n_u,), b, device=device, dtype=torch.int32)
        coords = torch.stack([b_col, ux.int(), uy.int(), uz.int()], dim=1)

        all_coords.append(coords)
        all_feats.append(feats)

    if not all_coords:
        return (
            torch.zeros((1, 4), device=device, dtype=torch.int32),
            torch.zeros((1, feat_dim), device=device, dtype=torch.float32),
        )
    return torch.cat(all_coords, dim=0), torch.cat(all_feats, dim=0)


class LiDARSpOcc(nn.Module):
    def __init__(
        self,
        grid_shape: tuple[int, int, int] = (192, 128, 37),
        voxel_size: float = 0.4,
        num_classes: int = NUM_CLASSES,
        base_ch: int = 32,
        use_articulation_prior: bool = False,
        use_radar: bool = False,
    ) -> None:
        super().__init__()
        self.grid_shape = grid_shape
        self.voxel_size = voxel_size
        self.is_high_res = grid_shape[0] > 256  # True for 0.2 m (384x256x74)
        self.use_articulation_prior = use_articulation_prior
        self.use_radar = use_radar

        c1 = base_ch       # 32
        c2 = base_ch * 2   # 64
        c3 = base_ch * 4   # 128

        # Sparse 3D Encoder
        self.stem = spconv.SparseSequential(
            spconv.SubMConv3d(9, c1, 3, padding=1, bias=False, indice_key="subm1"),
            nn.BatchNorm1d(c1),
            nn.ReLU(inplace=True),
        )
        self.enc1 = SparseResBlock(c1, "subm1")

        self.down2 = spconv.SparseSequential(
            spconv.SparseConv3d(c1, c2, 3, stride=2, padding=1, bias=False, indice_key="sp2"),
            nn.BatchNorm1d(c2),
            nn.ReLU(inplace=True),
        )
        self.enc2 = SparseResBlock(c2, "subm2")

        self.down3 = spconv.SparseSequential(
            spconv.SparseConv3d(c2, c3, 3, stride=2, padding=1, bias=False, indice_key="sp3"),
            nn.BatchNorm1d(c3),
            nn.ReLU(inplace=True),
        )
        self.enc3 = SparseResBlock(c3, "subm3")

        if self.is_high_res:
            self.down4 = spconv.SparseSequential(
                spconv.SparseConv3d(c3, c3, 3, stride=2, padding=1, bias=False, indice_key="sp4"),
                nn.BatchNorm1d(c3),
                nn.ReLU(inplace=True),
            )
            self.enc4 = SparseResBlock(c3, "subm4")

        # Optional lightweight sparse radar encoder (fused at 1/2 dense scale)
        if use_radar:
            self.radar_stem = spconv.SparseSequential(
                spconv.SubMConv3d(11, 16, 3, padding=1, bias=False, indice_key="rsubm1"),
                nn.BatchNorm1d(16),
                nn.ReLU(inplace=True),
                spconv.SparseConv3d(16, 32, 3, stride=2, padding=1, bias=False, indice_key="rsp2"),
                nn.BatchNorm1d(32),
                nn.ReLU(inplace=True),
            )

        # Dense 3D Completion Decoder (operates at 1/4 and 1/2 scales for 0.4 m; 1/8, 1/4, 1/2 for 0.2 m)
        extra_mid = (4 if use_articulation_prior else 0) + (32 if use_radar else 0)
        if self.is_high_res:
            # 0.2 m: dense completion at 1/8 (48x32x10) -> 1/4 (96x64x19) -> 1/2 (192x128x37) -> 1/1
            self.dec_bot = nn.Sequential(DenseResBlock3D(c3, c3), DenseResBlock3D(c3, c3))
            self.dec_mid4 = DenseResBlock3D(c3 + c3, c2)
            self.dec_mid2 = DenseResBlock3D(c2 + c2 + extra_mid, c1)
            self.head = nn.Sequential(
                nn.Conv3d(c1, c1, 3, padding=1, bias=False),
                nn.BatchNorm3d(c1),
                nn.ReLU(inplace=True),
                nn.ConvTranspose3d(c1, num_classes, kernel_size=2, stride=2),
            )
        else:
            # 0.4 m: dense completion at 1/4 (48x32x10) -> 1/2 (96x64x19) -> 1/1 (192x128x37)
            self.dec_bot = nn.Sequential(DenseResBlock3D(c3, c3), DenseResBlock3D(c3, c3))
            self.dec_mid = nn.Sequential(
                DenseResBlock3D(c3 + c2 + extra_mid, c2),
                DenseResBlock3D(c2, c2),
            )
            extra_full = 4 if use_articulation_prior else 0
            self.dec_full = DenseResBlock3D(c2 + c1 + extra_full, c1)
            self.head = nn.Conv3d(c1, num_classes, 1)

    def forward(
        self,
        lidar_list: list[torch.Tensor],
        radar_list: list[torch.Tensor] | None = None,
        articulation_prior: torch.Tensor | None = None,
    ) -> torch.Tensor:
        device = next(self.parameters()).device
        B = len(lidar_list)
        coords, feats = voxelize_point_batch(lidar_list, self.grid_shape, self.voxel_size, device, is_radar=False)
        x = spconv.SparseConvTensor(feats, coords, list(self.grid_shape), B)

        s1 = self.enc1(self.stem(x))
        s2 = self.enc2(self.down2(s1))
        s3 = self.enc3(self.down3(s2))

        d2 = s2.dense()  # (B, c2, nx/2, ny/2, nz/2)
        d3 = s3.dense()  # (B, c3, nx/4, ny/4, nz/4)

        if self.is_high_res:
            s4 = self.enc4(self.down4(s3))
            d4 = self.dec_bot(s4.dense())
            u4 = F.interpolate(d4, size=d3.shape[2:], mode="trilinear", align_corners=False)
            m4 = self.dec_mid4(torch.cat([u4, d3], dim=1))
            u2 = F.interpolate(m4, size=d2.shape[2:], mode="trilinear", align_corners=False)
            cat2 = [u2, d2]
            if self.use_radar and radar_list is not None:
                rc, rf = voxelize_point_batch(radar_list, self.grid_shape, self.voxel_size, device, is_radar=True)
                rs = self.radar_stem(spconv.SparseConvTensor(rf, rc, list(self.grid_shape), B)).dense()
                if rs.shape[2:] != d2.shape[2:]:
                    rs = F.interpolate(rs, size=d2.shape[2:], mode="trilinear", align_corners=False)
                cat2.append(rs)
            if self.use_articulation_prior and articulation_prior is not None:
                ap2 = F.interpolate(articulation_prior, size=d2.shape[2:], mode="trilinear", align_corners=False)
                cat2.append(ap2)
            m2 = self.dec_mid2(torch.cat(cat2, dim=1))
            return self.head(m2)

        # 0.4 m path: full dense skip at 1/1!
        d1 = s1.dense()  # (B, c1, 192, 128, 37)
        b3 = self.dec_bot(d3)
        u2 = F.interpolate(b3, size=d2.shape[2:], mode="trilinear", align_corners=False)
        cat2 = [u2, d2]
        if self.use_radar and radar_list is not None:
            rc, rf = voxelize_point_batch(radar_list, self.grid_shape, self.voxel_size, device, is_radar=True)
            rs = self.radar_stem(spconv.SparseConvTensor(rf, rc, list(self.grid_shape), B)).dense()
            if rs.shape[2:] != d2.shape[2:]:
                rs = F.interpolate(rs, size=d2.shape[2:], mode="trilinear", align_corners=False)
            cat2.append(rs)
        if self.use_articulation_prior and articulation_prior is not None:
            ap2 = F.interpolate(articulation_prior, size=d2.shape[2:], mode="trilinear", align_corners=False)
            cat2.append(ap2)
        m2 = self.dec_mid(torch.cat(cat2, dim=1))

        u1 = F.interpolate(m2, size=self.grid_shape, mode="trilinear", align_corners=False)
        cat1 = [u1, d1]
        if self.use_articulation_prior and articulation_prior is not None:
            cat1.append(articulation_prior)
        m1 = self.dec_full(torch.cat(cat1, dim=1))
        return self.head(m1)
