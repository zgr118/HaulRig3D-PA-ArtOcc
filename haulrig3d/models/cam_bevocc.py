"""Camera-Only 3D Occupancy Baselines: Cam-BEVOcc (B1) and Cam-TempOcc (B2).

Uses a shared ResNet-34 + 2D FPN image encoder over the 8 heterogeneous cab cameras,
followed by exact geometry-aware 3D-to-2D bilinear back-projection using saved P_img_ego,
optional 4-frame ego-motion-aligned 3D temporal fusion (B2), and a 3D completion decoder.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as tvm

from haulrig3d.models.lidar_spocc import DenseResBlock3D
from haulrig3d.taxonomy import GRID_04_SHAPE, GRID_04_VOXEL_M, GRID_MIN_M, IMG_H, IMG_W, NUM_CLASSES


class ResNet34FPN(nn.Module):
    """Lightweight ResNet-34 + 2D FPN producing stride-8 feature maps (B*8, out_ch, H/8, W/8)."""

    def __init__(self, out_ch: int = 64, pretrained: bool = True) -> None:
        super().__init__()
        weights = None
        if pretrained:
            try:
                weights = tvm.ResNet34_Weights.DEFAULT
                net = tvm.resnet34(weights=weights)
            except Exception:
                net = tvm.resnet34(weights=None)
        else:
            net = tvm.resnet34(weights=None)

        self.stem = nn.Sequential(net.conv1, net.bn1, net.relu, net.maxpool)
        self.layer1 = net.layer1  # stride 4, 64
        self.layer2 = net.layer2  # stride 8, 128
        self.layer3 = net.layer3  # stride 16, 256
        self.layer4 = net.layer4  # stride 32, 512

        self.lat2 = nn.Conv2d(128, out_ch, 1)
        self.lat3 = nn.Conv2d(256, out_ch, 1)
        self.lat4 = nn.Conv2d(512, out_ch, 1)
        self.smooth = nn.Sequential(
            nn.Conv2d(out_ch, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )
        # Per-pixel learned confidence weight for multi-view fusion
        self.conf_head = nn.Conv2d(out_ch, 1, 1)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        # x: (N, 3, H, W)
        x = self.stem(x)
        c1 = self.layer1(x)
        c2 = self.layer2(c1)
        c3 = self.layer3(c2)
        c4 = self.layer4(c3)

        p4 = self.lat4(c4)
        p3 = self.lat3(c3) + F.interpolate(p4, size=c3.shape[2:], mode="bilinear", align_corners=False)
        p2 = self.lat2(c2) + F.interpolate(p3, size=c2.shape[2:], mode="bilinear", align_corners=False)
        feat = self.smooth(p2)
        conf = torch.sigmoid(self.conf_head(feat))
        return feat, conf


class MultiViewVoxelLifter(nn.Module):
    """Exact 3D-to-2D back-projection from 8 heterogeneous cameras to a 3D voxel volume."""

    def __init__(
        self,
        vol_shape: tuple[int, int, int] = (96, 64, 19),
        grid_min: tuple[float, float, float] = tuple(GRID_MIN_M.tolist()),
        grid_max: tuple[float, float, float] = (51.2, 25.6, 9.9),
    ) -> None:
        super().__init__()
        self.vol_shape = vol_shape
        nx, ny, nz = vol_shape
        xs = torch.linspace(grid_min[0] + (grid_max[0] - grid_min[0]) / (2 * nx),
                            grid_max[0] - (grid_max[0] - grid_min[0]) / (2 * nx), nx)
        ys = torch.linspace(grid_min[1] + (grid_max[1] - grid_min[1]) / (2 * ny),
                            grid_max[1] - (grid_max[1] - grid_min[1]) / (2 * ny), ny)
        zs = torch.linspace(grid_min[2] + (grid_max[2] - grid_min[2]) / (2 * nz),
                            grid_max[2] - (grid_max[2] - grid_min[2]) / (2 * nz), nz)
        gx, gy, gz = torch.meshgrid(xs, ys, zs, indexing="ij")
        ones = torch.ones_like(gx)
        # (N_v, 4) homogeneous ego coordinates
        pts_h = torch.stack([gx, gy, gz, ones], dim=-1).reshape(-1, 4)
        self.register_buffer("pts_h", pts_h, persistent=False)

    def forward(
        self,
        cam_feats: torch.Tensor,  # (B, V, C, Hf, Wf)
        cam_confs: torch.Tensor,  # (B, V, 1, Hf, Wf)
        P_img_ego: torch.Tensor,  # (B, V, 3, 4)
    ) -> torch.Tensor:
        B, V, C, Hf, Wf = cam_feats.shape
        nx, ny, nz = self.vol_shape
        N_v = nx * ny * nz

        # Project all N_v voxel centers into all V cameras: (B, V, N_v, 3)
        pts_h = self.pts_h.to(dtype=P_img_ego.dtype)  # (N_v, 4)
        proj = torch.einsum("bvij,nj->bvni", P_img_ego, pts_h)  # (B, V, N_v, 3)
        depth = proj[..., 2]
        valid_z = depth > 0.5
        u = proj[..., 0] / depth.clamp_min(0.5)
        v = proj[..., 1] / depth.clamp_min(0.5)

        # Normalize to [-1, 1] for grid_sample (aligned with pixel corners [0, IMG_W])
        u_norm = 2.0 * (u / float(IMG_W)) - 1.0
        v_norm = 2.0 * (v / float(IMG_H)) - 1.0
        valid = valid_z & (u_norm >= -1.0) & (u_norm <= 1.0) & (v_norm >= -1.0) & (v_norm <= 1.0)

        # Sample features & confidences in one batched grid_sample call
        # Reshape (B*V, C+1, Hf, Wf) and grid (B*V, nx*ny, nz, 2)
        feat_cat = torch.cat([cam_feats, cam_confs], dim=2).reshape(B * V, C + 1, Hf, Wf)
        grid = torch.stack([u_norm, v_norm], dim=-1).reshape(B * V, nx * ny, nz, 2)
        sampled = F.grid_sample(
            feat_cat, grid.to(feat_cat.dtype), mode="bilinear", padding_mode="zeros", align_corners=False
        )  # (B*V, C+1, nx*ny, nz)
        sampled = sampled.reshape(B, V, C + 1, nx, ny, nz)

        f_s = sampled[:, :, :C]            # (B, V, C, nx, ny, nz)
        w_s = sampled[:, :, C:C + 1]       # (B, V, 1, nx, ny, nz)
        v_m = valid.reshape(B, V, 1, nx, ny, nz).to(f_s.dtype)

        weights = (w_s + 0.05) * v_m       # small baseline so valid views always contribute
        num = (f_s * weights).sum(dim=1)
        den = weights.sum(dim=1).clamp_min(1e-4)
        out = num / den
        # Zero out voxels viewed by zero cameras
        any_valid = (v_m.sum(dim=1) > 0).to(out.dtype)
        return out * any_valid


def warp_volume_3d(
    prev_vol: torch.Tensor,     # (B, C, nx, ny, nz)
    T_curr_prev: torch.Tensor,  # (B, 4, 4) transforms prev ego -> curr ego
    grid_min: tuple[float, float, float] = tuple(GRID_MIN_M.tolist()),
    grid_max: tuple[float, float, float] = (51.2, 25.6, 9.9),
) -> torch.Tensor:
    """Warp a previous 3D feature volume into the current tractor coordinate frame."""
    B, C, nx, ny, nz = prev_vol.shape
    device = prev_vol.device
    xs = torch.linspace(grid_min[0] + (grid_max[0] - grid_min[0]) / (2 * nx),
                        grid_max[0] - (grid_max[0] - grid_min[0]) / (2 * nx), nx, device=device)
    ys = torch.linspace(grid_min[1] + (grid_max[1] - grid_min[1]) / (2 * ny),
                        grid_max[1] - (grid_max[1] - grid_min[1]) / (2 * ny), ny, device=device)
    zs = torch.linspace(grid_min[2] + (grid_max[2] - grid_min[2]) / (2 * nz),
                        grid_max[2] - (grid_max[2] - grid_min[2]) / (2 * nz), nz, device=device)
    gx, gy, gz = torch.meshgrid(xs, ys, zs, indexing="ij")
    ones = torch.ones_like(gx)
    pts_curr = torch.stack([gx, gy, gz, ones], dim=-1).reshape(-1, 4)  # (N_v, 4)

    # Inverse transform: curr ego -> prev ego
    T_prev_curr = torch.linalg.inv(T_curr_prev.float())  # (B, 4, 4)
    pts_prev = torch.einsum("bij,nj->bni", T_prev_curr[:, :3, :], pts_curr)  # (B, N_v, 3)

    # Normalize to [-1, 1] for grid_sample on (D=nx, H=ny, W=nz): grid order is (z, y, x)!
    xn = 2.0 * (pts_prev[..., 0] - grid_min[0]) / (grid_max[0] - grid_min[0]) - 1.0
    yn = 2.0 * (pts_prev[..., 1] - grid_min[1]) / (grid_max[1] - grid_min[1]) - 1.0
    zn = 2.0 * (pts_prev[..., 2] - grid_min[2]) / (grid_max[2] - grid_min[2]) - 1.0
    grid = torch.stack([zn, yn, xn], dim=-1).reshape(B, nx, ny, nz, 3)

    return F.grid_sample(
        prev_vol, grid.to(prev_vol.dtype), mode="bilinear", padding_mode="zeros", align_corners=False
    )


class CamBEVOcc(nn.Module):
    """B1 (num_history=0) and B2 (num_history=3) Camera-Only 3D Occupancy Baseline."""

    def __init__(
        self,
        grid_shape: tuple[int, int, int] = GRID_04_SHAPE,
        num_classes: int = NUM_CLASSES,
        feat_ch: int = 64,
        num_history: int = 0,
        use_articulation_prior: bool = False,
        pretrained: bool = True,
    ) -> None:
        super().__init__()
        self.grid_shape = grid_shape
        self.num_history = num_history
        self.use_articulation_prior = use_articulation_prior
        self.half_shape = (grid_shape[0] // 2, grid_shape[1] // 2, (grid_shape[2] + 1) // 2)  # (96, 64, 19)

        self.img_enc = ResNet34FPN(out_ch=feat_ch, pretrained=pretrained)
        self.lifter = MultiViewVoxelLifter(vol_shape=self.half_shape)

        in_3d = feat_ch * (1 + num_history) + (4 if use_articulation_prior else 0)
        self.fuse_in = DenseResBlock3D(in_3d, feat_ch)

        # 3D U-Net Encoder-Decoder at 1/2 -> 1/4 -> 1/2 -> 1/1
        self.down = nn.Sequential(
            nn.Conv3d(feat_ch, feat_ch * 2, 3, stride=2, padding=1, bias=False),
            nn.BatchNorm3d(feat_ch * 2),
            nn.ReLU(inplace=True),
            DenseResBlock3D(feat_ch * 2, feat_ch * 2),
        )
        self.dec_mid = DenseResBlock3D(feat_ch * 2 + feat_ch, feat_ch)
        self.dec_full = nn.Sequential(
            nn.Conv3d(feat_ch, 32, 3, padding=1, bias=False),
            nn.BatchNorm3d(32),
            nn.ReLU(inplace=True),
            nn.Conv3d(32, num_classes, 1),
        )

    def _lift_frame(self, rgb: torch.Tensor, P_img_ego: torch.Tensor) -> torch.Tensor:
        B, V, C, H, W = rgb.shape
        f2d, c2d = self.img_enc(rgb.reshape(B * V, C, H, W))
        _, Cf, Hf, Wf = f2d.shape
        return self.lifter(f2d.reshape(B, V, Cf, Hf, Wf), c2d.reshape(B, V, 1, Hf, Wf), P_img_ego)

    def forward(
        self,
        rgb: torch.Tensor,
        P_img_ego: torch.Tensor,
        hist_rgb: torch.Tensor | None = None,
        hist_P_img_ego: torch.Tensor | None = None,
        hist_T_curr_prev: torch.Tensor | None = None,
        articulation_prior: torch.Tensor | None = None,
    ) -> torch.Tensor:
        vol_curr = self._lift_frame(rgb, P_img_ego)
        vols = [vol_curr]

        if self.num_history > 0 and hist_rgb is not None:
            for h in range(self.num_history):
                # Keep gradients on most recent history (h=0); detach older history (BEVDet4D memory trick)
                if h == 0:
                    vh = self._lift_frame(hist_rgb[:, h], hist_P_img_ego[:, h])
                else:
                    with torch.no_grad():
                        vh = self._lift_frame(hist_rgb[:, h], hist_P_img_ego[:, h])
                vw = warp_volume_3d(vh, hist_T_curr_prev[:, h])
                vols.append(vw)

        if self.use_articulation_prior and articulation_prior is not None:
            ap = F.interpolate(articulation_prior, size=self.half_shape, mode="trilinear", align_corners=False)
            vols.append(ap)

        x = self.fuse_in(torch.cat(vols, dim=1))
        bot = self.down(x)
        up = F.interpolate(bot, size=self.half_shape, mode="trilinear", align_corners=False)
        mid = self.dec_mid(torch.cat([up, x], dim=1))
        full = F.interpolate(mid, size=self.grid_shape, mode="trilinear", align_corners=False)
        return self.dec_full(full)
