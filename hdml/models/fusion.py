from __future__ import annotations

import torch
import torch.nn as nn


class VisualPatchEncoder(nn.Module):
    """Encodes 2D visual/depth frames into spatial visual tokens.

    Input:  (B, C, H, W) or (B, T, C, H, W)
    Output: (B, d_model) or (B, T, d_model)
    """

    def __init__(
        self,
        in_channels: int = 1,
        image_size: int = 64,
        d_model: int = 128,
    ) -> None:
        super().__init__()
        self.in_channels = in_channels
        self.image_size = image_size
        self.d_model = d_model

        self.conv_net = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=4, stride=2, padding=1),  # (B, 32, H/2, W/2)
            nn.SiLU(),
            nn.Conv2d(32, 64, kernel_size=4, stride=2, padding=1),           # (B, 64, H/4, W/4)
            nn.SiLU(),
            nn.Conv2d(64, 128, kernel_size=4, stride=2, padding=1),          # (B, 128, H/8, W/8)
            nn.SiLU(),
            nn.AdaptiveAvgPool2d((2, 2)),                                    # (B, 128, 2, 2)
            nn.Flatten(),                                                    # (B, 512)
        )
        self.proj = nn.Linear(512, d_model)
        self.layer_norm = nn.LayerNorm(d_model)

    def forward(self, visual_frames: torch.Tensor) -> torch.Tensor:
        """Forward pass for visual frame encoder.

        Args:
            visual_frames: Tensor of shape (B, C, H, W) or (B, T, C, H, W)

        Returns:
            Encoded visual tokens of shape (B, d_model) or (B, T, d_model)
        """
        if visual_frames.ndim not in (4, 5):
            raise ValueError(
                f"Expected visual_frames to have 4 or 5 dims, got shape {visual_frames.shape}"
            )

        if visual_frames.ndim == 5:
            b, t, c, h, w = visual_frames.shape
            flat_frames = visual_frames.view(b * t, c, h, w)
            feats = self.conv_net(flat_frames)
            tokens = self.layer_norm(self.proj(feats))
            return tokens.view(b, t, self.d_model)

        feats = self.conv_net(visual_frames)
        tokens = self.layer_norm(self.proj(feats))
        return tokens


class SpatialVisualEncoder(nn.Module):
    """Translation-equivariant Conv2d + dual-channel heatmap + SpatialSoftmax encoder.

    Channels 0..1 form a 56x56 class-specific object heatmap (can be grounded
    via auxiliary spatial supervision), while channels 2..2+K-1 form free
    SpatialSoftmax keypoints with attended RGB colors. Accepts either raw RGB
    frames ``(B, [T,] 3, H, W)`` or cached ``extract_features`` vectors
    ``(B, T, feat_dim)`` with identical mathematical output.
    """

    def __init__(
        self,
        in_channels: int = 3,
        image_size: int = 112,
        d_model: int = 192,
        num_kp: int = 16,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.num_kp = num_kp
        self.feat_hw = max(8, image_size // 2)
        self.conv = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=5, stride=2, padding=2),
            nn.BatchNorm2d(32),
            nn.SiLU(),
            nn.Conv2d(32, 64, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(64),
            nn.SiLU(),
            nn.Conv2d(64, 64, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(64),
            nn.SiLU(),
            nn.Conv2d(64, 2 + num_kp, kernel_size=1),
        )
        pos_y, pos_x = torch.meshgrid(
            torch.linspace(0.0, 1.0, self.feat_hw),
            torch.linspace(0.0, 1.0, self.feat_hw),
            indexing="ij",
        )
        self.register_buffer("pos_x", pos_x.reshape(-1), persistent=False)
        self.register_buffer("pos_y", pos_y.reshape(-1), persistent=False)
        # 200 (2x10x10 heatmap) + 14 (class + bidirectional extreme peaks) + 5*num_kp
        self.feat_dim = 200 + 14 + num_kp * 5
        self.proj = nn.Sequential(
            nn.Linear(self.feat_dim, d_model * 2),
            nn.LayerNorm(d_model * 2),
            nn.SiLU(),
            nn.Linear(d_model * 2, d_model),
            nn.LayerNorm(d_model),
        )

    def forward_heatmap_logits(self, rgb_01: torch.Tensor) -> torch.Tensor:
        """Return raw ``(N, 2, Hf, Wf)`` object heatmap logits for auxiliary supervision."""
        return self.conv(rgb_01)[:, :2]

    def extract_features(self, flat: torch.Tensor) -> torch.Tensor:
        """Extract ``(N, feat_dim)`` spatial descriptors from ``(N, C, H, W)`` RGB."""
        if flat.dtype == torch.uint8:
            flat = flat.float() / 255.0
        elif flat.max() > 1.5:
            flat = flat / 255.0

        fmap = self.conv(flat)
        n, _, hf, wf = fmap.shape
        px = self.pos_x
        py = self.pos_y
        if not isinstance(px, torch.Tensor) or not isinstance(py, torch.Tensor):
            raise RuntimeError("SpatialVisualEncoder buffers not initialized")
        if px.numel() != hf * wf:
            gy, gx = torch.meshgrid(
                torch.linspace(0.0, 1.0, hf, device=flat.device, dtype=flat.dtype),
                torch.linspace(0.0, 1.0, wf, device=flat.device, dtype=flat.dtype),
                indexing="ij",
            )
            px, py = gx.reshape(-1), gy.reshape(-1)

        # 1. Grounded 2-channel object heatmap features
        hm = torch.sigmoid(fmap[:, :2])  # (N, 2, Hf, Wf)
        hm_coarse = nn.functional.adaptive_max_pool2d(hm, (10, 10)).flatten(1)  # (N, 200)
        hm_flat = hm.reshape(n, 2, hf * wf)
        max_per_cls = hm_flat.amax(dim=-1)  # (N, 2)
        w_cls = torch.softmax(hm_flat * 20.0, dim=-1)
        u_cls = (w_cls * px).sum(dim=-1)  # (N, 2)
        v_cls = (w_cls * py).sum(dim=-1)  # (N, 2)

        # Bidirectional extreme peaks along image u-axis for camera-agnostic clutter ordering
        hm_any = torch.clamp(hm.amax(dim=1).reshape(n, hf * wf) - 0.15, min=0.0)
        w_neg = torch.softmax(hm_any * torch.exp(-1.8 * px) * 18.0, dim=-1)
        w_pos = torch.softmax(hm_any * torch.exp(1.8 * (px - 1.0)) * 18.0, dim=-1)
        peak_feats = torch.cat(
            [
                max_per_cls,
                u_cls,
                v_cls,
                (w_neg * px).sum(dim=-1, keepdim=True),
                (w_neg * py).sum(dim=-1, keepdim=True),
                (w_neg * hm_flat[:, 0]).sum(dim=-1, keepdim=True),
                (w_neg * hm_flat[:, 1]).sum(dim=-1, keepdim=True),
                (w_pos * px).sum(dim=-1, keepdim=True),
                (w_pos * py).sum(dim=-1, keepdim=True),
                (w_pos * hm_flat[:, 0]).sum(dim=-1, keepdim=True),
                (w_pos * hm_flat[:, 1]).sum(dim=-1, keepdim=True),
            ],
            dim=-1,
        )  # (N, 14)

        # 2. General SpatialSoftmax keypoints + attended RGB (arm/gripper/bins)
        kp_logits = fmap[:, 2:].reshape(n, self.num_kp, hf * wf)
        attn = torch.softmax(kp_logits, dim=-1)
        exp_x = (attn * px).sum(dim=-1)
        exp_y = (attn * py).sum(dim=-1)
        c = flat.shape[1]
        rgb_ds = nn.functional.adaptive_avg_pool2d(flat, (hf, wf)).reshape(n, c, hf * wf)
        attended_rgb = torch.bmm(attn, rgb_ds.transpose(1, 2)).reshape(n, self.num_kp * c)

        return torch.cat([hm_coarse, peak_feats, exp_x, exp_y, attended_rgb], dim=-1)

    def forward(self, visual_frames: torch.Tensor) -> torch.Tensor:
        if visual_frames.ndim == 3:
            return self.proj(visual_frames)
        if visual_frames.ndim == 5:
            b, t, c, h, w = visual_frames.shape
            feats = self.extract_features(visual_frames.reshape(b * t, c, h, w))
            return self.proj(feats).view(b, t, self.d_model)
        if visual_frames.ndim == 4:
            return self.proj(self.extract_features(visual_frames))
        raise ValueError(f"Expected 3D, 4D, or 5D visual_frames, got {visual_frames.shape}")


class VisionFeatureAdapter(nn.Module):
    """Small trainable MLP adapter mapping frozen vision backbone features to ``d_model``."""

    def __init__(
        self,
        vision_feat_dim: int = 1920,
        d_model: int = 128,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.vision_feat_dim = vision_feat_dim
        self.d_model = d_model
        hidden_dim = max(d_model * 2, 256)
        self.net = nn.Sequential(
            nn.Linear(vision_feat_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, d_model),
            nn.LayerNorm(d_model),
        )

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        """Project ``(B, D)`` or ``(B, T, D)`` visual features to ``d_model``."""
        return self.net(features)


def extract_dinov2_spatial_features(
    backbone: nn.Module,
    pixel_values: torch.Tensor,
) -> torch.Tensor:
    """Extract DINOv2 CLS (384-d) + 16x16 RGB spatial grid (768-d) = 1152-d."""
    with torch.inference_mode():
        out = backbone(pixel_values=pixel_values)
        cls_tok = out.last_hidden_state[:, 0, :]  # (N, 384)
    # Recover [0, 1] RGB from ImageNet-normalized pixel_values for sharp 16x16 localization
    mean = pixel_values.new_tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
    std = pixel_values.new_tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
    rgb_01 = torch.clamp(pixel_values * std + mean, 0.0, 1.0)
    rgb_grid = nn.functional.adaptive_avg_pool2d(rgb_01, (16, 16)).flatten(1)  # (N, 768)
    return torch.cat([cls_tok, rgb_grid], dim=-1)


class DINOv2VisionEncoder(nn.Module):
    """Frozen DINOv2 vision backbone paired with a trainable ``VisionFeatureAdapter``."""

    def __init__(
        self,
        d_model: int = 128,
        model_name: str = "facebook/dinov2-small",
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        from transformers import AutoModel

        self.backbone = AutoModel.from_pretrained(model_name)
        self.backbone.eval()
        for p in self.backbone.parameters():
            p.requires_grad_(False)
        hidden_size = int(self.backbone.config.hidden_size)
        self.vision_feat_dim = hidden_size + 768  # DINOv2 CLS + 16x16x3 RGB spatial grid
        self.adapter = VisionFeatureAdapter(
            vision_feat_dim=self.vision_feat_dim,
            d_model=d_model,
            dropout=dropout,
        )
        self.register_buffer(
            "_mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1), persistent=False
        )
        self.register_buffer(
            "_std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1), persistent=False
        )

    def forward(self, visual_frames: torch.Tensor) -> torch.Tensor:
        """Encode raw RGB frames ``(B, [T,] 3, H, W)`` or precomputed ``(B, T, D)``."""
        if visual_frames.ndim == 3:
            return self.adapter(visual_frames)
        if visual_frames.ndim == 5:
            b, t, c, h, w = visual_frames.shape
            flat = visual_frames.view(b * t, c, h, w)
        elif visual_frames.ndim == 4:
            b, c, h, w = visual_frames.shape
            t = 0
            flat = visual_frames
        else:
            raise ValueError(f"Expected 3D, 4D, or 5D visual input, got {visual_frames.shape}")

        if flat.dtype == torch.uint8:
            flat = flat.float() / 255.0
        elif flat.max() > 1.5:
            flat = flat / 255.0
        if flat.shape[-2:] != (224, 224):
            flat = nn.functional.interpolate(flat, size=(224, 224), mode="bilinear", align_corners=False)
        mean = self._mean
        std = self._std
        if not isinstance(mean, torch.Tensor) or not isinstance(std, torch.Tensor):
            raise RuntimeError("DINOv2 normalization buffers are not initialized")
        pixel_values = (flat - mean) / std
        feats = extract_dinov2_spatial_features(self.backbone, pixel_values)
        tokens = self.adapter(feats)
        if visual_frames.ndim == 5:
            return tokens.view(b, t, -1)
        return tokens


class CrossModalFusion(nn.Module):
    """Khối 1: Tầng Dung hợp Nhận thức Thể thức Giao thoa (Cross-Modal Fusion Layer).

    Merges proprioceptive kinematics, Return-to-Go (RTG), previous action tokens,
    temporal timestep embeddings, and optional visual representations into a unified
    latent sequence representation U_t for the Mamba Cognitive Backbone.

    Shape Contract:
        Input:
            states:    (Batch, Seq_Len, prop_dim)
            rtgs:      (Batch, Seq_Len, 1)
            actions:   (Batch, Seq_Len, action_dim) | None
            timesteps: (Batch, Seq_Len) | None
            visual:    (Batch, Seq_Len, C, H, W) | None
        Output:
            u_t:       (Batch, Seq_Len, d_model)
    """

    def __init__(
        self,
        prop_dim: int = 27,
        action_dim: int = 8,
        d_model: int = 128,
        max_timesteps: int = 4096,
        use_visual: bool = False,
        visual_channels: int = 1,
        visual_image_size: int = 64,
        visual_encoder_type: str = "patch",
        vision_feat_dim: int = 1920,
        dinov2_model_name: str = "facebook/dinov2-small",
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.prop_dim = prop_dim
        self.action_dim = action_dim
        self.d_model = d_model
        self.use_visual = use_visual
        self.visual_encoder_type = visual_encoder_type

        # 1. Proprioceptive State Kinematics Encoder: MLP
        self.prop_encoder = nn.Sequential(
            nn.Linear(prop_dim, d_model),
            nn.LayerNorm(d_model),
            nn.SiLU(),
            nn.Linear(d_model, d_model),
            nn.LayerNorm(d_model),
        )

        # 2. Return-to-Go (RTG) Target Reward Encoder
        self.rtg_encoder = nn.Sequential(
            nn.Linear(1, d_model),
            nn.LayerNorm(d_model),
            nn.SiLU(),
        )

        # 3. Action Embedding Encoder
        self.action_encoder = nn.Sequential(
            nn.Linear(action_dim, d_model),
            nn.LayerNorm(d_model),
            nn.SiLU(),
        )

        # 4. Temporal Timestep Positional Embedding
        self.timestep_embed = nn.Embedding(max_timesteps, d_model)

        # 5. Optional Visual Encoder
        self.visual_encoder: nn.Module | None
        if self.use_visual:
            if visual_encoder_type == "features":
                self.visual_encoder = VisionFeatureAdapter(
                    vision_feat_dim=vision_feat_dim,
                    d_model=d_model,
                    dropout=dropout,
                )
            elif visual_encoder_type == "dinov2":
                self.visual_encoder = DINOv2VisionEncoder(
                    d_model=d_model,
                    model_name=dinov2_model_name,
                    dropout=dropout,
                )
            elif visual_encoder_type == "spatial":
                self.visual_encoder = SpatialVisualEncoder(
                    in_channels=visual_channels,
                    image_size=visual_image_size,
                    d_model=d_model,
                )
            else:
                self.visual_encoder = VisualPatchEncoder(
                    in_channels=visual_channels,
                    image_size=visual_image_size,
                    d_model=d_model,
                )
            fusion_in_dim = d_model * 4
        else:
            self.visual_encoder = None
            fusion_in_dim = d_model * 3

        # Cross-modal projection & normalization
        self.fusion_proj = nn.Sequential(
            nn.Linear(fusion_in_dim, d_model),
            nn.LayerNorm(d_model),
            nn.SiLU(),
            nn.Dropout(dropout),
        )

    def forward(
        self,
        states: torch.Tensor,
        rtgs: torch.Tensor,
        actions: torch.Tensor | None = None,
        timesteps: torch.Tensor | None = None,
        visual_frames: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Embed and fuse multimodal inputs into a sequence of tokens.

        Args:
            states: Proprioceptive joint states, shape (B, T, prop_dim).
            rtgs: Target Return-to-Go, shape (B, T, 1) or (B, T).
            actions: Action tokens, shape (B, T, action_dim). If None, initialized to zeros.
            timesteps: Integer timestep indices, shape (B, T). If None, uses default 0..T-1.
            visual_frames: Visual image frames, shape (B, T, C, H, W) or None.

        Returns:
            Fused sequence tensor U_t, shape (B, T, d_model).
        """
        # Shape assertions are skipped while tracing: torch.onnx turns shape
        # comparisons into tensor ops, which only produce spurious TracerWarnings.
        if not torch.onnx.is_in_onnx_export():
            if states.ndim != 3:
                raise ValueError(f"Expected states (B, T, prop_dim), got {states.shape}")
            if states.shape[-1] != self.prop_dim:
                raise ValueError(f"Expected state dim {self.prop_dim}, got {states.shape[-1]}")

        batch_size, seq_len, _ = states.shape
        device = states.device

        # Reshape RTG if needed
        if rtgs.ndim == 2:
            rtgs = rtgs.unsqueeze(-1)
        if not torch.onnx.is_in_onnx_export() and rtgs.shape != (batch_size, seq_len, 1):
            raise ValueError(f"Expected rtgs shape {(batch_size, seq_len, 1)}, got {rtgs.shape}")

        # Handle actions
        if actions is None:
            actions = torch.zeros(batch_size, seq_len, self.action_dim, device=device, dtype=states.dtype)
        if not torch.onnx.is_in_onnx_export() and actions.shape != (batch_size, seq_len, self.action_dim):
            raise ValueError(
                f"Expected actions shape {(batch_size, seq_len, self.action_dim)}, got {actions.shape}"
            )

        # Handle timesteps
        if timesteps is None:
            timesteps = torch.arange(seq_len, device=device).unsqueeze(0).expand(batch_size, seq_len)
        if not torch.onnx.is_in_onnx_export() and timesteps.shape != (batch_size, seq_len):
            raise ValueError(f"Expected timesteps shape {(batch_size, seq_len)}, got {timesteps.shape}")

        # Encode individual modalities
        z_prop = self.prop_encoder(states)                 # (B, T, d_model)
        z_rtg = self.rtg_encoder(rtgs)                     # (B, T, d_model)
        z_act = self.action_encoder(actions)               # (B, T, d_model)
        z_time = self.timestep_embed(timesteps.clamp(0, self.timestep_embed.num_embeddings - 1)) # (B, T, d_model)

        # Add positional temporal information to state & rtg
        z_prop = z_prop + z_time
        z_rtg = z_rtg + z_time
        z_act = z_act + z_time

        modalities = [z_prop, z_rtg, z_act]

        if self.use_visual:
            if self.visual_encoder is None:
                raise RuntimeError("Visual encoder not initialized.")
            if visual_frames is None:
                z_vis = torch.zeros(batch_size, seq_len, self.d_model, device=device, dtype=states.dtype)
            else:
                z_vis = self.visual_encoder(visual_frames)
            z_vis = z_vis + z_time
            modalities.append(z_vis)

        # Concatenate along channel dimension and project
        fused_raw = torch.cat(modalities, dim=-1)           # (B, T, fusion_in_dim)
        u_t = self.fusion_proj(fused_raw)                   # (B, T, d_model)

        if not torch.onnx.is_in_onnx_export() and u_t.shape != (batch_size, seq_len, self.d_model):
            raise ValueError(
                f"Expected fused output shape {(batch_size, seq_len, self.d_model)}, got {u_t.shape}"
            )
        return u_t
