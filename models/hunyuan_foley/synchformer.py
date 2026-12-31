# Ported from Synchformer's visual feature extractor as Tencent HunyuanVideo-Foley ships it
# (hunyuanvideo_foley/models/synchformer/: synchformer.py, motionformer.py, video_model_builder.py,
# vit_helper.py). Synchformer: Copyright (c) 2024 Vladimir Iashin, MIT (LICENSE-synchformer in this
# directory). Motionformer (the video transformer): Copyright (c) Facebook, Inc. and its affiliates. All
# Rights Reserved. Copyright 2020 Ross Wightman. Apache-2.0 (LICENSE-motionformer in this directory).
# Changed by ComfyUI-BCVideoNodes: only the visual extractor is built (the audio branch, the sync
# transformer and the classifier heads are not), rewritten without einops, timm and omegaconf, the
# divided attention through torch's scaled_dot_product_attention, the training-only masks dropped.
"""Synchformer's visual extractor (a MotionFormer ViT with divided space-time attention and a spatial
aggregation layer): each 16-frame segment of 224 x 224 frames becomes 8 feature tokens, one per frame
pair. HunyuanVideo-Foley reads the 25 fps clip in segments of 16 frames every 8 frames. Torch only."""
import torch
import torch.nn.functional as F

EMBED_DIM = 768
HEADS = 12
DEPTH = 12
PATCH = 16
IMAGE_SIZE = 224
SEGMENT_FRAMES = 16
SEGMENT_STEP = 8
TUBELET = 2  # frames per temporal patch
TOKENS_PER_FRAME = (IMAGE_SIZE // PATCH) ** 2  # 196
TIME_TOKENS = SEGMENT_FRAMES // TUBELET  # 8


def segment_count(frames):
    """The 16-frame segments, 8 frames apart, the extractor reads from `frames` 25 fps frames."""
    if frames < SEGMENT_FRAMES:
        raise ValueError(f"Synchformer reads segments of {SEGMENT_FRAMES} frames at 25 fps; got {frames} frames "
                         f"(the clip must last at least {SEGMENT_FRAMES / 25:.2f} s).")
    return (frames - SEGMENT_FRAMES) // SEGMENT_STEP + 1


def segments(frames):
    """The segments of `frames` [T, 3, 224, 224]: a view [S, 16, 3, 224, 224]."""
    count = segment_count(frames.shape[0])
    return frames.unfold(0, SEGMENT_FRAMES, SEGMENT_STEP)[:count].permute(0, 4, 1, 2, 3)


class DividedAttention(torch.nn.Module):
    """Attention over time (each patch with itself across the frames) or space (each frame's patches):
    the CLS token attends to every token; every other token attends to the CLS token and to its own
    time or space group."""

    def __init__(self, dim=EMBED_DIM, heads=HEADS):
        super().__init__()
        self.heads = heads
        self.scale = (dim // heads) ** -0.5
        self.qkv = torch.nn.Linear(dim, dim * 3, bias=True)
        self.proj = torch.nn.Linear(dim, dim)

    def forward(self, x, over_time):
        batch, tokens, dim = x.shape
        heads, head_dim = self.heads, dim // self.heads
        # "b n (h d) -> (b h) n d"
        q, k, v = (t.reshape(batch, tokens, heads, head_dim).transpose(1, 2).reshape(batch * heads, tokens, head_dim)
                   for t in self.qkv(x).chunk(3, dim=-1))
        q = q * self.scale
        cls_out = F.scaled_dot_product_attention(q[:, :1], k, v, scale=1.0)
        frames = TIME_TOKENS

        def group(t):
            t = t[:, 1:].reshape(batch * heads, frames, TOKENS_PER_FRAME, head_dim)
            if over_time:  # "b (f n) d -> (b n) f d"
                return t.transpose(1, 2).reshape(-1, frames, head_dim)
            return t.reshape(-1, TOKENS_PER_FRAME, head_dim)  # "b (f n) d -> (b f) n d"

        q_, k_, v_ = group(q), group(k), group(v)
        repeats = q_.shape[0] // (batch * heads)
        k_ = torch.cat((k[:, :1].repeat_interleave(repeats, dim=0), k_), dim=1)
        v_ = torch.cat((v[:, :1].repeat_interleave(repeats, dim=0), v_), dim=1)
        out = F.scaled_dot_product_attention(q_, k_, v_, scale=1.0)
        if over_time:  # "(b n) f d -> b (f n) d"
            out = out.reshape(batch * heads, TOKENS_PER_FRAME, frames, head_dim).transpose(1, 2)
        out = out.reshape(batch * heads, frames * TOKENS_PER_FRAME, head_dim)
        out = torch.cat((cls_out, out), dim=1)
        # "(b h) n d -> b n (h d)"
        out = out.reshape(batch, heads, tokens, head_dim).transpose(1, 2).reshape(batch, tokens, dim)
        return self.proj(out)


class Mlp(torch.nn.Module):
    def __init__(self, dim=EMBED_DIM, hidden=4 * EMBED_DIM):
        super().__init__()
        self.fc1 = torch.nn.Linear(dim, hidden)
        self.fc2 = torch.nn.Linear(hidden, dim)

    def forward(self, x):
        return self.fc2(F.gelu(self.fc1(x)))


class DividedSpaceTimeBlock(torch.nn.Module):
    """Time attention, then space attention, then the MLP, each pre-normed and residual."""

    def __init__(self):
        super().__init__()
        self.norm1 = torch.nn.LayerNorm(EMBED_DIM, eps=1e-6)
        self.attn = DividedAttention()
        self.timeattn = DividedAttention()
        self.norm2 = torch.nn.LayerNorm(EMBED_DIM, eps=1e-6)
        self.mlp = Mlp()
        self.norm3 = torch.nn.LayerNorm(EMBED_DIM, eps=1e-6)

    def forward(self, x):
        x = x + self.timeattn(self.norm3(x), over_time=True)
        x = x + self.attn(self.norm1(x), over_time=False)
        return x + self.mlp(self.norm2(x))


class PatchEmbed3D(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.proj = torch.nn.Conv3d(3, EMBED_DIM, kernel_size=(TUBELET, PATCH, PATCH), stride=(TUBELET, PATCH, PATCH))

    def forward(self, x):
        return self.proj(x).flatten(2).transpose(1, 2)


class SpatialAggregation(torch.nn.Module):
    """A pre-norm transformer encoder layer over each frame's patches with a CLS token prepended; the
    CLS output is the frame's token (the reference's SpatialTransformerEncoderLayer)."""

    def __init__(self):
        super().__init__()
        self.cls_token = torch.nn.Parameter(torch.zeros(1, 1, EMBED_DIM))
        self.layer = torch.nn.TransformerEncoderLayer(
            d_model=EMBED_DIM, nhead=HEADS, dim_feedforward=4 * EMBED_DIM, dropout=0.0, activation=torch.nn.GELU(),
            layer_norm_eps=1e-6, batch_first=True, norm_first=True)

    def forward(self, x):
        x = torch.cat((self.cls_token.to(x).expand(x.shape[0], -1, -1), x), dim=1)
        return self.layer(x)[:, 0]


class SynchformerVisual(torch.nn.Module):
    """forward(segments [S, 16, 3, 224, 224]) -> features [S, 8, 768]."""

    def __init__(self):
        super().__init__()
        self.patch_embed_3d = PatchEmbed3D()
        self.cls_token = torch.nn.Parameter(torch.zeros(1, 1, EMBED_DIM))
        self.pos_embed = torch.nn.Parameter(torch.zeros(1, TOKENS_PER_FRAME + 1, EMBED_DIM))
        self.temp_embed = torch.nn.Parameter(torch.zeros(1, TIME_TOKENS, EMBED_DIM))
        self.blocks = torch.nn.ModuleList(DividedSpaceTimeBlock() for _ in range(DEPTH))
        self.norm = torch.nn.LayerNorm(EMBED_DIM, eps=1e-6)
        self.spatial_attn_agg = SpatialAggregation()

    def forward(self, segments):
        count = segments.shape[0]
        x = self.patch_embed_3d(segments.permute(0, 2, 1, 3, 4))  # [S, C, T, H, W] -> [S, 8 * 196, D]
        # the "separate" position embedding: the spatial one tiled over the frames plus the temporal one
        spatial = self.pos_embed[:, 1:].repeat(1, TIME_TOKENS, 1)
        temporal = self.temp_embed.repeat_interleave(TOKENS_PER_FRAME, dim=1)
        position = torch.cat((self.pos_embed[:, :1], spatial + temporal), dim=1).to(x)
        x = torch.cat((self.cls_token.to(x).expand(count, -1, -1), x), dim=1) + position
        for block in self.blocks:
            x = block(x)
        x = self.norm(x[:, 1:])
        # [S, 8 * 196, D] -> [S * 8, 196, D]: each frame pair's patches, aggregated into one token
        x = x.reshape(count * TIME_TOKENS, TOKENS_PER_FRAME, EMBED_DIM)
        return self.spatial_attn_agg(x).reshape(count, TIME_TOKENS, EMBED_DIM)


# the full Synchformer state dict holds the visual extractor under this prefix; its 2-D patch embedding
# is not used by the forward (the 3-D one is)
PREFIX = "vfeat_extractor."
UNUSED_KEYS = ("patch_embed.",)
# the reference's SpatialTransformerEncoderLayer is the encoder layer itself; ours wraps it
RENAMES = (("spatial_attn_agg.cls_token", "spatial_attn_agg.cls_token"), ("spatial_attn_agg.", "spatial_attn_agg.layer."))


def visual_state_dict(state_dict):
    """The visual extractor's weights out of a Synchformer state dict, in this module's names."""
    out = {}
    for key, value in state_dict.items():
        if not key.startswith(PREFIX):
            continue
        key = key[len(PREFIX):]
        if key.startswith(UNUSED_KEYS):
            continue
        for old, new in RENAMES:
            if key.startswith(old):
                key = new + key[len(old):]
                break
        out[key] = value
    if not out:
        raise ValueError(f"this file holds no Synchformer visual extractor ({PREFIX}* keys); pick "
                         f"synchformer_visual_fp16_fp32.safetensors or another safetensors conversion of synchformer_state_dict.pth.")
    return out
