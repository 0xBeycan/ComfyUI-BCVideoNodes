# Derived from index-tts/index-tts (d9e41aa): indextts/gpt/conformer_encoder.py (ConformerEncoder and its layers) with
# indextts/gpt/conformer/{attention,embedding,subsampling}.py, from WeNet (Apache-2.0); indextts/gpt/perceiver.py
# (PerceiverResampler), from lucidrains/naturalspeech2-pytorch (MIT); indextts/gpt/model_v2.py (UnifiedVoice
# .get_emo_conditioning, .get_emovec, .merge_emovec), indextts/infer_v2_5.py (IndexTTS2.get_emb, normalize_emo_vec,
# the emotion vector of infer_generator with use_random, find_most_similar_cosine) and webui.py (gen_single's emotion
# vector), bilibili Model Use License Agreement (models/indextts2/LICENSE).
# Modified: ported onto this pack's layers.
"""IndexTTS-2.5's speaker features and emotion vector, the GPT's conditioning beside CAMPPlus' style.

- Semantic features: w2v-BERT 2.0 (facebook/w2v-bert-2.0, transformers' own Wav2Vec2BertModel and
  SeamlessM4TFeatureExtractor) at the output of its 17th layer, normalised by IndexTTS's statistics
  (wav2vec2bert_stats.pt: (x - mean) / sqrt(var)). Only the first 17 of its 24 layers are built: the later ones do
  not touch that output. Of a 16 kHz clip; float32, as upstream runs it.
- The emotion vector: those features through a Conformer and a one-latent Perceiver, then two linear layers (the
  GPT checkpoint's emo_conditioning_encoder, emo_perceiver_encoder, emovec_layer, emo_layer). Line conditioning mixes
  the speaker's vector toward the emotion reference's by emotion_alpha (`EmotionEncoder.mixed`). Upstream passes the
  feature count of the last axis (1024) as the clip length, so its padding mask is all valid for any clip up to 20 s
  (it cuts references to 15 s): every frame is valid here.
- Emotion vectors (`rows`, `mix`): eight weights over IndexTTS's emotion matrices (feat2.pt), each emotion's row
  picked by the speaker matrix (feat1.pt) row nearest the speaker's style, or at random; webui.py's sliders reach
  them through `weighed`."""
import math

import torch
import torch.nn.functional as F

# infer_v2_5.py reads w2v-BERT's hidden_states[17], the output of its 17th layer
LAYER = 17
SEMANTIC_RATE = 16000


class SemanticEncoder(torch.nn.Module):
    """(input_features, attention_mask) from SeamlessM4TFeatureExtractor -> [batch, frames, hidden] normalised
    layer-17 features; `config` is w2v-bert-2.0's config.json."""
    mean: torch.Tensor
    var: torch.Tensor

    def __init__(self, config):
        super().__init__()
        from transformers import Wav2Vec2BertConfig, Wav2Vec2BertModel

        self.model = Wav2Vec2BertModel(Wav2Vec2BertConfig.from_dict(config | {"num_hidden_layers": LAYER}))
        self.register_buffer("mean", torch.empty(config["hidden_size"]))
        self.register_buffer("var", torch.empty(config["hidden_size"]))

    def forward(self, input_features, attention_mask):
        hidden = self.model(input_features=input_features, attention_mask=attention_mask).last_hidden_state
        return (hidden - self.mean) / torch.sqrt(self.var)


def _layer(key):
    """The encoder layer a w2v-BERT key belongs to, -1 for the others."""
    parts = key.split(".")
    return int(parts[2]) if parts[:2] == ["encoder", "layers"] else -1


def build_semantic(state, stats, config, operations):
    """SemanticEncoder holding w2v-bert-2.0's state dict `state` (its first 17 layers) and wav2vec2bert_stats'
    `stats` ({mean, var}), in eval mode; each Linear an int8 file quantizes is `operations`' (core's mixed-precision
    Linear: models/common/operations.speech_operations), the rest transformers' own."""
    from ..common.operations import quantized_linears
    from ..common.tts import weights

    state = {f"model.{key}": tensor for key, tensor in state.items() if _layer(key) < LAYER} | stats
    return weights.build(lambda: quantized_linears(SemanticEncoder(config), state, operations), state).eval()


def extractor(config):
    """w2v-BERT 2.0's feature extractor from its preprocessor_config.json."""
    from transformers import SeamlessM4TFeatureExtractor

    return SeamlessM4TFeatureExtractor.from_dict(config)


def features(encoder, extract, wave):
    """[1, frames, hidden]: `encoder`'s features of a 16 kHz mono wave [samples], extracted by `extract`."""
    inputs = extract(wave.detach().cpu().float().numpy(), sampling_rate=SEMANTIC_RATE, return_tensors="pt")
    device = encoder.mean.device
    return encoder(inputs["input_features"].to(device), inputs["attention_mask"].to(device))


class _PositionTable(torch.nn.Module):
    """WeNet's sinusoidal table (1, 5000, dim), as the checkpoint holds it."""
    pe: torch.Tensor

    def __init__(self, dim):
        super().__init__()
        self.register_buffer("pe", torch.empty(1, 5000, dim))


class _Subsampling(torch.nn.Module):
    """WeNet's Conv2dSubsampling2 with its relative positional encoding: [batch, frames, idim] -> (x scaled by
    sqrt(odim), [batch, (frames - 1) // 2, odim]; the position table's first frames)."""

    def __init__(self, ops, idim, odim):
        super().__init__()
        self.conv = torch.nn.Sequential(ops.Conv2d(1, odim, 3, 2), torch.nn.ReLU())
        self.out = torch.nn.Sequential(ops.Linear(odim * ((idim - 1) // 2), odim))
        self.pos_enc = _PositionTable(odim)
        self.xscale = math.sqrt(odim)

    def forward(self, x):
        x = self.conv(x.unsqueeze(1))
        batch, channels, frames, bins = x.shape
        x = self.out(x.transpose(1, 2).contiguous().view(batch, frames, channels * bins))
        return x * self.xscale, self.pos_enc.pe[:, :frames]


class _RelAttention(torch.nn.Module):
    """WeNet's RelPositionMultiHeadedAttention (without rel_shift, as upstream removed it)."""

    def __init__(self, ops, dim, heads):
        super().__init__()
        self.heads, self.d_k = heads, dim // heads
        self.linear_q = ops.Linear(dim, dim)
        self.linear_k = ops.Linear(dim, dim)
        self.linear_v = ops.Linear(dim, dim)
        self.linear_out = ops.Linear(dim, dim)
        self.linear_pos = ops.Linear(dim, dim, bias=False)
        self.pos_bias_u = torch.nn.Parameter(torch.empty(heads, self.d_k))
        self.pos_bias_v = torch.nn.Parameter(torch.empty(heads, self.d_k))

    def forward(self, x, pos):
        batch, frames, _ = x.shape
        q = self.linear_q(x).view(batch, frames, self.heads, self.d_k)
        k = self.linear_k(x).view(batch, frames, self.heads, self.d_k).transpose(1, 2)
        v = self.linear_v(x).view(batch, frames, self.heads, self.d_k).transpose(1, 2)
        p = self.linear_pos(pos).view(pos.shape[0], -1, self.heads, self.d_k).transpose(1, 2)
        scores = (torch.matmul((q + self.pos_bias_u).transpose(1, 2), k.transpose(-2, -1))
                  + torch.matmul((q + self.pos_bias_v).transpose(1, 2), p.transpose(-2, -1))) / math.sqrt(self.d_k)
        out = torch.matmul(torch.softmax(scores, dim=-1), v)
        return self.linear_out(out.transpose(1, 2).contiguous().view(batch, frames, self.heads * self.d_k))


class _FeedForward(torch.nn.Module):
    def __init__(self, ops, dim, hidden):
        super().__init__()
        self.w_1 = ops.Linear(dim, hidden)
        self.w_2 = ops.Linear(hidden, dim)

    def forward(self, x):
        return self.w_2(F.silu(self.w_1(x)))


class _ConvModule(torch.nn.Module):
    def __init__(self, ops, dim, kernel=15):
        super().__init__()
        self.pointwise_conv1 = ops.Conv1d(dim, 2 * dim, 1)
        self.depthwise_conv = ops.Conv1d(dim, dim, kernel, padding=(kernel - 1) // 2, groups=dim)
        self.norm = ops.LayerNorm(dim)
        self.pointwise_conv2 = ops.Conv1d(dim, dim, 1)

    def forward(self, x):
        x = self.depthwise_conv(F.glu(self.pointwise_conv1(x.transpose(1, 2)), dim=1))
        return self.pointwise_conv2(F.silu(self.norm(x.transpose(1, 2))).transpose(1, 2)).transpose(1, 2)


class _ConformerLayer(torch.nn.Module):
    def __init__(self, ops, dim, heads, hidden):
        super().__init__()
        self.self_attn = _RelAttention(ops, dim, heads)
        self.feed_forward = _FeedForward(ops, dim, hidden)
        self.conv_module = _ConvModule(ops, dim)
        self.norm_ff = ops.LayerNorm(dim)
        self.norm_mha = ops.LayerNorm(dim)
        self.norm_conv = ops.LayerNorm(dim)
        self.norm_final = ops.LayerNorm(dim)

    def forward(self, x, pos):
        x = x + self.self_attn(self.norm_mha(x), pos)
        x = x + self.conv_module(self.norm_conv(x))
        return self.norm_final(x + self.feed_forward(self.norm_ff(x)))


class _Conformer(torch.nn.Module):
    def __init__(self, ops, idim, dim, heads, hidden, layers):
        super().__init__()
        self.embed = _Subsampling(ops, idim, dim)
        self.encoders = torch.nn.ModuleList(_ConformerLayer(ops, dim, heads, hidden) for _ in range(layers))
        self.after_norm = ops.LayerNorm(dim)

    def forward(self, x):
        x, pos = self.embed(x)
        for layer in self.encoders:
            x = layer(x, pos)
        return self.after_norm(x)


class _GEGLU(torch.nn.Module):
    def forward(self, x):
        x, gate = x.chunk(2, dim=-1)
        return F.gelu(gate) * x


class _CrossAttention(torch.nn.Module):
    """The Perceiver's attention: the latents attend to themselves and the context."""

    def __init__(self, ops, dim, heads, dim_head=64):
        super().__init__()
        self.heads = heads
        self.to_q = ops.Linear(dim, heads * dim_head, bias=False)
        self.to_kv = ops.Linear(dim, 2 * heads * dim_head, bias=False)
        self.to_out = ops.Linear(heads * dim_head, dim, bias=False)

    def forward(self, latents, context):
        q, (k, v) = self.to_q(latents), self.to_kv(torch.cat((latents, context), dim=-2)).chunk(2, dim=-1)
        q, k, v = (t.unflatten(-1, (self.heads, -1)).transpose(1, 2) for t in (q, k, v))
        attention = (torch.matmul(q, k.transpose(-2, -1)) * q.shape[-1] ** -0.5).softmax(dim=-1)
        return self.to_out(torch.matmul(attention, v).transpose(1, 2).flatten(2))


class _PerceiverLayer(torch.nn.ModuleList):
    """[attention, GEGLU feed-forward], each residual."""

    def __init__(self, ops, dim, heads, inner):
        super().__init__([_CrossAttention(ops, dim, heads),
                          torch.nn.Sequential(ops.Linear(dim, 2 * inner), _GEGLU(), ops.Linear(inner, dim))])

    def forward(self, latents, context):
        attention, feed_forward = self
        latents = attention(latents, context) + latents
        return feed_forward(latents) + latents


class _Gamma(torch.nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.gamma = torch.nn.Parameter(torch.empty(dim))


class _Perceiver(torch.nn.Module):
    def __init__(self, ops, dim, context, heads, mult, latents=1, depth=2):
        super().__init__()
        self.proj_context = ops.Linear(context, dim)
        self.latents = torch.nn.Parameter(torch.empty(latents, dim))
        self.layers = torch.nn.ModuleList(_PerceiverLayer(ops, dim, heads, int(dim * mult * 2 / 3))
                                          for _ in range(depth))
        self.norm = _Gamma(dim)

    def forward(self, x):
        x = self.proj_context(x)
        latents = self.latents.expand(x.shape[0], -1, -1)
        for layer in self.layers:
            latents = layer(latents, x)
        return F.normalize(latents, dim=-1) * latents.shape[-1] ** 0.5 * self.norm.gamma


class EmotionEncoder(torch.nn.Module):
    """[batch, frames, 1024] semantic features -> [batch, model_dim] emotion vector; `config` is config.yaml's gpt."""

    def __init__(self, config, operations, semantic=1024):
        super().__init__()
        ops, module, model_dim = operations, config["emo_condition_module"], config["model_dim"]
        self.emo_conditioning_encoder = _Conformer(ops, semantic, module["output_size"], module["attention_heads"],
                                                   module["linear_units"], module["num_blocks"])
        self.emo_perceiver_encoder = _Perceiver(ops, semantic, module["output_size"], module["attention_heads"],
                                                module["perceiver_mult"])
        self.emovec_layer = ops.Linear(semantic, model_dim)
        self.emo_layer = ops.Linear(model_dim, model_dim)

    def forward(self, semantic):
        latent = self.emo_perceiver_encoder(self.emo_conditioning_encoder(semantic)).squeeze(1)
        return self.emo_layer(self.emovec_layer(latent))

    def mixed(self, speaker, emotion, alpha):
        """The line's emotion vector: the speaker's moved toward the emotion reference's by `alpha` (1: the
        reference's alone), each from its semantic features."""
        base = self(speaker)
        return base + alpha * (self(emotion) - base)


# the GPT checkpoint's tensors EmotionEncoder holds, by their prefixes
PREFIXES = ("emo_conditioning_encoder.", "emo_perceiver_encoder.", "emovec_layer.", "emo_layer.")


def build_encoder(state, config, operations, semantic=1024):
    """EmotionEncoder holding the emotion tensors of the GPT state dict `state` (the rest is ignored), in eval mode;
    `semantic`: the semantic features' channels (w2v-BERT's hidden_size)."""
    from ..common.tts import weights

    return weights.build(lambda: EmotionEncoder(config, operations, semantic),
                         {key: tensor for key, tensor in state.items() if key.startswith(PREFIXES)}).eval()


# the eight emotions of an emotion vector, in its order (infer_v2_5.py's emo_vector, QwenEmotion's)
EMOTIONS = ("happy", "angry", "sad", "afraid", "disgusted", "melancholic", "surprised", "calm")
# webui.py's sliders through normalize_emo_vec: each weight times its bias (de-emphasising the emotions that can
# sound strange), then the vector scaled down to a sum of MAX_SUM when it adds up to more
BIAS = (0.9375, 0.875, 1.0, 1.0, 0.9375, 0.9375, 0.6875, 0.5625)
MAX_SUM = 0.8


def weighed(vector):
    """The eight slider weights `vector` as webui.py hands them to inference (normalize_emo_vec, apply_bias=True)."""
    vector = [weight * bias for weight, bias in zip(vector, BIAS, strict=True)]
    total = sum(vector)
    if total > MAX_SUM:
        scale = MAX_SUM / total
        vector = [weight * scale for weight in vector]
    return vector


def rows(style, speakers, emotions, counts, generator=None):
    """[len(counts), dim]: one row of each emotion's block of `emotions` (feat2.pt, split by `counts`, config.yaml's
    emo_num), on emotions' device: the one whose `speakers` row (feat1.pt) is most cosine-similar to `style`
    (find_most_similar_cosine), or with a CPU `generator` one drawn at random (upstream's use_random draws with
    Python's unseeded random.randint)."""
    picked = emotions.new_empty((len(counts), emotions.shape[1]))
    for i, (keys, block) in enumerate(zip(speakers.split(counts), emotions.split(counts), strict=True)):
        if generator is None:
            index = torch.argmax(F.cosine_similarity(style.float(), keys.float(), dim=1))
        else:
            index = int(torch.randint(len(block), (1,), generator=generator))
        picked[i] = block[index]
    return picked


def mix(vector, alpha, picked, emovec):
    """The emotion vector guided by the eight weights `vector` (EMOTIONS) scaled by `alpha` (clamped to [0, 1],
    truncated to 4 decimals as upstream prints them): their weighted sum of the emotion rows `picked` (rows()) plus
    the rest of the weight's share of `emovec`, the reference's emotion vector."""
    scale = max(0.0, min(1.0, alpha))
    if scale != 1.0:
        vector = [int(x * scale * 10000) / 10000 for x in vector]
    weight = torch.tensor(vector, device=emovec.device)
    return torch.sum(weight.unsqueeze(1) * picked, 0).unsqueeze(0) + (1 - torch.sum(weight)) * emovec


def guided(vector, alpha, style, speakers, emotions, counts, emovec):
    """mix() of the rows nearest the speaker's `style` (rows())."""
    return mix(vector, alpha, rows(style, speakers, emotions, counts), emovec)
