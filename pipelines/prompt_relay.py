"""The Prompt Relay node's flow: the global and local prompts encoded as one prompt, the local prompts'
token spans found in it, and the model patched with the penalty (models/prompt_relay/)."""
from ..libs import log
from ..models.prompt_relay import patch, relay


def text_tokens(clip, text):
    """[(context position, token id)] of the tokens `clip` encodes `text`'s own words to (word id above
    0: no start, end or padding token)."""
    tokens = clip.tokenize(text, return_word_ids=True)
    if len(tokens) != 1:
        raise ValueError(f"Prompt Relay needs a CLIP with one text encoder (Wan's umt5-xxl); this one has "
                         f"{', '.join(sorted(tokens))}")
    (batches,) = tokens.values()
    if len(batches) != 1:
        raise ValueError(f"Prompt Relay: the prompt fills {len(batches)} contexts of the text encoder; shorten it "
                         f"to one")
    return [(position, token[0]) for position, token in enumerate(batches[0]) if token[2] > 0]


def prompt_relay(model, clip, global_prompt, local_prompts, segment_lengths, epsilon):
    """(the patched model, the positive conditioning): `local_prompts` one per line, `segment_lengths`
    their pixel-frame lengths (comma-separated; empty: each window split evenly)."""
    from ..models.common.core_nodes import call_node

    prompts = relay.local_prompts(local_prompts)
    lengths = relay.latent_lengths(segment_lengths, len(prompts))
    sigma = relay.sigma(epsilon)
    spans = relay.token_spans(global_prompt, prompts, lambda text: text_tokens(clip, text))
    positive = call_node("CLIPTextEncode", clip=clip, text=relay.full_prompt(global_prompt, prompts))[0]
    log.info(f"Prompt Relay: {len(prompts)} local prompts at tokens {spans}, "
             + (f"latent frames {lengths}" if lengths else "each window split evenly")
             + f", sigma {sigma:.4f} (epsilon {epsilon:g})")
    return patch.apply(model, spans, lengths, sigma), positive
