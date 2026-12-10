"""Load the pretraining rotary base before extending the SFT context."""

from transformers import AutoConfig


def load_sft_config(path, block_size):
    config = AutoConfig.from_pretrained(path, trust_remote_code=True)
    # Transformers 4.51.3 supplies a top-level default for newer exports.
    params = getattr(config, "rope_parameters", None)
    if isinstance(params, dict) and getattr(config, "rope_theta", None) == 10000:
        pending = [params]
        thetas = set()
        while pending:
            group = pending.pop()
            if "rope_theta" in group:
                thetas.add(group["rope_theta"])
            pending.extend(value for value in group.values() if isinstance(value, dict))
        if thetas == {1000000}:
            config.rope_theta = 1000000

    if block_size is not None:
        size = int(block_size)
        original = getattr(config, "max_position_embeddings", None)
        if original is not None and size > original:
            config.max_position_embeddings = size
            config.rope_scaling = {"type": "yarn", "factor": size / original,
                                   "original_max_position_embeddings": original}
        if hasattr(config, "n_positions"):
            config.n_positions = size
    return config


def assert_rotary_config(model, expected_theta):
    theta = model.config.rope_theta
    frequency = model.model.rotary_emb.inv_freq[32].item()
    print(f"rope_theta={theta} inv_freq[32]={frequency:.12g}", flush=True)
    assert theta == expected_theta, (theta, expected_theta)
