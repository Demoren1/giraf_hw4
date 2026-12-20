import mlx.core as mx
from mlx_lm.generate import batch_generate
from mlx_lm.models.qwen3_5 import TextModel, TextModelArgs
from mlx_lm.sample_utils import make_sampler
from mlx_lm.tokenizer_utils import TokenizerWrapper


def convert(model):
    config = model.config.get_text_config().to_dict()
    target = TextModel(TextModelArgs.from_dict(config))
    weights = {}
    for key, tensor in model.state_dict().items():
        value = tensor.detach().cpu()
        if key.endswith("A_log"):
            value = value.float()
        weights[key] = mx.array(value.numpy())
    target.load_weights(list(target.sanitize(weights).items()), strict=True)
    target.eval()
    mx.eval(target.parameters())
    return target


def generate_apple(model, tok, texts, limit, samples=1, seed=None):
    sampler = None
    inputs = tok(texts, add_special_tokens=False)["input_ids"]
    if samples > 1:
        mx.random.seed(seed)
        sampler = make_sampler(temp=0.85, top_p=0.95)
        inputs = [ids for ids in inputs for _ in range(samples)]
    result = batch_generate(
        model,
        TokenizerWrapper(tok),
        inputs,
        max_tokens=limit,
        sampler=sampler,
        return_token_ids=True,
        completion_batch_size=24,
        prefill_batch_size=4,
    )
    return [
        (tok.decode(ids, skip_special_tokens=True), len(ids))
        for ids in result.token_ids
    ]
