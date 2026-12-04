"""Exercise checkpoint conversion + streamed forward without downloading 30 GB."""
import json
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np
from safetensors.numpy import save_file

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'tools'))
from convert_minicpm5 import convert
from lfm25_oracle import Container, forward


def check(src):
    cfg = dict(model_type='minicpm5_moe', hidden_size=64, num_hidden_layers=3,
               num_attention_heads=4, num_key_value_heads=2, head_dim=32, vocab_size=128,
               moe_intermediate_size=32, intermediate_size=96, n_routed_experts=8,
               n_shared_experts=1, num_experts_per_tok=4, first_k_dense_replace=1,
               use_gated_attention=True, tie_word_embeddings=False, rope_theta=5000000,
               routed_scaling_factor=3.66, rms_norm_eps=1e-6, max_position_embeddings=128)
    (src/'config.json').write_text(json.dumps(cfg))
    rng = np.random.default_rng(42)
    tensors = {}

    def add(key, *shape):
        tensors[key] = rng.normal(0, 0.04, shape).astype('float32')
        if 'norm.weight' in key:
            tensors[key] += 1

    add('lm_head.weight', 128, 64)
    add('model.embed_tokens.weight', 128, 64)
    add('model.norm.weight', 64)
    for layer in range(3):
        p = f'model.layers.{layer}.'
        add(p+'input_layernorm.weight', 64)
        add(p+'post_attention_layernorm.weight', 64)
        for name, dims in [('q',(256,64)), ('k',(64,64)), ('v',(64,64)), ('o',(64,128))]:
            add(p+'self_attn.'+name+'_proj.weight', *dims)
        if layer:
            add(p+'mlp.gate.weight', 8, 64)
            add(p+'mlp.gate.e_score_correction_bias', 8)
        for mlp in (['mlp.shared_experts'] + [f'mlp.experts.{i}' for i in range(8)] if layer else ['mlp']):
            width = 32 if layer else 96
            for name in ('gate','up','down'):
                add(p+mlp+'.'+name+'_proj.weight', *((64,width) if name=='down' else (width,64)))
    save_file(tensors, src/'model.safetensors')
    dst = src/'container'
    convert(src, dst, 64, 1)
    ids = [6, 8, 9, 1, 21, 4, 17]
    (dst/'ref.json').write_text(json.dumps({'prompt': ids}))
    container = Container(dst)
    # Check the converter deinterleaved per head (the forward oracle reads the
    # container and would not by itself detect a consistently wrong split).
    qg = tensors['model.layers.0.self_attn.q_proj.weight'].reshape(4,2,32,64)
    for i, name in enumerate(('q_proj', 'attn_gate')):
        np.testing.assert_allclose(container.w('layers.0.'+name), qg[:,i].reshape(128,64), atol=.0015)
    forward(container, ids).astype('float32').tofile(dst/'deq_logits.f32')
    for flags in ([], ['--nobatch'], ['--batch','3']):
        subprocess.run(['./minicpm5-exact', dst, '--check', *flags], check=True)
    for flags in ([], ['--nobatch'], ['--batch', '3']):
        subprocess.run(['./minicpm5', dst, '--check', *flags], check=True)


if __name__ == '__main__':
    with tempfile.TemporaryDirectory() as tmp:
        check(Path(tmp))
