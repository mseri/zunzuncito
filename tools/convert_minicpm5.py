"""Convert openbmb/MiniCPM5-15B-A2.5B to a streaming MiniCPM5 container."""
import argparse
import json
from pathlib import Path

from convert_lfm25 import Shards, Dense, plan, qbytes, quant_rows, FMT_F32, FMT_Q40, FMT_Q80


def convert(src, dst, ctx, ram):
    t = json.loads((src / 'config.json').read_text())
    if (t['model_type'] != 'minicpm5_moe' or not t['use_gated_attention'] or
            t['n_shared_experts'] != 1 or t.get('n_group', 1) != 1 or
            t.get('rope_scaling') or t['tie_word_embeddings']):
        raise ValueError('expected MiniCPM5 MoE with gated GQA, one shared expert and ungrouped routing')
    D, L, H, K, hd = (t[k] for k in ('hidden_size', 'num_hidden_layers', 'num_attention_heads',
                                       'num_key_value_heads', 'head_dim'))
    V, NE, ND = t['vocab_size'], t['n_routed_experts'], t['first_k_dense_replace']
    MI, DI = t['moe_intermediate_size'], t['intermediate_size']
    cfg = dict(hidden=D, n_layers=L, n_heads=H, head_dim=hd, n_kv_heads=K,
               n_experts=NE, topk=t['num_experts_per_tok'], moe_inter=MI, dense_inter=DI,
               n_dense_layers=ND, conv_L=1, vocab=V, ctx=ctx, eps=t['rms_norm_eps'],
               rope_theta=t['rope_theta'], routed_scaling=t['routed_scaling_factor'],
               norm_topk_prob=int(t.get('norm_topk_prob', True)), use_expert_bias=1,
               layer_types=[1]*L)
    if not (0 < L < 64 and 0 < cfg['topk'] <= min(16, NE) and NE <= 256 and
            0 < K <= H and H % K == 0 and H // K <= 64 and hd <= 512 and
            0 <= ND < L and 0 < ctx <= t['max_position_embeddings']):
        raise ValueError('unsupported engine geometry or context')
    shards = Shards(src)
    dst.mkdir(parents=True, exist_ok=True)
    dn = Dense(dst / 'dense.bin')

    def weight(key, shape):
        w = shards.get(key)
        if w.shape != shape:
            raise ValueError(f'{key}: expected {shape}, got {w.shape}')
        return w

    for name, key in [('embed_tokens', 'model.embed_tokens'), ('lm_head', 'lm_head')]:
        # Quantize the vocabulary in chunks: intermediate arrays for the full
        # 130560 x 2048 table would dwarf the resident engine weights.
        w = weight(key + '.weight', (V, D))
        start = dn.off
        for i in range(0, V, 512):
            dn.off += dn.f.write(quant_rows(FMT_Q40, w[i:i+512]))
        dn.idx[name] = dict(off=start, len=dn.off-start, fmt=FMT_Q40, shape=(V,D))
        del w
    dn.add('embedding_norm', weight('model.norm.weight', (D,)), FMT_F32)
    gb, db = qbytes(FMT_Q40, MI, D), qbytes(FMT_Q40, D, MI)
    size = 2*gb + db
    offsets = []
    with (dst / 'experts.bin').open('wb') as out:
        for l in range(L):
            p, o = f'model.layers.{l}.', f'layers.{l}.'

            def add(name, key, shape, fmt=FMT_Q80):
                dn.add(o + name, weight(p + key, shape), fmt)

            add('operator_norm', 'input_layernorm.weight', (D,), FMT_F32)
            add('ffn_norm', 'post_attention_layernorm.weight', (D,), FMT_F32)
            # Within each query head the checkpoint packs [query | output gate].
            qg = weight(p+'self_attn.q_proj.weight', (2*H*hd,D)).reshape(H,2,hd,D)
            for i, name in enumerate(('q_proj', 'attn_gate')):
                dn.add(o+name, qg[:,i].reshape(H*hd,D), FMT_Q80)
            for name in ('k_proj', 'v_proj', 'o_proj'):
                add(name, f'self_attn.{name}.weight', (D,H*hd) if name=='o_proj' else (K*hd,D))
            prefix = 'mlp.' if l < ND else 'mlp.shared_experts.'
            width = DI if l < ND else MI
            for name in ('gate', 'up', 'down'):
                add('mlp_'+name, prefix+name+'_proj.weight', (D,width) if name=='down' else (width,D))
            if l < ND:
                continue
            add('router', 'mlp.gate.weight', (NE,D), FMT_F32)
            add('expert_bias', 'mlp.gate.e_score_correction_bias', (NE,), FMT_F32)
            for e in range(NE):
                out.write(bytes(-out.tell() % 4096))
                offsets.append((l, e, out.tell()))
                for name in ('gate', 'up', 'down'):
                    shape = (D,MI) if name=='down' else (MI,D)
                    w = weight(p+f'mlp.experts.{e}.{name}_proj.weight', shape)
                    out.write(quant_rows(FMT_Q40, w))
            print(f'converted layer {l+1}/{L}', flush=True)
    dn.close()
    budget = plan(cfg, dn.off, [0]*ND + [size]*(L-ND), ctx, ram)
    cfg['slots_per_layer'] = budget['slots_per_layer']
    if not budget['ok']:
        print(f"budget below cache floor; pass --ram >= {budget['min_ram_gb']:.2f} at runtime")
    (dst/'cfg.json').write_text(json.dumps(cfg, indent=2))
    with (dst/'manifest.txt').open('w') as f:
        for k, v in cfg.items():
            print('cfg', k, *(v if isinstance(v,list) else [v]), file=f)
        for l in range(ND,L):
            print('eszl', l, size, gb, db, FMT_Q40, file=f)
        print('ndense', len(dn.idx), file=f)
        for name, v in dn.idx.items():
            print('dense', name, v['off'], v['len'], v['fmt'], *v['shape'], file=f)
        print('nexpert', len(offsets), file=f)
        for entry in offsets:
            print('expert', *entry, file=f)


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('src', type=Path)
    ap.add_argument('dst', type=Path)
    ap.add_argument('--ctx', type=int, default=4096)
    ap.add_argument('--ram', type=float, default=4)
    a = ap.parse_args()
    convert(a.src, a.dst, a.ctx, a.ram)
