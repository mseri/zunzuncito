/* MiniCPM5 shares LFM's q4/q8 expert streaming, KV cache and HTTP engine.
 * Architecture-specific branches are guarded by MINICPM5 in lfm25.c.
 * See tools/convert_minicpm5.py for the checkpoint layout. */
#define MINICPM5
#define MODEL_BOS "<s>"
#define MODEL_EOS "</s>"
#define MODEL_ID "minicpm5-15b-a2.5b"
#include "lfm25.c"
