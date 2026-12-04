#define main engine_main
#include "../minicpm5.c"
#undef main
#include <assert.h>

int main(void) {
    const float expected[][5] = {
        /* temp, top_p, top_k, repetition, presence */
        {.7f, .8f, 20, 1, 1.5f}, {.7f, .8f, 20, 1, .5f},
        {1, .95f, 0, 1, 0}, {.7f, .95f, 0, 1.05f, 0}
    };
    for (int i = 0; i < 4; i++) {
        float t, p, r, presence; int k;
        minicpm_preset(i/2, i%2, &t, &p, &k, &r, &presence);
        const float *e = expected[i];
        assert(t == e[0] && p == e[1] && k == e[2] && r == e[3] && presence == e[4]);
        char prompt[256];
        chat_prompt(prompt, sizeof prompt, NULL, "Hi", i/2);
        assert(!strcmp(prompt, i/2 ? "<s><|im_start|>user\nHi<|im_end|>\n<|im_start|>assistant\n<think>\n" :
                                     "<s><|im_start|>user\nHi<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"));
    }
    float logits[] = {2, -2, 1};
    int ids[] = {2, 1, 1}; unsigned char seen[3];
    apply_presence(logits, ids + 1, 2, 3, 1.5f, seen);
    assert(logits[0] == 2 && logits[1] == -3.5f && logits[2] == 1);
    PI buf[3]; uint64_t rng = 42;
    for (int i=0; i<128; ++i) assert(sample(logits, 3, 1, 1, 0, .5f, buf, &rng) == 0);
    return 0;
}
