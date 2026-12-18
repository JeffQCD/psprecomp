/* Cheaper fragment shaders for all-white texture layers (rain, mist, veils).
 * Included once, by render_gl.c, before apply(). Linux ARM64 boards only:
 * elsewhere every entry point does nothing. Render thread only.
 *
 * MHFU draws several full screens per picture of blended textures whose texels
 * are all white and differ only in alpha, with one white vertex colour. Then
 * texture * colour is (1, 1, 1, ta * va): no colour varying is needed, and no
 * texture fetch either when the texture's alpha is constant. Same pixels.
 * On the Pi 4's V3D: 18 -> 11 instructions (6 without the fetch).
 * Only PROG_MOD_NOFOG draws are replaced. Opt-out: MHFU_NO_WHITE_FS=1. */
#if RGL_SBC

static const char *FS_WHITE_A =
    "uniform sampler2D u_tex;\n"
    "uniform mediump float u_va;\n"
    "in highp vec2 v_uv;\n"
    "out mediump vec4 o_col;\n"
    "void main() { o_col = vec4(1.0, 1.0, 1.0, texture(u_tex, v_uv).a * u_va); }\n";

static const char *FS_WHITE_FLAT =
    "uniform mediump float u_va;\n"
    "uniform mediump float u_ta;\n"
    "out mediump vec4 o_col;\n"
    "void main() { o_col = vec4(1.0, 1.0, 1.0, u_ta * u_va); }\n";

enum { WHITE_NO = 0, WHITE_VARY = 1, WHITE_CONST = 2 };   /* WHITE_CONST + alpha: one alpha all over */

static int16_t *g_white_tex;             /* texture id -> WHITE_* */
static int      g_white_ntex;
static int      g_white_prog;            /* this draw's program, 0: the usual one */
static int      g_white_va, g_white_ta;
static struct { GLint u_va, u_ta; int va, ta; } g_white_u[2];
static uint64_t g_white_miss;            /* MHFU_PERF: white texture, but mixed or tinted vertices */

static int white_enabled(void) {
    static int on = -1;
    if (on < 0) { const char *e = getenv("MHFU_NO_WHITE_FS"); on = !(e && *e == '1'); }
    return on;
}

static void white_setup(void) {
    for (int i = 0; i < 2; i++) {
        const GLuint p = g_progs[PROG_WHITE_A + i].prog;
        g_white_u[i].u_va = glGetUniformLocation(p, "u_va");
        g_white_u[i].u_ta = glGetUniformLocation(p, "u_ta");
        g_white_u[i].va = g_white_u[i].ta = -1;
    }
}

/* A texture was made (px: RGBA8, NULL if compressed) or freed (NULL). */
static void white_note_tex(int id, const uint32_t *px, size_t n) {
    if (!white_enabled()) return;
    g_white_tex = (int16_t *)grow(g_white_tex, &g_white_ntex, id, sizeof *g_white_tex);
    g_white_tex[id] = WHITE_NO;
    if (!px || !n) return;
    uint32_t diff = 0;
    for (size_t i = 0; i < n; i++) {
        if ((px[i] & 0xFFFFFFu) != 0xFFFFFFu) return;      /* most textures: the first texel */
        diff |= px[i] ^ px[0];
    }
    g_white_tex[id] = (int16_t)(diff ? WHITE_VARY : WHITE_CONST + (int)(px[0] >> 24));
}

/* Before apply(): can this draw's vertices do with a white program? */
static void white_select(const gstate *s, const gbuf *vtx, uint32_t first, uint32_t count) {
    g_white_prog = 0;
    if (s->tex_kind != 1 || s->tex_id >= g_white_ntex || !g_white_tex[s->tex_id] || !count) return;
    float aref;
    if (pick_prog(s, &aref) != PROG_MOD_NOFOG) return;
    const gvert *v = (const gvert *)vtx->p + first;
    const uint32_t col = v[0].rgba;
    if ((col & 0xFFFFFFu) != 0xFFFFFFu) { g_white_miss++; return; }
    for (uint32_t i = 1; i < count; i++)
        if (v[i].rgba != col) { g_white_miss++; return; }
    const int w = g_white_tex[s->tex_id];
    g_white_va = (int)(col >> 24);
    g_white_ta = w >= WHITE_CONST ? w - WHITE_CONST : -1;
    g_white_prog = w >= WHITE_CONST ? PROG_WHITE_FLAT : PROG_WHITE_A;
}

static inline int white_prog(int pi) { return g_white_prog ? g_white_prog : pi; }

/* With the white program bound. */
static void white_uniforms(void) {
    if (!g_white_prog) return;
    const int i = g_white_prog - PROG_WHITE_A;
    if (g_white_u[i].va != g_white_va) {
        glUniform1f(g_white_u[i].u_va, (float)g_white_va / 255.0f);
        g_white_u[i].va = g_white_va;
    }
    if (g_white_u[i].u_ta >= 0 && g_white_u[i].ta != g_white_ta) {
        glUniform1f(g_white_u[i].u_ta, (float)g_white_ta / 255.0f);
        g_white_u[i].ta = g_white_ta;
    }
}

static void white_report(const uint64_t *d, const uint64_t *v, double n) {
    fprintf(stderr, "[PERF2-WHITE] alpha=%.1f/%.0f flat=%.1f/%.0f miss=%.1f (draws/verts per frame)\n",
            (double)d[PROG_WHITE_A] / n, (double)v[PROG_WHITE_A] / n,
            (double)d[PROG_WHITE_FLAT] / n, (double)v[PROG_WHITE_FLAT] / n, (double)g_white_miss / n);
    g_white_miss = 0;
}

#else
static inline void white_setup(void) { }
static inline void white_note_tex(int id, const uint32_t *px, size_t n) { (void)id; (void)px; (void)n; }
static inline void white_select(const gstate *s, const gbuf *vtx, uint32_t first, uint32_t count) {
    (void)s; (void)vtx; (void)first; (void)count;
}
static inline int  white_prog(int pi) { return pi; }
static inline void white_uniforms(void) { }
static inline void white_report(const uint64_t *d, const uint64_t *v, double n) { (void)d; (void)v; (void)n; }
#endif
