/* A texture pack's pictures on the GPU, one per file of the pack, shared by the
 * textures that show it and filled ahead by the host while an area loads
 * (psp_render_gl_set_preloader), so that the area's first frame has them. Linux
 * ARM64 boards only; GE side, part of render_gl.c. The uploads ahead take what
 * a frame's own left of its share (SC_PACE). Opt-out: MHFU_NO_TEX_PRELOAD=1. */
#define POOL_IDLE 600                    /* flips a picture nothing shows is kept */
typedef struct { int key, id, refs; uint32_t bytes; uint64_t used; } pooltex;
static pooltex g_pool[MAX_TEX];
static int     g_npool, g_pool_key = -1;    /* the file the replacer last named */
static psp_tex_preloader volatile g_preloader;
void psp_render_gl_set_preloader(psp_tex_preloader fn) { g_preloader = fn; }

static int pool_by_key(int key) {
    for (int i = 0; i < g_npool; i++) if (g_pool[i].key == key) return i;
    return -1;
}
static int pool_by_id(int id) {
    for (int i = 0; i < g_npool; i++) if (g_pool[i].id == id) return i;
    return -1;
}
static void pool_free(int i) {
    c_id *c = (c_id *)cmd_add(C_TEX_FREE, sizeof *c);
    c->id = g_pool[i].id;
    g_tex_bytes -= g_pool[i].bytes;
    g_pool[i] = g_pool[--g_npool];
}
static int pool_add(int key, int id, uint32_t bytes, int refs) {
    if (key < 0 || g_npool == MAX_TEX) return 0;
    g_pool[g_npool++] = (pooltex){ key, id, refs, bytes, g_flip };
    g_tex_bytes += bytes;
    return 1;
}

/* 1: a texture replaced at its first use still has its own alpha range read, as
 * one replaced later has it from the wait: without it every surface is taken for a
 * see-through one, and early-Z goes (+1.5 ms of GPU a frame in the village). */
static int pool_alpha(void) {
    static int off = -1;
    if (off < 0) off = env_flag("PSPRECOMP_NO_TEX_PRELOAD", "MHFU_NO_TEX_PRELOAD", "1");
    return !off;
}

int psp_render_gl_tex_held(int key) {
    const int on = pool_alpha();
    g_pool_key = on ? key : -1;
    return on && pool_by_key(key) >= 0;
}

int psp_render_gl_tex_shown(int key) {
    const int i = pool_by_key(key);
    if (i < 0 || !g_pool[i].refs) return 0;
    for (int k = 0; k < g_ntex; k++)
        if (g_tex[k].id == g_pool[i].id && g_flip - g_tex[k].used < 60) return 1;
    return 0;
}

/* From the preloader only: the GE is idle and the frame still open. */
int psp_render_gl_tex_put(int key, int w, int h, uint32_t *data, uint32_t gl_fmt, uint32_t bytes) {
    if (g_npool == MAX_TEX || g_tex_bytes + bytes > tex_budget() / 4 * 3) { free(data); return 0; }
    c_tex_new *c = (c_tex_new *)cmd_add(C_TEX_NEW, sizeof *c);
    c->id = g_next_tex++;
    c->w = w;
    c->hgt = h;
    c->pixels = data;
    c->gl_fmt = gl_fmt;
    c->bytes = bytes;
    g_uploads++;
    g_upload_bytes += bytes;
    return pool_add(key, c->id, bytes, 0);
}

/* The texture lets go of a shared picture: 1 if it had one. */
static int pool_let(int id) {
    const int i = pool_by_id(id);
    if (i < 0) return 0;
    g_pool[i].used = g_flip;
    if (!--g_pool[i].refs && g_tex_bytes > tex_budget()) pool_free(i);
    return 1;
}
/* Before the texture gets a picture of its own: not over a shared one. */
static void pool_own(gtex *t) {
    if (pool_let(t->id)) t->id = g_next_tex++;
}
/* The replacer said ready without data: the picture is here already. */
static int pool_adopt(gtex *t) {
    const int i = pool_by_key(g_pool_key);
    if (i < 0) return 0;
    const int id = g_pool[i].id;
    if (t->id == id) return 1;
    g_pool[i].refs++;                    /* first: letting the other go may move it */
    if (!pool_let(t->id)) {
        c_id *c = (c_id *)cmd_add(C_TEX_FREE, sizeof *c);
        c->id = t->id;
    }
    t->id = id;
    tex_set_bytes(t, 0);
    return 1;
}
/* The picture just uploaded for the texture is the file's from now on. */
static void pool_share(gtex *t, uint32_t bytes) {
    if (pool_add(g_pool_key, t->id, bytes, 1)) tex_set_bytes(t, 0);
}
/* Pictures nothing shows go: all while over the budget, else those idle for long. */
static void pool_trim(void) {
    for (int i = 0; i < g_npool; )
        if (!g_pool[i].refs && (g_tex_bytes > tex_budget() || g_flip - g_pool[i].used > POOL_IDLE)) pool_free(i);
        else i++;
}
/* Once a game frame, before it is handed over. */
static void pool_tick(size_t verts) {
    psp_tex_preloader fn = g_preloader;
    if (fn) fn(verts >= SC_VERTS);
}
