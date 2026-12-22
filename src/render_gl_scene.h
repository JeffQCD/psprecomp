/* A texture pack's pictures without the change from the game's own showing, and
 * without their uploads stopping the game (and so its sound). Linux ARM64 boards
 * only; GE side, part of render_gl.c.
 *
 * 1. Pace: at most SC_PACE bytes handed to the render thread per game frame on
 *    average (a larger picture goes alone, the next frames pay for it). Dozens at
 *    once kept the render thread busy for 110 ms, gl_present waited for it and the
 *    sound ran dry. Opt-out: MHFU_NO_TEX_PACE=1.
 * 2. Hold: a new scene (SC_EMPTY frames or more that drew next to nothing, then
 *    one that wants pictures not uploaded yet) is shown black until every picture
 *    it uses is uploaded, SC_MAX_US at most. The game and its sound go on behind.
 *    Opt-out: MHFU_NO_SCENE_HOLD=1.
 * 3. Keep: where the game showed its "now loading" picture up to the new scene,
 *    that picture stays (a copy of the window) in place of the black, and of the
 *    game's own fade to it. A scene that comes from black still waits in black.
 *    Not where the host says so (quests). Opt-out: MHFU_NO_LOADING_KEEP=1.
 * 4. Lend: an area the game loads behind a bare black screen (the village's house),
 *    told by the host (psp_render_gl_loading), shows the last such copy meanwhile.
 *    Opt-out: MHFU_NO_LOADING_LEND=1, and 3's.
 * MHFU_SCENE_LOG=1 prints each hold. */
#define SC_PACE     (5 << 19)            /* 2.5 MB */
#define SC_EMPTY    5
#define SC_VERTS    600                  /* fewer vertices than this: next to nothing */
#define SC_MAX_US   1500000u

static int64_t  g_sc_left = SC_PACE;     /* what this frame may still upload */
static int      g_sc_pend;               /* pictures this frame wanted and has not got */
static int      g_sc_empty, g_sc_hold;
static uint64_t g_sc_t0;

int psp_render_gl_upload_ok(uint32_t bytes) {
    static int off = -1;
    if (off < 0) off = env_flag("PSPRECOMP_NO_TEX_PACE", "MHFU_NO_TEX_PACE", "1");
    if (off) return 1;
    if (g_sc_left <= 0) return 0;
    g_sc_left -= bytes;
    return 1;
}

/* The frame is complete (the GE is idle): 1 if it is to be shown black. */
static int scene_hold(size_t verts) {
    static int off = -1, log;
    if (off < 0) {
        off = env_flag("PSPRECOMP_NO_SCENE_HOLD", "MHFU_NO_SCENE_HOLD", "1");
        log = env_flag("PSPRECOMP_SCENE_LOG", "MHFU_SCENE_LOG", "1");
    }
    const int pend = g_sc_pend, empty = g_sc_empty;
    g_sc_pend = 0;
    g_sc_left = g_sc_left + SC_PACE > SC_PACE ? SC_PACE : g_sc_left + SC_PACE;
    g_sc_empty = verts < SC_VERTS ? empty + 1 : 0;
    if (off) return 0;
    if (!g_sc_hold) {
        if (!pend || empty < SC_EMPTY) return 0;
        g_sc_t0 = host_deadline_us();
        g_sc_hold = 1;
        if (log) fprintf(stderr, "scene: held, %d empty frames before, %d vertices, %d pictures wanted",
                         empty, (int)verts, pend);
        return 1;
    }
    const uint64_t us = host_deadline_us() - g_sc_t0;
    if (pend && us < SC_MAX_US) { g_sc_hold++; return 1; }
    if (log) fprintf(stderr, "; shown after %d frames, %u ms, %d still missing\n", g_sc_hold, (unsigned)(us / 1000), pend);
    g_sc_hold = 0;
    return 0;
}

#define SC_LEND_US  4000000u
static uint64_t g_sc_lend;               /* when the host said an area loads; 0: none */
static int      g_sc_keep = 1;           /* 0: this area's scene is waited for in black (quests) */
void psp_render_gl_loading(int keep) {
    g_sc_keep = keep;
    g_sc_lend = keep ? host_deadline_us() : 0;
}

/* The frame just recorded: 1 the game's loading picture (a clear, then the map and
 * the ten letters in one draw), 2 the same with a black sheet over it (it goes), else 0;
 * -1: nothing but black. */
static int scene_loading(const gframe *f) {
    const gvert *v = (const gvert *)f->vtx.p;
    int n = 0, bare = 1;
    if (f->vtx.n / sizeof(gvert) > 6 + 66 + 6) return 0;
    for (size_t at = 0; at < f->cmd.n; n++) {
        const chead *h = (const chead *)(f->cmd.p + at);
        at += h->size;
        if (h->op != C_DRAW) { n--; continue; }
        const c_draw *d = (const c_draw *)h;
        const int black = !d->s.tex_kind && d->count == 6 && !(v[d->first].rgba & 0xFFFFFFu);
        if (n == 1 && d->s.tex_kind == 1 && d->count == 66) bare = 0;
        else if (n > 2 || !black) return 0;
    }
    return !n ? 0 : bare ? -1 : n - 1;
}

/* What to show of the frame: all of it (SC_SHOW; SC_KEEP: and copy it), black, or the copy. */
enum { SC_SHOW, SC_BLACK, SC_COPY, SC_KEEP };
static int scene_flip(size_t verts) {
    static int off = -1, no_lend, have, any;
    if (off < 0) {
        off = env_flag("PSPRECOMP_NO_LOADING_KEEP", "MHFU_NO_LOADING_KEEP", "1");
        no_lend = env_flag("PSPRECOMP_NO_LOADING_LEND", "MHFU_NO_LOADING_LEND", "1");
    }
    const int held = scene_hold(verts);
    if (off || !g_sc_keep) return held ? SC_BLACK : SC_SHOW;
    if (held) return have ? SC_COPY : SC_BLACK;
    const int kind = scene_loading(&g_frames[g_rec]);
    if (kind == 1) { have = any = 1; return SC_KEEP; }
    if (kind == 2 && have) return SC_COPY;
    have = 0;
    if (!g_sc_lend) return SC_SHOW;
    if (kind == -1 && any && !no_lend && host_deadline_us() - g_sc_lend < SC_LEND_US) {
        have = 1;                        /* the scene's own wait goes on with it */
        return SC_COPY;
    }
    if (verts >= SC_VERTS) g_sc_lend = 0;
    return SC_SHOW;
}

/* Render thread, the window bound and the frame in it: copy it, or put the copy back. */
static void scene_copy(int back, int ww, int wh) {
    static GLuint tex, fbo;
    static int tw, th;
    if (!tex || tw != ww || th != wh) {
        if (back) return;
        if (tex) glDeleteTextures(1, &tex);
        if (!fbo) glGenFramebuffers(1, &fbo);
        tex = new_texture(tw = ww, th = wh, NULL, GL_NEAREST);
        glBindFramebuffer(GL_FRAMEBUFFER, fbo);
        glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, tex, 0);
    }
    glDisable(GL_SCISSOR_TEST);
    glColorMask(1, 1, 1, 1);
    glBindFramebuffer(GL_READ_FRAMEBUFFER, back ? fbo : 0);
    glBindFramebuffer(GL_DRAW_FRAMEBUFFER, back ? 0 : fbo);
    glBlitFramebuffer(0, 0, ww, wh, 0, 0, ww, wh, GL_COLOR_BUFFER_BIT, GL_NEAREST);
    glBindFramebuffer(GL_FRAMEBUFFER, 0);
}

/* The window as `what` (scene_flip) says. */
static void scene_show(int what, int ww, int wh) {
    if (what == SC_BLACK || what == SC_COPY) show_black();
    if (what == SC_COPY || what == SC_KEEP) scene_copy(what == SC_COPY, ww, wh);
}

/* Render thread: the framebuffer of a frame that is not shown, -1 for any
 * other frame. Its draws are skipped (nobody sees them, and the GPU drawing a
 * whole scene held the uploads up); draws into other framebuffers stay, the
 * game may read those later. */
static int scene_unseen_fb(const gframe *f) {
    int fb = -1;
    for (size_t at = 0; at < f->cmd.n; ) {
        const chead *h = (const chead *)(f->cmd.p + at);
        at += h->size;
        if (h->op != C_PRESENT) continue;
        const c_present *c = (const c_present *)h;
        fb = c->black == SC_BLACK || c->black == SC_COPY ? c->fb : -1;
    }
    return fb;
}
