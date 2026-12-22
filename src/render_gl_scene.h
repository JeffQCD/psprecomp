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
static int scene_flip(size_t verts) {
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
        if (log) fprintf(stderr, "scene: black, %d empty frames before, %d vertices, %d pictures wanted",
                         empty, (int)verts, pend);
        return 1;
    }
    const uint64_t us = host_deadline_us() - g_sc_t0;
    if (pend && us < SC_MAX_US) { g_sc_hold++; return 1; }
    if (log) fprintf(stderr, "; shown after %d frames, %u ms, %d still missing\n", g_sc_hold, (unsigned)(us / 1000), pend);
    g_sc_hold = 0;
    return 0;
}

/* Render thread: the framebuffer of a frame that is shown black, -1 for any
 * other frame. Its draws are skipped (nobody sees them, and the GPU drawing a
 * whole scene held the uploads up); draws into other framebuffers stay, the
 * game may read those later. */
static int scene_unseen_fb(const gframe *f) {
    int fb = -1;
    for (size_t at = 0; at < f->cmd.n; ) {
        const chead *h = (const chead *)(f->cmd.p + at);
        at += h->size;
        if (h->op == C_PRESENT) fb = ((const c_present *)h)->black ? ((const c_present *)h)->fb : -1;
    }
    return fb;
}
