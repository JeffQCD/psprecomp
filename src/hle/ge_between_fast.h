/* make_between() for Linux ARM64 boards (a Cortex-A72 at 2.1 GHz), included by ge.c.
 *
 * MHFU draws a scene in some 8,000 primitives of about 4 vertices, so the cost
 * of make_between() is the cost per draw, not per vertex: two lookups in
 * 256 KB tables and the candidates' 660-byte records missed the cache (1 MB of
 * L2 for all four cores), and the matrix work (copies, two inversions,
 * products) was done again for every draw, though hundreds of draws in a row
 * share their matrices.
 *
 * Here
 *  - the draws from one set of vertices (one `base`) are a group; groups are
 *    numbered in the order they are first drawn. Two frames draw nearly the
 *    same things in the same order, so the last frame's group is first looked
 *    for right after the one found before it, and it remembers its
 *    counterpart in this frame. The hash table is filled (in one go) only when
 *    that guess fails;
 *  - what the search reads of a draw is in a small array of its own;
 *  - matrices are kept once per change, not per draw, and what follows from
 *    a pair of them (this frame's, the last one's) is computed once.
 *
 * The result is bit for bit make_between()'s: same candidates in the same
 * order, same tests, same arithmetic. MHFU_NO_BTW_INDEX=1 turns it off. */
#include <stddef.h>

#define BX_SLOTS 32768                  /* a power of two, over BTAB: never full */
#define BX_NONE  0xFFFFu
#define BX_OCC   256                    /* as many draws of one thing as between_key() tells apart */

typedef struct { uint64_t base; uint16_t head, tail, n, cur; } bx_group;   /* cur: its number in the next frame + 1 */
typedef struct { float anchor[3], vel[3], avs[3]; uint16_t next, mat, skin; } bx_draw;
typedef struct { float world[12], view[12], proj[16], mv[12]; } bx_mat;
typedef struct { float bone[8 * 12], morph[8]; } bx_skin;
typedef struct {
    uint16_t slot[BX_SLOTS];            /* group number + 1; 0: free */
    uint32_t nslotted;                  /* groups that are in slot[] */
    uint32_t ngroup, ndraw, nmat, nskin;
    bx_group group[BTAB];
    bx_draw  draw[BTAB];
    bx_mat   mat[BTAB];
    bx_skin  skin[BTAB];
} bx_frame;
static bx_frame *g_bx[2];               /* by g_bcur, like g_btab */
static uint32_t  g_bx_next;             /* the last frame's group expected next */

/* What follows from this frame's matrices and a counterpart's. */
static struct {
    uint32_t mat, prev;                 /* BX_NONE: nothing yet */
    int      inv_ok, turn_ok, vote;     /* vote: its entry in g_bcf, -1 not looked for, -2 no room */
    float    F[12], prev_mvp[16];
} g_bxp = { BX_NONE, BX_NONE, 0, 0, -1, { 0 }, { 0 } };

static int bx_on(void) {
    static int on = -1;
    if (on < 0) {
        const char *e = getenv("MHFU_NO_BTW_INDEX");
        on = !(e && *e && *e != '0');
        if (on) {
            for (int i = 0; i < 2; i++) g_bx[i] = (bx_frame *)calloc(1, sizeof(bx_frame));
            if (!g_bx[0] || !g_bx[1]) { free(g_bx[0]); free(g_bx[1]); g_bx[0] = g_bx[1] = NULL; on = 0; }
        }
    }
    return on;
}

/* psp_ge_between_flip(); 0 when this is not in use. */
static int bx_flip(void) {
    if (!g_bx[0]) return 0;
    g_bcur ^= 1;
    g_bncf[g_bcur] = 0;
    bx_frame *f = g_bx[g_bcur];
    if (f->nslotted) memset(f->slot, 0, sizeof f->slot);
    f->nslotted = f->ngroup = f->ndraw = f->nmat = f->nskin = 0;
    g_bx_next = 0;
    g_bxp.mat = g_bxp.prev = BX_NONE;
    return 1;
}

/* The number of the group of `base` + 1, or 0. */
static uint32_t bx_find(bx_frame *f, uint64_t base) {
    for (; f->nslotted < f->ngroup; f->nslotted++) {
        uint32_t i = (uint32_t)f->group[f->nslotted].base & (BX_SLOTS - 1);
        while (f->slot[i]) i = (i + 1) & (BX_SLOTS - 1);
        f->slot[i] = (uint16_t)(f->nslotted + 1);
    }
    for (uint32_t i = (uint32_t)base & (BX_SLOTS - 1); f->slot[i]; i = (i + 1) & (BX_SLOTS - 1))
        if (f->group[f->slot[i] - 1].base == base) return f->slot[i];
    return 0;
}

/* A vertex's position, morphed and skinned: vertex_clip_mvp() before its matrix. */
static inline void bx_pos(uint32_t addr, uint32_t vtype, const vlayout *L, const float *bone, const float *morph, float pos[3]) {
    const uint8_t *hp = vptr(addr, (uint32_t)L->stride);
    read_pos_only(hp, addr, vtype, L, pos);
    if (L->morphs > 1) {
        float p[3];
        const float mw0 = morph[0];
        pos[0] *= mw0; pos[1] *= mw0; pos[2] *= mw0;
        for (int m = 1; m < L->morphs; m++) {
            const float mwm = morph[m];
            read_pos_only(hp ? hp + m * L->one : NULL, addr + (uint32_t)(m * L->one), vtype, L, p);
            pos[0] += p[0] * mwm; pos[1] += p[1] * mwm; pos[2] += p[2] * mwm;
        }
    }
    if (L->w_n) {                       /* skin(), without the normal */
        float op[3] = { 0, 0, 0 };
        for (int b = 0; b < L->w_n; b++) {
            const uint32_t wo = (uint32_t)(L->w_off + b * L->w_sz);
            float w;
            switch (VT_WEIGHT(vtype)) {
            case 1:  w = (float)hr8(hp, addr, wo) * (1.0f / 128.0f); break;
            case 2:  w = (float)hr16(hp, addr, wo) * (1.0f / 32768.0f); break;
            default: w = hrf(hp, addr, wo); break;
            }
            if (w == 0.0f) continue;
            float tp[3];
            mul43(bone + b * 12, pos, 1.0f, tp);
            op[0] += w * tp[0]; op[1] += w * tp[1]; op[2] += w * tp[2];
        }
        pos[0] = op[0]; pos[1] = op[1]; pos[2] = op[2];
    }
}

/* between_by_camera(), over a group of the last frame; r, now: bcamf_ref()'s. */
static uint32_t bx_by_camera(const float avs[3], const bx_frame *p, const bx_group *g, const bcamf *r, int now) {
    const float depth = sqrtf(avs[0] * avs[0] + avs[1] * avs[1] + avs[2] * avs[2]);
    uint32_t best = BX_NONE, second = BX_NONE;
    float d1 = 0, d2 = 0;
    int n = 0;
    for (uint32_t k = g->head; k != BX_NONE; k = p->draw[k].next) {
        const bx_draw *c = &p->draw[k];
        float q[3] = { c->avs[0], c->avs[1], c->avs[2] };
        if (r) mul43(r->F, c->avs, 1.0f, q);
        const float dx = q[0] - avs[0], dy = q[1] - avs[1], dz = q[2] - avs[2];
        const float d = dx * dx + dy * dy + dz * dz;
        if (!n || d < d1) { d2 = d1; second = best; d1 = d; best = k; }
        else if (n == 1 || d < d2) { d2 = d; second = k; }
        n++;
    }
    if (!now && n == 1) {               /* before this frame's vote is sure: see between_by_camera */
        float inv[12], F[12];
        if (aff_inv(p->mat[p->draw[best].mat].mv, inv)) {
            aff_mul(g_xf.mv, inv, F);
            if (aff_turn_ok(F)) { g_bprov = 1; return best; }
        }
    }
    if (!r) return BX_NONE;
    const float slack = now ? 0.005f : 0.05f;
    const float thr = smooth_maxdist() + slack * depth;
    if (d1 > thr * thr) return BX_NONE;
    if (n > 1 && !(d1 * 4.0f < d2)) {
        const float *a = p->draw[best].anchor, *b = p->draw[second].anchor;
        const float sx = a[0] - b[0], sy = a[1] - b[1], sz = a[2] - b[2];
        if (sx * sx + sy * sy + sz * sz > 1e-6f * (1.0f + d1)) return BX_NONE;
    }
    return best;
}

/* between_key(): records this draw (*mat: its matrices' number) and returns its
 * counterpart's number in the last frame, or BX_NONE. */
static uint32_t bx_key(uint64_t base, const vlayout *L, const float anchor[3], const float avs[3],
                       int camera, const bcamf *r, int now, uint32_t *mat) {
    bx_frame *f = g_bx[g_bcur], *p = g_bx[g_bcur ^ 1];
    g_bprov = 0;
    *mat = BX_NONE;

    /* Its group in the last frame, then in this one. */
    uint32_t gi = g_bx_next;
    if (gi >= p->ngroup || p->group[gi].base != base) {
        if (gi && p->group[gi - 1].base == base) gi--;      /* the same thing again */
        else gi = bx_find(p, base) - 1u;
    }
    bx_group *g = gi < p->ngroup ? &p->group[gi] : NULL;
    if (g) g_bx_next = gi + 1;
    const uint32_t ci = g ? g->cur : bx_find(f, base);
    if (f->ndraw >= BTAB || (ci && f->group[ci - 1].n >= BX_OCC)) return BX_NONE;

    /* This draw's record. */
    const uint32_t me = f->ndraw++;
    bx_draw *h = &f->draw[me];
    memcpy(h->anchor, anchor, sizeof h->anchor);
    memcpy(h->avs, avs, sizeof h->avs);
    h->vel[0] = h->vel[1] = h->vel[2] = 0.0f;
    h->next = BX_NONE;
    if (ci) {
        bx_group *c = &f->group[ci - 1];
        f->draw[c->tail].next = (uint16_t)me;
        c->tail = (uint16_t)me;
        c->n++;
    } else {
        f->group[f->ngroup++] = (bx_group){ base, (uint16_t)me, (uint16_t)me, 1, 0 };
        if (g) g->cur = (uint16_t)f->ngroup;
    }
    bx_mat *m = f->nmat ? &f->mat[f->nmat - 1] : NULL;
    if (!m || memcmp(m->world, g_xf.world, sizeof m->world) || memcmp(m->view, g_xf.view, sizeof m->view) ||
        memcmp(m->proj, g_xf.proj, sizeof m->proj)) {
        m = &f->mat[f->nmat++];
        memcpy(m->world, g_xf.world, sizeof m->world);
        memcpy(m->view, g_xf.view, sizeof m->view);
        memcpy(m->proj, g_xf.proj, sizeof m->proj);
        memcpy(m->mv, g_xf.mv, sizeof m->mv);
    }
    *mat = h->mat = (uint16_t)(f->nmat - 1);
    h->skin = 0;
    if (L->w_n || L->morphs > 1) {      /* read back only for a draw of the same format (it is in the key) */
        bx_skin *s = f->nskin ? &f->skin[f->nskin - 1] : NULL;
        if (!s || memcmp(s->bone, g_xf.bone, sizeof s->bone) || memcmp(s->morph, g_xf.morph, sizeof s->morph)) {
            s = &f->skin[f->nskin++];
            memcpy(s->bone, g_xf.bone, sizeof s->bone);
            memcpy(s->morph, g_xf.morph, sizeof s->morph);
        }
        h->skin = (uint16_t)(f->nskin - 1);
    }
    if (!g) return BX_NONE;

    uint32_t best = BX_NONE, second = BX_NONE;
    float d1 = 0, d2 = 0;
    int n = 0;
    for (uint32_t k = g->head; k != BX_NONE; k = p->draw[k].next) {
        const bx_draw *c = &p->draw[k];
        const float dx = c->anchor[0] + c->vel[0] - anchor[0], dy = c->anchor[1] + c->vel[1] - anchor[1],
                    dz = c->anchor[2] + c->vel[2] - anchor[2];
        const float d = dx * dx + dy * dy + dz * dz;
        if (!n || d < d1) { d2 = d1; second = best; d1 = d; best = k; }
        else if (n == 1 || d < d2) { d2 = d; second = k; }
        n++;
    }
    const float maxdist = smooth_maxdist();
    int turned_down = maxdist > 0.0f && d1 > maxdist * maxdist;
    if (!turned_down && n > 1 && !(d1 * 4.0f < d2)) {
        const float *a = p->draw[best].anchor, *b = p->draw[second].anchor;
        const float sx = a[0] - b[0], sy = a[1] - b[1], sz = a[2] - b[2];
        if (sx * sx + sy * sy + sz * sz > 1e-6f * (1.0f + d1)) turned_down = 1;
    }
    if (turned_down && (!camera || (best = bx_by_camera(avs, p, g, r, now)) == BX_NONE)) return BX_NONE;
    for (int i = 0; i < 3; i++) h->vel[i] = anchor[i] - p->draw[best].anchor[i];
    return best;
}

/* g_bxp for this draw's matrices (number mat) and the last frame's number prev. */
static void bx_pair(uint32_t mat, uint32_t prev, const bx_mat *o, int camera) {
    if (mat == g_bxp.mat && prev == g_bxp.prev && mat != BX_NONE) return;
    g_bxp.mat = mat;
    g_bxp.prev = prev;
    g_bxp.vote = -1;
    g_bxp.inv_ok = g_bxp.turn_ok = 0;
    float inv[12], prev_mv[12];
    if (camera && aff_inv(o->mv, inv)) {
        aff_mul(g_xf.mv, inv, g_bxp.F);
        g_bxp.inv_ok = 1;
        g_bxp.turn_ok = aff_turn_ok(g_bxp.F);
    }
    compute_mv_mvp(o->world, o->view, o->proj, prev_mv, g_bxp.prev_mvp);
}

/* bcamf_vote() for the pair in g_bxp: entries are only added within a frame,
 * so the one found stays the first that matches. */
static void bx_vote(const bx_mat *o, uint32_t count) {
    if (!g_bxp.inv_ok || g_bxp.vote == -2) return;
    bcamf *t = g_bcf[g_bcur];
    if (g_bxp.vote < 0) {
        const uint32_t n = g_bncf[g_bcur];
        uint32_t k = 0;
        while (k < n && !(!memcmp(t[k].proj, g_xf.proj, sizeof t[k].proj) && aff_near(t[k].F, g_bxp.F))) k++;
        if (k == n) {
            if (n >= BCAMF) { g_bxp.vote = -2; return; }
            memcpy(t[n].proj, g_xf.proj, sizeof t[n].proj);
            memcpy(t[n].prev_proj, o->proj, sizeof t[n].prev_proj);
            memcpy(t[n].F, g_bxp.F, sizeof t[n].F);
            t[n].weight = 0;
            g_bncf[g_bcur] = n + 1;
        }
        g_bxp.vote = (int)k;
    }
    t[g_bxp.vote].weight += count;
}

/* between_blend(): the clip-space points halfway, into g_bxc; 1 when one moves too far. */
static float g_bxc[65536][4];
static int bx_blend(const float prev_mvp[16], const float *bone, const float *morph, uint32_t count, uint32_t vtype,
                    const vlayout *L, int stride, const cvertex *v, int held) {
    static float    pc[65536][4];
    static uint32_t pk[65536], pstamp[65536], pgen;
    const int once = count > 32 && VT_INDEX(vtype);     /* a long indexed draw repeats vertices: each once */
    if (once && ++pgen == 0) { memset(pstamp, 0, sizeof pstamp); pgen = 1; }
    const float maxmove = held ? smooth_maxmove() : 0.0f, max2 = maxmove * maxmove;
    for (uint32_t n = 0; n < count; n++) {
        const uint32_t k = vertex_index(vtype, n), slot = k & 0xFFFF;
        float own[4], *c = once ? pc[slot] : own;
        if (!once || pstamp[slot] != pgen || pk[slot] != k) {
            float pos[3];
            bx_pos(g_ge.vaddr + k * (uint32_t)stride, vtype, L, bone, morph, pos);
            mul_mvp(prev_mvp, pos, c);
            if (once) { pstamp[slot] = pgen; pk[slot] = k; }
        }
        if (maxmove > 0.0f && c[3] > 1e-3f && v[n].c[3] > 1e-3f &&
            fabsf(v[n].c[0]) <= 1.5f * v[n].c[3] && fabsf(v[n].c[1]) <= 1.5f * v[n].c[3]) {
            const float dx = c[0] / c[3] - v[n].c[0] / v[n].c[3];
            const float dy = c[1] / c[3] - v[n].c[1] / v[n].c[3];
            if (dx * dx + dy * dy > max2) return 1;
        }
        for (int i = 0; i < 4; i++) g_bxc[n][i] = 0.5f * (c[i] + v[n].c[i]);
    }
    return 0;
}

static void bx_make_between(uint32_t type, uint32_t count, uint32_t vtype, const vlayout *L, int stride, const cvertex *v) {
    g_btotal += count;
    float anchor[3], avs[3], pos[3];
    bx_pos(g_ge.vaddr + vertex_index(vtype, 0) * (uint32_t)stride, vtype, L, g_xf.bone, g_xf.morph, pos);
    mul43(g_xf.world, pos, 1.0f, anchor);
    mul43(g_xf.mv, pos, 1.0f, avs);

    const int camera = smooth_camera();
    int now = 0;
    const float *pp = NULL;
    const bcamf *r = camera ? bcamf_ref(g_xf.proj, &now, &pp) : NULL;
    const uint64_t base = mix64(((uint64_t)g_ge.vaddr << 32 | g_ge.iaddr) ^ mix64((uint64_t)g_ge.vtype << 40 ^ (uint64_t)count << 4 ^ type));
    uint32_t mat;
    const uint32_t k = bx_key(base, L, anchor, avs, camera, r, now, &mat);
    if ((k == BX_NONE && !camera) || (!g_btri && !(g_btri = (psp_vertex *)malloc(sizeof *g_btri * 65536 * 6)))) return;

    int jump = 1;
    if (k != BX_NONE) {
        const bx_frame *p = g_bx[g_bcur ^ 1];
        const bx_draw *d = &p->draw[k];
        const bx_mat *o = &p->mat[d->mat];
        const bx_skin *s = &p->skin[d->skin];
        bx_pair(mat, d->mat, o, camera);
        /* Moved as the camera did: not held to smooth_maxmove (see make_between). */
        const int held = !(g_bxp.turn_ok && (g_bprov || (r && now && aff_near(g_bxp.F, r->F))));
        jump = bx_blend(g_bxp.prev_mvp, s->bone, s->morph, count, vtype, L, stride, v, held);
        if (!jump && camera) bx_vote(o, count);
    }
    if (jump && camera) {               /* with the camera alone (see make_between) */
        float inv[12];
        if (r && aff_inv(r->F, inv)) {
            static const float ident[12] = { 1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0 };
            float world[12], prev_mv[12], prev_mvp[16];
            aff_mul(inv, g_xf.mv, world);
            compute_mv_mvp(world, ident, pp, prev_mv, prev_mvp);
            jump = bx_blend(prev_mvp, g_xf.bone, g_xf.morph, count, vtype, L, stride, v, !(now && aff_turn_ok(r->F)));
            if (!jump) g_bcamera += count;
        }
    }
    if (jump) return;   /* psp_render_between_v stays NULL: drawn as this frame has it */

    int behind = 0;
    for (uint32_t n = 0; n < count; n++)
        if (!(g_bxc[n][2] + g_bxc[n][3] >= 0.0f && g_bxc[n][3] > 0.0f)) { behind = 1; break; }   /* in_front() */
    psp_render_between_prim = (int)type;
    psp_render_between_v = g_bflat;
    psp_render_between_n = 0;
    if (!behind) {
        for (uint32_t n = 0; n < count; n++) {
            g_bflat[n] = v[n].v;
            clip_to_screen(g_bxc[n], &g_bflat[n]);
        }
        psp_render_between_n = (int)count;
    } else if (type >= 3 && type <= 5) {
        for (uint32_t n = 0; n < count; n++) {
            g_bv[n].v = v[n].v;
            memcpy(g_bv[n].c, g_bxc[n], sizeof g_bv[n].c);
            if (in_front(&g_bv[n])) clip_to_screen(g_bv[n].c, &g_bv[n].v);
        }
        const uint64_t clipped = g_xf.clipped, wholly = g_xf.behind;   /* the report counts the frame's own */
        uint32_t m = 0;
        for (uint32_t i = 0; i + 2 < count; i += (type == 3 ? 3 : 1)) {
            const cvertex *a = (type == 5) ? &g_bv[0] : (type == 4 && (i & 1)) ? &g_bv[i + 1] : &g_bv[i];
            const cvertex *b = (type == 4 && (i & 1)) ? &g_bv[i] : &g_bv[i + 1];
            m += clip_triangle(a, b, &g_bv[i + 2], g_btri + m);
        }
        g_xf.clipped = clipped; g_xf.behind = wholly;
        psp_render_between_prim = PSP_PRIM_TRIANGLES;
        psp_render_between_v = g_btri;
        psp_render_between_n = (int)m;
    }
    g_bmatched += count;
}
