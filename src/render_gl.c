/* psprecomp -- the OpenGL backend: GL 3.3 core, or GLES 3.0 for Android.
 *
 * The shape follows PPSSPP's GPU backends (read for reference, not copied):
 *
 *  - The GE interpreter keeps doing everything up to screen space (ge.c), so
 *    this backend and the software one see the same vertices. The software
 *    backend stays the oracle to diff against.
 *  - A framebuffer manager: each framebuffer address the GE draws to becomes
 *    an FBO, at `scale` times the PSP's resolution. sceDisplaySetFrameBuf
 *    shows the FBO at the display address. A texture whose address lies in a
 *    framebuffer samples that FBO directly (render to texture), so nothing is
 *    read back to guest memory.
 *  - A texture cache: decoded once through psp_tex_fetch() (the one place that
 *    knows the PSP's formats), keyed by address, format, size and CLUT, and
 *    re-decoded when a hash of its memory changes.
 *  - A render thread that owns the context. The GE runs on whichever guest
 *    thread submitted the list, and a GL context can only be current on one
 *    thread, so the GE side records commands into a frame and the render
 *    thread plays them back -- one frame behind, as PPSSPP's render managers
 *    do. Recording is cheap; it is the playback that the GPU does.
 *
 * Not done: points and lines, stencil, colour test, logic ops, dithering,
 * mipmaps, framebuffers read by the CPU, block transfers into framebuffers,
 * and blend modes GL cannot express (doubled alphas, absolute difference,
 * two different fixed colours), which are approximated.
 */

#include "psprecomp/render.h"
#include "psprecomp/mem.h"
#include "psprecomp/hle.h"
#include "psprecomp/framelog.h"

#include "hle/host_thread.h"

#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* ---- the GL subset this file uses ---------------------------------------- */

typedef unsigned int GLenum, GLuint, GLbitfield;
typedef int GLint, GLsizei;
typedef float GLfloat;
typedef unsigned char GLboolean;
typedef char GLchar;
typedef ptrdiff_t GLsizeiptr;

#ifdef _WIN32
#define GLCALL __stdcall
#else
#define GLCALL
#endif

#define GL_ZERO                     0
#define GL_ONE                      1
#define GL_TRIANGLES                0x0004
#define GL_TRIANGLE_STRIP           0x0005
#define GL_NEVER                    0x0200
#define GL_LESS                     0x0201
#define GL_EQUAL                    0x0202
#define GL_LEQUAL                   0x0203
#define GL_GREATER                  0x0204
#define GL_NOTEQUAL                 0x0205
#define GL_GEQUAL                   0x0206
#define GL_ALWAYS                   0x0207
#define GL_SRC_COLOR                0x0300
#define GL_ONE_MINUS_SRC_COLOR      0x0301
#define GL_SRC_ALPHA                0x0302
#define GL_ONE_MINUS_SRC_ALPHA      0x0303
#define GL_DST_ALPHA                0x0304
#define GL_ONE_MINUS_DST_ALPHA      0x0305
#define GL_DST_COLOR                0x0306
#define GL_ONE_MINUS_DST_COLOR      0x0307
#define GL_CW                       0x0900
#define GL_CCW                      0x0901
#define GL_CULL_FACE                0x0B44
#define GL_DEPTH_TEST               0x0B71
#define GL_BLEND                    0x0BE2
#define GL_SCISSOR_TEST             0x0C11
#define GL_UNPACK_ALIGNMENT         0x0CF5
#define GL_PACK_ALIGNMENT           0x0D05
#define GL_TEXTURE_2D               0x0DE1
#define GL_UNSIGNED_BYTE            0x1401
#define GL_FLOAT                    0x1406
#define GL_RGBA                     0x1908
#define GL_NEAREST                  0x2600
#define GL_LINEAR                   0x2601
#define GL_TEXTURE_MAG_FILTER       0x2800
#define GL_TEXTURE_MIN_FILTER       0x2801
#define GL_TEXTURE_WRAP_S           0x2802
#define GL_TEXTURE_WRAP_T           0x2803
#define GL_REPEAT                   0x2901
#define GL_CONSTANT_COLOR           0x8001
#define GL_ONE_MINUS_CONSTANT_COLOR 0x8002
#define GL_FUNC_ADD                 0x8006
#define GL_MIN                      0x8007
#define GL_MAX                      0x8008
#define GL_FUNC_SUBTRACT            0x800A
#define GL_FUNC_REVERSE_SUBTRACT    0x800B
#define GL_RGBA8                    0x8058
#define GL_CLAMP_TO_EDGE            0x812F
#define GL_DEPTH_COMPONENT16        0x81A5
#define GL_DEPTH_STENCIL_ATTACHMENT 0x821A
#define GL_TEXTURE0                 0x84C0
#define GL_DEPTH_CLAMP              0x864F
#define GL_ARRAY_BUFFER             0x8892
#define GL_STREAM_DRAW              0x88E0
#define GL_DEPTH24_STENCIL8         0x88F0
#define GL_FRAGMENT_SHADER          0x8B30
#define GL_VERTEX_SHADER            0x8B31
#define GL_COMPILE_STATUS           0x8B81
#define GL_LINK_STATUS              0x8B82
#define GL_READ_FRAMEBUFFER         0x8CA8
#define GL_DRAW_FRAMEBUFFER         0x8CA9
#define GL_FRAMEBUFFER_COMPLETE     0x8CD5
#define GL_COLOR_ATTACHMENT0        0x8CE0
#define GL_DEPTH_ATTACHMENT         0x8D00
#define GL_FRAMEBUFFER              0x8D40
#define GL_RENDERBUFFER             0x8D41
#define GL_COLOR_BUFFER_BIT         0x4000
#define GL_DEPTH_BUFFER_BIT         0x0100
#define GL_STENCIL_BUFFER_BIT       0x0400
#define GL_COLOR                    0x1800
#define GL_DEPTH                    0x1801

/* Every entry point, loaded through the host. */
#define GL_FUNCS(X) \
    X(void,   Enable, (GLenum)) \
    X(void,   Disable, (GLenum)) \
    X(void,   FrontFace, (GLenum)) \
    X(GLenum, GetError, (void)) \
    X(void,   Finish, (void)) \
    X(void,   Viewport, (GLint, GLint, GLsizei, GLsizei)) \
    X(void,   Scissor, (GLint, GLint, GLsizei, GLsizei)) \
    X(void,   ClearColor, (GLfloat, GLfloat, GLfloat, GLfloat)) \
    X(void,   Clear, (GLbitfield)) \
    X(void,   ColorMask, (GLboolean, GLboolean, GLboolean, GLboolean)) \
    X(void,   DepthMask, (GLboolean)) \
    X(void,   DepthFunc, (GLenum)) \
    X(void,   BlendFuncSeparate, (GLenum, GLenum, GLenum, GLenum)) \
    X(void,   BlendEquationSeparate, (GLenum, GLenum)) \
    X(void,   BlendColor, (GLfloat, GLfloat, GLfloat, GLfloat)) \
    X(void,   PixelStorei, (GLenum, GLint)) \
    X(void,   ReadPixels, (GLint, GLint, GLsizei, GLsizei, GLenum, GLenum, void *)) \
    X(void,   GenTextures, (GLsizei, GLuint *)) \
    X(void,   DeleteTextures, (GLsizei, const GLuint *)) \
    X(void,   BindTexture, (GLenum, GLuint)) \
    X(void,   ActiveTexture, (GLenum)) \
    X(void,   TexImage2D, (GLenum, GLint, GLint, GLsizei, GLsizei, GLint, GLenum, GLenum, const void *)) \
    X(void,   CompressedTexImage2D, (GLenum, GLint, GLenum, GLsizei, GLsizei, GLint, GLsizei, const void *)) \
    X(void,   GetIntegerv, (GLenum, GLint *)) \
    X(const unsigned char *, GetStringi, (GLenum, GLuint)) \
    X(const unsigned char *, GetString, (GLenum)) \
    X(void,   TexParameteri, (GLenum, GLenum, GLint)) \
    X(void,   GenFramebuffers, (GLsizei, GLuint *)) \
    X(void,   DeleteFramebuffers, (GLsizei, const GLuint *)) \
    X(void,   BindFramebuffer, (GLenum, GLuint)) \
    X(void,   FramebufferTexture2D, (GLenum, GLenum, GLenum, GLuint, GLint)) \
    X(GLenum, CheckFramebufferStatus, (GLenum)) \
    X(void,   BlitFramebuffer, (GLint, GLint, GLint, GLint, GLint, GLint, GLint, GLint, GLbitfield, GLenum)) \
    X(void,   GenRenderbuffers, (GLsizei, GLuint *)) \
    X(void,   DeleteRenderbuffers, (GLsizei, const GLuint *)) \
    X(void,   BindRenderbuffer, (GLenum, GLuint)) \
    X(void,   RenderbufferStorage, (GLenum, GLenum, GLsizei, GLsizei)) \
    X(void,   FramebufferRenderbuffer, (GLenum, GLenum, GLenum, GLuint)) \
    X(void,   GenBuffers, (GLsizei, GLuint *)) \
    X(void,   BindBuffer, (GLenum, GLuint)) \
    X(void,   BufferData, (GLenum, GLsizeiptr, const void *, GLenum)) \
    X(void,   BufferSubData, (GLenum, ptrdiff_t, GLsizeiptr, const void *)) \
    X(void,   GenVertexArrays, (GLsizei, GLuint *)) \
    X(void,   BindVertexArray, (GLuint)) \
    X(void,   VertexAttribPointer, (GLuint, GLint, GLenum, GLboolean, GLsizei, const void *)) \
    X(void,   EnableVertexAttribArray, (GLuint)) \
    X(void,   DrawArrays, (GLenum, GLint, GLsizei)) \
    X(GLuint, CreateShader, (GLenum)) \
    X(void,   ShaderSource, (GLuint, GLsizei, const GLchar *const *, const GLint *)) \
    X(void,   CompileShader, (GLuint)) \
    X(void,   GetShaderiv, (GLuint, GLenum, GLint *)) \
    X(void,   GetShaderInfoLog, (GLuint, GLsizei, GLsizei *, GLchar *)) \
    X(GLuint, CreateProgram, (void)) \
    X(void,   AttachShader, (GLuint, GLuint)) \
    X(void,   LinkProgram, (GLuint)) \
    X(void,   GetProgramiv, (GLuint, GLenum, GLint *)) \
    X(void,   GetProgramInfoLog, (GLuint, GLsizei, GLsizei *, GLchar *)) \
    X(void,   UseProgram, (GLuint)) \
    X(GLint,  GetUniformLocation, (GLuint, const GLchar *)) \
    X(void,   Uniform1i, (GLint, GLint)) \
    X(void,   Uniform1f, (GLint, GLfloat)) \
    X(void,   Uniform4i, (GLint, GLint, GLint, GLint, GLint)) \
    X(void,   Uniform3f, (GLint, GLfloat, GLfloat, GLfloat))

#define GL_DECLARE(ret, name, args) static ret (GLCALL *gl##name) args;
GL_FUNCS(GL_DECLARE)

/* Optional GLES 3.0 / GL 4.x entry points for TBDR fast clears and depth discard. */
static void (GLCALL *glClearDepthf)(GLfloat);
static void (GLCALL *glClearDepth)(double);
static void (GLCALL *glInvalidateFramebuffer)(GLenum, GLsizei, const GLenum *);

/* ---- shared between the two threads ---------------------------------------- */

#define SW 480
#define SH 272

static psp_gl_host g_host;
static int         g_scale = 1;

/* A growable byte buffer. */
typedef struct { uint8_t *p; size_t n, cap; } gbuf;

static void *gbuf_add(gbuf *b, size_t n) {
    if (b->n + n > b->cap) {
        size_t cap = b->cap ? b->cap : 1 << 16;
        while (cap < b->n + n) cap *= 2;
        uint8_t *p = (uint8_t *)realloc(b->p, cap);
        if (!p) { fputs("render_gl: out of memory\n", stderr); abort(); }
        b->p = p;
        b->cap = cap;
    }
    void *at = b->p + b->n;
    b->n += n;
    return at;
}

/* One vertex as the GPU gets it: clip-space position (perspective comes from
 * w), colour, normalised texture coordinate, fog factor. */
typedef struct {
    float    x, y, z, w;
    uint32_t rgba;
    float    u, v;
    float    fog;
} gvert;

/* The GL state of one draw, resolved on the GE side to GL enums so that the
 * render thread only applies it, and consecutive draws in the same state
 * merge into one. Always memset before filling: draws are compared bytewise. */
typedef struct {
    int32_t tex_kind, tex_id;              /* 0 none, 1 cached texture, 2 framebuffer */
    int32_t wrap_s, wrap_t, min_f, mag_f;
    int32_t mode[4];                       /* flags, texture function, alpha func, ref | mask << 8 */
    float   env[3], fogc[3];
    int32_t blend, bsrc, bdst, beq;
    float   bcol[4];
    int32_t depth_test, depth_func, depth_mask;
    int32_t cull_mode;                     /* 0 off, 1 GL_CCW front (PSP CW), 2 GL_CW front (PSP CCW) */
    int32_t cmask[4];
    int32_t sc[4];                         /* scissor x, y, w, h in PSP pixels */
} gstate;

enum { MODE_TEX = 1, MODE_TEXALPHA = 2, MODE_DOUBLE = 4, MODE_FOG = 8, MODE_ATEST = 16, MODE_CLEAR = 32 };

/* Depth test ALWAYS without depth writes (no stencil here) changes nothing, but Mesa's
 * V3D driver turns early-Z off for the whole frame on it: run such draws untested
 * instead. Same pixels. Opt-out: MHFU_EZ_ALWAYS=0. Linux ARM64 boards only. */
#if defined(__linux__) && defined(__aarch64__) && !defined(__ANDROID__)
#define RGL_SBC 1
#else
#define RGL_SBC 0
#endif
static int ez_always_enabled(void) {
    static int on = -1;
    if (on < 0) { const char *e = getenv("MHFU_EZ_ALWAYS"); on = RGL_SBC && !(e && *e == '0'); }
    return on;
}
static inline int depth_test_on(const gstate *s) {
    return s->depth_test && !(s->depth_func == 0x0207 /* GL_ALWAYS */ && !s->depth_mask && ez_always_enabled());
}

/* The command stream. Every command starts with its op and size. */
enum { C_FB_NEW = 1, C_FB_FREE, C_FB_BIND, C_TEX_NEW, C_TEX_FREE, C_DRAW, C_PRESENT };

typedef struct { uint32_t op, size; } chead;
typedef struct { chead h; int32_t id, w, hgt; } c_fb_new;
typedef struct { chead h; int32_t id; } c_id;
/* The render thread frees pixels. gl_fmt: 0 for RGBA8, else a compressed GL
 * format of `bytes` bytes (a texture pack's picture). */
typedef struct { chead h; int32_t id, w, hgt; uint32_t *pixels; uint32_t gl_fmt, bytes; } c_tex_new;
typedef struct { chead h; gstate s; uint32_t first, count, bfirst, bcount; } c_draw;   /* b: the in-between frame's (bvtx) */
/* fb >= 0: show that framebuffer (its first 480x272); else show `pixels`. */
typedef struct { chead h; int32_t fb; uint32_t *pixels; int32_t black; } c_present;   /* black: scene_flip()'s answer, 0 shows it */

typedef struct { gbuf cmd, vtx, bvtx; } gframe;   /* bvtx: in-between vertices, while interpolating */

static gframe     g_frames[3];
static int        g_rec;                 /* the frame being recorded (GE side) */
static int        g_pending = -1;        /* handed to the render thread, not yet played */
static int        g_playing = -1;        /* currently being played by the render thread */
static int        g_ge_waited;           /* GE had to wait in gl_present (GPU fell behind) */
static host_mutex g_m = HOST_MUTEX_INIT;
static host_cond  g_cv = HOST_COND_INIT;
static int        g_started, g_init_result;

/* The overlay and captures, guarded by g_m. */
static uint32_t *g_ovl;
static int       g_ovl_w, g_ovl_h, g_ovl_dw, g_ovl_dh, g_ovl_dirty;
static int       g_want_capture;
static uint32_t  g_capture[SW * SH];
static int       g_have_capture;

static int g_hold_active;
static void at_hold_flush(void);

static void *cmd_add(uint32_t op, size_t size) {
    if (op != C_DRAW && g_hold_active) at_hold_flush();
    size = (size + 7) & ~(size_t)7;
    chead *h = (chead *)gbuf_add(&g_frames[g_rec].cmd, size);
    memset(h, 0, size);
    h->op = op;
    h->size = (uint32_t)size;
    return h;
}

/* ---- GE side: framebuffers ------------------------------------------------- */

typedef struct {
    uint32_t addr;
    int      stride, fmt, w, h, id;
    int      drawn;
    uint64_t used;                       /* g_flip of the last draw into it, read from it or show */
} gfb;

#define MAX_FB 32
static gfb      g_fbs[MAX_FB];
static int      g_nfb, g_next_fb = 1;
static uint32_t g_tgt_addr, g_tgt_stride;
static int      g_tgt_fmt;
static int      g_bound = -1;            /* the framebuffer bound in this frame's commands */
static uint64_t g_flip;

static int fb_bytes(int fmt) { return fmt == 3 ? 4 : 2; }

static gfb *fb_find(uint32_t addr) {
    for (int i = 0; i < g_nfb; i++) if (g_fbs[i].addr == addr) return &g_fbs[i];
    return NULL;
}

/* The framebuffer the next draw lands in, created on first use. FBP, FBW and
 * PSM arrive one at a time, so the target is only resolved at a draw. */
static gfb *fb_target(const psp_draw_state *st) {
    if (!g_tgt_addr || !g_tgt_stride) return NULL;
    gfb *f = fb_find(g_tgt_addr);
    if (f && (f->stride != (int)g_tgt_stride || f->fmt != g_tgt_fmt)) {
        c_id *c = (c_id *)cmd_add(C_FB_FREE, sizeof *c);
        c->id = f->id;
        *f = g_fbs[--g_nfb];
        f = NULL;
        g_bound = -1;
    }
    if (!f) {
        if (g_nfb == MAX_FB) {
            c_id *c = (c_id *)cmd_add(C_FB_FREE, sizeof *c);
            c->id = g_fbs[0].id;
            g_fbs[0] = g_fbs[--g_nfb];
            g_bound = -1;
        }
        f = &g_fbs[g_nfb++];
        memset(f, 0, sizeof *f);
        f->addr = g_tgt_addr;
        f->stride = (int)g_tgt_stride;
        f->fmt = g_tgt_fmt;
        f->w = f->stride;
        f->h = st->sc_y1 + 1 > SH ? st->sc_y1 + 1 : SH;
        if (f->h > 512) f->h = 512;
        f->id = g_next_fb++;
        c_fb_new *c = (c_fb_new *)cmd_add(C_FB_NEW, sizeof *c);
        c->id = f->id;
        c->w = f->w;
        c->hgt = f->h;
    }
    if (g_bound != f->id) {
        c_id *c = (c_id *)cmd_add(C_FB_BIND, sizeof *c);
        c->id = f->id;
        g_bound = f->id;
    }
    f->drawn = 1;
    f->used = g_flip;
    return f;
}

/* The framebuffer that texture address `addr` lies in, and where. */
static gfb *fb_for_texture(uint32_t addr, int *ox, int *oy) {
    if ((addr & 0x0F000000u) != 0x04000000u) return NULL;
    addr = 0x04000000u | (addr & 0x001FFFFFu);
    for (int i = 0; i < g_nfb; i++) {
        gfb *f = &g_fbs[i];
        const uint32_t size = (uint32_t)(f->stride * f->h * fb_bytes(f->fmt));
        if (!f->drawn || addr < f->addr || addr >= f->addr + size) continue;
        const uint32_t px = (addr - f->addr) / (uint32_t)fb_bytes(f->fmt);
        *ox = (int)(px % (uint32_t)f->stride);
        *oy = (int)(px / (uint32_t)f->stride);
        f->used = g_flip;
        return f;
    }
    return NULL;
}

/* ---- GE side: the texture cache ------------------------------------------- */

typedef struct {
    uint32_t addr;
    int      fmt, w, h, bw, swizzle;
    uint64_t clut_key, hash;
    uint64_t checked, used;              /* g_flip of the last hash, and of the last use */
    int      id;
    int      repl;                       /* PSP_REPLACE_*: what the replacer said at its last upload */
    /* PPSSPP's maxSeenV: a texture 512 or more high drawn in through mode
     * (2D) is hashed over the rows its draws reach (at least 272), since games
     * declare 512 for a 480x272 picture; texture packs are keyed that way. 0:
     * not known yet; tex_h once a draw went further or was not 2D. */
    int      seen_v;                     /* the picture still stands for all tex_h rows */
    uint32_t bytes;                      /* what its GL texture holds, about */
    uint8_t  min_alpha, max_alpha;       /* alpha range across texels (for exact Early-Z atest elision) */
    uint8_t  tile_min_a[64];             /* 8x8 spatial min_alpha grid for texture atlases */
} gtex;

static psp_texture_replacer volatile g_replacer;    /* psp_render_gl_set_replacer */
void psp_render_gl_set_replacer(psp_texture_replacer fn) { g_replacer = fn; }

#define MAX_TEX 1024
static gtex g_tex[MAX_TEX];
static int  g_ntex, g_next_tex = 1;
static int  g_last_tex = -1;             /* the cache entry of the previous draw */
static uint64_t g_uploads, g_upload_bytes;
static uint64_t g_tex_bytes;             /* sum of g_tex[].bytes */

/* How much the texture cache may hold on the GPU before the least recently
 * used textures go: PSPRECOMP_TEX_MB (or MHFU_TEX_MB), else 128 MB on Android
 * and 384 MB elsewhere. Phones share that memory with everything else, and a
 * low-end one (3-4 GB) was left with no limit but 1024 textures. */
static uint64_t tex_budget(void) {
    static uint64_t v;
    if (!v) {
        const char *e = getenv("PSPRECOMP_TEX_MB");
        if (!e || !*e) e = getenv("MHFU_TEX_MB");
        long mb = e && *e ? strtol(e, NULL, 10) : 0;
#if defined(__ANDROID__)
        if (mb <= 0) mb = 128;
#else
        if (mb <= 0) mb = 384;
#endif
        if (mb < 16) mb = 16;
        v = (uint64_t)mb << 20;
    }
    return v;
}

static void tex_set_bytes(gtex *t, uint64_t bytes) {
    g_tex_bytes -= t->bytes;
    t->bytes = bytes > 0xFFFFFFFFu ? 0xFFFFFFFFu : (uint32_t)bytes;
    g_tex_bytes += t->bytes;
}

static const int TEX_BITS[8] = { 16, 16, 16, 32, 4, 8, 16, 32 };

static uint64_t hash_bytes(const uint8_t *p, size_t n) {
    /* Four independent lanes, so the multiplies overlap. */
    uint64_t h[4] = { 0x9E3779B97F4A7C15ull, 0xC2B2AE3D27D4EB4Full, 0x165667B19E3779F9ull, 0x27D4EB2F165667C5ull };
    size_t i = 0;
    for (; i + 32 <= n; i += 32)
        for (int k = 0; k < 4; k++) {
            uint64_t w;
            memcpy(&w, p + i + k * 8, 8);
            h[k] = (h[k] ^ w) * 0x100000001B3ull;
            h[k] ^= h[k] >> 29;
        }
    uint64_t r = h[0] ^ (h[1] << 1) ^ (h[2] << 2) ^ (h[3] << 3) ^ n;
    for (; i < n; i++) r = (r ^ p[i]) * 0x100000001B3ull;
    return r;
}

/* Bytes a texture covers in memory, from its address. */
static uint32_t tex_span(const psp_draw_state *st) {
    uint32_t rowb = (uint32_t)st->tex_bw * (uint32_t)TEX_BITS[st->tex_fmt] / 8;
    uint32_t rows = (uint32_t)st->tex_h;
    if (st->tex_swizzle) { rowb = (rowb + 15) & ~15u; rows = (rows + 7) & ~7u; }
    return rowb * rows;
}

static uint64_t clut_key(const psp_draw_state *st) {
    if (st->tex_fmt < PSP_TPSM_T4 || !st->clut) return 0;
    const uint64_t params = (uint64_t)st->clut_fmt | (uint64_t)st->clut_shift << 2 |
                            (uint64_t)st->clut_mask << 8 | (uint64_t)st->clut_start << 16;
    /* Hashed again only when a CLOAD changed the palette (clut_version): it
     * was hashed for every draw with a paletted texture. */
    static uint64_t last_h;
    static uint32_t last_ver;
    static const uint8_t *last_p;
    if (!last_p || st->clut != last_p || st->clut_version != last_ver) {
        last_h = hash_bytes(st->clut, 1024);
        last_p = st->clut;
        last_ver = st->clut_version;
    }
    return last_h ^ (params * 0x9E3779B97F4A7C15ull);
}

#if RGL_SBC
static int env_flag(const char *a, const char *b, const char *on);
static GLuint new_texture(int w, int h, const void *px, GLenum filter);
static void show_black(void);
#include "render_gl_scene.h"   /* Pi: a pack's uploads paced, a new scene black until it has them */
#include "render_gl_pool.h"    /* Pi: a pack's pictures shared, and uploaded while an area loads */
#else
#define g_sc_pend          (*(int[1]){ 0 })
#define scene_flip(verts)  0
#define scene_unseen_fb(f) (-1)
#define scene_show(what, ww, wh) show_black()
#define pool_let(id)       0
#define pool_own(t)        ((void)0)
#define pool_adopt(t)      0
#define pool_share(t, n)   ((void)0)
#define pool_alpha()       0
#define pool_trim()        ((void)0)
#define pool_tick(verts)   ((void)0)
#endif

/* A texture pack's picture for this texture, uploaded if the host has it
 * ready: 1 if it was. t->repl says what the host answered. */
static int tex_replace(gtex *t, const psp_draw_state *st) {
    psp_texture_replacer rep = g_replacer;
    t->repl = PSP_REPLACE_NONE;
    if (!rep) return 0;
    int rw = 0, rh = 0;
    uint32_t *rpx = NULL, gl_fmt = 0, bytes = 0;
    const int hh = t->seen_v > 0 && t->seen_v < st->tex_h ? t->seen_v : st->tex_h;
    uint32_t lw = 0, lh = 0;
    while (lw < 15 && (1 << lw) < st->tex_w) lw++;
    while (lh < 15 && (1 << lh) < st->tex_h) lh++;
    const uint8_t *clut = NULL;
    uint32_t clut_bytes = 0;
    if (st->tex_fmt >= PSP_TPSM_T4 && st->tex_fmt <= PSP_TPSM_T32 && st->clut) {
        /* PPSSPP's UpdateCurrentClut: the last load plus the start's bytes, at most the largest load. */
        const uint32_t base = (uint32_t)st->clut_start * 16u * (st->clut_fmt == 3 ? 4u : 2u);
        clut_bytes = st->clut_load_bytes + base;
        if (clut_bytes > st->clut_max_bytes) clut_bytes = st->clut_max_bytes;
        clut = st->clut;
    }
    t->repl = rep(st->tex_addr, st->tex_bw, st->tex_w, hh, st->tex_fmt, st->tex_swizzle, lh << 8 | lw, clut,
                  clut_bytes, st->clut_cmode, &rw, &rh, &rpx, &gl_fmt, &bytes);
    if (t->repl == PSP_REPLACE_PENDING) g_sc_pend++;
    if (t->repl != PSP_REPLACE_READY) return 0;
    if (!rpx && pool_adopt(t)) return 1;
    if (!rpx || rw <= 0 || rh <= 0 || (gl_fmt && !bytes)) {                          /* said ready, gave nothing */
        free(rpx);
        t->repl = PSP_REPLACE_NONE;
        return 0;
    }
    pool_own(t);
    c_tex_new *c = (c_tex_new *)cmd_add(C_TEX_NEW, sizeof *c);
    c->id = t->id;
    c->w = rw;
    c->hgt = rh;
    c->pixels = rpx;
    c->gl_fmt = gl_fmt;
    c->bytes = bytes;
    g_uploads++;
    g_upload_bytes += gl_fmt ? bytes : (uint64_t)rw * (uint64_t)rh * 4;
    tex_set_bytes(t, gl_fmt ? bytes : (uint64_t)rw * (uint64_t)rh * 4);
    if (gl_fmt) pool_share(t, bytes);
    return 1;
}

static void tex_upload(gtex *t, const psp_draw_state *st) {
    const int replaced = tex_replace(t, st);
    if (replaced) {
        t->min_alpha = 0; t->max_alpha = 255;
        memset(t->tile_min_a, 0, sizeof t->tile_min_a);
        if (!pool_alpha()) return;
    }
    uint32_t *px = (uint32_t *)malloc((size_t)st->tex_w * (size_t)st->tex_h * 4);
    if (!px) return;
    uint8_t min_a = 255, max_a = 0;
    uint8_t tmin[64];
    memset(tmin, 255, sizeof tmin);
    const int tw = st->tex_w, th = st->tex_h;
    if (tw >= 8 && th >= 8) {
        for (int y = 0; y < th; y++) {
            const int ty = (y * 8) / th;
            for (int x = 0; x < tw; x++) {
                const uint32_t c = psp_tex_fetch(st, x, y);
                px[y * tw + x] = c;
                const uint8_t a = (uint8_t)(c >> 24);
                if (a < min_a) min_a = a;
                if (a > max_a) max_a = a;
                const int ti = (ty << 3) | ((x * 8) / tw);
                if (a < tmin[ti]) tmin[ti] = a;
            }
        }
        memcpy(t->tile_min_a, tmin, sizeof tmin);
    } else {
        for (int y = 0; y < th; y++) {
            for (int x = 0; x < tw; x++) {
                const uint32_t c = psp_tex_fetch(st, x, y);
                px[y * tw + x] = c;
                const uint8_t a = (uint8_t)(c >> 24);
                if (a < min_a) min_a = a;
                if (a > max_a) max_a = a;
            }
        }
        memset(t->tile_min_a, min_a, sizeof t->tile_min_a);
    }
    t->min_alpha = min_a;
    t->max_alpha = max_a;
    if (replaced) { free(px); return; }
    pool_own(t);
    c_tex_new *c = (c_tex_new *)cmd_add(C_TEX_NEW, sizeof *c);
    c->id = t->id;
    c->w = st->tex_w;
    c->hgt = st->tex_h;
    c->pixels = px;
    g_uploads++;
    g_upload_bytes += (uint64_t)st->tex_w * (uint64_t)st->tex_h * 4;
    tex_set_bytes(t, (uint64_t)st->tex_w * (uint64_t)st->tex_h * 4);
}

/* The cached texture for the current state: found, checked against memory
 * once per frame (or when it is bound anew and small), re-decoded when the
 * memory changed. Returns its id, or 0 for "no texture". max_v: how far down
 * this draw reaches, in rows, for a through-mode draw (else -1). */
static void seen_v_update(gtex *t, const psp_draw_state *st, int max_v) {
    if (st->tex_h < 512) return;
    if (max_v < 0) t->seen_v = st->tex_h;
    else if (t->seen_v == 0 && max_v > 0) t->seen_v = max_v > 272 ? max_v : 272;
    else if (max_v > t->seen_v) t->seen_v = st->tex_h;
}

/* PSPRECOMP_TEX_RECHECK=1 (or MHFU_TEX_RECHECK=1): check every texture against
 * memory at every use, not once a frame. For a game that rewrites a texture
 * between draws of one frame (MHFU's font glyphs: text missing or in pieces on
 * an AMD RX 9070 XT, issue #6, while the software renderer, which reads memory
 * at every draw, was right). Off by default: it hashes a texture per draw. */
static int tex_recheck(void) {
    static int v = -1;
    if (v < 0) {
        const char *e = getenv("PSPRECOMP_TEX_RECHECK");
        if (!e || !*e) e = getenv("MHFU_TEX_RECHECK");
        v = e && *e && *e != '0';
        if (v) fprintf(stderr, "render_gl: textures checked against memory at every use\n");
    }
    return v;
}

static void tex_drop(int i) {
    if (!pool_let(g_tex[i].id)) {
        c_id *c = (c_id *)cmd_add(C_TEX_FREE, sizeof *c);
        c->id = g_tex[i].id;
    }
    g_tex_bytes -= g_tex[i].bytes;
    g_tex[i] = g_tex[--g_ntex];
    if (g_last_tex == g_ntex) g_last_tex = i;
    else if (g_last_tex == i) g_last_tex = -1;
}

/* Drops the least recently used texture not used in this frame (when the
 * cache is full, any): the index it had (where the last entry now is), or -1
 * if every texture was used in this frame. */
static int tex_drop_lru(void) {
    int old = -1;
    for (int i = 0; i < g_ntex; i++)
        if (g_tex[i].used != g_flip && (old < 0 || g_tex[i].used < g_tex[old].used)) old = i;
    if (old < 0) {
        if (g_ntex < MAX_TEX) return -1;  /* only this frame's textures: let it run over */
        old = 0;
    }
    tex_drop(old);
    return old;
}

static int tex_lookup(const psp_draw_state *st, int max_v) {
    if (st->tex_fmt > PSP_TPSM_T32 || st->tex_w <= 0 || st->tex_h <= 0 || st->tex_bw <= 0) return 0;
    const uint64_t ck = clut_key(st);
    gtex *t = NULL;
    int idx = -1;
#define TEX_SAME(e) ((e)->addr == st->tex_addr && (e)->fmt == st->tex_fmt && (e)->w == st->tex_w && \
                     (e)->h == st->tex_h && (e)->bw == st->tex_bw && (e)->swizzle == st->tex_swizzle && \
                     (e)->clut_key == ck)
    if (g_last_tex >= 0 && g_last_tex < g_ntex && TEX_SAME(&g_tex[g_last_tex])) {   /* most draws: the previous one's */
        idx = g_last_tex;
        t = &g_tex[idx];
    } else
        for (int i = 0; i < g_ntex; i++)
            if (TEX_SAME(&g_tex[i])) { t = &g_tex[i]; idx = i; break; }
#undef TEX_SAME
    const uint32_t span = tex_span(st);
    const uint8_t *mem = (const uint8_t *)psp_mem_ptr(st->tex_addr, span);
    if (!t) {
        if (g_ntex == MAX_TEX) tex_drop_lru();   /* full */
        idx = g_ntex++;
        t = &g_tex[idx];
        memset(t, 0, sizeof *t);
        t->addr = st->tex_addr; t->fmt = st->tex_fmt; t->w = st->tex_w; t->h = st->tex_h;
        t->bw = st->tex_bw; t->swizzle = st->tex_swizzle; t->clut_key = ck;
        t->id = g_next_tex++;
        t->hash = mem ? hash_bytes(mem, span) : 0;
        t->checked = g_flip;
        seen_v_update(t, st, max_v);
        tex_upload(t, st);
        /* Over the budget: the least recently used go, never one used this frame. */
        t->used = g_flip;
        if (g_tex_bytes > tex_budget()) pool_trim();
        while (g_tex_bytes > tex_budget() && g_ntex > 1) {
            const int was_last = idx == g_ntex - 1;
            const int old = tex_drop_lru();
            if (old < 0) break;
            if (was_last) idx = old;      /* the last entry moved into the dropped one's place */
            t = &g_tex[idx];
        }
    } else {
        const int seen = t->seen_v;
        seen_v_update(t, st, max_v);
        if (t->seen_v != seen && g_replacer) {
            /* Hashed over more rows now: another key, so the pack is asked again. */
            t->checked = g_flip;
            tex_upload(t, st);
        } else if (t->checked != g_flip || (idx != g_last_tex && span <= 32768) || tex_recheck()) {
            const uint64_t h = mem ? hash_bytes(mem, span) : t->hash;
            const int was_checked = t->checked == g_flip;
            t->checked = g_flip;
            if (h != t->hash) { t->hash = h; tex_upload(t, st); }
            /* A replacement still loading: asked again once a frame until it is there. */
            else if (t->repl == PSP_REPLACE_PENDING && !was_checked) tex_replace(t, st);
        }
    }
    t->used = g_flip;
    g_last_tex = idx;
    return t->id;
}

/* Textures nobody drew with for a while go. */
static void tex_evict(void) {
    for (int i = 0; i < g_ntex; ) {
        if (g_flip - g_tex[i].used > 600) {
            tex_drop(i);
            g_last_tex = -1;
        } else {
            i++;
        }
    }
    pool_trim();
    /* Framebuffers nothing drew into, read from or showed for 300 frames
     * (PPSSPP drops them after a few): each is a colour texture and a depth
     * buffer at the internal resolution, 8 MB at 2x and 32 MB at 4x, and up
     * to 32 of them were kept for good. */
    for (int i = 0; i < g_nfb; ) {
        if (g_flip - g_fbs[i].used > 300) {
            c_id *c = (c_id *)cmd_add(C_FB_FREE, sizeof *c);
            c->id = g_fbs[i].id;
            g_fbs[i] = g_fbs[--g_nfb];
            g_bound = -1;
        } else {
            i++;
        }
    }
    if ((g_flip & 2047) == 0) {
        uint64_t fbb = 0;
        for (int i = 0; i < g_nfb; i++) fbb += (uint64_t)g_fbs[i].w * (uint64_t)g_fbs[i].h * 8;
        fbb *= (uint64_t)g_scale * (uint64_t)g_scale;
        fprintf(stderr, "render_gl: %d framebuffers (%.0f MB), %d textures (%.0f of %.0f MB)\n", g_nfb,
                (double)fbb / 1048576.0, g_ntex, (double)g_tex_bytes / 1048576.0,
                (double)tex_budget() / 1048576.0);
    }
}

/* ---- GE side: state ------------------------------------------------------ */

static const GLenum DEPTH_FUNC[8] = { GL_NEVER, GL_ALWAYS, GL_EQUAL, GL_NOTEQUAL,
                                      GL_LESS, GL_LEQUAL, GL_GREATER, GL_GEQUAL };

/* A PSP blend factor as a GL one. Codes 0 and 1 name the other colour; 6-9
 * are doubled alphas, which GL has no factor for (approximated undoubled);
 * 10 and up is the fixed colour, for which GL has one constant to share. */
static GLenum blend_factor(int code, int is_src, uint32_t fix, gstate *s, int *const_used) {
    switch (code) {
    case 0:  return is_src ? GL_DST_COLOR : GL_SRC_COLOR;
    case 1:  return is_src ? GL_ONE_MINUS_DST_COLOR : GL_ONE_MINUS_SRC_COLOR;
    case 2: case 6: return GL_SRC_ALPHA;
    case 3: case 7: return GL_ONE_MINUS_SRC_ALPHA;
    case 4: case 8: return GL_DST_ALPHA;
    case 5: case 9: return GL_ONE_MINUS_DST_ALPHA;
    default: break;
    }
    fix &= 0xFFFFFFu;
    if (fix == 0xFFFFFFu) return GL_ONE;
    if (fix == 0) return GL_ZERO;
    const float r = (float)(fix & 0xFF) / 255.0f, g = (float)((fix >> 8) & 0xFF) / 255.0f,
                b = (float)((fix >> 16) & 0xFF) / 255.0f;
    if (*const_used) {
        if (s->bcol[0] == r && s->bcol[1] == g && s->bcol[2] == b) return GL_CONSTANT_COLOR;
        if (s->bcol[0] == 1.0f - r && s->bcol[1] == 1.0f - g && s->bcol[2] == 1.0f - b)
            return GL_ONE_MINUS_CONSTANT_COLOR;
        return GL_CONSTANT_COLOR;           /* two different fixed colours: approximate */
    }
    *const_used = 1;
    s->bcol[0] = r; s->bcol[1] = g; s->bcol[2] = b; s->bcol[3] = 1.0f;
    return GL_CONSTANT_COLOR;
}

static void rgb_of(uint32_t c, float out[3]) {
    out[0] = (float)(c & 0xFF) / 255.0f;
    out[1] = (float)((c >> 8) & 0xFF) / 255.0f;
    out[2] = (float)((c >> 16) & 0xFF) / 255.0f;
}

/* ---- GE side: the backend ------------------------------------------------ */

static uint64_t g_draws, g_batches;
static volatile int g_interp;                 /* psp_render_gl_set_interpolation */
static size_t   g_last_draw = (size_t)-1;   /* offset of this frame's last C_DRAW */
/* How much narrower 2D is drawn while the picture is stretched over a window
 * wider than the PSP's 480:272 (present() sets it): 1 when not. */
static volatile float g_hud_k = 1.0f;
/* psp_render_gl_set_hud_corners: 2D narrowed toward the window's sides. */
static volatile int   g_hud_corners;
static volatile float g_hud_left = 160.0f, g_hud_right = 320.0f, g_hud_top = 0.0f;
void psp_render_gl_set_hud_corners(int on, float left, float right, float top) {
    g_hud_left = left;
    g_hud_right = right;
    g_hud_top = top;
    g_hud_corners = on;
}

/* This frame's 2D draws while the HUD goes to the corners: their vertices in
 * the frame's buffer and their box in PSP pixels. MHFU draws one element (a
 * box, its frame, each glyph of its text) as many draws: narrowed one by one
 * about their own side, a box across a dividing line came apart (Muhammad,
 * 2026-11-17, the "Time limit" notice). So draws that touch are one element,
 * and the element's box picks the side. */
typedef struct { uint32_t first, n, bfirst, bn; float x0, y0, x1, y1; int fb, fbw, root; } hud_rec;
static hud_rec *g_hr;
static int g_nhr, g_chr;
static int *g_hord;

static void hud_note(uint32_t first, uint32_t n, uint32_t bfirst, uint32_t bn, float x0, float y0, float x1, float y1, const gfb *fb) {
    if (g_nhr == g_chr) {
        const int cap = g_chr ? g_chr * 2 : 256;
        hud_rec *p = (hud_rec *)realloc(g_hr, sizeof *p * (size_t)cap);
        int *o = (int *)realloc(g_hord, sizeof *o * (size_t)cap);
        if (o) g_hord = o;
        if (!p || !o) return;
        g_hr = p;
        g_chr = cap;
    }
    hud_rec *r = &g_hr[g_nhr++];
    r->first = first; r->n = n; r->bfirst = bfirst; r->bn = bn;
    r->x0 = x0; r->y0 = y0; r->x1 = x1; r->y1 = y1;
    r->fb = fb->id; r->fbw = fb->w;
    r->root = g_nhr - 1;
}

static int hud_root(int i) {
    while (g_hr[i].root != i) i = g_hr[i].root = g_hr[g_hr[i].root].root;
    return i;
}

static int hud_by_x0(const void *a, const void *b) {
    const float d = g_hr[*(const int *)a].x0 - g_hr[*(const int *)b].x0;
    return d < 0 ? -1 : d > 0;
}

/* At the frame's end: join the draws that touch (3 pixels apart at most, on
 * one target), then narrow each element about the side it keeps to: one that
 * reaches left of `left` and not right of `right` about x 0, the other way
 * about x 480, one wholly above `top` that starts in the left half about x 0
 * (MHFU's health bars run from the clock to x 420), the rest (a notice in
 * the middle, or one across the screen) about the middle. Through-mode
 * vertices have w 1, so x in clip space is linear in the PSP's x. */
static void hud_apply(gframe *f) {
    const int n = g_nhr;
    g_nhr = 0;
    const float hk = g_hud_k;
    if (!n || hk >= 0.999f) return;
    const float GAP = 3.0f;
    for (int i = 0; i < n; i++) g_hord[i] = i;
    qsort(g_hord, (size_t)n, sizeof *g_hord, hud_by_x0);
    for (int a = 0; a < n; a++) {
        const hud_rec *ri = &g_hr[g_hord[a]];
        for (int b = a + 1; b < n; b++) {
            const hud_rec *rj = &g_hr[g_hord[b]];
            if (rj->x0 > ri->x1 + GAP) break;
            if (rj->fb != ri->fb || rj->y0 > ri->y1 + GAP || rj->y1 < ri->y0 - GAP) continue;
            const int x = hud_root(g_hord[a]), y = hud_root(g_hord[b]);
            if (x != y) g_hr[y].root = x;
        }
    }
    /* each element's box, kept in its root's record (x0..y1 of the root grow) */
    for (int i = 0; i < n; i++) {
        const int r = hud_root(i);
        if (r == i) continue;
        hud_rec *e = &g_hr[r];
        if (g_hr[i].x0 < e->x0) e->x0 = g_hr[i].x0;
        if (g_hr[i].y0 < e->y0) e->y0 = g_hr[i].y0;
        if (g_hr[i].x1 > e->x1) e->x1 = g_hr[i].x1;
        if (g_hr[i].y1 > e->y1) e->y1 = g_hr[i].y1;
    }
    gvert *vx = (gvert *)f->vtx.p;
    const size_t nv = f->vtx.n / sizeof(gvert);
    gvert *bvx = (gvert *)f->bvtx.p;
    const size_t nbv = f->bvtx.n / sizeof(gvert);
    for (int i = 0; i < n; i++) {
        const hud_rec *r = &g_hr[i], *e = &g_hr[hud_root(i)];
        const int L = e->x0 < g_hud_left, R = e->x1 > g_hud_right;
        float ax = (float)SW * 0.5f;
        if ((L && !R) || (!R && e->y1 <= g_hud_top && e->x0 < (float)SW * 0.5f)) ax = 0.0f;
        else if (R && !L) ax = (float)SW;
        const float a = ax / (float)r->fbw * 2.0f - 1.0f;
        for (uint32_t k = r->first; k < r->first + r->n && k < nv; k++) vx[k].x = a + (vx[k].x - a) * hk;
        for (uint32_t k = r->bfirst; k < r->bfirst + r->bn && k < nbv; k++) bvx[k].x = a + (bvx[k].x - a) * hk;
    }
}

static void gl_target(uint32_t addr, uint32_t stride, int fmt) {
    g_tgt_addr = addr;
    g_tgt_stride = stride;
    g_tgt_fmt = fmt;
}

/* Through-mode (2D) texture coordinates land exactly on texel edges when a
 * sprite's texels map 1:1 to pixels; which side a GPU's nearest sampling then
 * picks is not fixed: on an AMD RX 9070 XT (driver 26.10) MHFU's text was gone at
 * 1x and in pieces at 5x (issue #6; the software renderer was right). A nudge of
 * 1/256 texel puts every sample inside the texel the PSP reads. PSPRECOMP_UV_NUDGE=0
 * (or MHFU_UV_NUDGE=0) turns it off. */
/* PSPRECOMP_TEX_INPLACE=1 (or MHFU_TEX_INPLACE=1): re-upload a changed texture into
 * its own GL object (the old way) instead of a new one (issue #6). */
static int tex_inplace(void) {
    static int v = -1;
    if (v < 0) {
        const char *e = getenv("PSPRECOMP_TEX_INPLACE");
        if (!e || !*e) e = getenv("MHFU_TEX_INPLACE");
        v = e && *e && *e != '0';
    }
    return v;
}

/* Issue #6 experiments (AMD RX 9070 XT, driver 26.10: MHFU's font text, drawn
 * through mode with linear filtering and an alpha test "alpha != 0", loses its
 * thin strokes). PSPRECOMP_TEX_FILTER=nearest (or MHFU_TEX_FILTER) samples 2D
 * draws nearest; PSPRECOMP_ATEST=0 (or MHFU_ATEST) skips the alpha test in the
 * shader (blending still hides alpha 0). Both off by default. */
static int env_flag(const char *a, const char *b, const char *on) {
    const char *e = getenv(a);
    if (!e || !*e) e = getenv(b);
    return e && *e && !strcmp(e, on);
}
static int tex_filter_nearest(void) {
    static int v = -1;
    if (v < 0) v = env_flag("PSPRECOMP_TEX_FILTER", "MHFU_TEX_FILTER", "nearest");
    return v;
}
static int atest_off(void) {
    static int v = -1;
    if (v < 0) v = env_flag("PSPRECOMP_ATEST", "MHFU_ATEST", "0");
    return v;
}

static int atest_2d_keep(void) {
    static int v = -1;
    if (v < 0) v = env_flag("PSPRECOMP_ATEST", "MHFU_ATEST", "1");
    return v;
}

static float uv_nudge(void) {
    static float v = -1.0f;
    if (v < 0.0f) {
        const char *e = getenv("PSPRECOMP_UV_NUDGE");
        if (!e || !*e) e = getenv("MHFU_UV_NUDGE");
        v = e && *e == '0' ? 0.0f : 1.0f / 256.0f;
    }
    return v;
}

/* Depth 0..65535 as NDC z. By default each value lands in the middle of its
 * 1/65536 step, so nothing sits exactly on the near or far plane: MHFU draws
 * its font text at z 0 (NDC -1.0 exactly), and on AMD RX 9070 XT drivers 26.10
 * that text was gone at 1x and in pieces at 5x (issue #6), as if pixels whose
 * interpolated z fell a hair below -1 were clipped despite GL_DEPTH_CLAMP.
 * Monotonic and the same for every draw, so depth tests compare as before.
 * PSPRECOMP_Z_INSET=0 (or MHFU_Z_INSET=0): the old mapping. */
static int z_inset(void) {
    static int v = -1;
    if (v < 0) {
        const char *e = getenv("PSPRECOMP_Z_INSET");
        if (!e || !*e) e = getenv("MHFU_Z_INSET");
        v = !(e && *e == '0');
    }
    return v;
}

static inline void conv_vertex(gvert *o, const psp_vertex *v, uint32_t rgba,
                               float inv_fw, float inv_fh, float z_sc, float z_bias,
                               float us, float vs, float uo, float vo, float nudge_val) {
    const float W = v->w > 0.0f ? 1.0f / v->w : 1.0f;
    o->x = (v->fx * inv_fw - 1.0f) * W;
    o->y = (v->fy * inv_fh - 1.0f) * W;
    o->z = (v->z * z_sc + z_bias) * W;
    o->w = W;
    o->rgba = rgba;
    const float nudge = v->w <= 0.0f ? nudge_val : 0.0f;   /* through mode: w is 0 */
    o->u = (v->u + uo + nudge) * us;
    o->v = (v->v + vo + nudge) * vs;
    o->fog = v->fog;
}

/* Everything becomes a triangle list, into `buf`; returns the vertices added. */
static uint32_t emit(gbuf *buf, int prim, const psp_vertex *v, int count, int flat, const gfb *fb,
                     float us, float vs, float uo, float vo) {
    uint32_t nout = 0;
    switch (prim) {
    case PSP_PRIM_TRIANGLES:      nout = count >= 3 ? (uint32_t)(count / 3) * 3u : 0u; break;
    case PSP_PRIM_TRIANGLE_STRIP: nout = count >= 3 ? (uint32_t)(count - 2) * 3u : 0u; break;
    case PSP_PRIM_TRIANGLE_FAN:   nout = count >= 3 ? (uint32_t)(count - 2) * 3u : 0u; break;
    default:                      nout = count >= 2 ? (uint32_t)(count / 2) * 6u : 0u; break;
    }
    if (!nout) return 0;

    const float inv_fw = 2.0f / (float)fb->w;
    const float inv_fh = 2.0f / (float)fb->h;
    const int zi = z_inset();
    const float z_sc   = zi ? (2.0f / 65536.0f) : (2.0f / 65535.0f);
    const float z_bias = zi ? (0.5f * (2.0f / 65536.0f) - 1.0f) : -1.0f;
    const float nudge  = uv_nudge();

    gvert *o = (gvert *)gbuf_add(buf, (size_t)nout * sizeof(gvert));
    switch (prim) {
    case PSP_PRIM_TRIANGLES:
        for (int i = 0; i + 2 < count; i += 3) {
            const uint32_t pc = v[i + 2].rgba;
            conv_vertex(o++, &v[i],     flat ? pc : v[i].rgba,     inv_fw, inv_fh, z_sc, z_bias, us, vs, uo, vo, nudge);
            conv_vertex(o++, &v[i + 1], flat ? pc : v[i + 1].rgba, inv_fw, inv_fh, z_sc, z_bias, us, vs, uo, vo, nudge);
            conv_vertex(o++, &v[i + 2], pc,                        inv_fw, inv_fh, z_sc, z_bias, us, vs, uo, vo, nudge);
        }
        break;
    case PSP_PRIM_TRIANGLE_STRIP: {
        /* Convert each strip vertex ONCE (avoids 3x redundant 1/w & UV math). */
        gvert prev2, prev1;
        conv_vertex(&prev2, &v[0], v[0].rgba, inv_fw, inv_fh, z_sc, z_bias, us, vs, uo, vo, nudge);
        conv_vertex(&prev1, &v[1], v[1].rgba, inv_fw, inv_fh, z_sc, z_bias, us, vs, uo, vo, nudge);
        for (int i = 0; i + 2 < count; i++) {
            gvert cur;
            conv_vertex(&cur, &v[i + 2], v[i + 2].rgba, inv_fw, inv_fh, z_sc, z_bias, us, vs, uo, vo, nudge);
            if (i & 1) { o[0] = prev1; o[1] = prev2; o[2] = cur; }
            else       { o[0] = prev2; o[1] = prev1; o[2] = cur; }
            if (flat)  { o[0].rgba = cur.rgba; o[1].rgba = cur.rgba; }
            o += 3;
            prev2 = prev1;
            prev1 = cur;
        }
        break;
    }
    case PSP_PRIM_TRIANGLE_FAN: {
        gvert v0, prev;
        conv_vertex(&v0,   &v[0], v[0].rgba, inv_fw, inv_fh, z_sc, z_bias, us, vs, uo, vo, nudge);
        conv_vertex(&prev, &v[1], v[1].rgba, inv_fw, inv_fh, z_sc, z_bias, us, vs, uo, vo, nudge);
        for (int i = 1; i + 1 < count; i++) {
            gvert cur;
            conv_vertex(&cur, &v[i + 1], v[i + 1].rgba, inv_fw, inv_fh, z_sc, z_bias, us, vs, uo, vo, nudge);
            o[0] = v0; o[1] = prev; o[2] = cur;
            if (flat) { o[0].rgba = cur.rgba; o[1].rgba = cur.rgba; }
            o += 3;
            prev = cur;
        }
        break;
    }
    default:
        /* A sprite: two corners of a rectangle, coloured, deep and fogged by
         * the second; texture coordinates run corner to corner. */
        for (int i = 0; i + 1 < count; i += 2) {
            const psp_vertex *a = &v[i], *b = &v[i + 1];
            psp_vertex c[4];
            for (int k = 0; k < 4; k++) {
                c[k] = *b;
                c[k].w = 0;
            }
            c[0].fx = a->fx; c[0].fy = a->fy; c[0].u = a->u; c[0].v = a->v;
            c[1].fx = b->fx; c[1].fy = a->fy; c[1].u = b->u; c[1].v = a->v;
            c[2].fx = a->fx; c[2].fy = b->fy; c[2].u = a->u; c[2].v = b->v;
            c[3].fx = b->fx; c[3].fy = b->fy; c[3].u = b->u; c[3].v = b->v;
            gvert gv[4];
            for (int k = 0; k < 4; k++)
                conv_vertex(&gv[k], &c[k], b->rgba, inv_fw, inv_fh, z_sc, z_bias, us, vs, uo, vo, nudge);
            o[0] = gv[0]; o[1] = gv[1]; o[2] = gv[2];
            o[3] = gv[1]; o[4] = gv[3]; o[5] = gv[2];
            o += 6;
        }
        break;
    }
    return nout;
}

/* 2-bucket opaque/cutout batch splitter (bit-exact Early-Z recovery for texture atlases):
 * MHFU packs opaque walls/roofs and small transparent cutouts into the same 128x128/64x64
 * atlas and submits thousands of interleaved strips with blend=0, ztest=1, atest=GEQUAL.
 * Because blend=0 draws with Z-test are order-independent, we emit strips whose 8x8 atlas
 * tiles (+1 texel bilinear margin) are proven opaque directly into the Early-Z batch (no
 * discard!), and hold only the few cutout strips in g_hold_vtx to emit as ONE batched
 * alpha-tested draw right after — zero batch explosion, bit-exact rendering! */
static gstate g_hold_s;
static gbuf   g_hold_vtx, g_hold_bvtx;

static int atest_split_enabled(void) {
    static int v = -1;
    if (v < 0) { const char *e = getenv("MHFU_ATEST_SPLIT"); v = !(e && *e == '0'); }
    return v;
}

static void at_hold_flush(void) {
    if (!g_hold_active) return;
    g_hold_active = 0;
    const uint32_t n = (uint32_t)(g_hold_vtx.n / sizeof(gvert));
    const uint32_t bn = (uint32_t)(g_hold_bvtx.n / sizeof(gvert));
    if (!n) { g_hold_vtx.n = g_hold_bvtx.n = 0; return; }
    gframe *f = &g_frames[g_rec];
    const uint32_t first = (uint32_t)(f->vtx.n / sizeof(gvert));
    memcpy(gbuf_add(&f->vtx, g_hold_vtx.n), g_hold_vtx.p, g_hold_vtx.n);
    const uint32_t bfirst = (uint32_t)(f->bvtx.n / sizeof(gvert));
    if (bn) memcpy(gbuf_add(&f->bvtx, g_hold_bvtx.n), g_hold_bvtx.p, g_hold_bvtx.n);
    g_hold_vtx.n = g_hold_bvtx.n = 0;
    g_last_draw = f->cmd.n;
    c_draw *d = (c_draw *)cmd_add(C_DRAW, sizeof *d);
    d->s = g_hold_s;
    d->first = first;
    d->count = n;
    d->bfirst = bfirst;
    d->bcount = bn;
    g_batches++;
}

static int strip_opaque_by_tiles(const gtex *gt, const psp_draw_state *st,
                                 const psp_vertex *v, int count, int fn, int r, int uses_va) {
    if (!gt || count <= 0 || gt->w < 8 || gt->h < 8) return 0;
    if (gt->max_alpha < r || (fn != 7 && gt->max_alpha <= r)) return 0;
    float u0 = v[0].u, u1 = u0, v0 = v[0].v, v1 = v0;
    for (int i = 1; i < count; i++) {
        if (v[i].u < u0) u0 = v[i].u;
        if (v[i].u > u1) u1 = v[i].u;
        if (v[i].v < v0) v0 = v[i].v;
        if (v[i].v > v1) v1 = v[i].v;
    }
    /* Expand by 1 texel on each side for GL_LINEAR filtering safety. */
    u0 -= 1.0f; u1 += 1.0f;
    v0 -= 1.0f; v1 += 1.0f;
    const float fw = (float)gt->w, fh = (float)gt->h;
    if (u1 - u0 >= fw || v1 - v0 >= fh) return 0;
    const float su = 8.0f / fw, sv = 8.0f / fh;
    int tx0 = (int)floorf(u0 * su), tx1 = (int)floorf(u1 * su);
    int ty0 = (int)floorf(v0 * sv), ty1 = (int)floorf(v1 * sv);
    if (st->tex_clamp_u) {
        if (tx0 < 0) tx0 = 0;
        if (tx1 > 7) tx1 = 7;
        if (tx0 > 7) tx0 = 7;
        if (tx1 < 0) tx1 = 0;
    } else if (tx1 - tx0 >= 7) {
        tx0 = 0; tx1 = 7;
    }
    if (st->tex_clamp_v) {
        if (ty0 < 0) ty0 = 0;
        if (ty1 > 7) ty1 = 7;
        if (ty0 > 7) ty0 = 7;
        if (ty1 < 0) ty1 = 0;
    } else if (ty1 - ty0 >= 7) {
        ty0 = 0; ty1 = 7;
    }
    int ta_lo = 255;
    for (int ty = ty0; ty <= ty1; ty++) {
        const int row = (ty & 7) << 3;
        for (int tx = tx0; tx <= tx1; tx++) {
            const int a = (int)gt->tile_min_a[row | (tx & 7)];
            if (a < ta_lo) {
                ta_lo = a;
                if (fn == 7 ? (ta_lo < r) : (ta_lo <= r)) return 0;
            }
        }
    }
    int va_lo = 255;
    if (uses_va) {
        for (int i = 0; i < count; i++) {
            const int va = (int)(v[i].rgba >> 24);
            if (va < va_lo) {
                va_lo = va;
                const int prod = (ta_lo * va_lo) / 255;
                if (fn == 7 ? (prod < r) : (prod <= r)) return 0;
            }
        }
    }
    const int min_frag_a = (ta_lo * va_lo) / 255;
    return fn == 7 ? (min_frag_a >= r) : (min_frag_a > r);
}

static void gl_draw(int prim, const psp_vertex *v, int count, const psp_draw_state *st) {
    if (prim != PSP_PRIM_SPRITES && (prim < PSP_PRIM_TRIANGLES || prim > PSP_PRIM_TRIANGLE_FAN)) return;
    if (!g_started) return;
    gfb *fb = fb_target(st);
    if (!fb) return;
    g_draws++;

    gstate s;
    memset(&s, 0, sizeof s);
    s.sc[0] = st->sc_x0;
    s.sc[1] = st->sc_y0;
    s.sc[2] = st->sc_x1 - st->sc_x0 + 1;
    s.sc[3] = st->sc_y1 - st->sc_y0 + 1;
    if (s.sc[2] <= 0 || s.sc[3] <= 0) return;

    float us = 0, vs = 0, uo = 0, vo = 0;
    if (st->clear) {
        s.mode[0] = MODE_CLEAR;
        s.cmask[0] = s.cmask[1] = s.cmask[2] = st->clear_color;
        s.cmask[3] = st->clear_alpha;
        if (st->clear_depth) { s.depth_test = 1; s.depth_func = GL_ALWAYS; s.depth_mask = 1; }
    } else {
        s.cmask[0] = s.cmask[1] = s.cmask[2] = s.cmask[3] = 1;
        if (st->tex_enable) {
            int ox, oy;
            gfb *src = st->tex_fmt <= PSP_TPSM_8888 ? fb_for_texture(st->tex_addr, &ox, &oy) : NULL;
            if (src) {
                s.tex_kind = 2;
                s.tex_id = src->id;
                us = 1.0f / (float)src->w; vs = 1.0f / (float)src->h;
                uo = (float)ox; vo = (float)oy;
                s.wrap_s = s.wrap_t = GL_CLAMP_TO_EDGE;
            } else {
                /* Through mode (2D: no w) on a tall texture: how far down it reaches. */
                int max_v = -1;
                if (st->tex_h >= 512) {
                    float mv = 0;
                    int through = 1;
                    for (int i = 0; i < count && through; i++) {
                        if (v[i].w != 0.0f) through = 0;
                        if (v[i].v > mv) mv = v[i].v;
                    }
                    if (through) max_v = (int)ceilf(mv);
                }
                if ((s.tex_id = tex_lookup(st, max_v)) != 0) {
                    s.tex_kind = 1;
                    us = 1.0f / (float)st->tex_w; vs = 1.0f / (float)st->tex_h;
                    s.wrap_s = st->tex_clamp_u ? GL_CLAMP_TO_EDGE : GL_REPEAT;
                    s.wrap_t = st->tex_clamp_v ? GL_CLAMP_TO_EDGE : GL_REPEAT;
                }
            }
            if (s.tex_kind) {
                s.mode[0] |= MODE_TEX | (st->tex_alpha ? MODE_TEXALPHA : 0) | (st->tex_double ? MODE_DOUBLE : 0);
                s.mode[1] = st->tex_func;
                s.min_f = st->tex_min_linear ? GL_LINEAR : GL_NEAREST;
                s.mag_f = st->tex_mag_linear ? GL_LINEAR : GL_NEAREST;
                if (count > 0 && v[0].w <= 0.0f && tex_filter_nearest()) s.min_f = s.mag_f = GL_NEAREST;   /* 2D */
                rgb_of(st->tex_env, s.env);
            }
        }
        if (st->fog) { s.mode[0] |= MODE_FOG; rgb_of(st->fog_color, s.fogc); }
        /* Issue #6: on AMD (RX 9070 XT, 26.x drivers) the "alpha != 0" / "alpha > 0" test
         * drops MHFU's font strokes; MHFU_ATEST=0 brought them back but also dropped it
         * from foliage. A blended 2D draw shows alpha 0 as nothing anyway, so skip it
         * there only. PSPRECOMP_ATEST=1 (or MHFU_ATEST=1) keeps it everywhere. */
        const int atest_2d_skip = count > 0 && v[0].w <= 0.0f && st->blend && (st->atest_ref & 0xFF) == 0 &&
                                  (st->atest_func == 3 || st->atest_func == 6) &&
                                  !atest_2d_keep();
        if (st->atest && !atest_off() && !atest_2d_skip) {
            const int fn = st->atest_func & 7;
            const int m  = st->atest_mask & 0xFF;
            const int r  = (st->atest_ref & m) & 0xFF;
            /* Always-fail alpha test: skip draw completely. */
            if (fn == 0 || (fn == 3 && m == 0) || (fn == 4 && r == 0) || (fn == 6 && r == m))
                return;
            /* Always-pass alpha test by function/ref/mask alone. */
            int always_pass = (fn == 1) || (fn == 7 && r == 0) || (fn == 5 && r == m) || (fn == 2 && m == 0);
            /* Blended non-depth-writing draw (SRC_ALPHA, ONE_MINUS_SRC_ALPHA, ADD):
             * alpha==0 produces 0*src + 1*dst = dst and writes no depth, so discarding
             * alpha==0 (fn==6/3, r==0, m==0xFF) is a mathematical no-op -> Early-Z ON. */
            if (!always_pass && st->blend && !st->zwrite && st->blend_op == 0 &&
                (st->blend_src == 2 || st->blend_src == 6) &&
                (st->blend_dst == 3 || st->blend_dst == 7) &&
                m == 0xFF && r == 0 && (fn == 6 || fn == 3)) {
                always_pass = 1;
            }
            /* Exact range proof for opaque textures/vertices when mask == 0xFF:
             * linear filtering and barycentric interpolation preserve min_alpha,
             * so if min_frag_a strictly satisfies the test, discard can never fire
             * and we can re-enable hardware Early-Z bit-exactly! */
            if (!always_pass && m == 0xFF && (fn == 6 || fn == 7 || fn == 3)) {
                const int uses_ta = (s.tex_kind != 0) && st->tex_alpha && (st->tex_func != 1);
                const int uses_va = !(s.tex_kind != 0 && st->tex_alpha && st->tex_func == 3);
                const int ta_lo = !uses_ta ? 255
                                : (s.tex_kind == 1 && g_last_tex >= 0 ? (int)g_tex[g_last_tex].min_alpha : 0);
                if (ta_lo > r || (fn == 7 && ta_lo >= r)) {
                    int va_lo = 255;
                    if (uses_va) {
                        for (int i = 0; i < count; i++) {
                            const int va = (int)(v[i].rgba >> 24);
                            if (va < va_lo) {
                                va_lo = va;
                                const int prod = (ta_lo * va_lo) / 255;
                                if (fn == 7 ? (prod < r) : (prod <= r)) break;
                            }
                        }
                    }
                    const int min_frag_a = (ta_lo * va_lo) / 255;
                    if (fn == 7 ? (min_frag_a >= r) : (min_frag_a > r))
                        always_pass = 1;
                }
            }
            if (!always_pass) {
                s.mode[0] |= MODE_ATEST;
                s.mode[2] = fn;
                s.mode[3] = (st->atest_ref & 0xFF) | (m << 8);
            }
        }
        if (st->ztest && st->zb_stride) {
            s.depth_test = 1;
            s.depth_func = (int32_t)DEPTH_FUNC[st->ztest_func & 7];
            s.depth_mask = st->zwrite;
        }
        if (st->cull && count > 0 && v[0].w > 0.0f && prim != PSP_PRIM_SPRITES)
            s.cull_mode = st->cull_face ? 2 : 1;
        if (st->blend) {
            int const_used = 0;
            s.blend = 1;
            s.bsrc = (int32_t)blend_factor(st->blend_src, 1, st->blend_sfix, &s, &const_used);
            s.bdst = (int32_t)blend_factor(st->blend_dst, 0, st->blend_dfix, &s, &const_used);
            static const GLenum EQ[6] = { GL_FUNC_ADD, GL_FUNC_SUBTRACT, GL_FUNC_REVERSE_SUBTRACT,
                                          GL_MIN, GL_MAX, GL_FUNC_ADD };
            s.beq = (int32_t)EQ[st->blend_op < 6 ? st->blend_op : 0];
        }
    }

    /* Stretched over a wide window (psp_render_gl_set_stretch), 2D would come
     * out wide: a 2D draw on a screen-sized target (through mode: no w) is
     * narrowed back by g_hud_k about its own middle, so text, icons and bars
     * keep their shape and their place (a name stays over its hunter). One as
     * wide as the screen (a background) is left stretched, so nothing is bare. */
    /* About the screen's middle, not each draw's own: MHFU draws text a glyph
     * per draw and bars in pieces, which narrowed one by one left gaps. */
    /* With the HUD in the corners (psp_render_gl_set_hud_corners) the draw is
     * only noted here (hud_note) and narrowed at the frame's end with the
     * draws it touches (hud_apply): one element (a box, its text) moves whole. */
    const float hk = g_hud_k;
    int hud_rec = 0;
    float hx0 = 0, hy0 = 0, hx1 = 0, hy1 = 0;
    if (hk < 0.999f && count > 0 && fb->w >= SW && fb->h >= SH) {
        float x0 = v[0].fx, x1 = v[0].fx, y0 = v[0].fy, y1 = v[0].fy;
        int flat2d = 1;
        for (int i = 0; i < count && flat2d; i++) {
            if (v[i].w != 0.0f) flat2d = 0;
            if (v[i].fx < x0) x0 = v[i].fx;
            if (v[i].fx > x1) x1 = v[i].fx;
            if (v[i].fy < y0) y0 = v[i].fy;
            if (v[i].fy > y1) y1 = v[i].fy;
        }
        if (flat2d && x1 - x0 < (float)SW - 8.0f && g_hud_corners) {
            hud_rec = 1;
            hx0 = x0; hy0 = y0; hx1 = x1; hy1 = y1;
        } else if (flat2d && x1 - x0 < (float)SW - 8.0f) {
            static psp_vertex *nv;
            static int ncap;
            if (count > ncap) {
                psp_vertex *p = (psp_vertex *)realloc(nv, sizeof *nv * (size_t)count);
                if (p) { nv = p; ncap = count; }
            }
            if (count <= ncap) {
                const float cx = (float)SW * 0.5f;
                for (int i = 0; i < count; i++) {
                    nv[i] = v[i];
                    nv[i].fx = cx + (v[i].fx - cx) * hk;
                }
                v = nv;
            }
        }
    }

    const int flat = !st->gouraud && !st->clear;
    /* 2-bucket opaque/cutout batch splitter for order-independent (blend=0, ztest=1)
     * alpha-tested atlas draws: opaque strips go straight to the Early-Z batch,
     * while cutout strips accumulate in g_hold_vtx until the state/texture changes. */
    const int split_elig = !hud_rec && !s.blend && s.depth_test && (s.mode[0] & MODE_ATEST) &&
                           s.tex_kind == 1 && g_last_tex >= 0 && atest_split_enabled() &&
                           ((s.mode[3] >> 8) & 0xFF) == 0xFF &&
                           (s.mode[2] == 6 || s.mode[2] == 7 || s.mode[2] == 3);
    if (g_hold_active && (!split_elig || memcmp(&g_hold_s, &s, sizeof s) != 0))
        at_hold_flush();
    if (split_elig) {
        const int uses_va = !(st->tex_alpha && st->tex_func == 3);
        const int fn = s.mode[2], r = s.mode[3] & 0xFF;
        if (strip_opaque_by_tiles(&g_tex[g_last_tex], st, v, count, fn, r, uses_va)) {
            s.mode[0] &= ~MODE_ATEST;
            s.mode[2] = 0;
            s.mode[3] = 0;
        } else {
            if (!g_hold_active) { g_hold_active = 1; g_hold_s = s; }
            const uint32_t hn = emit(&g_hold_vtx, prim, v, count, flat, fb, us, vs, uo, vo);
            if (g_interp && hn) {
                if (psp_render_between_v) {
                    const int bp = psp_render_between_prim;
                    if (bp == PSP_PRIM_SPRITES || (bp >= PSP_PRIM_TRIANGLES && bp <= PSP_PRIM_TRIANGLE_FAN))
                        emit(&g_hold_bvtx, bp, psp_render_between_v, psp_render_between_n, flat, fb, us, vs, uo, vo);
                } else emit(&g_hold_bvtx, prim, v, count, flat, fb, us, vs, uo, vo);
            }
            return;
        }
    }

    gframe *f = &g_frames[g_rec];
    const uint32_t first = (uint32_t)(f->vtx.n / sizeof(gvert));
    const uint32_t n = emit(&f->vtx, prim, v, count, flat, fb, us, vs, uo, vo);
    /* The in-between frame's: ge.c's for a 3D draw it knows from the last
     * frame, else (2D, a new draw) the same as this frame's. */
    const uint32_t bfirst = (uint32_t)(f->bvtx.n / sizeof(gvert));
    uint32_t bn = 0;
    if (g_interp && n) {
        if (psp_render_between_v) {
            const int bp = psp_render_between_prim;
            if (bp == PSP_PRIM_SPRITES || (bp >= PSP_PRIM_TRIANGLES && bp <= PSP_PRIM_TRIANGLE_FAN))
                bn = emit(&f->bvtx, bp, psp_render_between_v, psp_render_between_n, flat, fb, us, vs, uo, vo);
        } else bn = emit(&f->bvtx, prim, v, count, flat, fb, us, vs, uo, vo);
    }
    if (!n) return;
    if (hud_rec) hud_note(first, n, bfirst, bn, hx0, hy0, hx1, hy1, fb);

    /* Same state, right after the previous draw with nothing in between: one
     * batch. */
    if (g_last_draw != (size_t)-1 && g_last_draw + ((sizeof(c_draw) + 7) & ~(size_t)7) == f->cmd.n) {
        c_draw *d = (c_draw *)(f->cmd.p + g_last_draw);
        if (d->first + d->count == first && d->bfirst + d->bcount == bfirst && !memcmp(&d->s, &s, sizeof s)) {
            d->count += n;
            d->bcount += bn;
            return;
        }
    }
    g_last_draw = f->cmd.n;
    c_draw *d = (c_draw *)cmd_add(C_DRAW, sizeof *d);
    d->s = s;
    d->first = first;
    d->count = n;
    d->bfirst = bfirst;
    d->bcount = bn;
    g_batches++;
}

/* sceDisplaySetFrameBuf: hand the recorded frame to the render thread, with
 * what to show -- the FBO at the display address, or (for a framebuffer the
 * GE never drew, like a CPU-drawn one) guest memory. */
static void gl_present(void) {
    if (!g_started) return;
    if (g_hold_active) at_hold_flush();
    uint32_t addr, stride, fmt;
    psp_display_get(&addr, &stride, &fmt);
    /* VRAM addresses fold their mirrors together; a framebuffer in main RAM
     * (MHFU's movies show the decoder's output straight from RAM) is left as
     * it is, and is never an FBO, so it is shown from memory. */
    if ((addr & 0x0F000000u) == 0x04000000u) addr = 0x04000000u | (addr & 0x001FFFFFu);
    hud_apply(&g_frames[g_rec]);                 /* the HUD in the corners: this frame's 2D, element by element */
    pool_tick(g_frames[g_rec].vtx.n / sizeof(gvert));
    c_present *c = (c_present *)cmd_add(C_PRESENT, sizeof *c);
    c->black = scene_flip(g_frames[g_rec].vtx.n / sizeof(gvert));
    gfb *f = fb_find(addr);
    if (f && f->drawn) {
        f->used = g_flip;
        c->fb = f->id;
    } else {
        c->fb = -1;
        const uint32_t bpp = fmt == 3 ? 4 : 2;
        const uint8_t *src = (const uint8_t *)psp_mem_ptr(addr, stride * SH * bpp);
        uint32_t *px = src && stride ? (uint32_t *)malloc(SW * SH * 4) : NULL;
        if (px)
            for (int y = 0; y < SH; y++)
                for (int x = 0; x < SW; x++) {
                    const uint8_t *p = src + ((size_t)y * stride + (size_t)x) * bpp;
                    const uint32_t raw = bpp == 4 ? (uint32_t)p[0] | p[1] << 8 | p[2] << 16 | (uint32_t)p[3] << 24
                                                  : (uint32_t)(p[0] | p[1] << 8);
                    px[y * SW + x] = psp_color_expand(raw, (int)fmt) | 0xFF000000u;
                }
        c->pixels = px;
    }

    g_flip++;
    if ((g_flip & 63) == 0) tex_evict();

    host_mutex_lock(&g_m);
    if (g_pending >= 0) g_ge_waited = 1;
    while (g_pending >= 0) host_cond_wait(&g_cv, &g_m);
    g_pending = g_rec;
    int next = (g_rec + 1) % 3;
    if (next == g_playing) next = (next + 1) % 3;
    g_rec = next;
    host_cond_broadcast(&g_cv);
    host_mutex_unlock(&g_m);

    g_frames[g_rec].cmd.n = 0;
    g_frames[g_rec].vtx.n = 0;
    g_frames[g_rec].bvtx.n = 0;
    psp_ge_between_flip();                       /* the GE is idle at a present */
    g_bound = -1;
    g_last_tex = -1;
    g_last_draw = (size_t)-1;
}

static int gl_capture(uint32_t *rgba) {
    host_mutex_lock(&g_m);
    g_want_capture = 1;
    const int have = g_have_capture;
    if (have) memcpy(rgba, g_capture, sizeof g_capture);
    host_mutex_unlock(&g_m);
    return have ? 0 : -1;
}

void psp_render_gl_overlay(const uint32_t *rgba, int w, int h) { psp_render_gl_overlay_scaled(rgba, w, h, w, h); }

void psp_render_gl_overlay_scaled(const uint32_t *rgba, int w, int h, int dst_w, int dst_h) {
    host_mutex_lock(&g_m);
    free(g_ovl);
    g_ovl = NULL;
    g_ovl_w = g_ovl_h = 0;
    if (rgba && w > 0 && h > 0 && (g_ovl = (uint32_t *)malloc((size_t)w * (size_t)h * 4)) != NULL) {
        memcpy(g_ovl, rgba, (size_t)w * (size_t)h * 4);
        g_ovl_w = w;
        g_ovl_h = h;
        g_ovl_dw = dst_w > 0 ? dst_w : w;
        g_ovl_dh = dst_h > 0 ? dst_h : h;
    }
    g_ovl_dirty = 1;
    host_mutex_unlock(&g_m);
}

static int  gl_init(int w, int h) { (void)w; (void)h; return g_started ? 0 : -1; }
static void gl_noop(void) { }

const psp_render_backend psp_render_gl = {
    "gl", gl_init, gl_noop, gl_target, gl_draw, gl_noop, gl_present, gl_capture
};

/* ---- render thread ------------------------------------------------------- */

static const char *VS_DRAW =
    "uniform highp float u_yflip;\n"
    "layout(location = 0) in highp vec4 a_pos;\n"
    "layout(location = 1) in mediump vec4 a_col;\n"
    "layout(location = 2) in highp vec2 a_uv;\n"
    "layout(location = 3) in mediump float a_fog;\n"
    "out mediump vec4 v_col;\n"
    "out highp vec2 v_uv;\n"
    "out mediump float v_fog;\n"
    "void main() { gl_Position = vec4(a_pos.x, a_pos.y * u_yflip, a_pos.z, a_pos.w); v_col = a_col; v_uv = a_uv; v_fog = a_fog; }\n";

/* Specialized fragment shaders (Onda 1 V3D 4.2):
 *  - No `discard` in opaque/non-atest variants -> re-enables hardware Early-Z!
 *  - `mediump` (FP16) for color/texture/fog math, `highp` for UVs and `u_mode`. */
enum {
    PROG_NOTEX_NOFOG = 0,
    PROG_MOD_NOFOG,
    PROG_MOD_FOG,
    PROG_MOD_ATEST_GT_NOFOG,
    PROG_MOD_ATEST_GT_FOG,
    PROG_MOD_ATEST,
    PROG_GEN_NOATEST,
    PROG_GEN_ATEST,
#if RGL_SBC
    PROG_WHITE_A,        /* render_gl_white.h */
    PROG_WHITE_FLAT,
#endif
    PROG_COUNT
};

static const char *FS_NOTEX_NOFOG =
    "in mediump vec4 v_col;\n"
    "out mediump vec4 o_col;\n"
    "void main() { o_col = v_col; }\n";

static const char *FS_MOD_NOFOG =
    "uniform sampler2D u_tex;\n"
    "in mediump vec4 v_col;\n"
    "in highp vec2 v_uv;\n"
    "out mediump vec4 o_col;\n"
    "void main() {\n"
    "    o_col = texture(u_tex, v_uv) * v_col;\n"
    "}\n";

static const char *FS_MOD_FOG =
    "uniform sampler2D u_tex;\n"
    "uniform mediump vec3 u_fog;\n"
    "in mediump vec4 v_col;\n"
    "in highp vec2 v_uv;\n"
    "in mediump float v_fog;\n"
    "out mediump vec4 o_col;\n"
    "void main() {\n"
    "    mediump vec4 c = texture(u_tex, v_uv) * v_col;\n"
    "    o_col = vec4(mix(u_fog, c.rgb, v_fog), c.a);\n"
    "}\n";

/* Fast branchless float alpha-test (> / >= / !=0 with mask=0xFF, ta=1, dbl=0). */
static const char *FS_MOD_ATEST_GT_NOFOG =
    "uniform sampler2D u_tex;\n"
    "uniform mediump float u_aref;\n"
    "in mediump vec4 v_col;\n"
    "in highp vec2 v_uv;\n"
    "out mediump vec4 o_col;\n"
    "void main() {\n"
    "    mediump vec4 c = texture(u_tex, v_uv) * v_col;\n"
    "    if (c.a < u_aref) discard;\n"
    "    o_col = c;\n"
    "}\n";

static const char *FS_MOD_ATEST_GT_FOG =
    "uniform sampler2D u_tex;\n"
    "uniform mediump vec3 u_fog;\n"
    "uniform mediump float u_aref;\n"
    "in mediump vec4 v_col;\n"
    "in highp vec2 v_uv;\n"
    "in mediump float v_fog;\n"
    "out mediump vec4 o_col;\n"
    "void main() {\n"
    "    mediump vec4 c = texture(u_tex, v_uv) * v_col;\n"
    "    if (c.a < u_aref) discard;\n"
    "    o_col = vec4(mix(u_fog, c.rgb, v_fog), c.a);\n"
    "}\n";

static const char *FS_MOD_ATEST =
    "uniform sampler2D u_tex;\n"
    "uniform highp ivec4 u_mode;\n"
    "uniform mediump vec3 u_fog;\n"
    "in mediump vec4 v_col;\n"
    "in highp vec2 v_uv;\n"
    "in mediump float v_fog;\n"
    "out mediump vec4 o_col;\n"
    "void main() {\n"
    "    mediump vec4 t = texture(u_tex, v_uv);\n"
    "    mediump float a = (u_mode.x & 2) != 0 ? (t.a * v_col.a) : v_col.a;\n"
    "    highp int m = (u_mode.w >> 8) & 255;\n"
    "    highp int ai = int(a * 255.0 + 0.5) & m;\n"
    "    highp int r = u_mode.w & m;\n"
    "    highp int fn = u_mode.z;\n"
    "    bool pass = fn == 1 || (fn == 2 && ai == r) || (fn == 3 && ai != r) || (fn == 4 && ai < r) ||\n"
    "                (fn == 5 && ai <= r) || (fn == 6 && ai > r) || (fn == 7 && ai >= r);\n"
    "    if (!pass) discard;\n"
    "    mediump vec3 rgb = t.rgb * v_col.rgb;\n"
    "    if ((u_mode.x & 4) != 0) rgb = min(rgb * 2.0, vec3(1.0));\n"
    "    if ((u_mode.x & 8) != 0) rgb = mix(u_fog, rgb, clamp(v_fog, 0.0, 1.0));\n"
    "    o_col = vec4(rgb, a);\n"
    "}\n";

/* General fallback without discard (Early-Z enabled). */
static const char *FS_GEN_NOATEST =
    "uniform sampler2D u_tex;\n"
    "uniform highp ivec4 u_mode;\n"
    "uniform mediump vec3 u_env;\n"
    "uniform mediump vec3 u_fog;\n"
    "in mediump vec4 v_col;\n"
    "in highp vec2 v_uv;\n"
    "in mediump float v_fog;\n"
    "out mediump vec4 o_col;\n"
    "void main() {\n"
    "    mediump vec4 c = v_col;\n"
    "    highp int f = u_mode.x;\n"
    "    if ((f & 32) != 0) { o_col = c; return; }\n"
    "    if ((f & 1) != 0) {\n"
    "        mediump vec4 t = texture(u_tex, v_uv);\n"
    "        bool ta = (f & 2) != 0;\n"
    "        highp int fn = u_mode.y;\n"
    "        mediump vec3 rgb;\n"
    "        mediump float a = c.a;\n"
    "        if (fn == 0)      { rgb = t.rgb * c.rgb; if (ta) a = t.a * c.a; }\n"
    "        else if (fn == 1) { rgb = ta ? mix(c.rgb, t.rgb, t.a) : t.rgb; }\n"
    "        else if (fn == 2) { rgb = mix(c.rgb, u_env, t.rgb); if (ta) a = t.a * c.a; }\n"
    "        else if (fn == 3) { rgb = t.rgb; if (ta) a = t.a; }\n"
    "        else              { rgb = t.rgb + c.rgb; if (ta) a = t.a * c.a; }\n"
    "        if ((f & 4) != 0) rgb *= 2.0;\n"
    "        c = vec4(clamp(rgb, 0.0, 1.0), a);\n"
    "    }\n"
    "    if ((f & 8) != 0) c.rgb = mix(u_fog, c.rgb, clamp(v_fog, 0.0, 1.0));\n"
    "    o_col = c;\n"
    "}\n";

/* Full fallback with alpha-test discard. */
static const char *FS_GEN_ATEST =
    "uniform sampler2D u_tex;\n"
    "uniform highp ivec4 u_mode;\n"
    "uniform mediump vec3 u_env;\n"
    "uniform mediump vec3 u_fog;\n"
    "in mediump vec4 v_col;\n"
    "in highp vec2 v_uv;\n"
    "in mediump float v_fog;\n"
    "out mediump vec4 o_col;\n"
    "void main() {\n"
    "    mediump vec4 c = v_col;\n"
    "    highp int f = u_mode.x;\n"
    "    if ((f & 1) != 0) {\n"
    "        mediump vec4 t = texture(u_tex, v_uv);\n"
    "        bool ta = (f & 2) != 0;\n"
    "        highp int fn = u_mode.y;\n"
    "        mediump vec3 rgb;\n"
    "        mediump float a = c.a;\n"
    "        if (fn == 0)      { rgb = t.rgb * c.rgb; if (ta) a = t.a * c.a; }\n"
    "        else if (fn == 1) { rgb = ta ? mix(c.rgb, t.rgb, t.a) : t.rgb; }\n"
    "        else if (fn == 2) { rgb = mix(c.rgb, u_env, t.rgb); if (ta) a = t.a * c.a; }\n"
    "        else if (fn == 3) { rgb = t.rgb; if (ta) a = t.a; }\n"
    "        else              { rgb = t.rgb + c.rgb; if (ta) a = t.a * c.a; }\n"
    "        if ((f & 4) != 0) rgb *= 2.0;\n"
    "        c = vec4(clamp(rgb, 0.0, 1.0), a);\n"
    "    }\n"
    "    if ((f & 8) != 0) c.rgb = mix(u_fog, c.rgb, clamp(v_fog, 0.0, 1.0));\n"
    "    highp int m = (u_mode.w >> 8) & 255;\n"
    "    highp int a = int(c.a * 255.0 + 0.5) & m;\n"
    "    highp int r = u_mode.w & m;\n"
    "    highp int fn = u_mode.z;\n"
    "    bool pass = fn == 1 || (fn == 2 && a == r) || (fn == 3 && a != r) || (fn == 4 && a < r) ||\n"
    "                (fn == 5 && a <= r) || (fn == 6 && a > r) || (fn == 7 && a >= r);\n"
    "    if (!pass) discard;\n"
    "    o_col = c;\n"
    "}\n";

static const char *VS_BLIT =
    "layout(location = 0) in highp vec4 a_pos;\n"
    "layout(location = 2) in highp vec2 a_uv;\n"
    "out highp vec2 v_uv;\n"
    "void main() { gl_Position = a_pos; v_uv = a_uv; }\n";

static const char *FS_BLIT =
    "uniform sampler2D u_tex;\n"
    "uniform highp ivec4 u_mode;\n"
    "in highp vec2 v_uv;\n"
    "out mediump vec4 o_col;\n"
    "void main() { mediump vec4 t = texture(u_tex, v_uv); o_col = u_mode.x != 0 ? t : vec4(t.rgb, 1.0); }\n";

typedef struct { GLuint fbo, tex, depth; int w, h; GLint filter; } rfb;   /* w, h in real pixels */
typedef struct {
    GLuint prog;
    GLint  u_mode, u_env, u_fog, u_aref, u_yflip;
    int    valid;
    int32_t mode[4];
    float   env[3], fog[3], aref, yflip;
} rprog;

#define VBO_RING 4

static GLuint *g_rtex;        /* texture id -> GL name */
static int     g_nrtex;
static rfb    *g_rfb;         /* framebuffer id -> objects */
static int     g_nrfb;
static rprog   g_progs[PROG_COUNT];
static int     g_cur_prog = -1;
static GLuint  g_blit, g_show_tex, g_ovl_tex, g_cap_fbo, g_cap_tex;
static GLuint  g_vao[VBO_RING], g_vbo[VBO_RING], g_bvao[VBO_RING], g_bvbo[VBO_RING];
static size_t  g_vbo_cap[VBO_RING];
static int     g_vbo_i, g_bvbo_i;
static GLint   g_b_mode;
static int     g_cur_fb_w, g_cur_fb_h;
/* Direct-to-screen (zero-blit) state for the current frame on the render thread. */
static int     g_direct, g_dir_fb, g_dir_ww, g_dir_wh;
static float   g_dir_x0, g_dir_y0, g_dir_w, g_dir_h;

static void *grow(void *p, int *n, int need, size_t one) {
    if (need < *n) return p;
    int m = *n ? *n : 64;
    while (m <= need) m *= 2;
    p = realloc(p, (size_t)m * one);
    if (!p) { fputs("render_gl: out of memory\n", stderr); abort(); }
    memset((uint8_t *)p + (size_t)*n * one, 0, (size_t)(m - *n) * one);
    *n = m;
    return p;
}

static GLuint compile(GLenum type, const char *body) {
    const char *head = g_host.gles
        ? (type == GL_FRAGMENT_SHADER
            ? "#version 300 es\nprecision mediump float;\nprecision highp int;\n"
            : "#version 300 es\nprecision highp float;\nprecision highp int;\n")
        : "#version 330 core\n";
    const char *src[2] = { head, body };
    GLuint s = glCreateShader(type);
    glShaderSource(s, 2, src, NULL);
    glCompileShader(s);
    GLint ok = 0;
    glGetShaderiv(s, GL_COMPILE_STATUS, &ok);
    if (!ok) {
        char log[1024];
        glGetShaderInfoLog(s, sizeof log, NULL, log);
        fprintf(stderr, "render_gl: shader: %s\n", log);
        return 0;
    }
    return s;
}

static GLuint program(const char *vs, const char *fs) {
    const uint64_t fl_t0 = PSP_FL_ON() ? psp_framelog_now_us() : 0;   /* MHFU_FRAMELOG */
    GLuint v = compile(GL_VERTEX_SHADER, vs), f = compile(GL_FRAGMENT_SHADER, fs);
    if (!v || !f) return 0;
    GLuint p = glCreateProgram();
    glAttachShader(p, v);
    glAttachShader(p, f);
    glLinkProgram(p);
    GLint ok = 0;
    glGetProgramiv(p, GL_LINK_STATUS, &ok);
    if (!ok) {
        char log[1024];
        glGetProgramInfoLog(p, sizeof log, NULL, log);
        fprintf(stderr, "render_gl: link: %s\n", log);
        return 0;
    }
    if (fl_t0) psp_framelog_event(PSP_FL_PROG, 0, psp_framelog_now_us() - fl_t0);
    return p;
}

static void vertex_layout(void) {
    glVertexAttribPointer(0, 4, GL_FLOAT, 0, sizeof(gvert), (const void *)offsetof(gvert, x));
    glVertexAttribPointer(1, 4, GL_UNSIGNED_BYTE, 1, sizeof(gvert), (const void *)offsetof(gvert, rgba));
    glVertexAttribPointer(2, 2, GL_FLOAT, 0, sizeof(gvert), (const void *)offsetof(gvert, u));
    glVertexAttribPointer(3, 1, GL_FLOAT, 0, sizeof(gvert), (const void *)offsetof(gvert, fog));
    for (GLuint i = 0; i < 4; i++) glEnableVertexAttribArray(i);
}

static GLuint new_texture(int w, int h, const void *px, GLenum filter) {
    GLuint t;
    glGenTextures(1, &t);
    glBindTexture(GL_TEXTURE_2D, t);
    glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA8, w, h, 0, GL_RGBA, GL_UNSIGNED_BYTE, px);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, (GLint)filter);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, (GLint)filter);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
    return t;
}

static int load_gl(void) {
    int missing = 0;
#define GL_LOAD(ret, name, args) \
    gl##name = (ret (GLCALL *) args)g_host.get_proc(g_host.user, "gl" #name); \
    if (!gl##name) { fprintf(stderr, "render_gl: no gl%s\n", #name); missing++; }
    GL_FUNCS(GL_LOAD)
#undef GL_LOAD
    glClearDepthf = (void (GLCALL *)(GLfloat))g_host.get_proc(g_host.user, "glClearDepthf");
    glClearDepth  = (void (GLCALL *)(double))g_host.get_proc(g_host.user, "glClearDepth");
    glInvalidateFramebuffer = (void (GLCALL *)(GLenum, GLsizei, const GLenum *))g_host.get_proc(g_host.user, "glInvalidateFramebuffer");
    return missing ? -1 : 0;
}

/* The compressed formats this GL takes (PSP_GL_ASTC4x4 | PSP_GL_BC7), for
 * replacements a host transcodes (texture packs). -1 until the GL is up. */
static volatile int g_cformats = -1;
int psp_render_gl_compressed_formats(void) { return g_cformats; }

static void find_formats(void) {
    GLint n = 0;
    int f = 0;
    glGetIntegerv(0x821D /* GL_NUM_EXTENSIONS */, &n);
    for (GLint i = 0; i < n; i++) {
        const char *e = (const char *)glGetStringi(0x1F03 /* GL_EXTENSIONS */, (GLuint)i);
        if (!e) continue;
        if (!strcmp(e, "GL_KHR_texture_compression_astc_ldr")) f |= PSP_GL_ASTC4x4;
        if (!strcmp(e, "GL_ARB_texture_compression_bptc") || !strcmp(e, "GL_EXT_texture_compression_bptc")) f |= PSP_GL_BC7;
    }
    g_cformats = f;
}

#if RGL_SBC
/* A pack's smaller levels (host/ktx2.cpp), so that a distant surface does not
 * read a 512x512 picture: on V3D those cache misses cost more than the shading.
 * Opt-out: MHFU_NO_TEX_MIPS=1. */
#define GL_TEXTURE_MAX_LEVEL_      0x813D
#define GL_MIPMAP_NEAREST_FROM(f) ((f) == GL_LINEAR ? 0x2701 : 0x2700)
static uint8_t *g_rmips;      /* texture id -> levels beyond the first */
static int      g_nrmips;
static void mips_note(int id, int levels) {
    if (levels < 1 && id >= g_nrmips) return;
    g_rmips = (uint8_t *)grow(g_rmips, &g_nrmips, id, sizeof *g_rmips);
    g_rmips[id] = (uint8_t)levels;
}
static GLint mips_min_filter(int id, GLint f) {
    return id < g_nrmips && g_rmips[id] ? GL_MIPMAP_NEAREST_FROM(f) : f;
}
/* The levels after the first, for the texture bound: how many. */
static int mips_upload(int w, int h, GLenum fmt, GLsizei bytes, const void *data) {
    static int off = -1;
    if (off < 0) off = env_flag("PSPRECOMP_NO_TEX_MIPS", "MHFU_NO_TEX_MIPS", "1");
    GLsizei at = ((w + 3) / 4) * ((h + 3) / 4) * 16;
    int l = 0;
    while (!off && at < bytes && (w > 1 || h > 1)) {
        w = w > 1 ? w >> 1 : 1;
        h = h > 1 ? h >> 1 : 1;
        const GLsizei n = ((w + 3) / 4) * ((h + 3) / 4) * 16;
        if (at + n > bytes) break;
        glCompressedTexImage2D(GL_TEXTURE_2D, ++l, fmt, w, h, 0, n, (const uint8_t *)data + at);
        at += n;
    }
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAX_LEVEL_, l);
    return l;
}
/* The whole texture allocated at once, then filled: the driver has nothing to
 * rearrange at its first draw. -1: not done (opt-out MHFU_NO_TEX_STORAGE=1, no
 * such call, or a file with one level), else the levels after the first. */
static int storage_upload(int w, int h, GLenum fmt, GLsizei bytes, const void *data) {
    static void (GLCALL *storage)(GLenum, GLsizei, GLenum, GLsizei, GLsizei);
    static void (GLCALL *sub)(GLenum, GLint, GLint, GLint, GLsizei, GLsizei, GLenum, GLsizei, const void *);
    static int off = -1;
    if (off < 0) {
        storage = (void (GLCALL *)(GLenum, GLsizei, GLenum, GLsizei, GLsizei))g_host.get_proc(g_host.user, "glTexStorage2D");
        sub = (void (GLCALL *)(GLenum, GLint, GLint, GLint, GLsizei, GLsizei, GLenum, GLsizei, const void *))
              g_host.get_proc(g_host.user, "glCompressedTexSubImage2D");
        off = !storage || !sub || env_flag("PSPRECOMP_NO_TEX_STORAGE", "MHFU_NO_TEX_STORAGE", "1") ||
              env_flag("PSPRECOMP_NO_TEX_MIPS", "MHFU_NO_TEX_MIPS", "1");
    }
    if (off) return -1;
    GLsizei at[15], len[15], end = 0;
    int n = 0;
    for (int lw = w, lh = h; n < 15; lw = lw > 1 ? lw >> 1 : 1, lh = lh > 1 ? lh >> 1 : 1) {
        len[n] = ((lw + 3) / 4) * ((lh + 3) / 4) * 16;
        if (end + len[n] > bytes) break;
        at[n] = end;
        end += len[n++];
        if (lw == 1 && lh == 1) break;
    }
    if (n < 2) return -1;
    storage(GL_TEXTURE_2D, n, fmt, w, h);
    for (int l = 0; l < n; l++)
        sub(GL_TEXTURE_2D, l, 0, 0, w >> l ? w >> l : 1, h >> l ? h >> l : 1, fmt, len[l], (const uint8_t *)data + at[l]);
    return n - 1;
}
#else
#define mips_note(id, levels)     ((void)0)
#define mips_min_filter(id, f)    (f)
#endif

static GLuint new_compressed(int id, int w, int h, GLenum fmt, GLsizei bytes, const void *data) {
    GLuint t;
    glGenTextures(1, &t);
    glBindTexture(GL_TEXTURE_2D, t);
#if RGL_SBC
    int more = storage_upload(w, h, fmt, bytes, data);
    if (more < 0) {
        glCompressedTexImage2D(GL_TEXTURE_2D, 0, fmt, w, h, 0, ((w + 3) / 4) * ((h + 3) / 4) * 16, data);
        more = mips_upload(w, h, fmt, bytes, data);
    }
    mips_note(id, more);
#else
    (void)id;
    glCompressedTexImage2D(GL_TEXTURE_2D, 0, fmt, w, h, 0, bytes, data);
#endif
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
    return t;
}

static int pick_prog(const gstate *s, float *aref_out);
#include "render_gl_white.h"   /* Pi: cheaper shaders for white layers */

static int setup(void) {
    if (g_host.init(g_host.user) != 0) return -1;
    if (load_gl() != 0) return -1;
    {   /* which GPU and driver: for reports like issue #6 (AMD only) */
        const char *vn = (const char *)glGetString(0x1F00 /* GL_VENDOR */);
        const char *rn = (const char *)glGetString(0x1F01 /* GL_RENDERER */);
        const char *vs = (const char *)glGetString(0x1F02 /* GL_VERSION */);
        fprintf(stderr, "render_gl: %s / %s / %s\n", vn ? vn : "?", rn ? rn : "?", vs ? vs : "?");
        fprintf(stderr, "render_gl: depth inset %s, uv nudge %s, tbdr_opt=on (invalidate=%s)\n",
                z_inset() ? "on" : "off", uv_nudge() > 0.0f ? "on" : "off",
                glInvalidateFramebuffer ? "yes" : "no");
        fprintf(stderr, "render_gl: 2D filter %s, alpha test %s\n", tex_filter_nearest() ? "nearest" : "game's",
                atest_off() ? "off" : atest_2d_keep() ? "on" : "on (2D alpha>0 skipped)");
    }
    find_formats();
    const char *const fs_list[PROG_COUNT] = {
        FS_NOTEX_NOFOG, FS_MOD_NOFOG, FS_MOD_FOG,
        FS_MOD_ATEST_GT_NOFOG, FS_MOD_ATEST_GT_FOG,
        FS_MOD_ATEST, FS_GEN_NOATEST, FS_GEN_ATEST,
#if RGL_SBC
        FS_WHITE_A, FS_WHITE_FLAT,
#endif
    };
    for (int i = 0; i < PROG_COUNT; i++) {
        GLuint p = program(VS_DRAW, fs_list[i]);
        if (!p) return -1;
        g_progs[i].prog = p;
        glUseProgram(p);
        GLint ut = glGetUniformLocation(p, "u_tex");
        if (ut >= 0) glUniform1i(ut, 0);
        g_progs[i].u_mode = glGetUniformLocation(p, "u_mode");
        g_progs[i].u_env  = glGetUniformLocation(p, "u_env");
        g_progs[i].u_fog  = glGetUniformLocation(p, "u_fog");
        g_progs[i].u_aref  = glGetUniformLocation(p, "u_aref");
        g_progs[i].u_yflip = glGetUniformLocation(p, "u_yflip");
        g_progs[i].valid   = 0;
    }
    white_setup();
    g_cur_prog = -1;

    g_blit = program(VS_BLIT, FS_BLIT);
    if (!g_blit) return -1;
    glUseProgram(g_blit);
    glUniform1i(glGetUniformLocation(g_blit, "u_tex"), 0);
    g_b_mode = glGetUniformLocation(g_blit, "u_mode");

    glGenVertexArrays(VBO_RING, g_vao);
    glGenBuffers(VBO_RING, g_vbo);
    for (int i = 0; i < VBO_RING; i++) {
        glBindVertexArray(g_vao[i]);
        glBindBuffer(GL_ARRAY_BUFFER, g_vbo[i]);
        vertex_layout();
        g_vbo_cap[i] = 0;
    }
    glGenVertexArrays(VBO_RING, g_bvao);
    glGenBuffers(VBO_RING, g_bvbo);
    for (int i = 0; i < VBO_RING; i++) {
        glBindVertexArray(g_bvao[i]);
        glBindBuffer(GL_ARRAY_BUFFER, g_bvbo[i]);
        glBufferData(GL_ARRAY_BUFFER, (GLsizeiptr)(sizeof(gvert) * 4), NULL, GL_STREAM_DRAW);
        vertex_layout();
    }

    glDisable(GL_CULL_FACE);
    if (!g_host.gles) glEnable(GL_DEPTH_CLAMP);   /* the PSP clamps depth rather than clipping it */
    glPixelStorei(GL_UNPACK_ALIGNMENT, 1);
    glPixelStorei(GL_PACK_ALIGNMENT, 1);
    glActiveTexture(GL_TEXTURE0);
    return glGetError() == 0 ? 0 : -1;
}

/* The state of the last draw, so only what changed is set. */
static gstate g_applied;
static int    g_applied_valid;

static int pick_prog(const gstate *s, float *aref_out) {
    const int f = s->mode[0];
    if (f & MODE_CLEAR) return PROG_NOTEX_NOFOG;
    const int fast_mod = (f & MODE_TEX) && s->mode[1] == 0 &&
                         ((f & (MODE_TEXALPHA | MODE_DOUBLE)) == MODE_TEXALPHA);
    if (f & MODE_ATEST) {
        if ((f & MODE_TEX) && s->mode[1] == 0) {
            const int fn = s->mode[2];
            const int m  = (s->mode[3] >> 8) & 255;
            const int r  = s->mode[3] & 255;
            if (fast_mod && m == 255 && (fn == 6 || fn == 7 || (fn == 3 && r == 0))) {
                *aref_out = (fn == 7 ? (float)r - 0.5f : (float)r + 0.5f) / 255.0f;
                return (f & MODE_FOG) ? PROG_MOD_ATEST_GT_FOG : PROG_MOD_ATEST_GT_NOFOG;
            }
            return PROG_MOD_ATEST;
        }
        return PROG_GEN_ATEST;
    }
    if (!(f & MODE_TEX)) {
        if (!(f & MODE_FOG)) return PROG_NOTEX_NOFOG;
        return PROG_GEN_NOATEST;
    }
    if (fast_mod) {
        return (f & MODE_FOG) ? PROG_MOD_FOG : PROG_MOD_NOFOG;
    }
    return PROG_GEN_NOATEST;
}

static void bind_texture(const gstate *s) {
    GLuint t = 0;
    if (s->tex_kind == 1 && s->tex_id < g_nrtex) t = g_rtex[s->tex_id];
    if (s->tex_kind == 2 && s->tex_id < g_nrfb) { t = g_rfb[s->tex_id].tex; g_rfb[s->tex_id].filter = 0; }
    glBindTexture(GL_TEXTURE_2D, t);
    if (!t) return;
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, s->wrap_s);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, s->wrap_t);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, s->tex_kind == 1 ? mips_min_filter(s->tex_id, s->min_f) : s->min_f);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, s->mag_f);
}

static void apply(const gstate *s) {
    const gstate *o = g_applied_valid ? &g_applied : NULL;
    float aref = 0.0f;
    const int pi = white_prog(pick_prog(s, &aref));
    rprog *rp = &g_progs[pi];
    if (g_cur_prog != pi) {
        glUseProgram(rp->prog);
        g_cur_prog = pi;
    }
    if ((s->mode[0] & MODE_TEX) && (!o || !(o->mode[0] & MODE_TEX) || o->tex_kind != s->tex_kind ||
        o->tex_id != s->tex_id || o->wrap_s != s->wrap_s || o->wrap_t != s->wrap_t ||
        o->min_f != s->min_f || o->mag_f != s->mag_f))
        bind_texture(s);
    if (rp->u_mode >= 0 && (!rp->valid || memcmp(rp->mode, s->mode, sizeof s->mode))) {
        glUniform4i(rp->u_mode, s->mode[0], s->mode[1], s->mode[2], s->mode[3]);
        memcpy(rp->mode, s->mode, sizeof s->mode);
    }
    if (rp->u_env >= 0 && (!rp->valid || memcmp(rp->env, s->env, sizeof s->env))) {
        glUniform3f(rp->u_env, s->env[0], s->env[1], s->env[2]);
        memcpy(rp->env, s->env, sizeof s->env);
    }
    if (rp->u_fog >= 0 && (!rp->valid || memcmp(rp->fog, s->fogc, sizeof s->fogc))) {
        glUniform3f(rp->u_fog, s->fogc[0], s->fogc[1], s->fogc[2]);
        memcpy(rp->fog, s->fogc, sizeof s->fogc);
    }
    if (rp->u_aref >= 0 && (!rp->valid || rp->aref != aref)) {
        glUniform1f(rp->u_aref, aref);
        rp->aref = aref;
    }
    const float yf = g_direct ? -1.0f : 1.0f;
    if (rp->u_yflip >= 0 && (!rp->valid || rp->yflip != yf)) {
        glUniform1f(rp->u_yflip, yf);
        rp->yflip = yf;
    }
    white_uniforms();
    rp->valid = 1;
    if (!o || o->blend != s->blend) { if (s->blend) glEnable(GL_BLEND); else glDisable(GL_BLEND); }
    if (s->blend) {
        if (!o || o->bsrc != s->bsrc || o->bdst != s->bdst || !o->blend)
            glBlendFuncSeparate((GLenum)s->bsrc, (GLenum)s->bdst, GL_ONE, GL_ZERO);   /* alpha: the source's */
        if (!o || o->beq != s->beq || !o->blend) glBlendEquationSeparate((GLenum)s->beq, GL_FUNC_ADD);
        if (!o || memcmp(o->bcol, s->bcol, sizeof s->bcol) || !o->blend)
            glBlendColor(s->bcol[0], s->bcol[1], s->bcol[2], s->bcol[3]);
    }
    const int dt = depth_test_on(s), odt = o ? depth_test_on(o) : -1;
    if (odt != dt) { if (dt) glEnable(GL_DEPTH_TEST); else glDisable(GL_DEPTH_TEST); }
    if (dt && (!o || o->depth_func != s->depth_func || !odt)) glDepthFunc((GLenum)s->depth_func);
    if (!o || o->depth_mask != s->depth_mask) glDepthMask((GLboolean)s->depth_mask);
    if (!o || o->cull_mode != s->cull_mode) {
        if (s->cull_mode) {
            glEnable(GL_CULL_FACE);
            glFrontFace(((s->cull_mode == 2) ^ g_direct) ? GL_CW : GL_CCW);
        } else {
            glDisable(GL_CULL_FACE);
        }
    }
    if (!o || memcmp(o->cmask, s->cmask, sizeof s->cmask))
        glColorMask((GLboolean)s->cmask[0], (GLboolean)s->cmask[1], (GLboolean)s->cmask[2], (GLboolean)s->cmask[3]);
    if (!o || memcmp(o->sc, s->sc, sizeof s->sc)) {
        if (g_direct) {
            const float sxk = g_dir_w / (float)SW, syk = g_dir_h / (float)SH;
            const int bx0 = (int)floorf(g_dir_x0 + 0.5f), bx1 = (int)floorf(g_dir_x0 + g_dir_w + 0.5f);
            const int by0 = (int)floorf(g_dir_y0 + 0.5f), by1 = (int)floorf(g_dir_y0 + g_dir_h + 0.5f);
            int x0 = (int)floorf(g_dir_x0 + (float)s->sc[0] * sxk + 0.5f);
            int x1 = (int)floorf(g_dir_x0 + (float)(s->sc[0] + s->sc[2]) * sxk + 0.5f);
            int y0 = (int)floorf(g_dir_y0 + (float)s->sc[1] * syk + 0.5f);
            int y1 = (int)floorf(g_dir_y0 + (float)(s->sc[1] + s->sc[3]) * syk + 0.5f);
            if (x0 < bx0) x0 = bx0;
            if (x1 > bx1) x1 = bx1;
            if (y0 < by0) y0 = by0;
            if (y1 > by1) y1 = by1;
            glScissor(x0, g_dir_wh - y1, x1 > x0 ? x1 - x0 : 0, y1 > y0 ? y1 - y0 : 0);
        } else {
            glScissor(s->sc[0] * g_scale, s->sc[1] * g_scale, s->sc[2] * g_scale, s->sc[3] * g_scale);
        }
    }
    g_applied = *s;
    g_applied_valid = 1;
}

static int use_depth24(void) {
    static int v = -1;
    if (v < 0) { const char *e = getenv("MHFU_DEPTH24"); v = (e && *e == '1') ? 1 : 0; }
    return v;
}

static void fb_new(int id, int w, int h) {
    g_rfb = (rfb *)grow(g_rfb, &g_nrfb, id, sizeof *g_rfb);
    rfb *f = &g_rfb[id];
    f->w = w * g_scale;
    f->h = h * g_scale;
    f->filter = GL_LINEAR;
    f->tex = new_texture(f->w, f->h, NULL, GL_LINEAR);
    glGenRenderbuffers(1, &f->depth);
    glBindRenderbuffer(GL_RENDERBUFFER, f->depth);
    const int d24 = use_depth24();
    glRenderbufferStorage(GL_RENDERBUFFER, d24 ? GL_DEPTH24_STENCIL8 : GL_DEPTH_COMPONENT16, f->w, f->h);
    glGenFramebuffers(1, &f->fbo);
    glBindFramebuffer(GL_FRAMEBUFFER, f->fbo);
    glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, f->tex, 0);
    glFramebufferRenderbuffer(GL_FRAMEBUFFER, d24 ? GL_DEPTH_STENCIL_ATTACHMENT : GL_DEPTH_ATTACHMENT,
                              GL_RENDERBUFFER, f->depth);
    if (glCheckFramebufferStatus(GL_FRAMEBUFFER) != GL_FRAMEBUFFER_COMPLETE)
        fprintf(stderr, "render_gl: framebuffer %d (%dx%d) incomplete\n", id, w, h);
    glDisable(GL_SCISSOR_TEST);
    glColorMask(1, 1, 1, 1);
    glDepthMask(1);
    glClearColor(0, 0, 0, 0);
    glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT | (d24 ? GL_STENCIL_BUFFER_BIT : 0));
    glEnable(GL_SCISSOR_TEST);
    g_applied_valid = 0;
    g_cur_fb_w = g_cur_fb_h = 0;
}

static void fb_free(int id) {
    if (id >= g_nrfb || !g_rfb[id].fbo) return;
    rfb *f = &g_rfb[id];
    glDeleteFramebuffers(1, &f->fbo);
    glDeleteTextures(1, &f->tex);
    glDeleteRenderbuffers(1, &f->depth);
    memset(f, 0, sizeof *f);
}

/* Set when fb_bind() has just TLB-cleared the whole letterboxed window and nothing has
 * been drawn since: the game's first full-screen clear can then clear depth unscissored
 * (Mesa keeps it a TLB clear instead of an ALWAYS-depth quad that disables early-Z for
 * the whole frame). Opt-out: MHFU_FULL_CLEAR=0. Linux ARM64 boards only. */
static int g_dir_fresh;
static int full_clear_enabled(void) {
    static int on = -1;
    if (on < 0) { const char *e = getenv("MHFU_FULL_CLEAR"); on = RGL_SBC && !(e && *e == '0'); }
    return on;
}

static void fb_bind(int id) {
    g_dir_fresh = 0;
    if (id >= g_nrfb || !g_rfb[id].fbo) return;
    if (g_direct && id == g_dir_fb) {
        const int psp_w = g_rfb[id].w / g_scale;
        const int psp_h = g_rfb[id].h / g_scale;
        const int ix0 = (int)floorf(g_dir_x0 + 0.5f);
        const int iy0 = (int)floorf(g_dir_y0 + 0.5f);
        const int vw = (int)floorf(g_dir_w * (float)psp_w / (float)SW + 0.5f);
        const int vh = (int)floorf(g_dir_h * (float)psp_h / (float)SH + 0.5f);
        const int vy = g_dir_wh - iy0 - vh;
        glBindFramebuffer(GL_FRAMEBUFFER, 0);
        glViewport(ix0, vy, vw, vh);
        /* Invalidate old window tiles (and keep letterbox bars black) before scene draws. */
        if (ix0 > 0 || iy0 > 0 || (int)floorf(g_dir_w + 0.5f) < g_dir_ww || (int)floorf(g_dir_h + 0.5f) < g_dir_wh) {
            glDisable(GL_SCISSOR_TEST);
            glColorMask(1, 1, 1, 1);
            glDepthMask(1);
            glClearColor(0, 0, 0, 1);
            glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);
            g_dir_fresh = 1;
        }
        glEnable(GL_SCISSOR_TEST);
        g_cur_fb_w = g_rfb[id].w;
        g_cur_fb_h = g_rfb[id].h;
        g_applied_valid = 0;
        return;
    }
    glBindFramebuffer(GL_FRAMEBUFFER, g_rfb[id].fbo);
    glViewport(0, 0, g_rfb[id].w, g_rfb[id].h);
    glEnable(GL_SCISSOR_TEST);
    g_cur_fb_w = g_rfb[id].w;
    g_cur_fb_h = g_rfb[id].h;
}

/* A textured rectangle in window pixels (y down), for presenting. */
static void blit_quad(float x0, float y0, float x1, float y1, int ww, int wh,
                      float u0, float v0, float u1, float v1) {
    gvert q[4];
    memset(q, 0, sizeof q);
    const float X0 = x0 / (float)ww * 2 - 1, X1 = x1 / (float)ww * 2 - 1;
    const float Y0 = 1 - y0 / (float)wh * 2, Y1 = 1 - y1 / (float)wh * 2;
    q[0].x = X0; q[0].y = Y0; q[0].u = u0; q[0].v = v0;
    q[1].x = X1; q[1].y = Y0; q[1].u = u1; q[1].v = v0;
    q[2].x = X0; q[2].y = Y1; q[2].u = u0; q[2].v = v1;
    q[3].x = X1; q[3].y = Y1; q[3].u = u1; q[3].v = v1;
    for (int i = 0; i < 4; i++) q[i].w = 1;
    g_bvbo_i = (g_bvbo_i + 1) & (VBO_RING - 1);
    glBindVertexArray(g_bvao[g_bvbo_i]);
    glBindBuffer(GL_ARRAY_BUFFER, g_bvbo[g_bvbo_i]);
    glBufferSubData(GL_ARRAY_BUFFER, 0, (GLsizeiptr)sizeof q, q);
    glDrawArrays(GL_TRIANGLE_STRIP, 0, 4);
}

/* Keep a 480x272 copy of what was shown, for psp_display_capture(). */
static void capture(GLuint src_fbo, int sw, int sh, const uint32_t *pixels) {
    host_mutex_lock(&g_m);
    const int want = g_want_capture;
    host_mutex_unlock(&g_m);
    if (!want) return;
    static uint32_t buf[SW * SH];
    if (pixels) {
        memcpy(buf, pixels, sizeof buf);
    } else {
        if (!g_cap_fbo) {
            g_cap_tex = new_texture(SW, SH, NULL, GL_NEAREST);
            glGenFramebuffers(1, &g_cap_fbo);
            glBindFramebuffer(GL_FRAMEBUFFER, g_cap_fbo);
            glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, g_cap_tex, 0);
        }
        if (src_fbo == 0 && g_direct) {
            const int ix0 = (int)floorf(g_dir_x0 + 0.5f);
            const int iy0 = (int)floorf(g_dir_y0 + 0.5f);
            const int iw  = (int)floorf(g_dir_w + 0.5f);
            const int ih  = (int)floorf(g_dir_h + 0.5f);
            glBindFramebuffer(GL_READ_FRAMEBUFFER, 0);
            glBindFramebuffer(GL_DRAW_FRAMEBUFFER, g_cap_fbo);
            glBlitFramebuffer(ix0, g_dir_wh - iy0, ix0 + iw, g_dir_wh - iy0 - ih,
                              0, 0, SW, SH, GL_COLOR_BUFFER_BIT, GL_LINEAR);
        } else {
            glBindFramebuffer(GL_READ_FRAMEBUFFER, src_fbo);
            glBindFramebuffer(GL_DRAW_FRAMEBUFFER, g_cap_fbo);
            glBlitFramebuffer(0, 0, sw, sh, 0, 0, SW, SH, GL_COLOR_BUFFER_BIT, GL_LINEAR);
        }
        glBindFramebuffer(GL_FRAMEBUFFER, g_cap_fbo);
        glReadPixels(0, 0, SW, SH, GL_RGBA, GL_UNSIGNED_BYTE, buf);
        glBindFramebuffer(GL_FRAMEBUFFER, 0);
    }
    host_mutex_lock(&g_m);
    memcpy(g_capture, buf, sizeof buf);
    g_have_capture = 1;
    host_mutex_unlock(&g_m);
}

static volatile int g_stretch;      /* psp_render_gl_set_stretch */

static void perf_on_present(void);
static inline int perf_enabled(void);
static uint64_t g_pf_scene_us;
static uint64_t g_fl_t0;      /* MHFU_FRAMELOG: start of the picture being played (render thread) */
static int      g_fl_between;

static void show_black(void) {
    glBindFramebuffer(GL_FRAMEBUFFER, 0);
    glDisable(GL_SCISSOR_TEST);
    glColorMask(1, 1, 1, 1);
    glClearColor(0, 0, 0, 1);
    glClear(GL_COLOR_BUFFER_BIT);
}

static void present(const c_present *c) {
    int ww = 0, wh = 0;
    if (g_direct) { ww = g_dir_ww; wh = g_dir_wh; }
    else g_host.size(g_host.user, &ww, &wh);
    if (ww <= 0 || wh <= 0) { free(c->pixels); return; }

    /* TBDR optimization: discard transient depth of the FBO we just
     * finished rendering so V3D never stores depth back to LPDDR4. */
    if (g_cur_fb_h && glInvalidateFramebuffer) {
        const GLenum inv_att = g_direct ? GL_DEPTH
                             : (use_depth24() ? GL_DEPTH_STENCIL_ATTACHMENT : GL_DEPTH_ATTACHMENT);
        glInvalidateFramebuffer(GL_FRAMEBUFFER, 1, &inv_att);
    }

    /* Once in 256 frames: a driver that ran out of memory says so only here
     * (low-end phones then draw black or lose textures, then get killed). */
    static unsigned shown;
    if ((++shown & 255) == 0) {
        GLenum e;
        int n = 0;
        while ((e = glGetError()) != 0 && n++ < 8)
            fprintf(stderr, "render_gl: GL error 0x%04X%s\n", (unsigned)e,
                    e == 0x0505 ? " (out of GPU memory)" : "");
    }

    if (g_direct) {
        if (c->black) scene_show(c->black, ww, wh);
        capture(0, 0, 0, NULL);
        free(c->pixels);
        g_hud_k = g_stretch && (float)ww * SH > (float)wh * SW ? ((float)SW * (float)wh) / ((float)SH * (float)ww) : 1.0f;
        if (perf_enabled() >= 2) {
            const uint64_t ts0 = host_deadline_us();
            glFinish();
            g_pf_scene_us = host_deadline_us() - ts0;
        }
        glBindFramebuffer(GL_FRAMEBUFFER, 0);
        glViewport(0, 0, ww, wh);
        glDisable(GL_SCISSOR_TEST);
        glDisable(GL_DEPTH_TEST);
        glDisable(GL_CULL_FACE);
        glDisable(GL_BLEND);
        glColorMask(1, 1, 1, 1);
    } else {
        GLuint src_tex = 0, src_fbo = 0;
        rfb *f_src = NULL;
        float u1 = 1, v1 = 1;
        if (c->fb >= 0 && c->fb < g_nrfb && g_rfb[c->fb].fbo) {
            f_src = &g_rfb[c->fb];
            src_tex = f_src->tex;
            src_fbo = f_src->fbo;
            u1 = (float)(SW * g_scale) / (float)f_src->w;
            v1 = (float)(SH * g_scale) / (float)f_src->h;
        } else if (c->pixels) {
            if (!g_show_tex) g_show_tex = new_texture(SW, SH, NULL, GL_LINEAR);
            glBindTexture(GL_TEXTURE_2D, g_show_tex);
            glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA8, SW, SH, 0, GL_RGBA, GL_UNSIGNED_BYTE, c->pixels);
            src_tex = g_show_tex;
        }
        if (src_tex) capture(src_fbo, SW * g_scale, SH * g_scale, src_fbo ? NULL : c->pixels);
        free(c->pixels);

        if (perf_enabled() >= 2) {
            const uint64_t ts0 = host_deadline_us();
            glFinish();
            g_pf_scene_us = host_deadline_us() - ts0;
        }

        glBindFramebuffer(GL_FRAMEBUFFER, 0);
        glViewport(0, 0, ww, wh);
        glDisable(GL_SCISSOR_TEST);
        glDisable(GL_DEPTH_TEST);
        glDisable(GL_CULL_FACE);
        glDisable(GL_BLEND);
        glColorMask(1, 1, 1, 1);

        int blitted = 0;
        if (src_tex) {
            /* Letterboxed at the PSP's aspect, or stretched over the window. */
            g_hud_k = g_stretch && (float)ww * SH > (float)wh * SW ? ((float)SW * (float)wh) / ((float)SH * (float)ww) : 1.0f;
            float w = (float)ww, h = w * SH / SW;
            if (g_stretch) h = (float)wh;
            else if (h > (float)wh) { h = (float)wh; w = h * SW / SH; }
            const float x0 = ((float)ww - w) / 2, y0 = ((float)wh - h) / 2;
            static int use_fb_blit = -1, force_nearest = -1;
            if (use_fb_blit < 0) { const char *e = getenv("MHFU_BLIT_FB"); use_fb_blit = !(e && *e == '0'); }
            if (force_nearest < 0) { const char *e = getenv("MHFU_BLIT_NEAREST"); force_nearest = (e && *e == '1') ? 1 : 0; }
            const int exact_1to1 = force_nearest || ((int)(w + 0.5f) == SW * g_scale && (int)(h + 0.5f) == SH * g_scale);
            if (use_fb_blit && src_fbo && x0 == 0.0f && y0 == 0.0f && (int)(w + 0.5f) == ww && (int)(h + 0.5f) == wh) {
                glBindFramebuffer(GL_READ_FRAMEBUFFER, src_fbo);
                glBindFramebuffer(GL_DRAW_FRAMEBUFFER, 0);
                if (glInvalidateFramebuffer) {   /* the whole window is overwritten: skip loading its tiles */
                    static const GLenum inv_win[] = { GL_COLOR };
                    glInvalidateFramebuffer(GL_DRAW_FRAMEBUFFER, 1, inv_win);
                }
                glBlitFramebuffer(0, SH * g_scale, SW * g_scale, 0, 0, 0, ww, wh,
                                  GL_COLOR_BUFFER_BIT, exact_1to1 ? GL_NEAREST : GL_LINEAR);
                glBindFramebuffer(GL_FRAMEBUFFER, 0);
                blitted = 1;
            }
            if (!blitted) {
                glClearColor(0, 0, 0, 1);
                glClear(GL_COLOR_BUFFER_BIT);
                glUseProgram(g_blit);
                g_cur_prog = -1;
                glBindTexture(GL_TEXTURE_2D, src_tex);
                if (f_src) {
                    /* Exact 1:1 blit uses GL_NEAREST (1 TMU tap vs 4 bilinear taps). */
                    const GLint want_f = exact_1to1 ? GL_NEAREST : GL_LINEAR;
                    if (f_src->filter != want_f) {
                        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, want_f);
                        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, want_f);
                        f_src->filter = want_f;
                    }
                }
                glUniform4i(g_b_mode, 0, 0, 0, 0);
                blit_quad(x0, y0, x0 + w, y0 + h, ww, wh, 0, 0, u1, v1);
            }
        } else {
            glClearColor(0, 0, 0, 1);
            glClear(GL_COLOR_BUFFER_BIT);
        }
    }

    if (c->black && !g_direct) scene_show(c->black, ww, wh);

    host_mutex_lock(&g_m);
    if (g_ovl_dirty) {
        if (g_ovl) {
            if (!g_ovl_tex) g_ovl_tex = new_texture(1, 1, NULL, GL_NEAREST);
            glBindTexture(GL_TEXTURE_2D, g_ovl_tex);
            glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA8, g_ovl_w, g_ovl_h, 0, GL_RGBA, GL_UNSIGNED_BYTE, g_ovl);
            /* Pixel for pixel stays sharp; scaled up, filtered. */
            const GLint f = g_ovl_dw == g_ovl_w && g_ovl_dh == g_ovl_h ? GL_NEAREST : GL_LINEAR;
            glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, f);
            glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, f);
        }
        g_ovl_dirty = 0;
    }
    const int ow = g_ovl ? g_ovl_dw : 0, oh = g_ovl ? g_ovl_dh : 0;
    host_mutex_unlock(&g_m);
    if (ow && g_ovl_tex) {
        glUseProgram(g_blit);
        g_cur_prog = -1;
        glEnable(GL_BLEND);
        glBlendFuncSeparate(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA, GL_ONE, GL_ZERO);
        glBlendEquationSeparate(GL_FUNC_ADD, GL_FUNC_ADD);
        glBindTexture(GL_TEXTURE_2D, g_ovl_tex);
        glUniform4i(g_b_mode, 1, 0, 0, 0);
        blit_quad(0, 0, (float)ow, (float)oh, ww, wh, 0, 0, 1, 1);
        glDisable(GL_BLEND);
    }

    perf_on_present();
    if (PSP_FL_ON()) {                  /* MHFU_FRAMELOG: no glFinish, so the pacing stays the real one */
        const uint64_t t_sw = psp_framelog_now_us();
        g_host.swap(g_host.user);
        const uint64_t t_end = psp_framelog_now_us();
        psp_framelog_render_swap(g_fl_between, g_fl_t0 ? t_sw - g_fl_t0 : 0, t_end - t_sw);
        g_fl_t0 = 0;
    } else {
        g_host.swap(g_host.user);
    }
    glBindVertexArray(g_vao[g_vbo_i]);
    glBindBuffer(GL_ARRAY_BUFFER, g_vbo[g_vbo_i]);
    g_cur_prog = -1;
    g_applied_valid = 0;
}

/* Opt-in per-frame CPU/GPU telemetry (MHFU_PERF=1 or 2): zero overhead when off. */
static int      g_perf_on = -1;
static uint64_t g_perf_t0, g_perf_last_present;
static uint64_t g_perf_n, g_perf_frame_us, g_perf_frame_max;
static uint64_t g_perf_ge_us, g_perf_gl_us, g_perf_gpu_us, g_perf_scene_us, g_perf_dir;
static uint64_t g_perf_draws, g_perf_verts, g_perf_tex, g_perf_fbo, g_perf_clears, g_perf_ez, g_perf_cull;
static uint64_t g_perf_prog_d[PROG_COUNT], g_perf_prog_v[PROG_COUNT];
static uint64_t g_perf_at_blend_noz, g_perf_at_dbl, g_perf_at_nota;
static uint32_t g_pf_draws, g_pf_verts, g_pf_tex, g_pf_fbo, g_pf_clears, g_pf_ez, g_pf_cull;

static inline int perf_enabled(void) {
    if (g_perf_on < 0) { const char *e = getenv("MHFU_PERF"); g_perf_on = (e && *e >= '1' && *e <= '9') ? (*e - '0') : 0; }
    return g_perf_on;
}

#include "render_gl_perfmon.h"   /* Pi: V3D performance counters (MHFU_PERF=3) */

static void perf_on_present(void) {
    const int pmode = perf_enabled();
    if (!pmode) return;
    if (pmode >= 3) pm_frame_end();
    const uint64_t t_sub = host_deadline_us();
    glFinish();
    const uint64_t t_fin = host_deadline_us();
    if (pmode >= 3) pm_frame_next();
    const uint64_t gl_us = g_perf_t0 ? (t_sub - g_perf_t0 - g_pf_scene_us) : 0;
    const uint64_t gpu_us = (t_fin - t_sub) + g_pf_scene_us;
    const uint64_t ge_us = psp_ge_perf_take_us();
    if (g_perf_last_present) {
        const uint64_t dt = t_fin - g_perf_last_present;
        g_perf_frame_us += dt;
        if (dt > g_perf_frame_max) g_perf_frame_max = dt;
    }
    g_perf_last_present = t_fin;
    g_perf_ge_us    += ge_us;
    g_perf_gl_us    += gl_us;
    g_perf_gpu_us   += gpu_us;
    g_perf_scene_us += g_pf_scene_us;
    g_perf_draws    += g_pf_draws;
    g_perf_verts    += g_pf_verts;
    g_perf_tex      += g_pf_tex;
    g_perf_fbo      += g_pf_fbo;
    g_perf_clears   += g_pf_clears;
    g_perf_ez       += g_pf_ez;
    g_perf_cull     += g_pf_cull;
    g_pf_scene_us = 0;
    g_perf_n++;
    if (g_perf_n >= 60) {
        const double n = (double)g_perf_n;
        const double frame_ms = (double)g_perf_frame_us / (n * 1000.0);
        const double fps = frame_ms > 0.0 ? 1000.0 / frame_ms : 0.0;
        const double ge_ms = (double)g_perf_ge_us / (n * 1000.0);
        const double gl_ms = (double)g_perf_gl_us / (n * 1000.0);
        const double gpu_ms = (double)g_perf_gpu_us / (n * 1000.0);
        const double ez_pct = g_perf_draws ? 100.0 * (double)g_perf_ez / (double)g_perf_draws : 100.0;
        const double cull_pct = g_perf_draws ? 100.0 * (double)g_perf_cull / (double)g_perf_draws : 0.0;
        fprintf(stderr,
                "[PERF] fps=%5.1f | frame=%5.2f ms (max %5.2f) | ge_cpu=%5.2f ms | "
                "gl_cpu=%5.2f ms | gpu_wait=%5.2f ms (gl+gpu=%5.2f ms) | "
                "draws=%4.0f verts=%6.0f tex=%4.1f fbo=%3.1f clr=%3.1f ez=%3.0f%% cull=%3.0f%%\n",
                fps, frame_ms, (double)g_perf_frame_max / 1000.0,
                ge_ms, gl_ms, gpu_ms, gl_ms + gpu_ms,
                (double)g_perf_draws / n, (double)g_perf_verts / n,
                (double)g_perf_tex / n, (double)g_perf_fbo / n,
                (double)g_perf_clears / n, ez_pct, cull_pct);
        if (pmode >= 2) {
            const double sc_ms = (double)g_perf_scene_us / (n * 1000.0);
            fprintf(stderr,
                    "[PERF2] scene_gpu=%5.2f ms | blit_gpu=%5.2f ms | dir=%3.0f%% | progs(d/v): "
                    "notex=%.0f/%.0f mod=%.0f/%.0f modfog=%.0f/%.0f atgt=%.0f/%.0f atgtfog=%.0f/%.0f "
                    "modat=%.0f/%.0f gen=%.0f/%.0f genat=%.0f/%.0f | at_v: b_noz=%.0f dbl=%.0f nota=%.0f\n",
                    sc_ms, gpu_ms - sc_ms, 100.0 * (double)g_perf_dir / n,
                    (double)g_perf_prog_d[0]/n, (double)g_perf_prog_v[0]/n,
                    (double)g_perf_prog_d[1]/n, (double)g_perf_prog_v[1]/n,
                    (double)g_perf_prog_d[2]/n, (double)g_perf_prog_v[2]/n,
                    (double)g_perf_prog_d[3]/n, (double)g_perf_prog_v[3]/n,
                    (double)g_perf_prog_d[4]/n, (double)g_perf_prog_v[4]/n,
                    (double)g_perf_prog_d[5]/n, (double)g_perf_prog_v[5]/n,
                    (double)g_perf_prog_d[6]/n, (double)g_perf_prog_v[6]/n,
                    (double)g_perf_prog_d[7]/n, (double)g_perf_prog_v[7]/n,
                    (double)g_perf_at_blend_noz/n, (double)g_perf_at_dbl/n, (double)g_perf_at_nota/n);
            white_report(g_perf_prog_d, g_perf_prog_v, n);
            memset(g_perf_prog_d, 0, sizeof g_perf_prog_d);
            memset(g_perf_prog_v, 0, sizeof g_perf_prog_v);
            g_perf_at_blend_noz = g_perf_at_dbl = g_perf_at_nota = 0;
            if (pmode >= 3) pm_report();
        }
        fflush(stderr);
        g_perf_n = g_perf_frame_us = g_perf_frame_max = 0;
        g_perf_ge_us = g_perf_gl_us = g_perf_gpu_us = g_perf_scene_us = g_perf_dir = 0;
        g_perf_draws = g_perf_verts = g_perf_tex = g_perf_fbo = g_perf_clears = g_perf_ez = g_perf_cull = 0;
    }
    g_perf_t0 = 0;
}

/* Convert a uniform-color/depth PSP clear draw (MODE_CLEAR) into a hardware
 * glClear() so TBDR GPUs (VideoCore VI / V3D) skip reloading old tiles from RAM. */
static int try_hw_clear(const c_draw *c, const gbuf *vtx, int between) {
    if (c->s.mode[0] != MODE_CLEAR) return 0;
    const uint32_t first = between ? c->bfirst : c->first;
    const uint32_t count = between ? c->bcount : c->count;
    if (!count || (count % 3) != 0) return 0;
    if ((size_t)(first + count) * sizeof(gvert) > vtx->n) return 0;
    const gvert *gv = (const gvert *)vtx->p + first;
    const uint32_t rgba0 = gv[0].rgba;
    const float z0 = gv[0].z;
    float min_x = gv[0].x, max_x = gv[0].x, min_y = gv[0].y, max_y = gv[0].y;
    for (uint32_t i = 0; i < count; i++) {
        if (gv[i].rgba != rgba0 || gv[i].z != z0 || gv[i].w != 1.0f) return 0;
        if (gv[i].x < min_x) min_x = gv[i].x;
        if (gv[i].x > max_x) max_x = gv[i].x;
        if (gv[i].y < min_y) min_y = gv[i].y;
        if (gv[i].y > max_y) max_y = gv[i].y;
    }
    float area = 0.0f;
    for (uint32_t i = 0; i < count; i += 3) {
        const gvert *a = &gv[i], *b = &gv[i + 1], *d = &gv[i + 2];
        area += 0.5f * fabsf((b->x - a->x) * (d->y - a->y) - (d->x - a->x) * (b->y - a->y));
    }
    const float box = (max_x - min_x) * (max_y - min_y);
    if (box <= 0.0f || fabsf(area - box) > 1e-2f) return 0;

    const float fw = (float)g_cur_fb_w, fh = (float)g_cur_fb_h;
    int rx0 = (int)floorf((min_x + 1.0f) * 0.5f * fw + 0.5f);
    int rx1 = (int)floorf((max_x + 1.0f) * 0.5f * fw + 0.5f);
    int ry0 = (int)floorf((min_y + 1.0f) * 0.5f * fh + 0.5f);
    int ry1 = (int)floorf((max_y + 1.0f) * 0.5f * fh + 0.5f);
    const int sx0 = c->s.sc[0] * g_scale, sy0 = c->s.sc[1] * g_scale;
    const int sx1 = sx0 + c->s.sc[2] * g_scale, sy1 = sy0 + c->s.sc[3] * g_scale;
    if (rx0 < sx0) rx0 = sx0;
    if (ry0 < sy0) ry0 = sy0;
    if (rx1 > sx1) rx1 = sx1;
    if (ry1 > sy1) ry1 = sy1;
    if (rx1 <= rx0 || ry1 <= ry0) return 1;

    const int vis_w = (g_cur_fb_w >= SW * g_scale) ? SW * g_scale : g_cur_fb_w;
    const int full = (rx0 <= 0 && ry0 <= 0 && rx1 >= vis_w && ry1 >= g_cur_fb_h);
    int disable_sc = 0, split = 0;
    if (g_direct) {
        const float sxk = g_dir_w / (float)(SW * g_scale), syk = g_dir_h / (float)(SH * g_scale);
        const int bx0 = (int)floorf(g_dir_x0 + 0.5f), bx1 = (int)floorf(g_dir_x0 + g_dir_w + 0.5f);
        const int by0 = (int)floorf(g_dir_y0 + 0.5f), by1 = (int)floorf(g_dir_y0 + g_dir_h + 0.5f);
        int wx0 = (int)floorf(g_dir_x0 + (float)rx0 * sxk + 0.5f);
        int wx1 = (int)floorf(g_dir_x0 + (float)rx1 * sxk + 0.5f);
        int wy0 = (int)floorf(g_dir_y0 + (float)ry0 * syk + 0.5f);
        int wy1 = (int)floorf(g_dir_y0 + (float)ry1 * syk + 0.5f);
        if (wx0 < bx0) wx0 = bx0;
        if (wx1 > bx1) wx1 = bx1;
        if (wy0 < by0) wy0 = by0;
        if (wy1 > by1) wy1 = by1;
        if (wx1 <= wx0 || wy1 <= wy0) return 1;
        disable_sc = (full && bx0 == 0 && by0 == 0 && bx1 == g_dir_ww && by1 == g_dir_wh);
        if (disable_sc) glDisable(GL_SCISSOR_TEST);
        else { glEnable(GL_SCISSOR_TEST); glScissor(wx0, g_dir_wh - wy1, wx1 - wx0, wy1 - wy0); }
        /* Letterboxed full-screen clear right after fb_bind()'s window clear: depth
         * outside the game area is never tested (every draw is scissored into it). */
        split = !disable_sc && full && g_dir_fresh && c->s.depth_mask && full_clear_enabled();
    } else {
        disable_sc = full;
        if (disable_sc) glDisable(GL_SCISSOR_TEST);
        else { glEnable(GL_SCISSOR_TEST); glScissor(rx0, ry0, rx1 - rx0, ry1 - ry0); }
    }

    GLbitfield bits = 0;
    if (c->s.cmask[0] || c->s.cmask[1] || c->s.cmask[2] || c->s.cmask[3]) {
        /* If clearing full-screen RGB without alpha, also clear alpha to 1.0 so
         * V3D triggers a full TLB fast clear (no RGBA8 reload from LPDDR4). */
        const GLboolean ca = (full && c->s.cmask[0] && c->s.cmask[1] && c->s.cmask[2]) ? 1 : (GLboolean)c->s.cmask[3];
        glColorMask((GLboolean)c->s.cmask[0], (GLboolean)c->s.cmask[1], (GLboolean)c->s.cmask[2], ca);
        glClearColor((float)(rgba0 & 0xFF) / 255.0f,
                     (float)((rgba0 >> 8) & 0xFF) / 255.0f,
                     (float)((rgba0 >> 16) & 0xFF) / 255.0f,
                     (float)((rgba0 >> 24) & 0xFF) / 255.0f);
        bits |= GL_COLOR_BUFFER_BIT;
    }
    if (c->s.depth_mask) {
        glDepthMask(1);
        float dz = (z0 + 1.0f) * 0.5f;
        if (dz < 0.0f) dz = 0.0f;
        if (dz > 1.0f) dz = 1.0f;
        if (glClearDepthf) glClearDepthf(dz);
        else if (glClearDepth) glClearDepth((double)dz);
        /* Clear stencil together with depth only when packed D24S8 is active. */
        const int has_stencil = g_direct ? !g_host.gles : use_depth24();
        bits |= GL_DEPTH_BUFFER_BIT | (has_stencil ? GL_STENCIL_BUFFER_BIT : 0);
    }
    if (split) {
        /* Depth, plus the color when it is the bars' black, over the whole window:
         * a TLB clear. Any other color stays scissored and color-only (depth test
         * off: Mesa's clear quad then leaves the job's early-Z alone). */
        const GLbitfield whole = (rgba0 & 0x00FFFFFFu) == 0 ? bits : (bits & ~(GLbitfield)GL_COLOR_BUFFER_BIT);
        glDisable(GL_SCISSOR_TEST);
        glClear(whole);
        glEnable(GL_SCISSOR_TEST);
        if (bits & ~whole) { glClear(bits & ~whole); g_dir_fresh = 0; }
    } else {
        if (bits) glClear(bits);
        if (bits && !disable_sc) g_dir_fresh = 0;
    }
    if (disable_sc) glEnable(GL_SCISSOR_TEST);
    g_applied_valid = 0;
    g_pf_clears++;
    return 1;
}

/* What play() runs: an ordinary frame runs everything; one shown with an
 * in-between frame first makes its textures and framebuffers, then draws
 * twice (the in-between vertices, then its own), then frees. */
enum { PLAY_MAKE = 1, PLAY_DRAW = 2, PLAY_FREE = 4, PLAY_PRESENT = 8, PLAY_ALL = 15, PLAY_BETWEEN = 16 };   /* BETWEEN: bfirst/bcount */

/* Direct-to-screen (zero-blit) eligibility check: when the frame renders to a
 * single FBO with a full color clear, never reads an FBO as a texture, needs no
 * capture, and window pixel count <= internal FBO pixel count (e.g. 4x on 1080p),
 * render straight into FBO 0 and skip the offscreen FBO store + present blit! */
static int check_direct_fb(const gframe *f, int what) {
    if ((what & (PLAY_DRAW | PLAY_PRESENT)) != (PLAY_DRAW | PLAY_PRESENT)) return 0;
    static int enabled = -1;
    if (enabled < 0) { const char *e = getenv("MHFU_DIRECT_FB"); enabled = !(e && *e == '0'); }
    if (!enabled) return 0;
    int reason = 0;

    int pres_fb = -1, n_pres = 0, n_bind = 0, first_clear = -1;
    int ww = 0, wh = 0;
    g_host.size(g_host.user, &ww, &wh);
    if (ww <= 0 || wh <= 0) { reason = 2; goto no; }
    float dw = (float)ww, dh = dw * SH / SW;
    if (g_stretch) dh = (float)wh;
    else if (dh > (float)wh) { dh = (float)wh; dw = dh * SW / SH; }
    /* Never inflate fragment cost for lower scales (1x/2x/3x on a 1080p TV). */
    const float internal_px = (float)(SW * g_scale) * (float)(SH * g_scale);
    if (dw * dh > internal_px * 1.05f) { reason = 3; goto no; }

    for (size_t at = 0; at < f->cmd.n; ) {
        const chead *h = (const chead *)(f->cmd.p + at);
        at += h->size;
        if (h->op == C_PRESENT) {
            n_pres++;
            pres_fb = ((const c_present *)h)->fb;
        } else if (h->op == C_FB_BIND) {
            n_bind++;
        } else if (h->op == C_DRAW) {
            const c_draw *d = (const c_draw *)h;
            if (d->s.tex_kind == 2) { reason = 4; goto no; }
            if (first_clear < 0)
                first_clear = (d->s.mode[0] == MODE_CLEAR && d->s.cmask[0] && d->s.cmask[1] && d->s.cmask[2]);
        }
    }
    if (n_pres != 1 || pres_fb < 0 || n_bind == 0) { reason = 5; goto no; }
    if (first_clear != 1) { reason = 6; goto no; }
    if (pres_fb >= g_nrfb || !g_rfb[pres_fb].fbo) { reason = 7; goto no; }
    /* Verify every C_FB_BIND targets pres_fb (no auxiliary/offscreen FBO pass). */
    for (size_t at = 0; at < f->cmd.n; ) {
        const chead *h = (const chead *)(f->cmd.p + at);
        at += h->size;
        if (h->op == C_FB_BIND && ((const c_id *)h)->id != pres_fb) { reason = 8; goto no; }
    }

    g_dir_fb = pres_fb;
    g_dir_ww = ww;
    g_dir_wh = wh;
    g_dir_w  = dw;
    g_dir_h  = dh;
    g_dir_x0 = ((float)ww - dw) * 0.5f;
    g_dir_y0 = ((float)wh - dh) * 0.5f;
    static int logged;
    if (!logged) {
        logged = 1;
        fprintf(stderr, "render_gl: direct-to-screen (zero-blit) active: %.0fx%.0f in %dx%d (scale %dx)\n",
                dw, dh, ww, wh, g_scale);
    }
    g_perf_dir++;
    return 1;
no:
    if (perf_enabled() >= 2) {
        static int seen_mask;
        if (!(seen_mask & (1 << reason))) {
            seen_mask |= (1 << reason);
            fprintf(stderr, "render_gl: direct-to-screen skipped (reason=%d, win=%dx%d, scale=%dx, pres=%d, fb=%d, bind=%d, clr=%d)\n",
                    reason, ww, wh, g_scale, n_pres, pres_fb, n_bind, first_clear);
        }
    }
    return 0;
}

static void play(gframe *f, int what, const gbuf *vtx) {
    if (PSP_FL_ON()) {                  /* MHFU_FRAMELOG: the picture starts at its first work */
        if (!g_fl_t0 && (what & (PLAY_MAKE | PLAY_DRAW))) g_fl_t0 = psp_framelog_now_us();
        if (what & PLAY_PRESENT) g_fl_between = (what & PLAY_BETWEEN) != 0;
    }
    if (perf_enabled() && (what & (PLAY_DRAW | PLAY_PRESENT))) {
        g_perf_t0 = host_deadline_us();
        g_pf_draws = g_pf_verts = g_pf_tex = g_pf_fbo = g_pf_clears = g_pf_ez = g_pf_cull = 0;
    }
    g_direct = check_direct_fb(f, what);
    if ((what & PLAY_DRAW) && vtx->n) {
        g_vbo_i = (g_vbo_i + 1) & (VBO_RING - 1);
        glBindVertexArray(g_vao[g_vbo_i]);
        glBindBuffer(GL_ARRAY_BUFFER, g_vbo[g_vbo_i]);
        if (vtx->n <= g_vbo_cap[g_vbo_i]) {
            glBufferSubData(GL_ARRAY_BUFFER, 0, (GLsizeiptr)vtx->n, vtx->p);
        } else {
            const size_t cap = vtx->n + (vtx->n >> 2) + 4096;
            glBufferData(GL_ARRAY_BUFFER, (GLsizeiptr)cap, NULL, GL_STREAM_DRAW);
            glBufferSubData(GL_ARRAY_BUFFER, 0, (GLsizeiptr)vtx->n, vtx->p);
            g_vbo_cap[g_vbo_i] = cap;
        }
    } else {
        glBindVertexArray(g_vao[g_vbo_i]);
        glBindBuffer(GL_ARRAY_BUFFER, g_vbo[g_vbo_i]);
    }
    g_cur_prog = -1;
    g_applied_valid = 0;
    int bound = -1;
    const int unseen = scene_unseen_fb(f);   /* shown black: what is drawn into it is left out */

    for (size_t at = 0; at < f->cmd.n; ) {
        chead *h = (chead *)(f->cmd.p + at);
        at += h->size;
        const int kind = h->op == C_FB_NEW || h->op == C_TEX_NEW ? PLAY_MAKE
                       : h->op == C_FB_FREE || h->op == C_TEX_FREE ? PLAY_FREE
                       : h->op == C_PRESENT ? PLAY_PRESENT : PLAY_DRAW;
        if (!(what & kind)) continue;
        switch (h->op) {
        case C_FB_NEW: {
            const c_fb_new *c = (const c_fb_new *)h;
            const uint64_t fl_t0 = PSP_FL_ON() ? psp_framelog_now_us() : 0;   /* MHFU_FRAMELOG */
            fb_new(c->id, c->w, c->hgt);
            if (fl_t0) psp_framelog_event(PSP_FL_FBO, 0, psp_framelog_now_us() - fl_t0);
            break;
        }
        case C_FB_FREE: fb_free(((const c_id *)h)->id); break;
        case C_FB_BIND: g_pf_fbo++; bound = ((const c_id *)h)->id; fb_bind(bound); break;
        case C_TEX_NEW: {
            g_pf_tex++;
            c_tex_new *c = (c_tex_new *)h;
            const uint64_t fl_t0 = PSP_FL_ON() ? psp_framelog_now_us() : 0;   /* MHFU_FRAMELOG */
            g_rtex = (GLuint *)grow(g_rtex, &g_nrtex, c->id, sizeof *g_rtex);
            mips_note(c->id, 0);
            if (c->gl_fmt) {                 /* a replacement, compressed (ASTC, BC7): a texture of its own */
                if (g_rtex[c->id]) glDeleteTextures(1, &g_rtex[c->id]);
                g_rtex[c->id] = new_compressed(c->id, c->w, c->hgt, (GLenum)c->gl_fmt, (GLsizei)c->bytes, c->pixels);
            } else if (!g_rtex[c->id]) g_rtex[c->id] = new_texture(c->w, c->hgt, c->pixels, GL_NEAREST);
            else if (!tex_inplace()) {
                /* a texture rewritten between draws of one frame (MHFU's font glyphs) gets a
                 * new GL object: re-specifying one that earlier draws of the batch still
                 * sample is legal GL, but issue #6 (text gone on AMD only) points at it */
                glDeleteTextures(1, &g_rtex[c->id]);
                g_rtex[c->id] = new_texture(c->w, c->hgt, c->pixels, GL_NEAREST);
            } else {
                glBindTexture(GL_TEXTURE_2D, g_rtex[c->id]);
                glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA8, c->w, c->hgt, 0, GL_RGBA, GL_UNSIGNED_BYTE, c->pixels);
            }
            if (fl_t0)
                psp_framelog_event(PSP_FL_TEX, c->gl_fmt ? c->bytes : (uint64_t)c->w * (uint64_t)c->hgt * 4u,
                                   psp_framelog_now_us() - fl_t0);
            white_note_tex(c->id, c->gl_fmt ? NULL : c->pixels, (size_t)c->w * (size_t)c->hgt);
            free(c->pixels);
            c->pixels = NULL;                /* made once, even when the frame is played twice */
            g_applied_valid = 0;             /* the texture binding moved */
            break;
        }
        case C_TEX_FREE: {
            const int id = ((const c_id *)h)->id;
            if (id < g_nrtex && g_rtex[id]) { glDeleteTextures(1, &g_rtex[id]); g_rtex[id] = 0; }
            white_note_tex(id, NULL, 0);
            g_applied_valid = 0;
            break;
        }
        case C_DRAW: {
            if (bound >= 0 && bound == unseen) break;
            const c_draw *c = (const c_draw *)h;
            if (!g_cur_fb_h) break;
            if (try_hw_clear(c, vtx, (what & PLAY_BETWEEN) != 0)) break;
            if (what & PLAY_BETWEEN) white_select(&c->s, vtx, c->bfirst, c->bcount);
            else white_select(&c->s, vtx, c->first, c->count);
            apply(&c->s);
            g_dir_fresh = 0;
            if (what & PLAY_BETWEEN) {
                if (c->bcount) {
                    g_pf_draws++; g_pf_verts += c->bcount;
                    if (!(c->s.mode[0] & MODE_ATEST)) g_pf_ez++;
                    if (c->s.cull_mode) g_pf_cull++;
                    if (perf_enabled() >= 2 && g_cur_prog >= 0 && g_cur_prog < PROG_COUNT) {
                        g_perf_prog_d[g_cur_prog]++; g_perf_prog_v[g_cur_prog] += c->bcount;
                    }
                    glDrawArrays(GL_TRIANGLES, (GLint)c->bfirst, (GLsizei)c->bcount);
                }
            } else {
                g_pf_draws++; g_pf_verts += c->count;
                if (!(c->s.mode[0] & MODE_ATEST)) g_pf_ez++;
                if (c->s.cull_mode) g_pf_cull++;
                if (perf_enabled() >= 2 && g_cur_prog >= 0 && g_cur_prog < PROG_COUNT) {
                    g_perf_prog_d[g_cur_prog]++; g_perf_prog_v[g_cur_prog] += c->count;
                    if (g_cur_prog == PROG_MOD_ATEST_GT_FOG) {
                        if (c->s.blend && !c->s.depth_mask) g_perf_at_blend_noz += c->count;
                        if (c->s.mode[0] & MODE_DOUBLE) g_perf_at_dbl += c->count;
                        if (!(c->s.mode[0] & MODE_TEXALPHA)) g_perf_at_nota += c->count;
                    }
                }
                glDrawArrays(GL_TRIANGLES, (GLint)c->first, (GLsizei)c->count);
            }
            break;
        }
        case C_PRESENT:
            present((const c_present *)h);
            g_cur_fb_w = g_cur_fb_h = 0;
            g_dir_fresh = 0;
            break;
        }
    }
    g_direct = 0;
}

/* ---- in-between frames (psp_render_gl_set_interpolation) ---------------------
 *
 * The GE side hands over a frame and records the next meanwhile; the render
 * thread copies the frame (so the GE side need not wait for both showings)
 * and, when the frame before it was a drawn one too, shows first the frame's
 * in-between vertices (bvtx: ge.c's, each 3D draw transformed halfway to the
 * last frame's matrices, see psp_ge_set_between), then half a frame later
 * the frame itself. A frame that came late (loading) or is shown from memory
 * (a movie) is shown alone, at once. */

void psp_render_gl_set_interpolation(int on) { g_interp = on ? 1 : 0; psp_ge_set_between(g_interp); }
void psp_render_gl_set_stretch(int on) { g_stretch = on ? 1 : 0; }
int  psp_render_gl_interpolation(void) { return g_interp; }

static int      g_have_prev;
static uint64_t g_last_arrival, g_interval_us = 33367;
static uint64_t g_smooth_frames, g_alone_frames;
static uint64_t g_why_nopresent, g_why_memory, g_why_noprev, g_why_late;   /* frames shown alone */
static uint64_t g_last_shown, g_shows, g_uneven;   /* pictures shown, and gaps between them off by > 4 ms */

static int g_swap_held;      /* 1: leave the next in-between out; 2: just did (render thread only) */
#if RGL_SBC
void psp_render_gl_swap_held(void) { g_swap_held = 1; }
#endif

static const c_present *find_present(const gframe *f) {
    const c_present *p = NULL;
    for (size_t at = 0; at < f->cmd.n; ) {
        const chead *h = (const chead *)(f->cmd.p + at);
        at += h->size;
        if (h->op == C_PRESENT) p = (const c_present *)h;
    }
    return p;
}

static void sleep_until(uint64_t deadline) {
    host_mutex_lock(&g_m);
    while (g_pending < 0 && host_deadline_us() < deadline && !host_cond_until(&g_cv, &g_m, deadline)) { }
    host_mutex_unlock(&g_m);
}

/* A picture just went out: count it, and whether it came half a frame after the last. */
static void shown(void) {
    const uint64_t t = host_deadline_us();
    if (g_last_shown) {
        const int64_t off = (int64_t)(t - g_last_shown) - (int64_t)(g_interval_us / 2);
        if (off > 4000 || off < -4000) g_uneven++;
    }
    g_last_shown = t;
    g_shows++;
}

static void play_smooth(gframe *f, int behind) {
    const uint64_t now = host_deadline_us();
    const uint64_t since = g_last_arrival ? now - g_last_arrival : 0;
    g_last_arrival = now;
    if (since >= 20000 && since <= 50000) g_interval_us = (g_interval_us * 7 + since) / 8;

    static int adaptive = -1;
    if (adaptive < 0) {
        const char *e = getenv("MHFU_ADAPTIVE_SMOOTH");
        adaptive = (e && *e == '0') ? 0 : 1;
    }
    if (!adaptive) behind = 0;
    else if (g_swap_held == 1) { behind = 1; g_swap_held = 2; }
    else if (g_swap_held == 2) { behind = 0; g_swap_held = 0; }   /* one late picture, one left out */

    const c_present *p = find_present(f);
    int between = 0;
    if (!p) g_why_nopresent++;
    else if (p->fb < 0) g_why_memory++;
    else if (!g_have_prev || !f->bvtx.n) g_why_noprev++;
    else if (since > 100000 || behind) g_why_late++; /* load or GPU already 1 game frame behind */
    else between = 1;
    if (between) {
        /* Shown as the frame comes. Held back to a steady clock instead, the
         * render thread slept past the next frame's arrival and slowed the
         * game: the sound stuttered (Muhammad, 2026-11-28). */
        const uint64_t at = now, half = g_interval_us / 2;
        play(f, PLAY_MAKE, &f->vtx);
        play(f, PLAY_DRAW | PLAY_PRESENT | PLAY_BETWEEN, &f->bvtx);   /* the in-between frame, now */
        shown();
        /* PSPRECOMP_SMOOTH_ONLY=1: only the in-between frames (to see them in snapshots) */
        static int only = -1;
        if (only < 0) { const char *e = getenv("PSPRECOMP_SMOOTH_ONLY"); only = e && *e == '1'; }
        if (only) play(f, PLAY_FREE, &f->vtx);
        else {
            sleep_until(at + half);
            play(f, PLAY_DRAW | PLAY_FREE | PLAY_PRESENT, &f->vtx);   /* and this frame, half a frame on */
            shown();
        }
        g_smooth_frames++;
    } else {
        play(f, PLAY_ALL, &f->vtx);
        g_alone_frames++;
        g_last_shown = 0;
    }
    g_have_prev = p && p->fb >= 0;
    if (((g_smooth_frames + g_alone_frames) % 600) == 0) {
        uint64_t matched, total;
        psp_ge_between_stats(&matched, &total);
        const uint64_t camera = psp_ge_between_camera_stats();
        fprintf(stderr, "render_gl: in-between frames for %llu of the last 600 frames, %.0f%% of 3D vertices "
                "known from the frame before (%.1f%% by the camera alone), %llu of %llu gaps between pictures off by > 4 ms "
                "(alone: %llu no present, %llu from memory, %llu after one, %llu late)\n",
                (unsigned long long)g_smooth_frames, total ? 100.0 * (double)matched / (double)total : 0.0,
                total ? 100.0 * (double)camera / (double)total : 0.0,
                (unsigned long long)g_uneven, (unsigned long long)g_shows,
                (unsigned long long)g_why_nopresent, (unsigned long long)g_why_memory, (unsigned long long)g_why_noprev,
                (unsigned long long)g_why_late);
        g_smooth_frames = g_alone_frames = g_uneven = g_shows = 0;
        g_why_nopresent = g_why_memory = g_why_noprev = g_why_late = 0;
    }
}

static void *render_thread(void *arg) {
    (void)arg;
    host_pin_core(3);
    const int r = setup();
    host_mutex_lock(&g_m);
    g_init_result = r == 0 ? 1 : -1;
    host_cond_broadcast(&g_cv);
    host_mutex_unlock(&g_m);
    if (r != 0) return NULL;

    for (;;) {
        host_mutex_lock(&g_m);
        while (g_pending < 0) host_cond_wait(&g_cv, &g_m);
        const int slot = g_pending;
        const int behind = g_ge_waited;
        g_ge_waited = 0;
        g_playing = slot;
        g_pending = -1;
        host_cond_broadcast(&g_cv);
        host_mutex_unlock(&g_m);

        gframe *f = &g_frames[slot];
        if (g_interp) {
            play_smooth(f, behind);
        } else {
            g_have_prev = 0;
            play(f, PLAY_ALL, &f->vtx);
        }

        host_mutex_lock(&g_m);
        g_playing = -1;
        host_mutex_unlock(&g_m);
    }
    return NULL;
}

int psp_render_gl_start(const psp_gl_host *host, int scale) {
    if (g_started) return 0;
    g_host = *host;
    g_scale = scale > 0 ? scale : 1;
    host_thread t;
    if (host_thread_create(&t, 1 << 20, render_thread, NULL) != 0) return -1;
    host_mutex_lock(&g_m);
    while (!g_init_result) host_cond_wait(&g_cv, &g_m);
    const int ok = g_init_result > 0;
    host_mutex_unlock(&g_m);
    if (!ok) { fputs("render_gl: no usable GL context\n", stderr); return -1; }
    g_started = 1;
    return 0;
}
