/* psprecomp -- render backend interface. See docs/RENDERER.md.
 *
 * Display-list *interpretation* has one implementation (src/hle/ge.c);
 * *presentation* is pluggable. The split matters because the software
 * rasterizer is the oracle every other backend is checked against, and it has
 * to keep working on a machine with no GPU.
 *
 * Primitives arrive assembled -- vertex format decoding happens once, in the
 * interpreter, rather than being duplicated (and mis-duplicated) per backend.
 * Texel decoding is shared the same way: psp_tex_fetch() is the one place that
 * knows the texture formats, swizzling and CLUTs.
 */
#ifndef PSPRECOMP_RENDER_H
#define PSPRECOMP_RENDER_H

#include <stdint.h>

/* A vertex after format decoding: screen space, colour resolved, texture
 * coordinates in texels (through mode addresses texels directly). Colours
 * here and below are 0xAABBGGRR, the GE's own byte order. */
typedef struct {
    int      x, y;
    uint32_t rgba;
    float    u, v;
    /* Depth after the viewport (0-65535), and 1/w for perspective-correct
     * texturing. A w of 0 means "no perspective": through-mode vertices and
     * anything built without one interpolate affinely. */
    float    z, w;
    /* Fog factor, 1 = none, 0 = all fog colour (FOG1/FOG2 on view-space z). */
    float    fog;
    /* x and y before rounding to pixels, for backends that rasterise with
     * subpixel precision. */
    float    fx, fy;
} psp_vertex;

/* GE primitive types, from the PRIM argument's type field. */
enum {
    PSP_PRIM_POINTS = 0,
    PSP_PRIM_LINES,
    PSP_PRIM_LINE_STRIP,
    PSP_PRIM_TRIANGLES,
    PSP_PRIM_TRIANGLE_STRIP,
    PSP_PRIM_TRIANGLE_FAN,
    PSP_PRIM_SPRITES
};

/* GE texture / CLUT formats (TPSM, CMODE). 0-3 are also the framebuffer and
 * display formats. */
enum {
    PSP_TPSM_565 = 0, PSP_TPSM_5551, PSP_TPSM_4444, PSP_TPSM_8888,
    PSP_TPSM_T4, PSP_TPSM_T8, PSP_TPSM_T16, PSP_TPSM_T32,
    PSP_TPSM_DXT1, PSP_TPSM_DXT3, PSP_TPSM_DXT5
};

/* Everything about the GE's state that changes what a primitive's pixels
 * become. Filled by the interpreter from the state commands; read by the
 * backend. Field comments name the command each comes from. */
typedef struct {
    int      clear;          /* CLEAR bit 0: write vertex colour, nothing else */
    int      clear_color;    /* CLEAR bit 8: ...to RGB */
    int      clear_alpha;    /* CLEAR bit 9: ...to alpha (stencil) */
    int      gouraud;        /* SHADE */

    int      tex_enable;     /* TME */
    uint32_t tex_addr;       /* TBP0 + TBW0 high byte */
    int      tex_bw;         /* TBW0: buffer width, texels */
    int      tex_w, tex_h;   /* TSIZE0, as sizes not logs */
    int      tex_fmt;        /* TPSM */
    int      tex_swizzle;    /* TMODE bit 0 */
    int      tex_clamp_u, tex_clamp_v;   /* TWRAP */
    int      tex_func;       /* TFUNC bits 0-2 */
    int      tex_alpha;      /* TFUNC bit 8: texture alpha is used */
    int      tex_double;     /* TFUNC bit 16: colour doubling */
    uint32_t tex_env;        /* TEC, for the blend function */
    int      tex_min_linear; /* TFLT bit 0 (the software backend always samples nearest) */
    int      tex_mag_linear; /* TFLT bit 8 */

    const uint8_t *clut;     /* bytes captured at the last CLOAD */
    int      clut_fmt;       /* CMODE bits 0-1 */
    int      clut_shift;     /* CMODE bits 2-6 */
    int      clut_mask;      /* CMODE bits 8-15 */
    int      clut_start;     /* CMODE bits 16-20, in units of 16 entries */
    uint32_t clut_version;   /* changes whenever a CLOAD changed `clut`'s bytes */
    uint32_t clut_load_bytes;/* bytes the last CLOAD loaded (PPSSPP's clutTotalBytes_) */
    uint32_t clut_max_bytes; /* the most any CLOAD loaded (clutMaxBytes_): texture packs' CLUT hash */
    uint32_t clut_cmode;     /* the whole CMODE word as PPSSPP keeps it (0xC5 << 24 | arg): XORed into its key */

    int      blend;          /* ABE */
    int      blend_src, blend_dst, blend_op;   /* ALPHA */
    uint32_t blend_sfix, blend_dfix;           /* SFIX, DFIX */

    int      atest;          /* ATE */
    int      atest_func, atest_ref, atest_mask; /* ATST */

    int      sc_x0, sc_y0, sc_x1, sc_y1;        /* SCISSOR1/2, inclusive */

    int      clear_depth;    /* CLEAR bit 10: ...to the vertex depth */
    int      ztest;          /* ZTE */
    int      ztest_func;     /* ZTST */
    int      zwrite;         /* !ZMSK */
    uint32_t zb_addr;        /* ZBP + ZBW high byte, in eDRAM */
    int      zb_stride;      /* ZBW */

    int      fog;            /* FGE: mix with fog_color by the vertex fog factor */
    uint32_t fog_color;      /* FCOL */

    int      cull;           /* BCE (0x1D): backface culling enable */
    int      cull_face;      /* FFACE (0x9B): 0 = cull CCW (front CW), 1 = cull CW (front CCW) */
} psp_draw_state;

typedef struct {
    const char *name;

    int  (*init)(int width, int height);
    void (*shutdown)(void);

    /* GE_FBP / GE_FBW: the framebuffer being drawn into. */
    void (*set_target)(uint32_t addr, uint32_t stride, int fmt);

    /* One assembled primitive. `count` vertices, already in screen space,
     * drawn with state `st`. */
    void (*draw)(int prim, const psp_vertex *v, int count, const psp_draw_state *st);

    /* End of a display list -- a natural point to flush batched work. */
    void (*finish)(void);

    /* sceDisplaySetFrameBuf -- show what has accumulated. */
    void (*present)(void);

    /* The last frame shown, 480x272 as 0xAABBGGRR, for backends whose pixels
     * are not in guest memory. 0 on success; NULL or -1 means "read memory". */
    int  (*capture)(uint32_t *rgba);
} psp_render_backend;

/* Select a backend by name ("software", "null", ...). Returns 0 on success,
 * -1 if the name is unknown, leaving the current backend in place. */
int psp_render_select(const char *name);

/* The active backend. Never NULL -- defaults to software. */
const psp_render_backend *psp_render_current(void);

/* Backends provided by the runtime. */
extern const psp_render_backend psp_render_software;
extern const psp_render_backend psp_render_null;
extern const psp_render_backend psp_render_gl;

/* The OpenGL backend (src/render_gl.c): GL 3.3 core or GLES 3.0, on a render
 * thread of its own. The host owns the window and the context; these are
 * called on the render thread. */
typedef struct {
    void *user;
    int   gles;                                     /* GLES 3.0 shaders */
    int   (*init)(void *user);                      /* create the context, make it current; 0 = ok */
    void *(*get_proc)(void *user, const char *name);
    void  (*swap)(void *user);
    void  (*size)(void *user, int *w, int *h);      /* the drawable, in pixels */
} psp_gl_host;

/* Start the render thread; `scale` is the internal resolution (1 = 480x272).
 * 0 when the context works, after which psp_render_select("gl") uses it. */
int  psp_render_gl_start(const psp_gl_host *host, int scale);
/* An image drawn over the top-left corner of every frame (the host's FPS
 * line), 0xAABBGGRR; NULL removes it. Any thread. */
void psp_render_gl_overlay(const uint32_t *rgba, int w, int h);
/* The same, drawn at dst_w x dst_h window pixels (linearly filtered): a
 * phone's touch controls cover the screen, and are drawn at half its size. */
void psp_render_gl_overlay_scaled(const uint32_t *rgba, int w, int h, int dst_w, int dst_h);

/* In-between frames: a game that draws at 30 frames a second is shown at 60.
 * Each frame is shown after one made from it and the frame before (every
 * vertex of a draw both frames share halfway between them), half a frame
 * apart. The game's own pace and logic are unchanged; what is seen is half a
 * game frame later. Any time, from any thread. */
void psp_render_gl_set_interpolation(int on);
int  psp_render_gl_interpolation(void);
#if defined(__linux__) && defined(__aarch64__) && !defined(__ANDROID__)
/* The host, from its swap: the picture before missed a refresh and held this
 * one up. The next in-between frame is left out, before the game has to wait. */
void psp_render_gl_swap_held(void);
#endif

/* The GE side of in-between frames. While on, ge.c knows each 3D draw again
 * in the next frame (by its vertex and index addresses, format, count and
 * how many times the frame drew them), transforms the same vertices with the
 * previous frame's matrices too, and hands the backend, during its draw()
 * call, the draw as it is halfway between the two frames, clipped on its own:
 * psp_render_between_v/n/prim (v NULL: the draw is the same in both, as 2D
 * is). flip() is called once a frame, at present, with the GE idle. */
void psp_ge_set_between(int on);
void psp_ge_between_flip(void);
void psp_ge_between_stats(uint64_t *matched, uint64_t *total);   /* vertices since the last call */
uint64_t psp_ge_between_camera_stats(void);   /* of those matched, moved with the camera alone */
extern const psp_vertex *psp_render_between_v;
extern int psp_render_between_n, psp_render_between_prim;

/* The picture stretched over the whole window instead of letterboxed at the
 * PSP's aspect (for a game told to draw wider: a widescreen hack). Any time,
 * from any thread. */
void psp_render_gl_set_stretch(int on);
/* While stretched: 2D drawn at the window's sides instead of a 16:9-ish middle
 * (an ultrawide HUD in the corners). 2D draws that touch are one element; an
 * element reaching left of `left` (PSP pixels) and not right of `right` is
 * narrowed about x 0, the other way about x 480, one wholly above `top` that
 * starts in the left half about x 0, the rest about the middle as before.
 * Any thread, any time (the host switches it per frame). */
void psp_render_gl_set_hud_corners(int on, float left, float right, float top);

/* Texture replacement (a host's texture pack, as PPSSPP's): asked on the GE's
 * thread each time a texture is decoded from memory, with its address, buffer
 * width (pixels), size, format (PSP_TPSM_*) and whether it is swizzled.
 * Returns PSP_REPLACE_NONE (decode it as usual), PSP_REPLACE_PENDING (decode
 * it as usual for now; ask again next frame, the replacement is being loaded)
 * or PSP_REPLACE_READY, with *w, *h and *data (malloc'd, the backend frees
 * it) set: RGBA8 when *gl_fmt is 0, else blocks of that compressed GL format
 * (one psp_render_gl_compressed_formats() offered), *bytes long. NULL turns
 * it off. `dim` is TSIZE0's log2 sizes (h << 8 | w), and a paletted texture
 * comes with the CLUT bytes PPSSPP hashes for its key (`clut`, `clut_bytes`:
 * the last load plus the start offset, at most the largest load; NULL, 0 for
 * the others) and the CMODE word (`cmode`, 0xC5 << 24 | its argument), which
 * PPSSPP XORs into the CLUT hash ("cluthash = clutHash_ ^ gstate.clutformat"). */
enum { PSP_REPLACE_NONE = 0, PSP_REPLACE_PENDING = 1, PSP_REPLACE_READY = 2 };
typedef int (*psp_texture_replacer)(uint32_t addr, int bufw, int w, int h, int fmt, int swizzled,
                                    uint32_t dim, const uint8_t *clut, uint32_t clut_bytes, uint32_t cmode,
                                    int *out_w, int *out_h, uint32_t **data, uint32_t *gl_fmt, uint32_t *bytes);
void psp_render_gl_set_replacer(psp_texture_replacer fn);

/* The compressed texture formats the GL takes, once it is up (-1 before):
 * PSP_GL_ASTC4x4 (GL_COMPRESSED_RGBA_ASTC_4x4_KHR, phones), PSP_GL_BC7
 * (GL_COMPRESSED_RGBA_BPTC_UNORM, PC graphics cards). */
enum { PSP_GL_ASTC4x4 = 1, PSP_GL_BC7 = 2 };
#define PSP_GL_FMT_ASTC4x4 0x93B0u
#define PSP_GL_FMT_BC7     0x8E8Cu
int psp_render_gl_compressed_formats(void);

/* Asked by a replacer with a picture of `bytes` ready: 0 if this frame has
 * uploaded enough (answer PSP_REPLACE_PENDING, it is asked again next frame).
 * Linux ARM64 boards only (render_gl_scene.h). */
#if defined(__linux__) && defined(__aarch64__) && !defined(__ANDROID__)
int psp_render_gl_upload_ok(uint32_t bytes);
/* The host, on the game's thread: an area loads. keep 1: the game's "now loading"
 * picture stays until the scene is ready (the last one shown, if the game shows only
 * black there); 0: the scene is waited for in black. */
void psp_render_gl_loading(int keep);
/* A pack's pictures kept on the GPU by a number of the host's (its file's). The
 * replacer names the one it is asked for: 1 if it is there (answer
 * PSP_REPLACE_READY and set nothing). The preloader is called once a game frame,
 * scene 1 if that frame draws one, and may put pictures there with _put, which
 * takes `data` as the replacer's is taken (0: no room). _shown: 1 if drawn lately. */
typedef void (*psp_tex_preloader)(int scene);
void psp_render_gl_set_preloader(psp_tex_preloader fn);
int psp_render_gl_tex_held(int key);
int psp_render_gl_tex_shown(int key);
int psp_render_gl_tex_put(int key, int w, int h, uint32_t *data, uint32_t gl_fmt, uint32_t bytes);
#else
#define psp_render_gl_tex_held(key)    0
#define psp_render_gl_upload_ok(bytes) 1
#define psp_render_gl_loading(keep)    ((void)0)
#endif

/* Pixels written by the active backend -- the proof of life during bring-up. */
uint64_t psp_render_pixels(void);
/* Fragments depth-tested, rejected by the test, and depth pixels cleared.
 * PSPRECOMP_NO_DEPTH=1 disables the depth buffer. */
void psp_render_depth_stats(uint64_t *tested, uint64_t *failed, uint64_t *cleared);
void     psp_render_reset_pixels(void);

/* One pixel in format 0-3 (565, 5551, 4444, 8888) as 0xAABBGGRR. The 16-bit
 * formats replicate their high bits into the low ones. */
uint32_t psp_color_expand(uint32_t px, int fmt);

/* The texel at integer coordinates (x, y), wrapped or clamped, as 0xAABBGGRR.
 * DXT formats are not decoded: they return opaque magenta and are counted. */
uint32_t psp_tex_fetch(const psp_draw_state *st, int x, int y);
uint64_t psp_render_unsupported_texels(void);

/* Pixel tracing (PSPRECOMP_TRACE_PIXEL=x,y), on while psp_render_trace is set. */
extern int psp_render_trace;
void psp_render_trace_init(void);

#endif
