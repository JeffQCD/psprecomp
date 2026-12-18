/* psprecomp — sceDisplay.
 *
 * The PSP's display is a framebuffer address plus a pixel format, scanned out
 * at ~59.94 Hz. There is no blitting and no compositing: a game writes pixels
 * (usually via the GE) and tells sceDisplay where they are.
 *
 * That makes this small but pivotal — it is the first point in bring-up where
 * a recompiled game produces something you can *look at*. psp_display_capture()
 * exists for exactly that: dump whatever the game currently considers the
 * front buffer, and compare it against the same frame from an emulator.
 */

#include "psprecomp/hle.h"
#include "psprecomp/render.h"
#include "psprecomp/framelog.h"

#include <stdio.h>
#include <string.h>
#include <time.h>

#define PSP_SCREEN_W 480
#define PSP_SCREEN_H 272

/* Pixel formats, as passed to sceDisplaySetFrameBuf. */
#define PSP_DISPLAY_PIXEL_FORMAT_565  0
#define PSP_DISPLAY_PIXEL_FORMAT_5551 1
#define PSP_DISPLAY_PIXEL_FORMAT_4444 2
#define PSP_DISPLAY_PIXEL_FORMAT_8888 3

static uint32_t g_fb_addr;
static uint32_t g_fb_width;      /* in pixels, the stride -- usually 512 */
static uint32_t g_fb_format;
static uint32_t g_mode, g_mode_w, g_mode_h;
static uint64_t g_vblank_count;

void psp_display_reset(void) {
    g_fb_addr = 0;
    g_fb_width = 512;
    g_fb_format = PSP_DISPLAY_PIXEL_FORMAT_8888;
    g_mode = 0;
    g_mode_w = PSP_SCREEN_W;
    g_mode_h = PSP_SCREEN_H;
    g_vblank_count = 0;
}

void psp_display_init(void) { psp_display_reset(); }

uint64_t psp_display_vblanks(void) { return g_vblank_count; }
uint32_t psp_display_framebuffer(void) { return g_fb_addr; }

void psp_display_get(uint32_t *addr, uint32_t *stride, uint32_t *format) {
    if (addr)   *addr = g_fb_addr;
    if (stride) *stride = g_fb_width;
    if (format) *format = g_fb_format;
}

/* Write the current framebuffer as a binary PPM. Returns 0 on success, -1 if
 * no framebuffer has been set yet (which is itself worth knowing during
 * bring-up: the game never got as far as showing anything). */
int psp_display_capture(const char *path) {
    if (!g_fb_addr) return -1;

    /* A GPU backend's pixels are not in guest memory: ask it. */
    static uint32_t shot[PSP_SCREEN_W * PSP_SCREEN_H];
    const psp_render_backend *be = psp_render_current();
    if (be->capture && be->capture(shot) == 0) {
        FILE *f = fopen(path, "wb");
        if (!f) return -1;
        fprintf(f, "P6\n%d %d\n255\n", PSP_SCREEN_W, PSP_SCREEN_H);
        for (int i = 0; i < PSP_SCREEN_W * PSP_SCREEN_H; i++) {
            uint8_t rgb[3] = { (uint8_t)shot[i], (uint8_t)(shot[i] >> 8), (uint8_t)(shot[i] >> 16) };
            fwrite(rgb, 1, 3, f);
        }
        fclose(f);
        return 0;
    }

    FILE *f = fopen(path, "wb");
    if (!f) return -1;
    fprintf(f, "P6\n%d %d\n255\n", PSP_SCREEN_W, PSP_SCREEN_H);

    const int bpp = (g_fb_format == PSP_DISPLAY_PIXEL_FORMAT_8888) ? 4 : 2;
    for (int y = 0; y < PSP_SCREEN_H; y++) {
        for (int x = 0; x < PSP_SCREEN_W; x++) {
            uint32_t at = g_fb_addr + (uint32_t)(y * (int)g_fb_width + x) * (uint32_t)bpp;
            uint32_t px = (bpp == 4) ? psp_read32(at) : psp_read16(at);
            uint32_t c = psp_color_expand(px, (int)g_fb_format);
            uint8_t rgb[3] = { (uint8_t)c, (uint8_t)(c >> 8), (uint8_t)(c >> 16) };
            fwrite(rgb, 1, 3, f);        /* PPM is RGB; alpha is dropped */
        }
    }
    fclose(f);
    return 0;
}

/* ---- the calls ----------------------------------------------------------- */

static void hle_SetMode(void) {
    g_mode   = psp_arg(0);
    g_mode_w = psp_arg(1);
    g_mode_h = psp_arg(2);
    psp_ret(SCE_KERNEL_ERROR_OK);
}

/* Frame pacing as the host sees it: each SetFrameBuf is a finished frame, so
 * the count and the longest gap between two are the game's FPS and its worst
 * frametime. psp_display_frame_stats() reads and resets the longest gap. */
static volatile uint64_t g_flips, g_flip_last_us, g_flip_max_us;

static uint64_t flip_now_us(void) {
    struct timespec ts;
#ifdef _WIN32
    timespec_get(&ts, TIME_UTC);
#else
    clock_gettime(CLOCK_REALTIME, &ts);
#endif
    return (uint64_t)ts.tv_sec * 1000000u + (uint64_t)ts.tv_nsec / 1000u;
}

void psp_display_frame_stats(uint64_t *flips, uint64_t *max_gap_us) {
    if (flips) *flips = g_flips;
    if (max_gap_us) { *max_gap_us = g_flip_max_us; g_flip_max_us = 0; }
}

static void hle_SetFrameBuf(void) {
    /* (topaddr, bufferwidth, pixelformat, sync) */
    const uint64_t now = flip_now_us();
    if (g_flip_last_us && now - g_flip_last_us > g_flip_max_us) g_flip_max_us = now - g_flip_last_us;
    g_flip_last_us = now;
    g_flips++;
    g_fb_addr   = psp_arg(0);
    g_fb_width  = psp_arg(1);
    g_fb_format = psp_arg(2);
    if (!g_fb_width) g_fb_width = 512;
    if (PSP_FL_ON()) {                   /* MHFU_FRAMELOG: where this frame's time went */
        const uint64_t t0 = psp_framelog_now_us();
        psp_ge_wait_idle();
        const uint64_t t1 = psp_framelog_now_us();
        psp_render_current()->present();
        psp_framelog_guest_flip(t1 - t0, psp_framelog_now_us() - t1);
        psp_ret(SCE_KERNEL_ERROR_OK);
        return;
    }
    psp_ge_wait_idle();                  /* GE thread: the lists of this frame are drawn */
    psp_render_current()->present();
    psp_ret(SCE_KERNEL_ERROR_OK);
}

/* There is no scanout, so a vblank wait does not wait for one: it bumps the
 * counter and gives the CPU away. A game's main loop is usually
 * `render(); WaitVblank();`, which means this counter is the frame number --
 * the most useful single number to have during bring-up, because it tells you
 * whether the game is looping or stuck -- and the yield is what lets the
 * threads that feed that loop run. */
static void hle_WaitVblank(void) {
    g_vblank_count++;
    /* A frame boundary is the guest asking for time to pass, so it is the third
     * point where an interrupt is delivered (src/hle/intrman.c) -- and, on one
     * CPU, the most natural place to hand the CPU over. */
    psp_threadman_frame_wait();
    psp_ret(SCE_KERNEL_ERROR_OK);
}

void psp_display_register(void) {
    psp_hle_register(0x0E20F177, "sceDisplay", "sceDisplaySetMode",           hle_SetMode);
    psp_hle_register(0x289D82FE, "sceDisplay", "sceDisplaySetFrameBuf",       hle_SetFrameBuf);
    psp_hle_register(0x36CDFADE, "sceDisplay", "sceDisplayWaitVblank",        hle_WaitVblank);
    psp_hle_register(0x46F186C3, "sceDisplay", "sceDisplayWaitVblankStartCB", hle_WaitVblank);
}
