/* Per-frame telemetry for stutter hunting (MHFU_FRAMELOG=<prefix>), off by default.
 *
 * Linux ARM64 boards only (Raspberry Pi and the like): everywhere else
 * PSP_FRAMELOG is 0, PSP_FL_ON() is the constant 0 and every call below is an
 * empty inline, so no other build changes.
 *
 * Three CSV files are written, <prefix>_guest.csv, <prefix>_render.csv and
 * <prefix>_audio.csv (a trailing ".csv" on the prefix is dropped). Rows go to
 * preallocated memory; a low-priority thread pinned to core 0 writes them to
 * disk every second, so the frame path never does I/O. See src/framelog.c for
 * the columns. MHFU_FRAMELOG=1 means /tmp/mhfu_framelog. Does not call
 * glFinish(), unlike MHFU_PERF, so it does not change the pacing it measures. */
#ifndef PSPRECOMP_FRAMELOG_H
#define PSPRECOMP_FRAMELOG_H

#include <stdint.h>

#if defined(__linux__) && defined(__aarch64__) && !defined(__ANDROID__)
#define PSP_FRAMELOG 1
#else
#define PSP_FRAMELOG 0
#endif

/* Events counted from any thread and read back per frame. */
enum { PSP_FL_TEX, PSP_FL_PROG, PSP_FL_FBO, PSP_FL_ISO, PSP_FL_EVENTS };

/* Audio event kinds for psp_framelog_audio_event(). */
enum {
    PSP_FL_AUD_GAP  = 1,   /* a channel fed for a while ran dry, then got data again: v1 gap ms, v2 ms it had been fed, v3 frames it lacked */
    PSP_FL_AUD_LATE = 2    /* the output asked for data late: v1 ms since the last request, v2 bytes asked */
};

#ifdef __cplusplus
extern "C" {
#endif

#if PSP_FRAMELOG

extern int psp_framelog_on;                 /* -1 not read yet, 0 off, 1 on */
int psp_framelog_init(void);                /* reads MHFU_FRAMELOG once; returns 1 when on */
#define PSP_FL_ON() (psp_framelog_on > 0 || (psp_framelog_on < 0 && psp_framelog_init()))

uint64_t psp_framelog_now_us(void);         /* CLOCK_MONOTONIC */
double psp_framelog_t_ms(void);             /* now, as the tables' t_ms */
/* One event of kind PSP_FL_*: `bytes` moved, `us` spent (wall). Any thread. */
void psp_framelog_event(int ev, uint64_t bytes, uint64_t us);
/* GE list CPU time (ge_worker), summed into the next guest row. */
void psp_framelog_ge_us(uint64_t us);
/* The guest finished a frame (sceDisplaySetFrameBuf): time spent waiting for
 * the GE to go idle, and inside the render backend's present(). */
void psp_framelog_guest_flip(uint64_t ge_wait_us, uint64_t present_us);
/* The render thread showed a picture: `play_us` is the GL work before the
 * swap, `swap_us` the swap itself. between: 1 for an interpolated picture. */
void psp_framelog_render_swap(int between, uint64_t play_us, uint64_t swap_us);
/* Audio: frames still queued (rings + device), and the events above. */
void psp_framelog_audio_level(uint32_t frames);
void psp_framelog_audio_event(int kind, int ch, uint32_t v1, uint32_t v2, uint32_t v3);

#else

#define PSP_FL_ON() 0
static inline uint64_t psp_framelog_now_us(void) { return 0; }
static inline void psp_framelog_event(int ev, uint64_t bytes, uint64_t us) { (void)ev; (void)bytes; (void)us; }
static inline void psp_framelog_ge_us(uint64_t us) { (void)us; }
static inline void psp_framelog_guest_flip(uint64_t a, uint64_t b) { (void)a; (void)b; }
static inline void psp_framelog_render_swap(int b, uint64_t p, uint64_t s) { (void)b; (void)p; (void)s; }
static inline void psp_framelog_audio_level(uint32_t f) { (void)f; }
static inline void psp_framelog_audio_event(int k, int c, uint32_t a, uint32_t b, uint32_t d) {
    (void)k; (void)c; (void)a; (void)b; (void)d;
}

#endif

#ifdef __cplusplus
}
#endif

#endif
