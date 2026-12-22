/* Per-frame telemetry (MHFU_FRAMELOG), see include/psprecomp/framelog.h.
 *
 * Three producers, three tables, no locks on the frame path:
 *   guest  one row per sceDisplaySetFrameBuf, written by the guest thread
 *   render one row per picture shown (interpolated ones too), by the render thread
 *   audio  one row per audio event, by the game's audio thread and the output callback
 * Events counted by any thread (textures, shaders, FBOs, ISO reads, GE time)
 * are atomic counters that the table that owns them takes (and zeroes) per row.
 *
 * Columns (times in ms, t_ms from the first use of the log):
 *   guest : t_ms dt_ms cpu_ms gewait_ms present_ms ge_ms iso_n iso_kb iso_ms
 *           dt: since the previous frame | cpu: CPU time of the calling thread
 *           (the game's main loop) | gewait: waiting for the GE to go idle |
 *           present: inside the render backend's present() (blocks when the
 *           render thread is 2 pictures behind) | ge: GE list CPU time summed
 *           since the previous row | iso: disc reads by any thread
 *           dt - cpu - gewait - present - iso is time slept (vblank, sync, locks)
 *   render: t_ms dt_ms between play_ms swap_ms tex_n tex_kb tex_ms prog_n prog_ms
 *           fbo_n fbo_ms aud_ms
 *           dt: since the previous picture | play: GL work from the start of the
 *           picture to the swap (blocking inside the driver counts: a spike with
 *           no tex/prog/fbo event is a lazy shader variant or a sync) | swap: the
 *           swap call | tex/prog/fbo: uploads, shader builds and FBO creations
 *           since the previous picture | aud: audio queued (rings + device)
 *   audio : t_ms kind ch v1 v2 v3
 *           G (gap): a channel fed for v2 ms ran dry and got data again v1 ms
 *           later, lacking v3 frames. Only a stream (v2 of some hundred ms)
 *           resuming within a few tens of ms is an underrun: a sound effect
 *           that ended and a channel reused later give the same row.
 *           L (late): the output asked v1 ms after the last request (> 20 ms),
 *           for v2 bytes: the audio thread was not scheduled in time.
 *
 * Rows go to memory; the file is written once a second by a thread kept
 * on core 0 at low priority (so it never competes with the guest, GE or render
 * cores), and once more at exit. A killed run loses at most the last second. */
#define _GNU_SOURCE
#include "psprecomp/framelog.h"

#if PSP_FRAMELOG

#include <pthread.h>
#include <sched.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/resource.h>
#include <sys/syscall.h>
#include <time.h>
#include <unistd.h>

int psp_framelog_on = -1;

typedef struct {
    uint64_t t_us;
    uint32_t dt_us, cpu_us, gewait_us, pres_us, ge_us, iso_n, iso_kb, iso_us;
} guest_row;
typedef struct {
    uint64_t t_us;
    uint32_t dt_us, play_us, swap_us, tex_n, tex_kb, tex_us, prog_n, prog_us, fbo_n, fbo_us, aud_frames;
    uint8_t between;
} render_row;
typedef struct {
    uint64_t t_us;
    uint32_t v1, v2, v3;
    uint8_t kind, ch;
    volatile uint8_t ready;
} audio_row;

#define G_CAP (1u << 17)     /* 131072 frames: 70 min at 30 fps */
#define R_CAP (1u << 18)     /* 262144 pictures: 70 min at 60 pictures/s */
#define A_CAP (1u << 16)

static guest_row  *g_g;
static render_row *g_r;
static audio_row  *g_a;
static uint32_t g_gn, g_rn;          /* rows published (single producer each) */
static uint32_t g_an_res;            /* audio rows reserved (two producers) */
static uint32_t g_gf, g_rf, g_af;    /* rows already written to disk */
static int g_g_full, g_r_full, g_a_full;
static FILE *g_fg, *g_fr, *g_fa;
static pthread_mutex_t g_fm = PTHREAD_MUTEX_INITIALIZER;

static uint64_t g_t0;
static uint64_t g_ev_n[PSP_FL_EVENTS], g_ev_bytes[PSP_FL_EVENTS], g_ev_us[PSP_FL_EVENTS];
static uint64_t g_ge_acc;
static uint32_t g_aud_level;

uint64_t psp_framelog_now_us(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000000u + (uint64_t)ts.tv_nsec / 1000u;
}

static uint64_t thread_cpu_us(void) {
    struct timespec ts;
    clock_gettime(CLOCK_THREAD_CPUTIME_ID, &ts);
    return (uint64_t)ts.tv_sec * 1000000u + (uint64_t)ts.tv_nsec / 1000u;
}

double psp_framelog_t_ms(void) { return (double)(psp_framelog_now_us() - g_t0) / 1000.0; }

static uint64_t take(uint64_t *p) { return __atomic_exchange_n(p, 0, __ATOMIC_RELAXED); }

static double ms(uint64_t us) { return (double)us / 1000.0; }

static void flush_all(void) {
    pthread_mutex_lock(&g_fm);
    uint32_t n = __atomic_load_n(&g_gn, __ATOMIC_ACQUIRE);
    for (; g_gf < n; g_gf++) {
        const guest_row *r = &g_g[g_gf];
        fprintf(g_fg, "%.3f,%.3f,%.3f,%.3f,%.3f,%.3f,%u,%u,%.3f\n", ms(r->t_us), ms(r->dt_us), ms(r->cpu_us),
                ms(r->gewait_us), ms(r->pres_us), ms(r->ge_us), r->iso_n, r->iso_kb, ms(r->iso_us));
    }
    n = __atomic_load_n(&g_rn, __ATOMIC_ACQUIRE);
    for (; g_rf < n; g_rf++) {
        const render_row *r = &g_r[g_rf];
        fprintf(g_fr, "%.3f,%.3f,%u,%.3f,%.3f,%u,%u,%.3f,%u,%.3f,%u,%.3f,%.1f\n", ms(r->t_us), ms(r->dt_us),
                r->between, ms(r->play_us), ms(r->swap_us), r->tex_n, r->tex_kb, ms(r->tex_us), r->prog_n,
                ms(r->prog_us), r->fbo_n, ms(r->fbo_us), (double)r->aud_frames * 1000.0 / 44100.0);
    }
    n = __atomic_load_n(&g_an_res, __ATOMIC_ACQUIRE);
    if (n > A_CAP) n = A_CAP;
    while (g_af < n && __atomic_load_n(&g_a[g_af].ready, __ATOMIC_ACQUIRE)) {
        const audio_row *r = &g_a[g_af++];
        fprintf(g_fa, "%.3f,%c,%u,%u,%u,%u\n", ms(r->t_us), r->kind == PSP_FL_AUD_GAP ? 'G' : 'L', r->ch, r->v1,
                r->v2, r->v3);
    }
    fflush(g_fg);
    fflush(g_fr);
    fflush(g_fa);
    if (g_g_full == 1 && g_gn >= G_CAP) { fprintf(stderr, "framelog: guest table full, rows dropped\n"); g_g_full = 2; }
    if (g_r_full == 1 && g_rn >= R_CAP) { fprintf(stderr, "framelog: render table full, rows dropped\n"); g_r_full = 2; }
    if (g_a_full == 1 && g_an_res >= A_CAP) { fprintf(stderr, "framelog: audio table full, rows dropped\n"); g_a_full = 2; }
    pthread_mutex_unlock(&g_fm);
}

static void *flusher(void *arg) {
    (void)arg;
    cpu_set_t set;
    CPU_ZERO(&set);
    CPU_SET(0, &set);
    pthread_setaffinity_np(pthread_self(), sizeof set, &set);   /* the OS core: this thread inherited a game core */
    setpriority(PRIO_PROCESS, (id_t)syscall(SYS_gettid), 10);
    for (;;) {
        struct timespec one = { 1, 0 };
        nanosleep(&one, NULL);
        flush_all();
    }
    return NULL;
}

static FILE *open_csv(const char *prefix, const char *name, const char *header) {
    char path[1100];
    snprintf(path, sizeof path, "%s_%s.csv", prefix, name);
    FILE *f = fopen(path, "w");
    if (!f) { fprintf(stderr, "framelog: cannot write %s\n", path); return NULL; }
    fprintf(f, "%s\n", header);
    fprintf(stderr, "framelog: %s\n", path);
    return f;
}

static pthread_once_t g_once = PTHREAD_ONCE_INIT;

static void init_once(void) {
    const char *e = getenv("MHFU_FRAMELOG");
    if (!e || !*e || (e[0] == '0' && !e[1])) { psp_framelog_on = 0; return; }
    char prefix[1000];
    snprintf(prefix, sizeof prefix, "%s", (e[0] == '1' && !e[1]) ? "/tmp/mhfu_framelog" : e);
    const size_t len = strlen(prefix);
    if (len > 4 && !strcmp(prefix + len - 4, ".csv")) prefix[len - 4] = 0;

    g_g = (guest_row *)calloc(G_CAP, sizeof *g_g);
    g_r = (render_row *)calloc(R_CAP, sizeof *g_r);
    g_a = (audio_row *)calloc(A_CAP, sizeof *g_a);
    g_fg = open_csv(prefix, "guest", "t_ms,dt_ms,cpu_ms,gewait_ms,present_ms,ge_ms,iso_n,iso_kb,iso_ms");
    g_fr = open_csv(prefix, "render",
                    "t_ms,dt_ms,between,play_ms,swap_ms,tex_n,tex_kb,tex_ms,prog_n,prog_ms,fbo_n,fbo_ms,aud_ms");
    g_fa = open_csv(prefix, "audio", "t_ms,kind,ch,v1,v2,v3");
    if (!g_g || !g_r || !g_a || !g_fg || !g_fr || !g_fa) { psp_framelog_on = 0; return; }
    g_g_full = g_r_full = g_a_full = 1;
    g_t0 = psp_framelog_now_us();
    atexit(flush_all);
    pthread_t th;
    if (pthread_create(&th, NULL, flusher, NULL) == 0) pthread_detach(th);
    psp_framelog_on = 1;
}

int psp_framelog_init(void) {
    pthread_once(&g_once, init_once);
    return psp_framelog_on > 0;
}

void psp_framelog_event(int ev, uint64_t bytes, uint64_t us) {
    if (ev < 0 || ev >= PSP_FL_EVENTS || !PSP_FL_ON()) return;
    __atomic_fetch_add(&g_ev_n[ev], 1, __ATOMIC_RELAXED);
    __atomic_fetch_add(&g_ev_bytes[ev], bytes, __ATOMIC_RELAXED);
    __atomic_fetch_add(&g_ev_us[ev], us, __ATOMIC_RELAXED);
}

void psp_framelog_ge_us(uint64_t us) {
    if (PSP_FL_ON()) __atomic_fetch_add(&g_ge_acc, us, __ATOMIC_RELAXED);
}

void psp_framelog_guest_flip(uint64_t ge_wait_us, uint64_t present_us) {
    if (!PSP_FL_ON()) return;
    static uint64_t last_t, last_cpu;
    const uint64_t now = psp_framelog_now_us(), cpu = thread_cpu_us();
    const uint32_t at = g_gn;
    if (at < G_CAP) {
        guest_row *r = &g_g[at];
        r->t_us = now - g_t0;
        r->dt_us = last_t ? (uint32_t)(now - last_t) : 0;
        r->cpu_us = last_cpu ? (uint32_t)(cpu - last_cpu) : 0;
        r->gewait_us = (uint32_t)ge_wait_us;
        r->pres_us = (uint32_t)present_us;
        r->ge_us = (uint32_t)take(&g_ge_acc);
        r->iso_n = (uint32_t)take(&g_ev_n[PSP_FL_ISO]);
        r->iso_kb = (uint32_t)(take(&g_ev_bytes[PSP_FL_ISO]) >> 10);
        r->iso_us = (uint32_t)take(&g_ev_us[PSP_FL_ISO]);
        __atomic_store_n(&g_gn, at + 1, __ATOMIC_RELEASE);
    }
    last_t = now;
    last_cpu = cpu;
}

void psp_framelog_render_swap(int between, uint64_t play_us, uint64_t swap_us) {
    if (!PSP_FL_ON()) return;
    static uint64_t last_t;
    const uint64_t now = psp_framelog_now_us();
    const uint32_t at = g_rn;
    if (at < R_CAP) {
        render_row *r = &g_r[at];
        r->t_us = now - g_t0;
        r->dt_us = last_t ? (uint32_t)(now - last_t) : 0;
        r->between = (uint8_t)(between != 0);
        r->play_us = (uint32_t)play_us;
        r->swap_us = (uint32_t)swap_us;
        r->tex_n = (uint32_t)take(&g_ev_n[PSP_FL_TEX]);
        r->tex_kb = (uint32_t)(take(&g_ev_bytes[PSP_FL_TEX]) >> 10);
        r->tex_us = (uint32_t)take(&g_ev_us[PSP_FL_TEX]);
        r->prog_n = (uint32_t)take(&g_ev_n[PSP_FL_PROG]);
        take(&g_ev_bytes[PSP_FL_PROG]);
        r->prog_us = (uint32_t)take(&g_ev_us[PSP_FL_PROG]);
        r->fbo_n = (uint32_t)take(&g_ev_n[PSP_FL_FBO]);
        take(&g_ev_bytes[PSP_FL_FBO]);
        r->fbo_us = (uint32_t)take(&g_ev_us[PSP_FL_FBO]);
        r->aud_frames = __atomic_load_n(&g_aud_level, __ATOMIC_RELAXED);
        __atomic_store_n(&g_rn, at + 1, __ATOMIC_RELEASE);
    }
    last_t = now;
}

void psp_framelog_audio_level(uint32_t frames) {
    if (PSP_FL_ON()) __atomic_store_n(&g_aud_level, frames, __ATOMIC_RELAXED);
}

void psp_framelog_audio_event(int kind, int ch, uint32_t v1, uint32_t v2, uint32_t v3) {
    if (!PSP_FL_ON()) return;
    const uint32_t at = __atomic_fetch_add(&g_an_res, 1, __ATOMIC_ACQ_REL);
    if (at >= A_CAP) return;
    audio_row *r = &g_a[at];
    r->t_us = psp_framelog_now_us() - g_t0;
    r->kind = (uint8_t)kind;
    r->ch = (uint8_t)ch;
    r->v1 = v1;
    r->v2 = v2;
    r->v3 = v3;
    __atomic_store_n(&r->ready, 1, __ATOMIC_RELEASE);
}

#endif /* PSP_FRAMELOG */
