/* The Raspberry Pi's V3D performance counters, read per frame (MHFU_PERF=3)
 * through GL_AMD_performance_monitor (Mesa v3d exposes the kernel perfmon).
 * Included once, by render_gl.c, before perf_on_present(). Linux ARM64 boards
 * only: elsewhere every entry point does nothing.
 *
 * One monitor spans a frame (present to present). perf_on_present() already
 * glFinish()es each frame when MHFU_PERF is on, so the result is read right
 * after that without a new stall. A fresh monitor is made each frame, so no
 * driver or kernel accumulation leaks from one frame into the next.
 * Cycle counters are also shown in ms at MHFU_PERF3_MHZ (V3D clock, default 850). */
#if defined(__linux__) && defined(__aarch64__) && !defined(__ANDROID__)

#define PM_COUNTER_TYPE_AMD     0x8BC0
#define PM_UNSIGNED_INT64_AMD   0x8BC2
#define PM_RESULT_AVAILABLE_AMD 0x8BC4
#define PM_RESULT_SIZE_AMD      0x8BC5
#define PM_RESULT_AMD           0x8BC6
#define PM_UNSIGNED_INT         0x1405

static void (GLCALL *pmGetGroups)(GLint *, GLsizei, GLuint *);
static void (GLCALL *pmGetCounters)(GLuint, GLint *, GLint *, GLsizei, GLuint *);
static void (GLCALL *pmGetCounterString)(GLuint, GLuint, GLsizei, GLsizei *, GLchar *);
static void (GLCALL *pmGetCounterInfo)(GLuint, GLuint, GLenum, void *);
static void (GLCALL *pmGen)(GLsizei, GLuint *);
static void (GLCALL *pmDelete)(GLsizei, GLuint *);
static void (GLCALL *pmSelect)(GLuint, GLboolean, GLuint, GLint, GLuint *);
static void (GLCALL *pmBegin)(GLuint);
static void (GLCALL *pmEnd)(GLuint);
static void (GLCALL *pmGetData)(GLuint, GLenum, GLsizei, GLuint *, GLint *);

/* What is read; cyc = a V3D clock-cycle counter (shown in ms too). */
static const struct { const char *name, *tag; int cyc; } PM_WANT[] = {
    { "CLE-bin-thread-active-cycles",                     "bin",        1 },
    { "CLE-render-thread-active-cycles",                  "render",     1 },
    { "QPU-total-active-clk-cycles-fragment-shading",     "qpu_frag",   1 },
    { "QPU-total-active-clk-cycles-vertex-coord-shading", "qpu_vtx",    1 },
    { "QPU-total-clk-cycles-executing-valid-instr",       "qpu_exec",   1 },
    { "QPU-total-clk-cycles-waiting-TMU",                 "qw_tmu",     1 },
    { "QPU-total-clk-cycles-waiting-scoreboard",          "qw_sb",      1 },
    { "QPU-total-clk-cycles-waiting-varyings",            "qw_vary",    1 },
    { "QPU-total-idle-clk-cycles",                        "qpu_idle",   1 },
    { "TMU-active-cycles",                                "tmu_act",    1 },
    { "TMU-stalled-cycles",                               "tmu_stall",  1 },
    { "FEP-valid-quads",                                  "fep_quads",  0 },
    { "FEP-clipped-quads",                                "fep_ezclip", 0 },
    { "FEP-valid-primitives-rendered-pixels",             "fep_prims",  0 },
    { "TLB-quads-passing-z-and-stencil-test",             "z_pass",     0 },
    { "TLB-quads-not-passing-z-and-stencil-test",         "z_fail",     0 },
    { "TLB-quads-written-to-color-buffer",                "col_quads",  0 },
    { "TLB-memory-words-reads",                           "tlb_rd_w",   0 },
    { "TLB-memory-words-writes",                          "tlb_wr_w",   0 },
    { "PTB-primitives-binned",                            "binned",     0 },
    { "PTB-primitives-need-clipping",                     "clipneed",   0 },
    { "PTB-memory-writes",                                "ptb_wr",     0 },
    { "TMU-total-text-quads-access",                      "tex_quads",  0 },
    { "TMU-total-text-cache-miss",                        "tex_miss",   0 },
};
enum { PM_N = (int)(sizeof PM_WANT / sizeof PM_WANT[0]) };

static int      g_pm_state;            /* 0 untried, 1 ready, -1 unavailable */
static GLuint   g_pm_group, g_pm_id[PM_N], g_pm_mon;
static int      g_pm_is64[PM_N], g_pm_active;
static uint64_t g_pm_sum[PM_N], g_pm_frames, g_pm_lost;
static double   g_pm_mhz = 850.0;

static void pm_init(void) {
    g_pm_state = -1;
    const char *mhz = getenv("MHFU_PERF3_MHZ");
    if (mhz && atof(mhz) > 0.0) g_pm_mhz = atof(mhz);
#define PM_LOAD(var, name) var = (__typeof__(var))g_host.get_proc(g_host.user, name); if (!var) { fprintf(stderr, "[PERF3] no %s\n", name); return; }
    PM_LOAD(pmGetGroups, "glGetPerfMonitorGroupsAMD")
    PM_LOAD(pmGetCounters, "glGetPerfMonitorCountersAMD")
    PM_LOAD(pmGetCounterString, "glGetPerfMonitorCounterStringAMD")
    PM_LOAD(pmGetCounterInfo, "glGetPerfMonitorCounterInfoAMD")
    PM_LOAD(pmGen, "glGenPerfMonitorsAMD")
    PM_LOAD(pmDelete, "glDeletePerfMonitorsAMD")
    PM_LOAD(pmSelect, "glSelectPerfMonitorCountersAMD")
    PM_LOAD(pmBegin, "glBeginPerfMonitorAMD")
    PM_LOAD(pmEnd, "glEndPerfMonitorAMD")
    PM_LOAD(pmGetData, "glGetPerfMonitorCounterDataAMD")
#undef PM_LOAD
    while (glGetError()) {}
    GLint ng = 0;
    pmGetGroups(&ng, 0, NULL);
    if (glGetError() || ng <= 0) { fprintf(stderr, "[PERF3] GL_AMD_performance_monitor not usable (groups=%d)\n", ng); return; }
    GLuint groups[16];
    if (ng > 16) ng = 16;
    pmGetGroups(NULL, ng, groups);
    int found = 0;
    for (int g = 0; g < ng && found < PM_N; g++) {
        GLint nc = 0, maxact = 0;
        pmGetCounters(groups[g], &nc, &maxact, 0, NULL);
        if (nc <= 0) continue;
        GLuint *ids = (GLuint *)malloc(sizeof(GLuint) * (size_t)nc);
        if (!ids) return;
        pmGetCounters(groups[g], NULL, NULL, nc, ids);
        found = 0;
        for (int i = 0; i < PM_N; i++) g_pm_id[i] = ~0u;
        for (int c = 0; c < nc; c++) {
            char s[96] = { 0 };
            pmGetCounterString(groups[g], ids[c], (GLsizei)sizeof s - 1, NULL, s);
            for (int i = 0; i < PM_N; i++)
                if (g_pm_id[i] == ~0u && strcmp(s, PM_WANT[i].name) == 0) {
                    GLenum type = 0;
                    pmGetCounterInfo(groups[g], ids[c], PM_COUNTER_TYPE_AMD, &type);
                    g_pm_id[i] = ids[c];
                    g_pm_is64[i] = (type == PM_UNSIGNED_INT64_AMD);
                    if (!g_pm_is64[i] && type != PM_UNSIGNED_INT)
                        fprintf(stderr, "[PERF3] %s: type 0x%x read as uint32\n", s, type);
                    found++;
                }
        }
        free(ids);
        if (found) {
            g_pm_group = groups[g];
            fprintf(stderr, "[PERF3] group %u: %d of %d counters (group has %d, max active %d), V3D at %.0f MHz\n",
                    groups[g], found, PM_N, nc, maxact, g_pm_mhz);
        }
    }
    if (found != PM_N) {
        for (int i = 0; i < PM_N; i++) if (g_pm_id[i] == ~0u) fprintf(stderr, "[PERF3] missing %s\n", PM_WANT[i].name);
        return;
    }
    g_pm_state = 1;
}

static void pm_begin(void) {
    pmGen(1, &g_pm_mon);
    GLuint ids[PM_N];
    for (int i = 0; i < PM_N; i++) ids[i] = g_pm_id[i];
    pmSelect(g_pm_mon, 1, g_pm_group, PM_N, ids);
    pmBegin(g_pm_mon);
    g_pm_active = 1;
}

/* Before perf_on_present()'s glFinish(): close the frame's monitor. */
static inline void pm_frame_end(void) {
    if (g_pm_active) pmEnd(g_pm_mon);
}

/* After the glFinish(): add the frame's counts, then open the next frame's monitor. */
static void pm_frame_next(void) {
    if (g_pm_state == 0) pm_init();
    if (g_pm_state != 1) return;
    if (g_pm_active) {
        GLuint avail = 0;
        pmGetData(g_pm_mon, PM_RESULT_AVAILABLE_AMD, (GLsizei)sizeof avail, &avail, NULL);
        GLuint data[PM_N * 4];
        GLint bytes = 0;
        if (avail) pmGetData(g_pm_mon, PM_RESULT_AMD, (GLsizei)sizeof data, data, &bytes);
        if (avail && bytes > 0) {
            const int words = bytes / 4;
            for (int w = 0; w + 2 < words;) {
                const GLuint cid = data[w + 1];
                int i = 0;
                while (i < PM_N && g_pm_id[i] != cid) i++;
                uint64_t v;
                if (i < PM_N && g_pm_is64[i]) { memcpy(&v, &data[w + 2], 8); w += 4; }
                else { v = data[w + 2]; w += 3; }
                if (i < PM_N) g_pm_sum[i] += v;
            }
            g_pm_frames++;
        } else {
            g_pm_lost++;
        }
        pmDelete(1, &g_pm_mon);
        g_pm_active = 0;
    }
    pm_begin();
}

static void pm_report(void) {
    if (g_pm_state != 1 || !g_pm_frames) {
        if (g_pm_state == 1) fprintf(stderr, "[PERF3] no frame read (lost=%llu)\n", (unsigned long long)g_pm_lost);
        return;
    }
    const double n = (double)g_pm_frames, kcyc_per_ms = g_pm_mhz * 1000.0;
    char line[1024];
    int len = snprintf(line, sizeof line, "[PERF3] frames=%llu lost=%llu | ms/frame:",
                       (unsigned long long)g_pm_frames, (unsigned long long)g_pm_lost);
    for (int i = 0; i < PM_N && len < (int)sizeof line; i++)
        if (PM_WANT[i].cyc)
            len += snprintf(line + len, sizeof line - (size_t)len, " %s=%.2f", PM_WANT[i].tag,
                            (double)g_pm_sum[i] / n / kcyc_per_ms);
    fprintf(stderr, "%s\n", line);
    len = snprintf(line, sizeof line, "[PERF3] per frame:");
    for (int i = 0; i < PM_N && len < (int)sizeof line; i++)
        if (!PM_WANT[i].cyc)
            len += snprintf(line + len, sizeof line - (size_t)len, " %s=%.0f", PM_WANT[i].tag, (double)g_pm_sum[i] / n);
    fprintf(stderr, "%s\n", line);
    memset(g_pm_sum, 0, sizeof g_pm_sum);
    g_pm_frames = g_pm_lost = 0;
}

#else

static inline void pm_frame_end(void) {}
static inline void pm_frame_next(void) {}
static inline void pm_report(void) {}

#endif
