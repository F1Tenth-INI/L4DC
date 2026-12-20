/* Auto-Tuning MPPI in C: a line-by-line port of race/controllers/atmppi.py (with drive_costs_jax.py, walls.py and
 * the ks_pacejka model of race/dynamics.py) for one control step and the lap-level updates.
 *
 * The Python side (__init__.py) builds the same inputs as the Python controller (memory table, wall distance map,
 * free-space path field) and owns every array that the viewer or the lap logic reads; this file only keeps
 * pointers to them. The sampling noise is drawn in Python with torch.randn in the same order as the Python
 * controller and passed in, so both controllers see identical random numbers.
 *
 * Precision follows the Python code: float where it computes in float32 (torch, numpy, JAX float32), double where
 * it computes in float64 (body corners and wall lookups, Python scalars).
 */
#define _GNU_SOURCE
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#define D_STATE 10
#define S_YAW 0
#define S_VX 1
#define S_VY 2
#define S_TH 3
#define S_COS 4
#define S_SIN 5
#define S_X 6
#define S_Y 7
#define S_SLIP 8
#define S_STEER 9

#define WPC 14
#define WP_X 1
#define WP_Y 2
#define WP_HEADING 3
#define WP_SPEED 5
#define WP_DRIFT 10
#define WP_STEER 11
#define WP_YAW 12
#define WP_SLIP 13

/* Fixed parameters of atmppi.py */
#define MAX_TRANSLATIONAL_CONTROL 12.0
#define TARGET_SPEED_FACTOR 1.03
#define WALL_CLEARANCE 0.25
#define WALL_WEIGHT 0.2
#define TRACK_WINDOW 8
#define IGNORE_STEPS 1
#define DETOUR_START 0.5
#define DETOUR_SPAN 0.5
#define R_WINDOW 40
#define R_DISTANCE 4.0
#define R_HEADING 3.0
#define R_STEER_IN 1.5
#define R_STEER_IN_MAX 0.9
#define R_SPEED_MIN 1.5
#define R_GATE 4.0
#define R_NOISE_SCALE 3.0
#define R_SPEED_MIN_W 1.5
#define R_SPEED_MAX 3.0
#define R_SPEED_MAX_W 2.0
#define R_REVERSE 1.0
#define R_SLIP 1.0
#define R_YAW 0.3
#define OFF_TRACK_GRACE 3.0
#define STALL_DISTANCE 0.5
#define STALL_TIME 2.0
#define STALL_REVERSE_STEPS 25
#define STALL_BACKTRACK_WAYPOINTS 3
#define CREEP_SPEED 1.0
#define CREEP_ACCEL 2.0
#define BACK_OFF_SPEED 0.5
#define BLOCKED_DISTANCE 0.3
#define WE_LATERAL 0.5
#define WE_HEADING 0.5
#define WE_SPEED 0.2
#define WE_DRIFT 0.2
#define WE_YAW 0.05
#define WINDOW_LINE_REACH 0.5
#define WINDOW_MAX_SLIP 5.0
#define WINDOW_HISTORY 40
#define FILL_MIN_SPEED 0.5
#define DRIVEN_MEMORY 400
#define N_SHIFTED 8

typedef struct {
    /* sizes */
    int n, h, d, k, kw, span, down, lag, back, ahead, patience, gw, gh;
    /* settings (Python floats) */
    double dt, rho, temperature, noise_std[2], window_noise_scale;
    double w_pos, w_head, w_short, w_over, w_drift, w_arrival, w_reverse, seed_gain, share, margin;
    double tolerance, error_cost, wall_clear, wall_clear_min, corridor, heading_limit, brake_mult;
    float brake_lim, accel_lim; /* normalized acceleration command range */
    float denorm[2];
    float cp[32]; /* CarParameters.to_array() */
    /* walls */
    double corner_x[4], corner_y[4], res, ox, oy, ocos, osin;
    const float *wall;     /* (gh, gw) */
    const float *tlen;     /* (gh, gw) */
    const int64_t *tlab;   /* (gh, gw) */
    const float *tdir;     /* (gh, gw, 2) */
    /* memory, shared with Python */
    float *wp;        /* (n, 14) */
    float *act;       /* (n, h, 2) */
    uint8_t *known;   /* (n,) */
    float *pend;      /* (n, d, 2) */
    uint8_t *vss;     /* (n,) vehicle state set */
    float *off_count; /* (n,) */
    uint8_t *off_marked;
    const float *anchor, *tangent, *ortho; /* (n, 2) */
    float *mean_states; /* (h + 1, 10) display */
    int *mean_valid;
    /* step state */
    int64_t total, episode;
    int recover, off_track, frozen;
    float issued[16][2];
    int n_issued;
    float *abuf;     /* (h, 2) action buffer */
    float *seed;     /* (h, 2) */
    int has_seed;
    float fill_prev[D_STATE];
    int has_fill_prev;
    int car_wp; /* -1: None */
    /* stall */
    int seen_on_track, was_off_track, stall_phase, reverse_left, backtrack_wp, stalled;
    float stall_anchor[2];
    float pose_hist[64][2];
    int ph_start, ph_count;
    /* driven */
    int has_driven;
    int64_t dr_step, dr_first;
    float dr_act[DRIVEN_MEMORY + 1][2];
    int dr_start, dr_count;
    float dr_prev[D_STATE];
    int dr_has_prev;
    float *dr_cross; /* (n,) */
    /* window history H_i */
    int64_t *h_step;   /* (n, 40) */
    float *h_row;      /* (n, 40, 14) */
    float *h_act;      /* (n, 40, h, 2) */
    uint8_t *h_known;  /* (n, 40) */
    float *h_pend;     /* (n, 40, d, 2) */
    int *h_start, *h_count;
    int64_t accepted, tried;
    /* tables (snapshots) */
    float *tables; /* 6 snapshots: driven, freeze_lap_start, freeze_best, lap_start, best_lap, scratch */
    int has_table[6];
    int driven_last;
    int has_last_lap_steps, has_lap_end;
    int64_t last_lap_steps, lap_end_step;
    int has_freeze_best, freeze_since;
    double freeze_best;
    int has_best_lap, laps_since_best;
    double best_lap;
    /* step scratch */
    float *nominal; int has_nominal;
    int need_window, w;
    float *actions, *samples, *traj, *wtraj, *tmp;
    float state[D_STATE];
    float wstart[D_STATE];
    float wpend[32];
    /* last step outputs */
    float steering, accel;
    int threads, scalar_math, reflect;
    uint32_t rng_seed, rng_counter;
    float *own_eps;
} Ctl;

#define TBL_DRIVEN 0
#define TBL_FREEZE_START 1
#define TBL_FREEZE_BEST 2
#define TBL_LAP_START 3
#define TBL_BEST_LAP 4

/* ------------------------------------------------------------------ helpers */
static inline float clipf(float x, float lo, float hi) { return fminf(fmaxf(x, lo), hi); }
static inline float jclip(float x, float lo, float hi) { /* jnp.clip: min(max(x, lo), hi), NaN propagates */
    float y = x < lo ? lo : x;
    return y > hi ? hi : y;
}
static inline int imod(int a, int n) { int r = a % n; return r < 0 ? r + n : r; }
static inline float wrapf(float a) { return atan2f(sinf(a), cosf(a)); }
static inline float signf(float x) { return x > 0 ? 1.0f : (x < 0 ? -1.0f : x); }
static inline float hyp2(float x, float y) { return sqrtf(x * x + y * y); }

static size_t tbl_size(const Ctl *c) {
    return (size_t)c->n * WPC + (size_t)c->n * c->h * 2 + (size_t)c->n * c->d * 2 + 2 * (size_t)c->n;
}
static float *tbl(Ctl *c, int i) { return c->tables + (size_t)i * tbl_size(c); }

static void snapshot_to(Ctl *c, float *t) {
    size_t a = (size_t)c->n * WPC, b = (size_t)c->n * c->h * 2, p = (size_t)c->n * c->d * 2;
    memcpy(t, c->wp, a * 4);
    memcpy(t + a, c->act, b * 4);
    memcpy(t + a + b, c->pend, p * 4);
    for (int i = 0; i < c->n; i++) { t[a + b + p + i] = c->known[i]; t[a + b + p + c->n + i] = c->vss[i]; }
}
static void table_rows_from_current(Ctl *c, float *t, int i) {
    size_t a = (size_t)c->n * WPC, b = (size_t)c->n * c->h * 2, p = (size_t)c->n * c->d * 2;
    memcpy(t + (size_t)i * WPC, c->wp + (size_t)i * WPC, WPC * 4);
    memcpy(t + a + (size_t)i * c->h * 2, c->act + (size_t)i * c->h * 2, c->h * 2 * 4);
    memcpy(t + a + b + (size_t)i * c->d * 2, c->pend + (size_t)i * c->d * 2, c->d * 2 * 4);
    t[a + b + p + i] = c->known[i];
    t[a + b + p + c->n + i] = c->vss[i];
}
static void restore_from(Ctl *c, const float *t) {
    size_t a = (size_t)c->n * WPC, b = (size_t)c->n * c->h * 2, p = (size_t)c->n * c->d * 2;
    memcpy(c->wp, t, a * 4);
    memcpy(c->act, t + a, b * 4);
    memcpy(c->pend, t + a + b, p * 4);
    for (int i = 0; i < c->n; i++) { c->known[i] = t[a + b + p + i] != 0; c->vss[i] = t[a + b + p + c->n + i] != 0; }
    for (int i = 0; i < c->n; i++) c->h_count[i] = 0;
}

/* ------------------------------------------------------------------ dynamics (ODE:ks_pacejka) */
#include "vecmath.h"

#ifdef ATM_PROFILE
#include <time.h>
double atm_prof[8];
static double prof_now(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec * 1e6 + t.tv_nsec * 1e-3; }
#define PROF_T(v) double v = prof_now()
#define PROF_ADD(i, a, b) atm_prof[i] += (b) - (a)
#else
#define PROF_T(v)
#define PROF_ADD(i, a, b)
#endif

static void out_state(float *o, float psi_dot, float v_x, float v_y, float psi, float s_x, float s_y, float delta) {
    float vxs = v_x < 1.0e-3f ? 1.0e-3f : v_x;
    o[0] = psi_dot; o[1] = v_x; o[2] = v_y; o[3] = psi; o[4] = cosf(psi); o[5] = sinf(psi);
    o[6] = s_x; o[7] = s_y; o[8] = atanf(v_y / vxs); o[9] = delta;
}

static void dyn_substep(const float *in, float *out, float u_steer, float u_acc, const float *cp, float dt) {
    const float mu = cp[P_MU], lf = cp[P_LF], lr = cp[P_LR], h_cg = cp[P_H], m = cp[P_M], I_z = cp[P_IZ], g_ = cp[P_G];
    const float s_min = cp[P_SMIN], s_max = cp[P_SMAX], sv_min = cp[P_SVMIN], sv_max = cp[P_SVMAX];
    const float v_dead = cp[P_VDEAD];
    const float l_wb = lf + lr;
    float psi_dot = in[0], v_x = in[1], v_y = in[2], psi = in[3], s_x = in[6], s_y = in[7], delta = in[9];

    float desired = u_steer * cp[P_STEERM];
    float diff = desired - delta;
    float delta_dot = (fabsf(diff) > cp[P_SDL] ? 1.0f : 0.0f) * (diff * cp[P_SERVO]);
    delta_dot = jclip(delta_dot, sv_min, sv_max);
    {
        int at_min = (delta <= s_min) && (delta_dot <= 0.0f);
        int at_max = (delta >= s_max) && (delta_dot >= 0.0f);
        delta_dot = delta_dot * (float)(!(at_min || at_max));
        delta_dot = jclip(delta_dot, sv_min, sv_max);
    }
    float t = tanhf(25.0f * u_acc);
    float sig_neg = 0.5f * (1.0f - t), sig_pos = 0.5f * (1.0f + t);
    float neutral = fmaxf(0.0f, 1.0f - sig_neg - sig_pos);
    float scale = sig_neg * cp[P_BRAKE] + sig_pos * cp[P_ACCEL] + neutral;
    float vxd = u_acc * scale;
    {
        float vel = v_x == 0.0f ? 1.0e-4f : v_x;
        float pos_limit = vel > cp[P_VSW] ? cp[P_AMAX] * cp[P_VSW] / vel : cp[P_AMAX];
        int low = (v_x < cp[P_VMIN]) && (vxd < 0.0f), high = (v_x > cp[P_VMAX]) && (vxd > 0.0f);
        if (low || high) vxd = 0.0f;
        vxd = jclip(vxd, cp[P_AMIN], pos_limit);
        float mf = mu * g_;
        vxd = jclip(vxd, -mf, mf);
    }
    vxd = vxd + (-cp[P_CRR] * g_ * (v_x / sqrtf(v_x * v_x + v_dead * v_dead)));
    float maxf_ = mu * g_;
    vxd = jclip(vxd, -maxf_, maxf_);

    /* Pacejka */
    float pac[D_STATE];
    {
        float vxs = fmaxf(fabsf(v_x), 1.0e-3f);
        float alpha_f = -atanf((v_y + psi_dot * lf) / vxs) + signf(v_x) * delta;
        float alpha_r = -atanf((v_y - psi_dot * lr) / vxs);
        float F_zf = m * (-vxd * h_cg + g_ * lr) / (lr + lf);
        float F_zr = m * (vxd * h_cg + g_ * lf) / (lr + lf);
        float bf = cp[P_BF] * alpha_f, br = cp[P_BR] * alpha_r;
        float F_yf = mu * F_zf * cp[P_DF] * sinf(cp[P_CF] * atanf(bf - cp[P_EF] * (bf - atanf(bf))));
        float F_yr = mu * F_zr * cp[P_DR] * sinf(cp[P_CR] * atanf(br - cp[P_ER] * (br - atanf(br))));
        float q = vxd / (mu * g_);
        float lat = sqrtf(fmaxf(1.0f - q * q, 1.0e-4f));
        F_yf = F_yf * lat; F_yr = F_yr * lat;
        float v2 = vxd + (-cp[P_CURVE] * sqrtf(F_yf * F_yf + F_yr * F_yr) / m * (v_x / sqrtf(v_x * v_x + v_dead * v_dead)));
        v2 = jclip(v2, -maxf_, maxf_);
        float cp_ = cosf(psi), sp = sinf(psi), cd = cosf(delta), sd = sinf(delta);
        float d_s_x = v_x * cp_ - v_y * sp, d_s_y = v_x * sp + v_y * cp_;
        float d_v_x = v2 - F_yf * sd / m + v_y * psi_dot;
        float d_v_y = (F_yr + F_yf * cd) / m - v_x * psi_dot;
        float d_pd = (-lr * F_yr + lf * F_yf * cd) / I_z;
        float p_sx = s_x + dt * d_s_x, p_sy = s_y + dt * d_s_y;
        float p_delta = jclip(delta + dt * delta_dot, s_min, s_max);
        float p_vx = v_x + dt * d_v_x, p_vy = v_y + dt * d_v_y;
        float p_psi = wrapf(psi + dt * psi_dot);
        float p_pd = psi_dot + dt * d_pd;
        out_state(pac, p_pd, p_vx, p_vy, p_psi, p_sx, p_sy, p_delta);
    }
    /* kinematic */
    float ks[D_STATE];
    {
        float v = (v_x < 0.0f ? -1.0f : 1.0f) * sqrtf(v_x * v_x + v_y * v_y);
        float beta = atanf(tanf(delta) * lr / l_wb);
        float sxd = v * cosf(psi + beta), syd = v * sinf(psi + beta);
        float pd = v * cosf(beta) * tanf(delta) / l_wb;
        float k_sx = s_x + dt * sxd, k_sy = s_y + dt * syd;
        float k_delta = jclip(delta + dt * delta_dot, s_min, s_max);
        float vv = v + dt * vxd;
        float k_psi = wrapf(psi + dt * pd);
        float b2 = atanf(tanf(k_delta) * lr / l_wb);
        float k_vx = vv * cosf(b2), k_vy = vv * sinf(b2);
        float avz = k_vx * tanf(k_delta) / l_wb;
        out_state(ks, avz, k_vx, k_vy, k_psi, k_sx, k_sy, k_delta);
    }
    float speed = sqrtf(v_x * v_x + v_y * v_y);
    float slide_f = (v_y + lf * psi_dot) * cosf(delta) - v_x * sinf(delta);
    float slide_r = v_y - lr * psi_dot;
    float slide = fmaxf(fabsf(slide_f), fabsf(slide_r));
    float ws = 1.0f / (1.0f + expf(-4.8f * (speed - 1.75f)));
    float wl = 1.0f / (1.0f + expf(-10.0f * (slide - 0.5f)));
    float w = 1.0f - (1.0f - ws) * (1.0f - wl);
    for (int i = 0; i < D_STATE; i++) out[i] = (1.0f - w) * ks[i] + w * pac[i];
    float sy = (1.0f - w) * sinf(ks[3]) + w * sinf(pac[3]);
    float cy = (1.0f - w) * cosf(ks[3]) + w * cosf(pac[3]);
    float ps = atan2f(sy, cy);
    out[3] = ps; out[4] = cosf(ps); out[5] = sinf(ps);
}


/* one control step (nsub substeps) of the LANES rollouts in S[10][LANES]. The ks_pacejka model of dyn_substep,
 * rearranged for speed (same values up to float rounding): sin/cos of the wrapped headings are those of the
 * unwrapped ones, tan(delta) and the kinematic slip angle beta = atan(tan(delta) lr / l_wb) are algebraic
 * (cos beta = 1 / sqrt(1 + tan^2 beta)), and the slip angle and cos/sin of the heading, which the next
 * substep does not read, are computed after the last substep only. */
static void dyn_control_step_v(float S[D_STATE][LANES], const float *u0, const float *u1, const float *cp, float dt, int nsub, int nl) {
    const float mu = cp[P_MU], lf = cp[P_LF], lr = cp[P_LR], h_cg = cp[P_H], m = cp[P_M], I_z = cp[P_IZ], g_ = cp[P_G];
    const float s_min = cp[P_SMIN], s_max = cp[P_SMAX], sv_min = cp[P_SVMIN], sv_max = cp[P_SVMAX];
    const float v_dead = cp[P_VDEAD], l_wb = lf + lr;
    const float Bf = cp[P_BF], Cf = cp[P_CF], Df = cp[P_DF], Ef = cp[P_EF], Br = cp[P_BR], Cr = cp[P_CR], Dr = cp[P_DR], Er = cp[P_ER];
    const float sdl = cp[P_SDL], servo = cp[P_SERVO], steerm = cp[P_STEERM], bm = cp[P_BRAKE], am = cp[P_ACCEL];
    const float vsw = cp[P_VSW], amax = cp[P_AMAX], amin = cp[P_AMIN], vmin = cp[P_VMIN], vmax = cp[P_VMAX];
    const float crr = cp[P_CRR], crf = cp[P_CURVE];
    const float inv_m = 1.0f / m, inv_lwb = 1.0f / l_wb, inv_iz = 1.0f / I_z, inv_l = 1.0f / (lr + lf), inv_mg = 1.0f / (mu * g_);
    float kvx_l[LANES], kvy_l[LANES], pvx_l[LANES], pvy_l[LANES], w_l[LANES], acc_l[LANES];
    /* the brake / accel multiplier depends on the command only: once per control step */
#pragma omp simd
    for (int l = 0; l < nl; l++) {
        float t = v_tanh(25.0f * u1[l]);
        float sig_neg = 0.5f * (1.0f - t), sig_pos = 0.5f * (1.0f + t);
        float neutral = v_max(0.0f, 1.0f - sig_neg - sig_pos);
        acc_l[l] = u1[l] * (sig_neg * bm + sig_pos * am + neutral);
    }
    for (int sub = 0; sub < nsub; sub++) {
#pragma omp simd
        for (int l = 0; l < nl; l++) {
            float psi_dot = S[0][l], v_x = S[1][l], v_y = S[2][l], psi = S[3][l], s_x = S[6][l], s_y = S[7][l], delta = S[9][l];
            float diff = u0[l] * steerm - delta;
            float delta_dot = (fabsf(diff) > sdl ? 1.0f : 0.0f) * (diff * servo);
            delta_dot = v_clip(delta_dot, sv_min, sv_max);
            int at_min = (delta <= s_min) & (delta_dot <= 0.0f), at_max = (delta >= s_max) & (delta_dot >= 0.0f);
            delta_dot = delta_dot * ((at_min | at_max) ? 0.0f : 1.0f);
            delta_dot = v_clip(delta_dot, sv_min, sv_max);
            float vxd = acc_l[l];
            float vel = v_x == 0.0f ? 1.0e-4f : v_x;
            float pos_limit = vel > vsw ? amax * vsw / vel : amax;
            int low = (v_x < vmin) & (vxd < 0.0f), high = (v_x > vmax) & (vxd > 0.0f);
            vxd = (low | high) ? 0.0f : vxd;
            vxd = v_clip(vxd, amin, pos_limit);
            float mf = mu * g_;
            vxd = v_clip(vxd, -mf, mf);
            float ssign = v_x / sqrtf(v_x * v_x + v_dead * v_dead);
            vxd = vxd + (-crr * g_ * ssign);
            vxd = v_clip(vxd, -mf, mf);
            sc_t a1 = v_sincos(psi), a2 = v_sincos(delta);
            const float sp = a1.s, cpv = a1.c, sd = a2.s, cd = a2.c;
            /* Pacejka */
            float vxs = v_max(fabsf(v_x), 1.0e-3f);
            float sgn = v_x > 0.0f ? 1.0f : (v_x < 0.0f ? -1.0f : 0.0f);
            float alpha_f = -v_atan((v_y + psi_dot * lf) / vxs) + sgn * delta;
            float alpha_r = -v_atan((v_y - psi_dot * lr) / vxs);
            float F_zf = m * (-vxd * h_cg + g_ * lr) * inv_l;
            float F_zr = m * (vxd * h_cg + g_ * lf) * inv_l;
            float bf = Bf * alpha_f, br = Br * alpha_r;
            float F_yf = mu * F_zf * Df * v_sin(Cf * v_atan(bf - Ef * (bf - v_atan(bf))));
            float F_yr = mu * F_zr * Dr * v_sin(Cr * v_atan(br - Er * (br - v_atan(br))));
            float q = vxd * inv_mg;
            float lat = sqrtf(v_max(1.0f - q * q, 1.0e-4f));
            F_yf = F_yf * lat; F_yr = F_yr * lat;
            float v2 = vxd + (-crf * sqrtf(F_yf * F_yf + F_yr * F_yr) * inv_m * ssign);
            v2 = v_clip(v2, -mf, mf);
            float d_s_x = v_x * cpv - v_y * sp, d_s_y = v_x * sp + v_y * cpv;
            float d_v_x = v2 - F_yf * sd * inv_m + v_y * psi_dot;
            float d_v_y = (F_yr + F_yf * cd) * inv_m - v_x * psi_dot;
            float d_pd = (-lr * F_yr + lf * F_yf * cd) * inv_iz;
            float p_sx = s_x + dt * d_s_x, p_sy = s_y + dt * d_s_y;
            float n_delta = v_clip(delta + dt * delta_dot, s_min, s_max);
            float p_vx = v_x + dt * d_v_x, p_vy = v_y + dt * d_v_y;
            float p_ang = psi + dt * psi_dot;
            float p_pd = psi_dot + dt * d_pd;
            /* kinematic */
            float v = (v_x < 0.0f ? -1.0f : 1.0f) * sqrtf(v_x * v_x + v_y * v_y);
            float tdel = sd / cd;
            float tb = tdel * lr * inv_lwb;
            float cb = 1.0f / sqrtf(1.0f + tb * tb), sb = tb * cb;
            float k_sx = s_x + dt * (v * (cpv * cb - sp * sb)), k_sy = s_y + dt * (v * (sp * cb + cpv * sb));
            float pdk = v * cb * tdel * inv_lwb;
            float vv = v + dt * vxd;
            float k_ang = psi + dt * pdk;
            sc_t a4 = v_sincos(n_delta);
            float tn = a4.s / a4.c;
            float tb2 = tn * lr * inv_lwb;
            float cb2 = 1.0f / sqrtf(1.0f + tb2 * tb2), sb2 = tb2 * cb2;
            float k_vx = vv * cb2, k_vy = vv * sb2;
            float avz = k_vx * tn * inv_lwb;
            /* blend */
            float speed = sqrtf(v_x * v_x + v_y * v_y);
            float slide_f = (v_y + lf * psi_dot) * cd - v_x * sd;
            float slide_r = v_y - lr * psi_dot;
            float slide = v_max(fabsf(slide_f), fabsf(slide_r));
            float ws = 1.0f / (1.0f + v_exp(-4.8f * (speed - 1.75f)));
            float wl = 1.0f / (1.0f + v_exp(-10.0f * (slide - 0.5f)));
            float w = 1.0f - (1.0f - ws) * (1.0f - wl), iw = 1.0f - w;
            sc_t a5 = v_sincos(p_ang), a6 = v_sincos(k_ang);
            S[0][l] = iw * avz + w * p_pd;
            S[1][l] = iw * k_vx + w * p_vx;
            S[2][l] = iw * k_vy + w * p_vy;
            S[6][l] = iw * k_sx + w * p_sx;
            S[7][l] = iw * k_sy + w * p_sy;
            S[9][l] = iw * n_delta + w * n_delta;
            S[3][l] = v_atan2(iw * a6.s + w * a5.s, iw * a6.c + w * a5.c);
            kvx_l[l] = k_vx; kvy_l[l] = k_vy; pvx_l[l] = p_vx; pvy_l[l] = p_vy; w_l[l] = w;
        }
    }
#pragma omp simd
    for (int l = 0; l < nl; l++) {
        float w = w_l[l], iw = 1.0f - w;
        float pvx_s = pvx_l[l] < 1.0e-3f ? 1.0e-3f : pvx_l[l], kvx_s = kvx_l[l] < 1.0e-3f ? 1.0e-3f : kvx_l[l];
        S[8][l] = iw * v_atan(kvy_l[l] / kvx_s) + w * v_atan(pvy_l[l] / pvx_s);
        sc_t a7 = v_sincos(S[3][l]);
        S[4][l] = a7.c; S[5][l] = a7.s;
    }
}

static void rollout_chunk(const Ctl *c, int b0, int nb, const float *s0, const float *actions, const float *pend, float *out) {
    const int h = c->h, d = c->d;
    const float dt_sub = (float)(c->dt / 4.0), cap = (float)MAX_TRANSLATIONAL_CONTROL;
    float S[D_STATE][LANES], q[17][2][LANES], u0[LANES], u1[LANES];
    for (int l = 0; l < LANES; l++) {
        int b = b0 + (l < nb ? l : nb - 1);
        for (int i = 0; i < D_STATE; i++) S[i][l] = s0[(size_t)b * D_STATE + i];
        for (int i = 0; i < d; i++) { q[i][0][l] = pend[((size_t)b * d + i) * 2]; q[i][1][l] = pend[((size_t)b * d + i) * 2 + 1]; }
    }
    for (int l = 0; l < nb; l++) memcpy(out + (size_t)(b0 + l) * (h + 1) * D_STATE, s0 + (size_t)(b0 + l) * D_STATE, D_STATE * 4);
    for (int t = 0; t < h; t++) {
        for (int l = 0; l < LANES; l++) {
            int b = b0 + (l < nb ? l : nb - 1);
            q[d][0][l] = actions[((size_t)b * h + t) * 2]; q[d][1][l] = actions[((size_t)b * h + t) * 2 + 1];
            u0[l] = q[0][0][l] * c->denorm[0];
            u1[l] = v_clip(q[0][1][l] * c->denorm[1], -cap, cap);
            for (int i = 0; i < d; i++) { q[i][0][l] = q[i + 1][0][l]; q[i][1][l] = q[i + 1][1][l]; }
        }
        dyn_control_step_v(S, u0, u1, c->cp, dt_sub, 4, nb < 8 ? nb : LANES);
#pragma omp simd
        for (int l = 0; l < LANES; l++) S[S_TH][l] = v_atan2(S[S_SIN][l], S[S_COS][l]);
        for (int l = 0; l < nb; l++) {
            float *o = out + ((size_t)(b0 + l) * (h + 1) + t + 1) * D_STATE;
            for (int i = 0; i < D_STATE; i++) o[i] = S[i][l];
        }
    }
}

/* states (B, h + 1, 10) for actions (B, h, 2) from s0 (B, 10) with delay queues pend (B, d, 2): scalar libm version */
static void rollout_scalar(Ctl *c, int B, const float *s0, const float *actions, const float *pend, float *out) {
    const int h = c->h, d = c->d;
    const float dt_sub = (float)(c->dt / 4.0);
    const float cap = (float)MAX_TRANSLATIONAL_CONTROL;
    for (int b = 0; b < B; b++) {
        float s[D_STATE], q[17][2];
        memcpy(s, s0 + (size_t)b * D_STATE, sizeof s);
        for (int i = 0; i < d; i++) { q[i][0] = pend[((size_t)b * d + i) * 2]; q[i][1] = pend[((size_t)b * d + i) * 2 + 1]; }
        float *o = out + (size_t)b * (h + 1) * D_STATE;
        memcpy(o, s, sizeof s);
        for (int t = 0; t < h; t++) {
            q[d][0] = actions[((size_t)b * h + t) * 2]; q[d][1] = actions[((size_t)b * h + t) * 2 + 1];
            float a0 = q[0][0] * c->denorm[0], a1 = q[0][1] * c->denorm[1];
            for (int i = 0; i < d; i++) { q[i][0] = q[i + 1][0]; q[i][1] = q[i + 1][1]; }
            a1 = jclip(a1, -cap, cap);
            for (int sub = 0; sub < 4; sub++) {
                float nx[D_STATE];
                dyn_substep(s, nx, a0, a1, c->cp, dt_sub);
                memcpy(s, nx, sizeof s);
            }
            s[S_TH] = atan2f(s[S_SIN], s[S_COS]);
            memcpy(o + (size_t)(t + 1) * D_STATE, s, sizeof s);
        }
    }
}

static void rollout(Ctl *c, int B, const float *s0, const float *actions, const float *pend, float *out) {
    if (c->scalar_math) { rollout_scalar(c, B, s0, actions, pend, out); return; }
    int chunks = (B + LANES - 1) / LANES;
#pragma omp parallel for num_threads(c->threads) schedule(static) if (c->threads > 1 && chunks > 1)
    for (int k = 0; k < chunks; k++) {
        int b0 = k * LANES, nb = B - b0 < LANES ? B - b0 : LANES;
        rollout_chunk(c, b0, nb, s0, actions, pend, out);
    }
}

/* ------------------------------------------------------------------ walls */
static void cell_of(const Ctl *c, double x, double y, int *row, int *col, int *inside) {
    double xt = x - c->ox, yt = y - c->oy;
    double xr = xt * c->ocos + yt * c->osin, yr = -xt * c->osin + yt * c->ocos;
    *inside = (xr >= 0) && (xr < c->gw * c->res) && (yr >= 0) && (yr < c->gh * c->res);
    double cf = floor(xr / c->res), rf = floor(yr / c->res);
    if (isnan(cf)) cf = 0; if (isnan(rf)) rf = 0;
    cf = fmin(fmax(cf, 0.0), c->gw - 1.0);
    rf = fmin(fmax(rf, 0.0), c->gh - 1.0);
    *col = (int)cf; *row = (int)rf;
}
/* Wall distance under the 4 body corners of T states (stride 10), vectorized over the states: wv (T, 4) and
 * inside (T, 4). The corners are float64 as in Python; cos/sin of the heading come from the float routine
 * (relative error 1e-7, a few 1e-8 m at the corners). */
static void corner_walls(const Ctl *c, const float *S, int T, float *wv, int *inside) {
    const double ox = c->ox, oy = c->oy, oc = c->ocos, os = c->osin, res = c->res;
    const double wmax = c->gw * res, hmax = c->gh * res, gw1 = c->gw - 1.0, gh1 = c->gh - 1.0;
    const float *wall = c->wall; const int gw = c->gw;
    double cs[128], sn[128], xs[128], ys[128];
    for (int t = 0; t < T; t++) { xs[t] = S[t * D_STATE + S_X]; ys[t] = S[t * D_STATE + S_Y]; }
#pragma omp simd
    for (int t = 0; t < T; t++) { sc_t r = v_sincos(S[t * D_STATE + S_TH]); cs[t] = r.c; sn[t] = r.s; }
    double rfs[128], cfs[128], ins[128];
    for (int i = 0; i < 4; i++) {
        const double kx = c->corner_x[i], ky = c->corner_y[i];
#pragma omp simd
        for (int t = 0; t < T; t++) {
            double px = xs[t] + cs[t] * kx - sn[t] * ky, py = ys[t] + sn[t] * kx + cs[t] * ky;
            double xt = px - ox, yt = py - oy;
            double xr = xt * oc + yt * os, yr = -xt * os + yt * oc;
            double in = ((xr >= 0) & (xr < wmax) & (yr >= 0) & (yr < hmax)) ? 1.0 : 0.0;
            double cf = floor(xr / res), rf = floor(yr / res);
            cf = cf < 0.0 ? 0.0 : (cf > gw1 ? gw1 : cf);
            rf = rf < 0.0 ? 0.0 : (rf > gh1 ? gh1 : rf);
            cfs[t] = cf; rfs[t] = rf; ins[t] = in;
        }
        for (int t = 0; t < T; t++) {
            wv[t * 4 + i] = wall[(int)rfs[t] * gw + (int)cfs[t]];
            inside[t * 4 + i] = ins[t] != 0.0;
        }
    }
}

static void field_at(const Ctl *c, float x, float y, float *len, int64_t *lab, float *dir) {
    int r, k, in;
    cell_of(c, (double)x, (double)y, &r, &k, &in);
    size_t i = (size_t)r * c->gw + k;
    *len = c->tlen[i]; *lab = c->tlab[i];
    if (dir) { dir[0] = c->tdir[2 * i]; dir[1] = c->tdir[2 * i + 1]; }
}
static int matchable(const Ctl *c, int64_t label, int j) {
    if (label < 0) return 1;
    int gap = imod(j - (int)label, c->n);
    int g2 = c->n - gap;
    return (gap < g2 ? gap : g2) <= TRACK_WINDOW;
}
static float detour(const Ctl *c, float x, float y) {
    float len; int64_t lab;
    field_at(c, x, y, &len, &lab, NULL);
    int l = lab < 0 ? 0 : (int)lab;
    float straight = hyp2(x - c->anchor[2 * l], y - c->anchor[2 * l + 1]);
    return lab >= 0 ? len - straight : 0.0f;
}

/* ------------------------------------------------------------------ matching positions to the memory */
#define WPX(i) c->wp[(size_t)(i) * WPC + WP_X]
#define WPY(i) c->wp[(size_t)(i) * WPC + WP_Y]

/* _raceline_segment / nearest_waypoint_index: segment index and clamped progress, matchable waypoints only */
static int segment_of(const Ctl *c, float px, float py, float *progress_out, int masked) {
    int64_t label = -1;
    if (masked) { float len; field_at(c, px, py, &len, &label, NULL); }
    float best = INFINITY; int bi = 0; float bp = 0;
    for (int i = 0; i < c->n; i++) {
        int j = (i + 1) % c->n;
        float sx = WPX(j) - WPX(i), sy = WPY(j) - WPY(i);
        float l2 = fmaxf(sx * sx + sy * sy, 1e-12f);
        float pr = ((px - WPX(i)) * sx + (py - WPY(i)) * sy) / l2;
        pr = jclip(pr, 0.0f, 1.0f);
        float qx = WPX(i) + pr * sx, qy = WPY(i) + pr * sy;
        float d2 = (px - qx) * (px - qx) + (py - qy) * (py - qy);
        if (masked && !matchable(c, label, i)) d2 = INFINITY;
        if (i == 0 || d2 < best) { best = d2; bi = i; bp = pr; } /* argmin: first minimum */
    }
    *progress_out = bp;
    return bi;
}
static int nearest_waypoint_index(const Ctl *c, const float *s) {
    float along;
    int seg = segment_of(c, s[S_X], s[S_Y], &along, 1);
    int ahead = along <= 0 ? seg : (along >= 1 ? seg + 2 : seg + 1);
    return imod(ahead + IGNORE_STEPS, c->n);
}
static int matched_count(const Ctl *c, int closest, int steps) {
    double duration = (steps - 1 > 0 ? steps - 1 : 0) * c->dt;
    float limit = (float)(c->share * duration);
    double cum = 0; int covered = 0;
    for (int t = 0; t < c->n - 1; t++) {
        int a = (closest + t) % c->n, b = (closest + t + 1) % c->n;
        float len = hyp2(WPX(b) - WPX(a), WPY(b) - WPY(a));
        float sp = fmaxf(c->wp[(size_t)a * WPC + WP_SPEED], 0.5f);
        cum += (double)(len / sp);
        if ((float)cum <= limit) covered++;
    }
    int m = covered + 1;
    if (m < 1) m = 1;
    return m < c->n ? m : c->n;
}

/* ------------------------------------------------------------------ line crossings (Sec. 3.4) */
/* states (B, T, 10); idx (J); times (B, J) NaN if not crossed; at (B, J, 10) */
static void line_crossings(const Ctl *c, int B, int T, const float *states, int J, const int *idx, float *times, float *at) {
#pragma omp parallel for num_threads(c->threads) schedule(static) if (c->threads > 1 && B > 8)
    for (int b = 0; b < B; b++) {
        for (int j = 0; j < J; j++) {
        int w = idx[j];
        float ax = c->anchor[2 * w], ay = c->anchor[2 * w + 1];
        float tx = c->tangent[2 * w], ty = c->tangent[2 * w + 1], ox = c->ortho[2 * w], oy = c->ortho[2 * w + 1];
        float stored = (WPX(w) - ax) * ox + (WPY(w) - ay) * oy;
        {
            const float *S = states + (size_t)b * T * D_STATE;
            int k = -1; float a0 = 0, a1 = 0;
            float al[128], nr[128];
#pragma omp simd
            for (int t = 0; t < T; t++) {
                float rx = S[t * D_STATE + S_X] - ax, ry = S[t * D_STATE + S_Y] - ay;
                al[t] = rx * tx + ry * ty;
                nr[t] = fabsf((rx * ox + ry * oy) - stored) < (float)WINDOW_LINE_REACH ? 1.0f : 0.0f;
            }
            for (int t = 1; t < T; t++)
                if (al[t - 1] < 0 && al[t] >= 0 && nr[t - 1] != 0.0f && nr[t] != 0.0f) { k = t - 1; a0 = al[t - 1]; a1 = al[t]; break; }
            int crossed = k >= 0;
            if (!crossed) {
                k = 0;
                float rx = S[S_X] - ax, ry = S[S_Y] - ay; a0 = rx * tx + ry * ty;
                rx = S[D_STATE + S_X] - ax; ry = S[D_STATE + S_Y] - ay; a1 = rx * tx + ry * ty;
            }
            float frac = jclip(-a0 / fmaxf(a1 - a0, 1e-9f), 0.0f, 1.0f);
            times[(size_t)b * J + j] = crossed ? (float)k + frac : NAN;
            float *o = at + ((size_t)b * J + j) * D_STATE;
            const float *s0 = S + (size_t)k * D_STATE, *s1 = S + (size_t)(k + 1) * D_STATE;
            for (int i = 0; i < D_STATE; i++) o[i] = s0[i] + frac * (s1[i] - s0[i]);
            o[S_TH] = atan2f(o[S_SIN], o[S_COS]);
        }
        }
    }
}
static float window_error(const Ctl *c, const float *at, int w) {
    const float *r = c->wp + (size_t)w * WPC;
    float dx = at[S_X] - r[WP_X], dy = at[S_Y] - r[WP_Y];
    float lateral = fabsf(dx * c->ortho[2 * w] + dy * c->ortho[2 * w + 1]);
    float heading = fabsf(wrapf(at[S_TH] - r[WP_HEADING]));
    float speed = fabsf(at[S_VX] - r[WP_SPEED]);
    float drift = fabsf(at[S_VY] - r[WP_DRIFT]);
    float yaw = fabsf(at[S_YAW] - r[WP_YAW]);
    return (float)WE_LATERAL * lateral + (float)WE_HEADING * heading + (float)WE_SPEED * speed
        + (float)WE_DRIFT * drift + (float)WE_YAW * yaw;
}
/* values (L, 2) issued at start, start + 1, ...; interpolated at times (M,) into out (M, 2) */
static void timeline_at(const float *values, int L, float start, const float *times, int M, float *out) {
    int last = L - 1;
    for (int m = 0; m < M; m++) {
        float pos = times[m] - start;
        if (!isnan(pos)) { pos = pos > 0.0f ? pos : 0.0f; pos = pos < (float)last ? pos : (float)last; }
        int64_t lo = (int64_t)floorf(pos);
        if (lo > last) lo = last;
        int64_t hi = lo + 1 < last ? lo + 1 : last;
        float frac = pos - (float)lo;
        for (int i = 0; i < 2; i++) out[m * 2 + i] = values[lo * 2 + i] * (1.0f - frac) + values[hi * 2 + i] * frac;
    }
}
static void write_waypoint_state(Ctl *c, int idx, const float *s) {
    float ax = c->anchor[2 * idx], ay = c->anchor[2 * idx + 1], ox = c->ortho[2 * idx], oy = c->ortho[2 * idx + 1];
    float dot = (s[S_X] - ax) * ox + (s[S_Y] - ay) * oy;
    float *r = c->wp + (size_t)idx * WPC;
    r[WP_X] = ax + dot * ox;
    r[WP_Y] = ay + dot * oy;
    r[WP_HEADING] = s[S_TH];
    r[WP_SPEED] = s[S_VX] < 0.0f ? 0.0f : s[S_VX];
    r[WP_DRIFT] = s[S_VY];
    r[WP_STEER] = s[S_STEER];
    r[WP_YAW] = s[S_YAW];
    r[WP_SLIP] = s[S_SLIP];
    c->vss[idx] = 1;
}
static void waypoint_state(const Ctl *c, int w, float *s) {
    const float *r = c->wp + (size_t)w * WPC;
    memset(s, 0, D_STATE * 4);
    float h = r[WP_HEADING];
    s[S_X] = r[WP_X]; s[S_Y] = r[WP_Y]; s[S_TH] = h; s[S_SIN] = sinf(h); s[S_COS] = cosf(h);
    s[S_VX] = r[WP_SPEED]; s[S_VY] = r[WP_DRIFT]; s[S_STEER] = r[WP_STEER]; s[S_YAW] = r[WP_YAW]; s[S_SLIP] = r[WP_SLIP];
}
static int wknown(const Ctl *c, int i) { return c->known[i] && c->vss[i]; }

static void issued_actions(const Ctl *c, float *out) {
    memset(out, 0, (size_t)c->d * 2 * 4);
    int n = c->n_issued;
    for (int i = 0; i < n; i++) { out[(c->d - n + i) * 2] = c->issued[i][0]; out[(c->d - n + i) * 2 + 1] = c->issued[i][1]; }
}

/* ------------------------------------------------------------------ history H_i */
static void hist_push(Ctl *c, int k) {
    int s = c->h_start[k], n = c->h_count[k];
    int slot;
    if (n == WINDOW_HISTORY) { slot = s; c->h_start[k] = (s + 1) % WINDOW_HISTORY; }
    else { slot = (s + n) % WINDOW_HISTORY; c->h_count[k] = n + 1; }
    size_t e = (size_t)k * WINDOW_HISTORY + slot;
    c->h_step[e] = c->total;
    memcpy(c->h_row + e * WPC, c->wp + (size_t)k * WPC, WPC * 4);
    memcpy(c->h_act + e * c->h * 2, c->act + (size_t)k * c->h * 2, (size_t)c->h * 2 * 4);
    c->h_known[e] = c->known[k];
    memcpy(c->h_pend + e * c->d * 2, c->pend + (size_t)k * c->d * 2, (size_t)c->d * 2 * 4);
}
static void revert_window_updates(Ctl *c) {
    if (!c->has_last_lap_steps) return;
    int64_t since = c->total - c->last_lap_steps;
    for (int off = -c->back; off <= c->ahead; off++) {
        int idx = imod(c->car_wp + off, c->n);
        int found = 0; size_t e = 0;
        while (c->h_count[idx] > 0) {
            size_t last = (size_t)idx * WINDOW_HISTORY + (c->h_start[idx] + c->h_count[idx] - 1) % WINDOW_HISTORY;
            if (!(c->h_step[last] > since)) break;
            e = last; found = 1; c->h_count[idx]--;
        }
        if (!found) continue;
        memcpy(c->wp + (size_t)idx * WPC, c->h_row + e * WPC, WPC * 4);
        memcpy(c->act + (size_t)idx * c->h * 2, c->h_act + e * c->h * 2, (size_t)c->h * 2 * 4);
        c->known[idx] = c->h_known[e];
        memcpy(c->pend + (size_t)idx * c->d * 2, c->h_pend + e * c->d * 2, (size_t)c->d * 2 * 4);
    }
}
static void revert_nearby(Ctl *c) {
    if (c->car_wp < 0 || c->frozen || !c->seen_on_track) return;
    revert_window_updates(c);
}

/* ------------------------------------------------------------------ stall / recovery */
static void reset_stall(Ctl *c) {
    c->seen_on_track = 0; c->was_off_track = 1; c->stall_phase = 0; c->reverse_left = 0;
    c->backtrack_wp = -1; c->stalled = 0; c->ph_count = 0; c->ph_start = 0;
}
static void start_backtrack(Ctl *c, int car_wp) {
    c->ph_count = 0; c->ph_start = 0;
    c->stall_phase = 1; c->reverse_left = STALL_REVERSE_STEPS;
    c->backtrack_wp = imod(car_wp - STALL_BACKTRACK_WAYPOINTS, c->n);
    c->stalled = 0;
}
static void update_stall(Ctl *c, float x, float y, int car_wp) {
    if (c->stall_phase == 1) {
        float d = hyp2(x - WPX(c->backtrack_wp), y - WPY(c->backtrack_wp));
        if (c->reverse_left <= 0 || d < 0.5f) { c->stall_phase = 2; c->stall_anchor[0] = x; c->stall_anchor[1] = y; }
    } else if (c->stall_phase == 2) {
        if (hyp2(x - c->stall_anchor[0], y - c->stall_anchor[1]) >= (float)STALL_DISTANCE) {
            c->stall_phase = 0; c->ph_count = 0; c->ph_start = 0;
        }
    } else {
        long steps = lround(STALL_TIME / c->dt); if (steps < 1) steps = 1;
        int slot = (c->ph_start + c->ph_count) % 64;
        c->pose_hist[slot][0] = x; c->pose_hist[slot][1] = y; c->ph_count++;
        while (c->ph_count > steps + 1) { c->ph_start = (c->ph_start + 1) % 64; c->ph_count--; }
        if (c->ph_count > steps) {
            float *a = c->pose_hist[c->ph_start], *b = c->pose_hist[(c->ph_start + c->ph_count - 1) % 64];
            if (hyp2(b[0] - a[0], b[1] - a[1]) < (float)STALL_DISTANCE) start_backtrack(c, car_wp);
        }
    }
    c->stalled = c->stall_phase == 2;
}
static void capture_driven_table(Ctl *c) {
    int car = c->car_wp;
    if (car < 0) return;
    float *t = tbl(c, TBL_DRIVEN);
    if (!c->has_table[TBL_DRIVEN]) { snapshot_to(c, t); c->has_table[TBL_DRIVEN] = 1; c->driven_last = car; return; }
    int ahead = imod(car - c->driven_last, c->n);
    if (ahead == 0) return;
    if (ahead <= c->n / 4) { for (int i = 0; i < ahead; i++) table_rows_from_current(c, t, (c->driven_last + 1 + i) % c->n); }
    else table_rows_from_current(c, t, car);
    c->driven_last = car;
}
static void note_off_track_pass(Ctl *c, int off) {
    if (c->car_wp < 0 || !c->seen_on_track) return;
    int car = c->car_wp;
    for (int i = 0; i < c->n; i++) {
        int gap = imod(i - car, c->n), g2 = c->n - gap;
        if ((gap < g2 ? gap : g2) > 10) c->off_marked[i] = 0;
    }
    if (off && !c->off_marked[car]) { c->off_marked[car] = 1; c->off_count[car] += 1.0f; }
}
static float raceline_distance(const Ctl *c, const float *s) {
    float pr;
    int st = segment_of(c, s[S_X], s[S_Y], &pr, 1);
    int en = (st + 1) % c->n;
    float qx = WPX(st) + pr * (WPX(en) - WPX(st)), qy = WPY(st) + pr * (WPY(en) - WPY(st));
    float dist = hyp2(s[S_X] - qx, s[S_Y] - qy);
    if ((double)detour(c, s[S_X], s[S_Y]) > DETOUR_START) {
        float len; int64_t lab; field_at(c, s[S_X], s[S_Y], &len, &lab, NULL);
        return fmaxf(dist, len);
    }
    return dist;
}
static void refresh_recovery(Ctl *c, const float *s) {
    float x = s[S_X], y = s[S_Y];
    float line = raceline_distance(c, s);
    {
        float len; int64_t lab; field_at(c, x, y, &len, &lab, NULL);
        float best = INFINITY; int bi = 0;
        for (int i = 0; i < c->n; i++) {
            float d = hyp2(WPX(i) - x, WPY(i) - y);
            if (!matchable(c, lab, i)) d = INFINITY;
            if (i == 0 || d < best) { best = d; bi = i; }
        }
        c->car_wp = bi;
    }
    capture_driven_table(c);
    int on_track = (double)line <= c->corridor;
    if (on_track && c->heading_limit > 0.0) {
        double err = (double)s[S_TH] - (double)c->wp[(size_t)c->car_wp * WPC + WP_HEADING];
        on_track = fabs(atan2(sin(err), cos(err))) <= c->heading_limit;
    }
    if (on_track) c->seen_on_track = 1;
    update_stall(c, x, y, c->car_wp);
    c->off_track = (!on_track) || c->stalled;
    int affects = c->off_track && (double)c->episode * c->dt >= OFF_TRACK_GRACE;
    if (affects && !c->was_off_track) revert_nearby(c);
    c->was_off_track = affects;
    c->recover = c->off_track || c->stall_phase == 1;
    note_off_track_pass(c, affects);
}

/* ------------------------------------------------------------------ sampling */
static float reflectf(float x, float lo, float hi) { /* torch.remainder: the result has the sign of the divisor */
    float w = hi - lo, y = fmodf(x - lo, 2.0f * w);
    if (y < 0) y += 2.0f * w;
    return lo + (y > w ? 2.0f * w - y : y);
}
/* nominal (h, 2), eps (count, h, 2) -> out (count, h, 2) */
static void sample_actions(Ctl *c, const float *nominal, int count, double noise_scale, const float *eps, float *out) {
    const int h = c->h;
    float ns[2];
    for (int i = 0; i < 2; i++) {
        float v = (float)noise_scale * (float)c->noise_std[i];
        ns[i] = v / c->denorm[i];
        if (c->off_track || c->stall_phase == 1) ns[i] = ns[i] * (float)R_NOISE_SCALE;
    }
    double rho = c->rho < 0 ? 0 : (c->rho > 0.999 ? 0.999 : c->rho);
    float fresh = (float)sqrt(1.0 - rho * rho);
    float one_m_rho = (float)(1.0 - rho);
    float rhof = (float)rho;
    for (int b = 0; b < count; b++) {
        const float *e = eps + (size_t)b * h * 2;
        float *o = out + (size_t)b * h * 2;
        for (int t = 0; t < h; t++) for (int i = 0; i < 2; i++) o[t * 2 + i] = nominal[t * 2 + i] + e[t * 2 + i] * ns[i];
        if (rho > 0.0) {
            for (int t = 1; t < h; t++) for (int i = 0; i < 2; i++) {
                float drift = one_m_rho * nominal[t * 2 + i];
                float kick = (fresh * ns[i]) * e[t * 2 + i];
                float v = o[(t - 1) * 2 + i] * rhof;
                v = v + drift;
                v = v + kick;
                o[t * 2 + i] = v;
            }
        }
        if (c->reflect) /* ablation: commands beyond the limits are mirrored back inside instead of clipped */
            for (int t = 0; t < h; t++) {
                o[t * 2] = reflectf(o[t * 2], -1.0f, 1.0f);
                o[t * 2 + 1] = reflectf(o[t * 2 + 1], c->brake_lim, c->accel_lim);
            }
        for (int t = 0; t < h; t++) {
            o[t * 2] = jclip(o[t * 2], -1.0f, 1.0f);
            o[t * 2 + 1] = jclip(o[t * 2 + 1], c->brake_lim, c->accel_lim);
        }
    }
}
static void with_fallback_samples(Ctl *c, float *actions, const float *nominal_in, double speed) {
    const int h = c->h;
    const float *nominal = nominal_in ? nominal_in : c->abuf;
    float fixed[12][64][2];
    int nf = 0;
    for (int t = 0; t < h; t++) { fixed[nf][t][0] = c->abuf[t * 2]; fixed[nf][t][1] = c->abuf[t * 2 + 1]; }
    nf++;
    const float scales[2] = {0.5f, 0.75f};
    for (int s = 0; s < 2; s++, nf++)
        for (int t = 0; t < h; t++) { fixed[nf][t][0] = nominal[t * 2] * scales[s]; fixed[nf][t][1] = nominal[t * 2 + 1]; }
    if (speed < CREEP_SPEED) {
        int steps = (int)ceil((CREEP_SPEED - speed) / (CREEP_ACCEL * c->dt));
        float thr = (float)CREEP_ACCEL / c->denorm[1];
        const float steers[4] = {-1.0f, -0.5f, 0.5f, 1.0f};
        for (int s = 0; s < 4; s++, nf++)
            for (int t = 0; t < h; t++) { fixed[nf][t][0] = steers[s]; fixed[nf][t][1] = t < steps ? thr : 0.0f; }
        double braking = CREEP_ACCEL * c->brake_mult;
        steps = (int)ceil(((speed > 0.0 ? speed : 0.0) + BACK_OFF_SPEED) / (braking * c->dt));
        float rev = -(float)CREEP_ACCEL / c->denorm[1];
        const float st2[2] = {-1.0f, 1.0f};
        for (int s = 0; s < 2; s++, nf++)
            for (int t = 0; t < h; t++) { fixed[nf][t][0] = st2[s]; fixed[nf][t][1] = t < steps ? rev : 0.0f; }
    }
    if (nf >= c->k) return;
    for (int f = 0; f < nf; f++) memcpy(actions + (size_t)(c->k - nf + f) * h * 2, fixed[f], (size_t)h * 2 * 4);
}

/* ------------------------------------------------------------------ driving objective (Sec. 3.3) */
static void drive_costs_one(const Ctl *c, const float *S, int T, const float *dist, const float *rows, int width, int count,
                            float *drive, int *active, int *late, float *closeness) {
    /* waypoint matching */
    int taken[128] = {0};
    int *best_idx = (int *)malloc(sizeof(int) * width), *valid = (int *)malloc(sizeof(int) * width);
    /* padding columns (j >= count) are all inf: argmin 0, not reachable, nothing taken */
    float col[128];
    for (int j = 0; j < width; j++) {
        if (j >= count) { best_idx[j] = 0; valid[j] = 0; continue; }
        float bv = INFINITY;
        for (int t = 0; t < T; t++) { col[t] = taken[t] ? INFINITY : dist[j * T + t]; bv = col[t] < bv ? col[t] : bv; }
        int bi = 0;
        if (bv == bv) { for (int t = 0; t < T; t++) if (col[t] == bv) { bi = t; break; } }
        else { for (int t = 0; t < T; t++) if (col[t] != col[t]) { bi = t; break; } } /* argmin returns the first NaN */
        int reach = isfinite(bv);
        taken[bi] = taken[bi] | reach;
        best_idx[j] = bi; valid[j] = reach;
    }
    int cv = 0;
    float distance = 0, heading = 0, drift = 0, shortfall = 0, overspeed = 0, fast = -INFINITY;
    const float tsf = (float)TARGET_SPEED_FACTOR;
    for (int j = 0; j < width; j++) {
        int ix = valid[j] ? best_idx[j] : 0;
        const float *m = S + (size_t)ix * D_STATE;
        const float *r = rows + j * 5;
        float dx = m[S_X] - r[0], dy = m[S_Y] - r[1];
        distance += valid[j] ? sqrtf(dx * dx + dy * dy) : 0.0f;
        heading += valid[j] ? fabsf(wrapf(m[S_TH] - r[2])) : 0.0f;
        float sp = m[S_VX], target = r[3] * tsf;
        drift += valid[j] ? fabsf(m[S_VY] - r[4]) : 0.0f;
        shortfall += valid[j] ? fmaxf(target - sp, 0.0f) : 0.0f;
        overspeed += valid[j] ? fmaxf(sp - target, 0.0f) : 0.0f;
        if (valid[j]) { cv++; if ((float)ix > fast) fast = (float)ix; }
    }
    float counts = (float)(cv > 1 ? cv : 1);
    float dr = ((float)c->w_pos * distance + (float)c->w_head * heading + (float)c->w_short * shortfall
                + overspeed * (float)c->w_over + (float)c->w_drift * drift + (float)c->w_arrival * fast) / counts;
    float mn = INFINITY;
    for (int t = 1; t < T; t++) if (S[t * D_STATE + S_VX] < mn) mn = S[t * D_STATE + S_VX];
    dr = dr + (mn < 0 ? (float)c->w_reverse * fabsf(mn) : 0.0f);
    *drive = dr; *active = cv > 0;
    /* walls */
    int first_crash = -1;
    float close = 0;
    const float border = (float)c->margin, clr = (float)WALL_CLEARANCE;
    const float span = (float)fmax(WALL_CLEARANCE - c->margin, 1e-3);
    float wv[128 * 4]; int inb[128 * 4];
    corner_walls(c, S, T, wv, inb);
    for (int t = 0; t < T; t++) {
        int crashed = 0; float cd = INFINITY;
        for (int i = 0; i < 4; i++) {
            float w = wv[t * 4 + i]; int in = inb[t * 4 + i];
            if (!in || w < border) crashed = 1;
            float v = in ? w : 0.0f;
            if (v < cd) cd = v;
        }
        if (crashed && first_crash < 0) first_crash = t;
        close += jclip((clr - cd) / span, 0.0f, 1.0f);
    }
    *late = T - (first_crash >= 0 ? first_crash : T);
    *closeness = close;
    free(best_idx); free(valid);
}

static float recovery_cost(const Ctl *c, const float *S, int T, int start) {
    const int nw = R_WINDOW + 3;
    float sd = 0, sh = 0, slow = 0, fast = 0, rev = 0, slip = 0, yaw = 0, last_d = 0, last_h = 0;
    for (int t = 0; t < T; t++) {
        const float *s = S + (size_t)t * D_STATE;
        float px = s[S_X], py = s[S_Y];
        float nd = INFINITY; int near = 0;
        for (int q = 0; q < nw; q++) {
            int w = imod(start - 3 + q, c->n);
            float d = hyp2(px - WPX(w), py - WPY(w));
            if (q == 0 || d < nd) { nd = d; near = w; }
        }
        float th = c->wp[(size_t)near * WPC + WP_HEADING];
        float ct = (px - WPX(near)) * (-sinf(th)) + (py - WPY(near)) * cosf(th);
        float wanted = th - jclip((float)R_STEER_IN * ct, -(float)R_STEER_IN_MAX, (float)R_STEER_IN_MAX);
        float len; int64_t lab; float dir[2];
        field_at(c, px, py, &len, &lab, dir);
        float det = jclip((detour(c, px, py) - (float)DETOUR_START) / (float)DETOUR_SPAN, 0.0f, 1.0f);
        float turn = atan2f(dir[1], dir[0]) - wanted;
        wanted = wanted + det * atan2f(sinf(turn), cosf(turn));
        if (det > 0) nd = fmaxf(nd, len);
        float he = fabsf(wrapf(s[S_TH] - wanted));
        float speed = s[S_VX];
        float along = he < (float)R_GATE ? 1.0f : 0.0f;
        sd += nd; sh += he;
        slow += fmaxf((float)R_SPEED_MIN - speed, 0.0f) * along;
        fast += fmaxf(speed - (float)R_SPEED_MAX, 0.0f);
        rev += fmaxf(-speed, 0.0f);
        slip += fmaxf(fabsf(s[S_VY]) - 1.0f, 0.0f);
        yaw += fmaxf(fabsf(s[S_YAW]) - 3.0f, 0.0f);
        if (t == T - 1) { last_d = nd; last_h = he; }
    }
    float Tf = (float)T;
    return (float)R_DISTANCE * (sd / Tf + last_d) + (float)R_HEADING * (sh / Tf + last_h)
        + (float)R_SPEED_MIN_W * (slow / Tf) + (float)R_SPEED_MAX_W * (fast / Tf) + (float)R_REVERSE * (rev / Tf)
        + (float)R_SLIP * (slip / Tf) + (float)R_YAW * (yaw / Tf);
}
static float backtrack_cost(const Ctl *c, const float *S, int T) {
    float tx = WPX(c->backtrack_wp), ty = WPY(c->backtrack_wp);
    float sd = 0, slip = 0, yaw = 0, fast = 0, last = 0;
    for (int t = 0; t < T; t++) {
        const float *s = S + (size_t)t * D_STATE;
        float d = hyp2(s[S_X] - tx, s[S_Y] - ty);
        sd += d; if (t == T - 1) last = d;
        slip += fmaxf(fabsf(s[S_VY]) - 1.0f, 0.0f);
        yaw += fmaxf(fabsf(s[S_YAW]) - 3.0f, 0.0f);
        fast += fmaxf(fabsf(s[S_VX]) - (float)R_SPEED_MAX, 0.0f);
    }
    float Tf = (float)T;
    return (float)R_DISTANCE * (sd / Tf + last) + (float)R_SLIP * (slip / Tf) + (float)R_YAW * (yaw / Tf)
        + (float)R_SPEED_MAX_W * (fast / Tf);
}
/* rewards (B,) and crash terms (B,) */
static void drive_rewards(Ctl *c, int B, const float *states, int start, float *reward, float *crash) {
    const int T = c->h + 1;
    int count = matched_count(c, start, T);
    int width = ((count + 15) / 16) * 16;
    float *rows = (float *)malloc(sizeof(float) * width * 5), *mxy = (float *)malloc(sizeof(float) * width * 2);
    for (int j = 0; j < width; j++) {
        int w = (start + j) % c->n;
        const float *r = c->wp + (size_t)w * WPC;
        rows[j * 5] = r[WP_X]; rows[j * 5 + 1] = r[WP_Y]; rows[j * 5 + 2] = r[WP_HEADING];
        rows[j * 5 + 3] = r[WP_SPEED]; rows[j * 5 + 4] = r[WP_DRIFT];
        mxy[j * 2] = r[WP_X]; mxy[j * 2 + 1] = r[WP_Y];
    }
    int *late = (int *)malloc(sizeof(int) * B);
    float *close = (float *)malloc(sizeof(float) * B);
#pragma omp parallel for num_threads(c->threads) schedule(static) if (c->threads > 1)
    for (int b = 0; b < B; b++) {
        const float *S = states + (size_t)b * T * D_STATE;
        float *dist = (float *)malloc(sizeof(float) * (size_t)T * width);
        for (int t = 0; t < T; t++) for (int j = 0; j < width; j++) {
            float dx = S[t * D_STATE + S_X] - mxy[j * 2], dy = S[t * D_STATE + S_Y] - mxy[j * 2 + 1];
            dist[j * T + t] = dx * dx + dy * dy;
        }
        float dm; int act;
        drive_costs_one(c, S, T, dist, rows, width, count, &dm, &act, &late[b], &close[b]);
        free(dist);
        float drive;
        if (!c->off_track) drive = act ? dm : 0.0f;
        else drive = recovery_cost(c, S, T, start);
        if (c->stall_phase == 1) drive = backtrack_cost(c, S, T);
        reward[b] = drive;
    }
    float maxabs = 0;
    for (int b = 0; b < B; b++) {
        float a = fabsf(reward[b]);
        if (b == 0 || a > maxabs || isnan(a)) { if (!isnan(maxabs) || b == 0) maxabs = a; } /* torch max: NaN propagates */
    }
    float scale = fmaxf(maxabs, 1.0f);
    for (int b = 0; b < B; b++) {
        crash[b] = -(scale * 10.0f * (float)late[b]);
        reward[b] = -reward[b] - (float)WALL_WEIGHT * close[b];
    }
    free(late); free(close); free(rows); free(mxy);
}

/* ------------------------------------------------------------------ experience-guided initialization (Sec. 3.2) */
static int interpolated_waypoint_actions(Ctl *c, const float *s, float *out) {
    int any = 0;
    for (int i = 0; i < c->n; i++) if (c->known[i]) { any = 1; break; }
    if (!any) return 0;
    float alpha;
    int st = segment_of(c, s[S_X], s[S_Y], &alpha, 1);
    int en = (st + 1) % c->n;
    int hs = c->known[st], he = c->known[en];
    if (!(hs || he)) return 0;
    const int h = c->h;
    if (hs != he) { memcpy(out, c->act + (size_t)(hs ? st : en) * h * 2, (size_t)h * 2 * 4); return 1; }
    float a1 = (float)(1.0 - (double)alpha), a2 = alpha;
    for (int i = 0; i < h * 2; i++) out[i] = a1 * c->act[(size_t)st * h * 2 + i] + a2 * c->act[(size_t)en * h * 2 + i];
    return 1;
}
static void seed_from_states(Ctl *c, const float *path, float *out) {
    const int h = c->h;
    const float tsf = (float)TARGET_SPEED_FACTOR;
    const float gain = (float)(c->seed_gain / (double)c->denorm[1]);
    for (int t = 0; t < h; t++) {
        const float *s = path + (size_t)t * D_STATE;
        float alpha;
        int st = segment_of(c, s[S_X], s[S_Y], &alpha, 0);
        int en = (st + 1) % c->n;
        int hs = c->known[st], he = c->known[en];
        const float *fs = c->act + (size_t)st * h * 2, *fe = c->act + (size_t)en * h * 2;
        float m0 = (1.0f - alpha) * fs[0] + alpha * fe[0];
        float m1 = (1.0f - alpha) * fs[1] + alpha * fe[1];
        if (hs && !he) { m0 = fs[0]; m1 = fs[1]; }
        if (he && !hs) { m0 = fe[0]; m1 = fe[1]; }
        float sps = c->wp[(size_t)st * WPC + WP_SPEED] * tsf, spe = c->wp[(size_t)en * WPC + WP_SPEED] * tsf;
        float target = (1.0f - alpha) * sps + alpha * spe;
        if (hs && !he) target = sps;
        if (he && !hs) target = spe;
        m1 = m1 + gain * (target - s[S_VX]);
        if (hs || he) { out[t * 2] = m0; out[t * 2 + 1] = m1; }
        else { out[t * 2] = c->abuf[t * 2]; out[t * 2 + 1] = c->abuf[t * 2 + 1]; }
    }
}

/* ------------------------------------------------------------------ driven commands, memory filling */
static void record_driven(Ctl *c, const float *s, const float *action) {
    if (!c->has_driven) {
        c->has_driven = 1; c->dr_step = -1; c->dr_first = 0; c->dr_start = 0; c->dr_count = 0; c->dr_has_prev = 0;
        for (int i = 0; i < c->n; i++) c->dr_cross[i] = NAN;
    }
    c->dr_step++;
    int slot = (c->dr_start + c->dr_count) % (DRIVEN_MEMORY + 1);
    c->dr_act[slot][0] = action[0]; c->dr_act[slot][1] = action[1]; c->dr_count++;
    if (c->dr_count > DRIVEN_MEMORY) { c->dr_start = (c->dr_start + 1) % (DRIVEN_MEMORY + 1); c->dr_count--; c->dr_first++; }
    float prev[D_STATE]; int had = c->dr_has_prev;
    memcpy(prev, c->dr_prev, sizeof prev);
    memcpy(c->dr_prev, s, sizeof prev); c->dr_has_prev = 1;
    if (!had || c->car_wp < 0 || c->recover) return;
    int idx[7]; float path[2 * D_STATE], times[7], at[7 * D_STATE];
    for (int i = 0; i < 7; i++) idx[i] = imod(c->car_wp - 3 + i, c->n);
    memcpy(path, prev, sizeof prev); memcpy(path + D_STATE, s, sizeof prev);
    line_crossings(c, 1, 2, path, 7, idx, times, at);
    for (int i = 0; i < 7; i++) if (!isnan(times[i])) c->dr_cross[idx[i]] = (float)(double)(c->dr_step - 1) + times[i];
}
static int driven_candidate(Ctl *c, int w, float *out) {
    if (!c->has_driven) return 0;
    float crossed = c->dr_cross[w];
    if (isnan(crossed) || (double)crossed < (double)c->dr_first || (double)crossed + c->h - 1 > (double)c->dr_step) return 0;
    float tl[(DRIVEN_MEMORY + 1) * 2], times[64];
    for (int i = 0; i < c->dr_count; i++) {
        int sl = (c->dr_start + i) % (DRIVEN_MEMORY + 1);
        tl[i * 2] = c->dr_act[sl][0]; tl[i * 2 + 1] = c->dr_act[sl][1];
    }
    for (int t = 0; t < c->h; t++) times[t] = crossed + (float)t;
    timeline_at(tl, c->dr_count, (float)(double)c->dr_first, times, c->h, out);
    return 1;
}
static void fill_passed_waypoints(Ctl *c, const float *s, const float *seq) {
    float prev[D_STATE]; int had = c->has_fill_prev;
    memcpy(prev, c->fill_prev, sizeof prev);
    memcpy(c->fill_prev, s, sizeof prev); c->has_fill_prev = 1;
    if (!had || c->car_wp < 0 || c->stall_phase == 1) return;
    if (c->frozen || c->recover) return;
    if (s[S_VX] < (float)FILL_MIN_SPEED) return;
    int idx[7], J = 0;
    for (int i = 0; i < 7; i++) { int k = imod(c->car_wp - 3 + i, c->n); if (!wknown(c, k)) idx[J++] = k; }
    if (!J) return;
    float path[2 * D_STATE], times[7], at[7 * D_STATE], pending[32];
    memcpy(path, prev, sizeof prev); memcpy(path + D_STATE, s, sizeof prev);
    line_crossings(c, 1, 2, path, J, idx, times, at);
    issued_actions(c, pending);
    for (int j = 0; j < J; j++) {
        if (isnan(times[j])) continue;
        int k = idx[j];
        write_waypoint_state(c, k, at + (size_t)j * D_STATE);
        memcpy(c->act + (size_t)k * c->h * 2, seq, (size_t)c->h * 2 * 4);
        memcpy(c->pend + (size_t)k * c->d * 2, pending, (size_t)c->d * 2 * 4);
        c->known[k] = 1;
    }
}

/* ------------------------------------------------------------------ lagged window updates (Sec. 3.4) */
static int window_job(Ctl *c) {
    if (c->recover || c->car_wp < 0 || c->frozen) return 0;
    int w = imod(c->car_wp - c->lag, c->n);
    for (int i = 0; i < c->span + 2; i++) if (!wknown(c, (w + i) % c->n)) return 0;
    c->w = w;
    return 1;
}
static void window_samples(Ctl *c, const float *eps) {
    const int h = c->h, w = c->w;
    const float *stored = c->act + (size_t)w * h * 2;
    sample_actions(c, stored, c->kw, c->window_noise_scale, eps, c->samples);
    memcpy(c->samples, stored, (size_t)h * 2 * 4);
    if (c->kw > 1) {
        float drv[128];
        if (driven_candidate(c, w, drv)) memcpy(c->samples + (size_t)h * 2, drv, (size_t)h * 2 * 4);
    }
    if (c->kw > 2 + N_SHIFTED) {
        const int shifts[4] = {-2, -1, 1, 2};
        int q = 2;
        for (int ch = 1; ch >= 0; ch--) for (int s = 0; s < 4; s++, q++) {
            float *o = c->samples + (size_t)q * h * 2;
            memcpy(o, stored, (size_t)h * 2 * 4);
            for (int t = 0; t < h; t++) {
                int ix = t + shifts[s]; ix = ix < 0 ? 0 : (ix > h - 1 ? h - 1 : ix);
                o[t * 2 + ch] = stored[ix * 2 + ch];
            }
        }
    }
    waypoint_state(c, w, c->wstart);
    memcpy(c->wpend, c->pend + (size_t)w * c->d * 2, (size_t)c->d * 2 * 4);
}
static void window_update(Ctl *c, const float *states) {
    const int h = c->h, d = c->d, Bw = c->kw, T = h + 1, w = c->w;
    const int span = c->span > 1 ? c->span : 1, down = c->down > 1 ? c->down : 1;
    int J0 = span + down;
    int idx[128];
    for (int j = 0; j < J0; j++) idx[j] = (w + 1 + j) % c->n;
    float *times = (float *)malloc(sizeof(float) * Bw * J0);
    float *at = (float *)malloc(sizeof(float) * Bw * J0 * D_STATE);
    line_crossings(c, Bw, T, states, J0, idx, times, at);
    int count = 0;
    for (int j = 0; j < J0; j++) { if (!isnan(times[j]) && wknown(c, idx[j])) count++; else break; }
    if (count < span + 1) { free(times); free(at); return; }
    c->tried++;
    float *err = (float *)malloc(sizeof(float) * Bw), *arr = (float *)malloc(sizeof(float) * Bw);
    float *clear = (float *)malloc(sizeof(float) * Bw);
    int *crossed = (int *)malloc(sizeof(int) * Bw), *valid = (int *)malloc(sizeof(int) * Bw);
#pragma omp parallel for num_threads(c->threads) schedule(static) if (c->threads > 1)
    for (int b = 0; b < Bw; b++) {
        float cd[128];
        const float *tb = times + (size_t)b * J0;
        int ok = 1;
        for (int j = 0; j < count; j++) if (isnan(tb[j])) ok = 0;
        for (int j = 1; j < count; j++) if (!(tb[j] > tb[j - 1])) ok = 0;
        crossed[b] = ok;
        float e = -INFINITY;
        for (int j = span; j < count; j++) {
            float v = window_error(c, at + ((size_t)b * J0 + j) * D_STATE, idx[j]);
            if (isnan(v) || v > e) { if (!isnan(e)) e = v; } /* amax: NaN propagates */
        }
        err[b] = e;
        arr[b] = tb[count - 1];
        float until = (isnan(arr[b]) ? (float)T : arr[b]);
        until = ceilf(until) + 1.0f;
        const float *S = states + (size_t)b * T * D_STATE;
        float cl = INFINITY, sl = 0.0f;
        float wv[128 * 4]; int inb[128 * 4];
        corner_walls(c, S, T, wv, inb);
        for (int t = 0; t < T; t++) {
            int cmp = (float)t <= until;
            float m4 = INFINITY;
            for (int i = 0; i < 4; i++) { float v = inb[t * 4 + i] ? wv[t * 4 + i] : 0.0f; m4 = v < m4 ? v : m4; }
            cd[t] = m4;
            if (cmp && cd[t] < cl) cl = cd[t];
            float sv = atan2f(fabsf(S[t * D_STATE + S_VY]), fmaxf(S[t * D_STATE + S_VX], 1.0f));
            if (cmp && sv > sl) sl = sv;
        }
        clear[b] = cl;
        valid[b] = (sl <= (float)WINDOW_MAX_SLIP);
    }
    double margin = fmin(c->wall_clear, (double)clear[0]);
    margin = fmax(margin, c->wall_clear_min);
    for (int b = 0; b < Bw; b++) valid[b] = crossed[b] && (clear[b] >= (float)margin) && valid[b];
    float stored_arrival = valid[0] ? arr[0] : INFINITY;
    int repair = (double)err[0] > c->tolerance;
    int best = -1; float bs = INFINITY;
    for (int b = 1; b < Bw; b++) {
        int elig; float score;
        if (repair) { elig = valid[b] && (err[b] < err[0]); score = err[b]; }
        else {
            elig = valid[b] && (err[b] <= (float)c->tolerance) && (arr[b] < stored_arrival);
            score = arr[b] + (float)c->error_cost * err[b];
        }
        if (elig && (best < 0 || score < bs)) { best = b; bs = score; }
    }
    if (best >= 0) {
        float sample_tl[(16 + 64) * 2], stored_tl[(16 + 64) * 2];
        memcpy(sample_tl, c->wpend, (size_t)d * 2 * 4);
        memcpy(sample_tl + d * 2, c->samples + (size_t)best * h * 2, (size_t)h * 2 * 4);
        int last = idx[span];
        double reached = (double)times[(size_t)best * J0 + span];
        memcpy(stored_tl, c->pend + (size_t)last * d * 2, (size_t)d * 2 * 4);
        memcpy(stored_tl + d * 2, c->act + (size_t)last * h * 2, (size_t)h * 2 * 4);
        const int L = d + h;
        const float own_start = (float)(-d), down_start = (float)(reached - d), rf = (float)reached;
        /* all updates computed before any is written, as in Python */
        int nu = span + 1;
        float *seqs = (float *)malloc(sizeof(float) * nu * h * 2);
        float *queues = (float *)malloc(sizeof(float) * nu * (d + 1) * 2);
        float tt[64], o1[128], o2[128];
        for (int u = 0; u < nu; u++) {
            float t0 = u == 0 ? 0.0f : times[(size_t)best * J0 + (u - 1)];
            for (int s = 0; s < h; s++) tt[s] = u == 0 ? (float)s : t0 + (float)s;
            timeline_at(sample_tl, L, own_start, tt, h, o1);
            timeline_at(stored_tl, L, down_start, tt, h, o2);
            for (int s = 0; s < h; s++) for (int i = 0; i < 2; i++)
                seqs[((size_t)u * h + s) * 2 + i] = tt[s] < rf ? o1[s * 2 + i] : o2[s * 2 + i];
            if (u > 0) {
                for (int s = 0; s < d; s++) tt[s] = t0 + (float)(s - d);
                timeline_at(sample_tl, L, own_start, tt, d, o1);
                timeline_at(stored_tl, L, down_start, tt, d, o2);
                for (int s = 0; s < d; s++) for (int i = 0; i < 2; i++)
                    queues[((size_t)u * (d + 1) + s) * 2 + i] = tt[s] < rf ? o1[s * 2 + i] : o2[s * 2 + i];
            }
        }
        for (int u = 0; u < nu; u++) {
            int k = u == 0 ? w : idx[u - 1];
            hist_push(c, k);
            memcpy(c->act + (size_t)k * h * 2, seqs + (size_t)u * h * 2, (size_t)h * 2 * 4);
            if (u > 0) {
                memcpy(c->pend + (size_t)k * d * 2, queues + (size_t)u * (d + 1) * 2, (size_t)d * 2 * 4);
                write_waypoint_state(c, k, at + ((size_t)best * J0 + (u - 1)) * D_STATE);
            }
        }
        c->accepted++;
        free(seqs); free(queues);
    }
    free(times); free(at); free(err); free(arr); free(clear); free(crossed); free(valid);
}

/* ------------------------------------------------------------------ public API */
Ctl *atm_create(const int *ints, const double *dbl, const float *cp, const double *walls,
                const float *wall, const float *tlen, const int64_t *tlab, const float *tdir,
                float *wp, float *act, uint8_t *known, float *pend, uint8_t *vss, float *off_count, uint8_t *off_marked,
                const float *anchor, const float *tangent, const float *ortho, float *mean_states, int *mean_valid) {
    Ctl *c = (Ctl *)calloc(1, sizeof(Ctl));
    c->n = ints[0]; c->h = ints[1]; c->d = ints[2]; c->k = ints[3]; c->kw = ints[4]; c->span = ints[5];
    c->down = ints[6]; c->lag = ints[7]; c->back = ints[8]; c->ahead = ints[9]; c->patience = ints[10];
    c->gw = ints[11]; c->gh = ints[12];
    int i = 0;
    c->dt = dbl[i++]; c->rho = dbl[i++]; c->temperature = dbl[i++]; c->noise_std[0] = dbl[i++]; c->noise_std[1] = dbl[i++];
    c->window_noise_scale = dbl[i++]; c->w_pos = dbl[i++]; c->w_head = dbl[i++]; c->w_short = dbl[i++];
    c->w_over = dbl[i++]; c->w_drift = dbl[i++]; c->w_arrival = dbl[i++]; c->w_reverse = dbl[i++];
    c->seed_gain = dbl[i++]; c->share = dbl[i++]; c->margin = dbl[i++]; c->tolerance = dbl[i++];
    c->error_cost = dbl[i++]; c->wall_clear = dbl[i++]; c->wall_clear_min = dbl[i++]; c->corridor = dbl[i++];
    c->heading_limit = dbl[i++]; c->brake_mult = dbl[i++];
    c->brake_lim = (float)dbl[i++]; c->accel_lim = (float)dbl[i++];
    c->denorm[0] = (float)dbl[i++]; c->denorm[1] = (float)dbl[i++];
    memcpy(c->cp, cp, sizeof c->cp);
    for (int q = 0; q < 4; q++) { c->corner_x[q] = walls[q]; c->corner_y[q] = walls[4 + q]; }
    c->res = walls[8]; c->ox = walls[9]; c->oy = walls[10]; c->ocos = walls[11]; c->osin = walls[12];
    c->wall = wall; c->tlen = tlen; c->tlab = tlab; c->tdir = tdir;
    c->wp = wp; c->act = act; c->known = known; c->pend = pend; c->vss = vss; c->off_count = off_count;
    c->off_marked = off_marked; c->anchor = anchor; c->tangent = tangent; c->ortho = ortho;
    c->mean_states = mean_states; c->mean_valid = mean_valid;
    const int n = c->n, h = c->h, d = c->d;
    c->abuf = (float *)calloc((size_t)h * 2, 4);
    c->seed = (float *)calloc((size_t)h * 2, 4);
    c->nominal = (float *)calloc((size_t)h * 2, 4);
    c->dr_cross = (float *)calloc(n, 4);
    c->h_step = (int64_t *)calloc((size_t)n * WINDOW_HISTORY, 8);
    c->h_row = (float *)calloc((size_t)n * WINDOW_HISTORY * WPC, 4);
    c->h_act = (float *)calloc((size_t)n * WINDOW_HISTORY * h * 2, 4);
    c->h_known = (uint8_t *)calloc((size_t)n * WINDOW_HISTORY, 1);
    c->h_pend = (float *)calloc((size_t)n * WINDOW_HISTORY * (d > 0 ? d : 1) * 2, 4);
    c->h_start = (int *)calloc(n, sizeof(int)); c->h_count = (int *)calloc(n, sizeof(int));
    c->tables = (float *)calloc(6 * tbl_size(c), 4);
    int bmax = c->k + c->kw;
    c->actions = (float *)calloc((size_t)c->k * h * 2, 4);
    c->samples = (float *)calloc((size_t)(c->kw > 0 ? c->kw : 1) * h * 2, 4);
    c->traj = (float *)calloc((size_t)bmax * (h + 1) * D_STATE, 4);
    c->wtraj = (float *)calloc((size_t)(h + 1) * D_STATE, 4);
    c->tmp = (float *)calloc((size_t)(h + 1) * (((n + 15) / 16) * 16 + 16), 4);
    c->car_wp = -1;
    c->threads = ints[13] > 0 ? ints[13] : 1;
    c->scalar_math = ints[14];
    c->rng_seed = (uint32_t)ints[15];
    c->reflect = ints[16];
    c->own_eps = (float *)calloc((size_t)(c->k > c->kw ? c->k : c->kw) * h * 2 + 2, 4);
    return c;
}
void atm_free(Ctl *c) {
    free(c->own_eps);
    free(c->abuf); free(c->seed); free(c->nominal); free(c->dr_cross); free(c->h_step); free(c->h_row); free(c->h_act);
    free(c->h_known); free(c->h_pend); free(c->h_start); free(c->h_count); free(c->tables); free(c->actions);
    free(c->samples); free(c->traj); free(c->wtraj); free(c->tmp); free(c);
}
void atm_reset(Ctl *c) {
    c->episode = 0; c->steering = 0; c->accel = 0;
    memset(c->abuf, 0, (size_t)c->h * 2 * 4);
    c->has_seed = 0; c->has_fill_prev = 0; c->has_driven = 0; c->n_issued = 0;
    reset_stall(c);
    *c->mean_valid = 0;
}

/* Phase 1 of a step, up to the sampling: returns 1 if a window update runs (then draw its noise after the drive noise). */
int atm_step_begin(Ctl *c, const float *state) {
    memcpy(c->state, state, sizeof c->state);
    refresh_recovery(c, state);
    c->has_nominal = 0;
    if (!c->recover) c->has_nominal = interpolated_waypoint_actions(c, state, c->nominal);
    if (c->has_nominal && c->has_seed) memcpy(c->nominal, c->seed, (size_t)c->h * 2 * 4);
    c->need_window = window_job(c);
    return c->need_window;
}

/* Phase 2: the rest of the step with the drive noise (K, h, 2) and window noise (K_w, h, 2). Writes the command. */
void atm_step_end(Ctl *c, const float *eps_drive, const float *eps_window, float *command) {
    const int h = c->h, K = c->k, T = h + 1;
    const float *state = c->state;
    PROF_T(p0);
    if (!eps_drive) { normal_noise(c->rng_seed, c->rng_counter++, c->own_eps, K * h * 2); eps_drive = c->own_eps; }
    sample_actions(c, c->has_nominal ? c->nominal : c->abuf, K, 1.0, eps_drive, c->actions);
    double speed = (double)state[S_VX];
    with_fallback_samples(c, c->actions, c->has_nominal ? c->nominal : NULL, speed);
    float *pend = (float *)malloc(sizeof(float) * (K + c->kw) * (c->d > 0 ? c->d : 1) * 2);
    float *s0 = (float *)malloc(sizeof(float) * (K + c->kw) * D_STATE);
    float issued[32];
    issued_actions(c, issued);
    for (int b = 0; b < K; b++) { memcpy(s0 + (size_t)b * D_STATE, state, D_STATE * 4); memcpy(pend + (size_t)b * c->d * 2, issued, (size_t)c->d * 2 * 4); }
    int B = K;
    float *allact = c->actions;
    float *joined = NULL;
    if (c->need_window) {
        float *ew = NULL;
        if (!eps_window) { ew = (float *)malloc(sizeof(float) * ((size_t)c->kw * h * 2 + 2)); normal_noise(c->rng_seed, c->rng_counter++, ew, c->kw * h * 2); eps_window = ew; }
        window_samples(c, eps_window);
        free(ew);
        for (int b = 0; b < c->kw; b++) {
            memcpy(s0 + (size_t)(K + b) * D_STATE, c->wstart, D_STATE * 4);
            memcpy(pend + (size_t)(K + b) * c->d * 2, c->wpend, (size_t)c->d * 2 * 4);
        }
        joined = (float *)malloc(sizeof(float) * (K + c->kw) * h * 2);
        memcpy(joined, c->actions, (size_t)K * h * 2 * 4);
        memcpy(joined + (size_t)K * h * 2, c->samples, (size_t)c->kw * h * 2 * 4);
        allact = joined;
        B = K + c->kw;
    }
    PROF_T(p1);
    rollout(c, B, s0, allact, pend, c->traj);
    PROF_T(p2); PROF_ADD(0, p0, p1); PROF_ADD(1, p1, p2);
    free(joined); free(pend); free(s0);
    const float *traj = c->traj;
    int start = nearest_waypoint_index(c, state);
    float *reward = (float *)malloc(sizeof(float) * K), *crash = (float *)malloc(sizeof(float) * K);
    float *total = (float *)malloc(sizeof(float) * K), *wts = (float *)malloc(sizeof(float) * K);
    drive_rewards(c, K, traj, start, reward, crash);
    PROF_T(p3); PROF_ADD(2, p2, p3);
    float tmax = -INFINITY; int best = 0;
    for (int b = 0; b < K; b++) { total[b] = reward[b] + crash[b]; if (b == 0 || total[b] > tmax) { tmax = total[b]; best = b; } }
    /* softmax(total / temperature) */
    const float temp = (float)c->temperature;
    float zmax = -INFINITY;
    for (int b = 0; b < K; b++) { float z = total[b] / temp; if (z > zmax) zmax = z; }
    float zs = 0;
    for (int b = 0; b < K; b++) { wts[b] = expf(total[b] / temp - zmax); zs += wts[b]; }
    for (int b = 0; b < K; b++) wts[b] = wts[b] / zs;
    float seq[128];
    for (int i = 0; i < h * 2; i++) seq[i] = 0.0f;
    for (int b = 0; b < K; b++) {
        const float wb = wts[b], *ab = c->actions + (size_t)b * h * 2;
#pragma omp simd
        for (int i = 0; i < h * 2; i++) seq[i] += wb * ab[i];
    }
    /* _safe_mean */
    {
        int any_crash = 0;
        for (int b = 0; b < K; b++) if (crash[b] < 0) any_crash = 1;
        if (!(crash[best] < 0) && any_crash) {
            float *path = (float *)malloc(sizeof(float) * T * D_STATE);
            rollout(c, 1, state, seq, issued, path);
            int hit = 0;
            float wv[128 * 4]; int inb[128 * 4];
            corner_walls(c, path, T, wv, inb);
            for (int q = 0; q < T * 4; q++) if (!inb[q] || wv[q] < (float)c->margin) { hit = 1; break; }
            free(path);
            if (hit) {
                memcpy(seq, c->actions + (size_t)best * h * 2, (size_t)h * 2 * 4);
                for (int b = 0; b < K; b++) wts[b] = b == best ? 1.0f : 0.0f;
            }
        }
    }
    for (int t = 0; t < h - 1; t++) { c->abuf[t * 2] = seq[(t + 1) * 2]; c->abuf[t * 2 + 1] = seq[(t + 1) * 2 + 1]; }
    c->abuf[(h - 1) * 2] = seq[(h - 1) * 2]; c->abuf[(h - 1) * 2 + 1] = seq[(h - 1) * 2 + 1];
    /* mean prediction */
    float *mean = c->mean_states;
    for (int i = 0; i < T * D_STATE; i++) mean[i] = 0.0f;
    for (int b = 0; b < K; b++) {
        const float wb = wts[b], *tb = traj + (size_t)b * T * D_STATE;
#pragma omp simd
        for (int i = 0; i < T * D_STATE; i++) mean[i] += wb * tb[i];
    }
    for (int t = 0; t < T; t++) mean[t * D_STATE + S_TH] = atan2f(mean[t * D_STATE + S_SIN], mean[t * D_STATE + S_COS]);
    *c->mean_valid = 1;
    int stall_return = 0;
    if (c->stall_phase != 1) {
        int blocked = 0;
        if (speed < CREEP_SPEED) {
            int bb = best;
            if (crash[bb] < 0) blocked = 1;
            else {
                float fw = 0;
                for (int t = 1; t < T; t++) fw += fmaxf(traj[((size_t)bb * T + t) * D_STATE + S_VX], 0.0f);
                blocked = (double)fw * c->dt < BLOCKED_DISTANCE;
            }
        }
        if (blocked) start_backtrack(c, c->car_wp);
    }
    if (c->stall_phase == 1) { c->reverse_left--; c->has_seed = 0; stall_return = 1; }
    PROF_T(p4); PROF_ADD(3, p3, p4);
    if (!stall_return) {
        if (c->need_window) window_update(c, traj + (size_t)K * T * D_STATE);
        PROF_T(p5); PROF_ADD(4, p4, p5);
        record_driven(c, state, seq);
        fill_passed_waypoints(c, state, seq);
        seed_from_states(c, mean + D_STATE, c->seed);
        c->has_seed = 1;
        PROF_T(p6); PROF_ADD(5, p5, p6);
    }
    free(reward); free(crash); free(total); free(wts);
    /* AutoTuningMPPI.step */
    float a0 = seq[0], a1 = seq[1];
    float st = a0 * c->denorm[0], ac = a1 * c->denorm[1];
    c->steering = st;
    double acc = (double)ac;
    acc = acc < -MAX_TRANSLATIONAL_CONTROL ? -MAX_TRANSLATIONAL_CONTROL : (acc > MAX_TRANSLATIONAL_CONTROL ? MAX_TRANSLATIONAL_CONTROL : acc);
    c->accel = (float)acc;
    if (c->d > 0) {
        if (c->n_issued == c->d) { for (int i = 0; i < c->d - 1; i++) { c->issued[i][0] = c->issued[i + 1][0]; c->issued[i][1] = c->issued[i + 1][1]; } c->n_issued--; }
        c->issued[c->n_issued][0] = a0; c->issued[c->n_issued][1] = a1; c->n_issued++;
    }
    c->total++; c->episode++;
    command[0] = st; command[1] = (float)acc; command[2] = (float)c->total; command[3] = (float)c->episode;
}

void atm_on_crash(Ctl *c) { revert_nearby(c); atm_reset(c); }

/* lap end. info: [accepted, tried, known count, mean stored speed, event (0 none, 1 frozen, 2 reset), best] */
void atm_report_lap(Ctl *c, double lap, double *info) {
    info[4] = 0;
    int had = c->has_lap_end; int64_t prev = c->lap_end_step;
    c->lap_end_step = c->total; c->has_lap_end = 1;
    if (had) { c->last_lap_steps = c->lap_end_step - prev; c->has_last_lap_steps = 1; }
    /* _update_permanent_freeze */
    if (!(c->frozen || c->patience <= 0)) {
        int has_start = c->has_table[TBL_FREEZE_START];
        float *scratch = tbl(c, 5);
        if (has_start) memcpy(scratch, tbl(c, TBL_FREEZE_START), tbl_size(c) * 4);
        snapshot_to(c, tbl(c, TBL_FREEZE_START)); c->has_table[TBL_FREEZE_START] = 1;
        if (has_start && (!c->has_freeze_best || lap < c->freeze_best)) {
            c->freeze_best = lap; c->has_freeze_best = 1; c->freeze_since = 0;
            memcpy(tbl(c, TBL_FREEZE_BEST), c->has_table[TBL_DRIVEN] ? tbl(c, TBL_DRIVEN) : scratch, tbl_size(c) * 4);
        } else if (c->has_freeze_best) {
            c->freeze_since++;
            if (c->freeze_since >= c->patience) {
                restore_from(c, tbl(c, TBL_FREEZE_BEST));
                c->frozen = 1;
                info[4] = 1; info[5] = c->freeze_best;
            }
        }
    }
    /* _update_best_lap_table */
    if (!c->frozen) {
        int has_start = c->has_table[TBL_LAP_START];
        float *scratch = tbl(c, 5);
        if (has_start) memcpy(scratch, tbl(c, TBL_LAP_START), tbl_size(c) * 4);
        snapshot_to(c, tbl(c, TBL_LAP_START)); c->has_table[TBL_LAP_START] = 1;
        if (has_start && (!c->has_best_lap || lap < c->best_lap)) {
            c->best_lap = lap; c->has_best_lap = 1; c->laps_since_best = 0;
            memcpy(tbl(c, TBL_BEST_LAP), c->has_table[TBL_DRIVEN] ? tbl(c, TBL_DRIVEN) : scratch, tbl_size(c) * 4);
        } else if (c->has_best_lap) {
            c->laps_since_best++;
            if (c->laps_since_best >= c->patience) {
                restore_from(c, tbl(c, TBL_BEST_LAP));
                memcpy(tbl(c, TBL_LAP_START), tbl(c, TBL_BEST_LAP), tbl_size(c) * 4);
                c->laps_since_best = 0;
                info[4] = 2; info[5] = c->best_lap;
            }
        }
    }
    int kn = 0; double sp = 0; float spf = 0;
    for (int i = 0; i < c->n; i++) if (wknown(c, i)) { kn++; spf += c->wp[(size_t)i * WPC + WP_SPEED]; }
    sp = kn ? (double)(spf / (float)kn) : 0.0;
    info[0] = (double)c->accepted; info[1] = (double)c->tried; info[2] = kn; info[3] = sp;
    c->accepted = c->tried = 0;
}
int atm_frozen(const Ctl *c) { return c->frozen; }
void atm_controls(const Ctl *c, double *out) { out[0] = c->steering; out[1] = c->accel; out[2] = (double)c->total; out[3] = (double)c->episode; }

/* ------------------------------------------------------------------ test hooks (check.py) */
void atm_test_rollout(Ctl *c, int B, const float *s0, const float *actions, const float *pend, float *out) {
    rollout(c, B, s0, actions, pend, out);
}
void atm_test_rewards(Ctl *c, int B, const float *states, int start, float *reward, float *crash) {
    drive_rewards(c, B, states, start, reward, crash);
}
/* Copy the continuous step state of the Python controller (check.py, resync mode). */
void atm_test_sync(Ctl *c, const float *abuf, const float *seed, int has_seed, const float *issued, int n_issued,
                   int has_driven, int64_t dr_step, int64_t dr_first, const float *dr_actions, int dr_count,
                   const float *dr_cross) {
    memcpy(c->abuf, abuf, (size_t)c->h * 2 * 4);
    if (has_seed) memcpy(c->seed, seed, (size_t)c->h * 2 * 4);
    c->has_seed = has_seed;
    c->n_issued = n_issued;
    for (int i = 0; i < n_issued; i++) { c->issued[i][0] = issued[2 * i]; c->issued[i][1] = issued[2 * i + 1]; }
    c->has_driven = has_driven;
    if (has_driven) {
        c->dr_step = dr_step; c->dr_first = dr_first; c->dr_start = 0; c->dr_count = dr_count;
        for (int i = 0; i < dr_count; i++) { c->dr_act[i][0] = dr_actions[2 * i]; c->dr_act[i][1] = dr_actions[2 * i + 1]; }
        memcpy(c->dr_cross, dr_cross, (size_t)c->n * 4);
    }
}
void atm_test_flags(const Ctl *c, int *out) {
    out[0] = c->car_wp; out[1] = c->recover; out[2] = c->off_track; out[3] = c->stall_phase; out[4] = c->frozen;
    out[5] = c->seen_on_track; out[6] = c->need_window; out[7] = (int)c->accepted; out[8] = (int)c->tried;
}
