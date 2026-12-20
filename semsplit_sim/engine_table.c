#include <stdint.h>
#include <stdlib.h>

/*
 * Fast F1 table-driven streaming simulator.
 * mode:
 *   0 = strict_prefix (S1, S2): frame refreshes iff packet 1 arrives; distortion uses
 *       longest arriving prefix 1..k (D_table[(1<<k)-1]).
 *   1 = full_mask_p1 (S1 full-mask variant): frame refreshes iff packet 1 arrives;
 *       distortion uses D_table[mask].
 *   2 = any_m_min (S4 Split-only control): frame refreshes iff popcount(mask) >= m_min;
 *       distortion uses D_table[mask].
 *   3 = normal_jscc (S5): frame refreshes iff popcount(mask) >= m_min; distortion uses
 *       D_table[255] (whole frame decoded) when refreshed.
 *   4 = genie_prefix (S7): transmitter skips bad slots and redistributes frame energy
 *       equally-scaled across good slots inside [0..N-1] using the slot power profile.
 */
void simulate_frames_c(
    const double *gains,
    const uint8_t *states,
    int64_t n_frames,
    int N,
    int L,
    const double *powers,
    double a_thresh,
    double Tb,
    double d0,
    double Pmax,
    const double *D_table,
    int mode,
    int m_min,
    double *out_stats,      /* [D_time, D_per_ref, age_mean, age_p95_approx_unused, freeze_prob, energy_per_frame, refreshes] */
    double *out_ages_sample, /* optional buffer of length n_frames for exact p95; may be NULL */
    int64_t n_ages_cap
) {
    double T = (double)N * Tb;
    double D_curr = D_table[0]; /* initial gray screen */
    double total_D_time = 0.0;
    double total_D_ref = 0.0;
    double total_age = 0.0;
    double total_energy = 0.0;
    int64_t n_freeze = 0;
    int64_t n_ref = 0;
    int64_t age_slots = 0; /* frames since last refresh (1, 2, ...) */
    int has_ref = 0;

    for (int64_t f = 0; f < n_frames; ++f) {
        int64_t base = f * (int64_t)N;
        int mask = 0;
        int cnt = 0;
        double frame_energy = 0.0;

        if (mode == 4) {
            /* Genie: knows states[base .. base+N-1]; pick up to L good slots and scale powers to budget */
            int good_cnt = 0;
            for (int i = 0; i < N; ++i) {
                if (states[base + i] != 0) good_cnt++;
            }
            int k_send = good_cnt < L ? good_cnt : L;
            double budget_sum = Pmax * (double)N;
            double raw_sum = 0.0;
            for (int i = 0; i < k_send; ++i) raw_sum += powers[i];
            double scale = (raw_sum > 0.0) ? (budget_sum / raw_sum) : 0.0;
            /* Clamp scale slightly? Keep realistic by capping at 10x single p_max only if needed */
            int pkt_idx = 0;
            for (int i = 0; i < N && pkt_idx < k_send; ++i) {
                if (states[base + i] != 0) {
                    double p = powers[pkt_idx] * scale;
                    frame_energy += p * Tb;
                    if (p * gains[base + i] >= a_thresh) {
                        mask |= (1 << pkt_idx);
                        cnt++;
                    }
                    pkt_idx++;
                }
            }
        } else {
            for (int i = 0; i < L; ++i) {
                double p = powers[i];
                frame_energy += p * Tb;
                if (p * gains[base + i] >= a_thresh) {
                    mask |= (1 << i);
                    cnt++;
                }
            }
        }
        total_energy += frame_energy;

        int refreshed = 0;
        double D_new = D_curr;
        if (mode == 0 || mode == 4) {
            if (mask & 1) {
                int k = 1;
                while (k < L && ((mask >> k) & 1)) k++;
                D_new = D_table[(1 << k) - 1];
                refreshed = 1;
            }
        } else if (mode == 1) {
            if (mask & 1) {
                D_new = D_table[mask];
                refreshed = 1;
            }
        } else if (mode == 2) {
            if (cnt >= m_min) {
                D_new = D_table[mask];
                refreshed = 1;
            }
        } else if (mode == 3) {
            if (cnt >= m_min) {
                D_new = D_table[255];
                refreshed = 1;
            }
        }

        if (refreshed) {
            D_curr = D_new;
            age_slots = 0;
            has_ref = 1;
            n_ref++;
            total_D_ref += D_curr;
        } else {
            age_slots++;
        }

        /* Over this frame period [fT, (f+1)T], displayed image has distortion D_curr
           and age increases linearly from d0 + age_slots*T to d0 + (age_slots+1)*T. */
        double age_start = d0 + (double)age_slots * T;
        double age_avg_period = age_start + 0.5 * T;
        total_D_time += D_curr;
        total_age += age_avg_period;
        if (age_avg_period > 3.0 * T) {
            n_freeze++;
        }
        if (out_ages_sample != NULL && f < n_ages_cap) {
            out_ages_sample[f] = age_avg_period;
        }
        (void)has_ref;
    }

    out_stats[0] = total_D_time / (double)n_frames;
    out_stats[1] = (n_ref > 0) ? (total_D_ref / (double)n_ref) : D_table[0];
    out_stats[2] = total_age / (double)n_frames;
    out_stats[3] = 0.0;
    out_stats[4] = (double)n_freeze / (double)n_frames;
    out_stats[5] = total_energy / (double)n_frames;
    out_stats[6] = (double)n_ref;
}

/*
 * S3: No-drop FIFO baseline.
 * Every frame generates K=8 packets into a queue; transmitter sends packets strictly
 * in order and NEVER drops remaining packets of an unfinished frame (it also retries
 * packet 1 until accepted so head-of-line blocking occurs under bursts).
 */
void simulate_nodrop_c(
    const double *gains,
    int64_t n_frames,
    int N,
    int K,
    const double *powers,
    double a_thresh,
    double Tb,
    double d0,
    const double *D_table,
    double *out_stats
) {
    double T = (double)N * Tb;
    int64_t n_slots = n_frames * (int64_t)N;
    int cur_frame = 0;       /* frame index currently being transmitted */
    int cur_pkt = 0;         /* packet index [0..K-1] */
    int cur_prefix_ok = 1;   /* still contiguous prefix */
    int cur_prefix_len = 0;
    int disp_frame = -1;
    double disp_D = D_table[0];

    double total_D_time = 0.0;
    double total_age = 0.0;
    double total_energy = 0.0;
    int64_t n_freeze = 0;
    int64_t n_ref = 0;

    for (int64_t t = 0; t < n_slots; ++t) {
        double now = (double)t * Tb;
        int64_t arrival_frame = t / (int64_t)N;
        if (cur_frame <= arrival_frame) {
            double p = powers[cur_pkt];
            total_energy += p * Tb;
            int ok = (p * gains[t] >= a_thresh) ? 1 : 0;
            if (cur_pkt == 0) {
                if (ok) {
                    cur_prefix_len = 1;
                    cur_prefix_ok = 1;
                    disp_frame = cur_frame;
                    disp_D = D_table[1];
                    n_ref++;
                    cur_pkt++;
                }
                /* If packet 1 fails, no-drop retries packet 1 on the next slot (HOL blocking) */
            } else {
                if (ok && cur_prefix_ok) {
                    cur_prefix_len++;
                    disp_D = D_table[(1 << cur_prefix_len) - 1];
                } else {
                    cur_prefix_ok = 0;
                }
                cur_pkt++;
                if (cur_pkt >= K) {
                    cur_frame++;
                    cur_pkt = 0;
                    cur_prefix_ok = 1;
                    cur_prefix_len = 0;
                }
            }
        }
        double age_t = d0 + (disp_frame >= 0 ? (now - (double)disp_frame * T) : (now + T));
        total_D_time += disp_D;
        total_age += age_t;
        if (age_t > 3.0 * T) n_freeze++;
    }

    out_stats[0] = total_D_time / (double)n_slots;
    out_stats[1] = total_D_time / (double)n_slots;
    out_stats[2] = total_age / (double)n_slots;
    out_stats[3] = 0.0;
    out_stats[4] = (double)n_freeze / (double)n_slots;
    out_stats[5] = total_energy / (double)n_frames;
    out_stats[6] = (double)n_ref;
}
