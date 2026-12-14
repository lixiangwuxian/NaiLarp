//! 2048-point real-to-complex and complex-to-real transforms built on a
//! 1024-point radix-2 decimation-in-time complex FFT over split SoA arrays,
//! with runtime-dispatched AVX2+FMA kernels on x86-64.
#![cfg_attr(not(target_arch = "x86_64"), forbid(unsafe_code))]

use std::sync::OnceLock;

#[cfg(target_arch = "x86_64")]
#[inline(always)]
pub(super) fn has_avx2_fma() -> bool {
    std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma")
}

pub(super) const FFT_SIZE: usize = 2048;
pub(super) const HALF_BINS: usize = FFT_SIZE / 2;
pub(super) const CFFT_SIZE: usize = FFT_SIZE / 2;
pub(super) const CFFT_HALF: usize = CFFT_SIZE / 2;
pub(super) const CFFT_LOG2: u32 = CFFT_SIZE.trailing_zeros();
pub(super) const IFFT_SCALE: f32 = 2.0 / (FFT_SIZE as f32);

const SWAP_PAIR_COUNT: usize = (CFFT_SIZE - (1 << (CFFT_LOG2 / 2))) / 2;

const _: () = assert!(FFT_SIZE.is_power_of_two() && CFFT_SIZE >= 8);
const _: () = assert!(HALF_BINS == CFFT_SIZE);
const _: () = assert!(super::BLOCK_SIZE == CFFT_SIZE);

/// SoA spectrum of `HALF_BINS` complex frequency bins (`0..HALF_BINS`),
/// also used as the 1024-point complex FFT working buffer (`CFFT_SIZE == HALF_BINS`).
#[repr(C, align(32))]
#[derive(Clone)]
pub(super) struct Spectrum {
    pub(super) re: [f32; HALF_BINS],
    pub(super) im: [f32; HALF_BINS],
}

impl Spectrum {
    pub(super) const ZERO: Self = Self {
        re: [0.0; HALF_BINS],
        im: [0.0; HALF_BINS],
    };
}

pub(super) struct FftPlan {
    bit_rev_9: [u16; CFFT_HALF],
    swap_pairs: [(u16, u16); SWAP_PAIR_COUNT],
    /// Entries `half..2 * half` hold `W_{2 * half}^k` for `stage in 2..CFFT_LOG2`.
    fwd_twiddles: Spectrum,
    inv_twiddles: Spectrum,
    /// Unpack/pack twiddle `T_k = -i * W_{FFT_SIZE}^k` for `k in 0..CFFT_HALF`.
    r2c_re: [f32; CFFT_HALF],
    r2c_im: [f32; CFFT_HALF],
}

static FFT_PLAN: OnceLock<FftPlan> = OnceLock::new();

pub(super) fn fft_plan() -> &'static FftPlan {
    FFT_PLAN.get_or_init(|| {
        let mut bit_rev_9 = [0u16; CFFT_HALF];
        let shift9 = u16::BITS - (CFFT_LOG2 - 1);
        for (q, slot) in bit_rev_9.iter_mut().enumerate() {
            *slot = (q as u16).reverse_bits() >> shift9;
        }

        let mut swap_pairs = [(0u16, 0u16); SWAP_PAIR_COUNT];
        let mut pair_idx = 0usize;
        let shift10 = u16::BITS - CFFT_LOG2;
        for i in 0..CFFT_SIZE {
            let j = ((i as u16).reverse_bits() >> shift10) as usize;
            if i < j {
                swap_pairs[pair_idx] = (i as u16, j as u16);
                pair_idx += 1;
            }
        }
        assert_eq!(pair_idx, SWAP_PAIR_COUNT);

        let mut fwd_twiddles = Spectrum::ZERO;
        let mut inv_twiddles = Spectrum::ZERO;
        for stage in 2..CFFT_LOG2 {
            let half = 1usize << stage;
            let len = (half << 1) as f64;
            for k in 0..half {
                let angle = 2.0 * std::f64::consts::PI * (k as f64) / len;
                let (sin, cos) = angle.sin_cos();
                let (c, s) = (cos as f32, sin as f32);
                fwd_twiddles.re[half + k] = c;
                fwd_twiddles.im[half + k] = -s;
                inv_twiddles.re[half + k] = c;
                inv_twiddles.im[half + k] = s;
            }
        }

        let mut r2c_re = [0.0f32; CFFT_HALF];
        let mut r2c_im = [0.0f32; CFFT_HALF];
        for k in 0..CFFT_HALF {
            let angle = std::f64::consts::PI * (k as f64) / (CFFT_SIZE as f64);
            let (sin, cos) = angle.sin_cos();
            r2c_re[k] = (-sin) as f32;
            r2c_im[k] = (-cos) as f32;
        }

        FftPlan {
            bit_rev_9,
            swap_pairs,
            fwd_twiddles,
            inv_twiddles,
            r2c_re,
            r2c_im,
        }
    })
}

/// Packs `BLOCK_SIZE` real samples (followed by `BLOCK_SIZE` implicit zeros)
/// into `z[j] = x[2j] + i * x[2j + 1]` in 10-bit bit-reversed order, with
/// stage-0 (`half = 1`) butterflies pre-applied by duplicating each sample into
/// its paired odd slot (`z[j + CFFT_HALF] == 0`).
#[inline]
pub(super) fn pack_zero_padded_input(
    input: &[f32; super::BLOCK_SIZE],
    dst: &mut Spectrum,
    plan: &FftPlan,
) {
    for q in 0..CFFT_HALF {
        let j = plan.bit_rev_9[q] as usize;
        let even = input[2 * j];
        let odd = input[2 * j + 1];
        dst.re[2 * q] = even;
        dst.re[2 * q + 1] = even;
        dst.im[2 * q] = odd;
        dst.im[2 * q + 1] = odd;
    }
}

#[inline]
pub(super) fn bit_reverse_swap(buf: &mut Spectrum, plan: &FftPlan) {
    for &(i, j) in &plan.swap_pairs {
        buf.re.swap(i as usize, j as usize);
        buf.im.swap(i as usize, j as usize);
    }
}

#[inline(always)]
fn butterfly_block(
    ur: &mut [f32],
    ui: &mut [f32],
    vr: &mut [f32],
    vi: &mut [f32],
    wr: &[f32],
    wi: &[f32],
) {
    let len = ur
        .len()
        .min(ui.len())
        .min(vr.len())
        .min(vi.len())
        .min(wr.len())
        .min(wi.len());
    let ur = &mut ur[..len];
    let ui = &mut ui[..len];
    let vr = &mut vr[..len];
    let vi = &mut vi[..len];
    let wr = &wr[..len];
    let wi = &wi[..len];
    for k in 0..len {
        let (ar, ai) = (ur[k], ui[k]);
        let (br, bi) = (vr[k], vi[k]);
        let (cr, ci) = (wr[k], wi[k]);
        let tr = br * cr - bi * ci;
        let ti = br * ci + bi * cr;
        ur[k] = ar + tr;
        ui[k] = ai + ti;
        vr[k] = ar - tr;
        vi[k] = ai - ti;
    }
}

#[inline]
fn fft1024_early_stages<const INVERSE: bool, const SKIP_STAGE0: bool>(
    buf: &mut Spectrum,
    tw: &Spectrum,
) {
    if !SKIP_STAGE0 {
        for (rc, ic) in buf.re.chunks_exact_mut(2).zip(buf.im.chunks_exact_mut(2)) {
            let (ur, tr) = (rc[0], rc[1]);
            let (ui, ti) = (ic[0], ic[1]);
            rc[0] = ur + tr;
            ic[0] = ui + ti;
            rc[1] = ur - tr;
            ic[1] = ui - ti;
        }
    }

    // Stage 1: half = 2, twiddles = [1, ∓i].
    for (rc, ic) in buf.re.chunks_exact_mut(4).zip(buf.im.chunks_exact_mut(4)) {
        let (u0r, u0i) = (rc[0], ic[0]);
        let (t0r, t0i) = (rc[2], ic[2]);
        rc[0] = u0r + t0r;
        ic[0] = u0i + t0i;
        rc[2] = u0r - t0r;
        ic[2] = u0i - t0i;

        let (u1r, u1i) = (rc[1], ic[1]);
        let (v1r, v1i) = (rc[3], ic[3]);
        let (t1r, t1i) = if INVERSE { (-v1i, v1r) } else { (v1i, -v1r) };
        rc[1] = u1r + t1r;
        ic[1] = u1i + t1i;
        rc[3] = u1r - t1r;
        ic[3] = u1i - t1i;
    }

    // Stage 2: half = 4, step = 8.
    let wr = &tw.re[4..8];
    let wi = &tw.im[4..8];
    for (rc, ic) in buf
        .re
        .chunks_exact_mut(8)
        .zip(buf.im.chunks_exact_mut(8))
    {
        let (ur, vr) = rc.split_at_mut(4);
        let (ui, vi) = ic.split_at_mut(4);
        butterfly_block(ur, ui, vr, vi, wr, wi);
    }
}

fn fft1024_scalar<const INVERSE: bool, const SKIP_STAGE0: bool>(
    buf: &mut Spectrum,
    plan: &FftPlan,
) {
    let tw = if INVERSE {
        &plan.inv_twiddles
    } else {
        &plan.fwd_twiddles
    };
    fft1024_early_stages::<INVERSE, SKIP_STAGE0>(buf, tw);
    for stage in 3..CFFT_LOG2 {
        let half = 1usize << stage;
        let step = half << 1;
        let wr = &tw.re[half..step];
        let wi = &tw.im[half..step];
        for (rc, ic) in buf
            .re
            .chunks_exact_mut(step)
            .zip(buf.im.chunks_exact_mut(step))
        {
            let (ur, vr) = rc.split_at_mut(half);
            let (ui, vi) = ic.split_at_mut(half);
            butterfly_block(ur, ui, vr, vi, wr, wi);
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
unsafe fn fft1024_stages_avx2(buf: &mut Spectrum, tw: &Spectrum) {
    use std::arch::x86_64::*;
    const _: () = assert!(CFFT_SIZE.is_power_of_two() && CFFT_SIZE >= 16);
    const _: () = assert!(CFFT_LOG2 >= 4);

    let re = buf.re.as_mut_ptr();
    let im = buf.im.as_mut_ptr();
    let tw_re = tw.re.as_ptr();
    let tw_im = tw.im.as_ptr();

    // SAFETY: `Spectrum` is `#[repr(C, align(32))]` with `CFFT_SIZE == 1024`.
    // For `stage in 3..CFFT_LOG2`, `half = 1 << stage` is in `8..=512` (a
    // multiple of 8) and `step = 2 * half` divides `CFFT_SIZE`, so every
    // `base + k`, `base + half + k`, and `half + k` is 32-byte aligned and
    // strictly inside `0..CFFT_SIZE`.
    unsafe {
        // Stage 3 (`half = 8`, `step = 16`): keep the 8 twiddles in registers
        // across all `CFFT_SIZE / 16` blocks.
        {
            let cr = _mm256_load_ps(tw_re.add(8));
            let ci = _mm256_load_ps(tw_im.add(8));
            let mut base = 0usize;
            while base < CFFT_SIZE {
                let ur_p = re.add(base);
                let ui_p = im.add(base);
                let vr_p = re.add(base + 8);
                let vi_p = im.add(base + 8);

                let ar = _mm256_load_ps(ur_p);
                let ai = _mm256_load_ps(ui_p);
                let br = _mm256_load_ps(vr_p);
                let bi = _mm256_load_ps(vi_p);

                let tr = _mm256_fmsub_ps(br, cr, _mm256_mul_ps(bi, ci));
                let ti = _mm256_fmadd_ps(br, ci, _mm256_mul_ps(bi, cr));

                _mm256_store_ps(ur_p, _mm256_add_ps(ar, tr));
                _mm256_store_ps(ui_p, _mm256_add_ps(ai, ti));
                _mm256_store_ps(vr_p, _mm256_sub_ps(ar, tr));
                _mm256_store_ps(vi_p, _mm256_sub_ps(ai, ti));
                base += 16;
            }
        }

        // Stages `4..CFFT_LOG2` (`half = 16, 32, 64, 128, 256, 512`).
        for stage in 4..CFFT_LOG2 {
            let half = 1usize << stage;
            let step = half << 1;
            let wr_base = tw_re.add(half);
            let wi_base = tw_im.add(half);

            let mut base = 0usize;
            while base < CFFT_SIZE {
                let mut k = 0usize;
                while k < half {
                    let ur_p = re.add(base + k);
                    let ui_p = im.add(base + k);
                    let vr_p = re.add(base + half + k);
                    let vi_p = im.add(base + half + k);

                    let ar = _mm256_load_ps(ur_p);
                    let ai = _mm256_load_ps(ui_p);
                    let br = _mm256_load_ps(vr_p);
                    let bi = _mm256_load_ps(vi_p);
                    let cr = _mm256_load_ps(wr_base.add(k));
                    let ci = _mm256_load_ps(wi_base.add(k));

                    let tr = _mm256_fmsub_ps(br, cr, _mm256_mul_ps(bi, ci));
                    let ti = _mm256_fmadd_ps(br, ci, _mm256_mul_ps(bi, cr));

                    _mm256_store_ps(ur_p, _mm256_add_ps(ar, tr));
                    _mm256_store_ps(ui_p, _mm256_add_ps(ai, ti));
                    _mm256_store_ps(vr_p, _mm256_sub_ps(ar, tr));
                    _mm256_store_ps(vi_p, _mm256_sub_ps(ai, ti));
                    k += 8;
                }
                base += step;
            }
        }
    }
}

/// In-place 1024-point radix-2 DIT FFT on bit-reversed SoA buffers (unnormalized).
/// When `SKIP_STAGE0` is true, the caller already folded stage 0 during zero-padded
/// input packing.
pub(super) fn fft1024<const INVERSE: bool, const SKIP_STAGE0: bool>(
    buf: &mut Spectrum,
    plan: &FftPlan,
) {
    #[cfg(target_arch = "x86_64")]
    if has_avx2_fma() {
        let tw = if INVERSE {
            &plan.inv_twiddles
        } else {
            &plan.fwd_twiddles
        };
        fft1024_early_stages::<INVERSE, SKIP_STAGE0>(buf, tw);
        // SAFETY: runtime AVX2 + FMA feature check succeeded above.
        unsafe {
            fft1024_stages_avx2(buf, tw);
        }
        return;
    }
    fft1024_scalar::<INVERSE, SKIP_STAGE0>(buf, plan);
}

fn r2c_unpack_scalar(src: &Spectrum, dst: &mut Spectrum, plan: &FftPlan) {
    dst.re[0] = src.re[0] + src.im[0];
    dst.im[0] = 0.0;
    dst.re[CFFT_HALF] = src.re[CFFT_HALF];
    dst.im[CFFT_HALF] = -src.im[CFFT_HALF];
    for k in 1..CFFT_HALF {
        let nk = CFFT_SIZE - k;
        let (ar, ai) = (src.re[k], src.im[k]);
        let (br, bi) = (src.re[nk], src.im[nk]);
        let er = 0.5 * (ar + br);
        let ei = 0.5 * (ai - bi);
        let dr = 0.5 * (ar - br);
        let di = 0.5 * (ai + bi);
        let (tr, ti) = (plan.r2c_re[k], plan.r2c_im[k]);
        let pr = tr * dr - ti * di;
        let pi = tr * di + ti * dr;
        dst.re[k] = er + pr;
        dst.im[k] = ei + pi;
        dst.re[nk] = er - pr;
        dst.im[nk] = pi - ei;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
unsafe fn r2c_unpack_avx2(src: &Spectrum, dst: &mut Spectrum, plan: &FftPlan) {
    use std::arch::x86_64::*;
    const _: () = assert!(CFFT_HALF >= 8 && CFFT_HALF.is_multiple_of(8));
    const _: () = assert!(CFFT_SIZE == 2 * CFFT_HALF);

    dst.re[0] = src.re[0] + src.im[0];
    dst.im[0] = 0.0;
    dst.re[CFFT_HALF] = src.re[CFFT_HALF];
    dst.im[CFFT_HALF] = -src.im[CFFT_HALF];

    for k in 1..8 {
        let nk = CFFT_SIZE - k;
        let (ar, ai) = (src.re[k], src.im[k]);
        let (br, bi) = (src.re[nk], src.im[nk]);
        let er = 0.5 * (ar + br);
        let ei = 0.5 * (ai - bi);
        let dr = 0.5 * (ar - br);
        let di = 0.5 * (ai + bi);
        let (tr, ti) = (plan.r2c_re[k], plan.r2c_im[k]);
        let pr = tr * dr - ti * di;
        let pi = tr * di + ti * dr;
        dst.re[k] = er + pr;
        dst.im[k] = ei + pi;
        dst.re[nk] = er - pr;
        dst.im[nk] = pi - ei;
    }

    let sre = src.re.as_ptr();
    let sim = src.im.as_ptr();
    let dre = dst.re.as_mut_ptr();
    let dim = dst.im.as_mut_ptr();
    let r2c_re = plan.r2c_re.as_ptr();
    let r2c_im = plan.r2c_im.as_ptr();

    // SAFETY: `Spectrum` is `#[repr(C, align(32))]` with `CFFT_SIZE == 1024`
    // and `CFFT_HALF == 512`. For `k in {8, 16, ..., 504}`, `[k..k+8]` lies
    // strictly inside `8..512` (32-byte aligned on `Spectrum`), and
    // `nk_base = CFFT_SIZE - k - 7` puts `[nk_base..nk_base+8]` strictly inside
    // `513..1017` (valid for unaligned 8-float loads/stores). `plan.r2c_re` and
    // `plan.r2c_im` have length `CFFT_HALF == 512`.
    unsafe {
        let half = _mm256_set1_ps(0.5);
        let rev = _mm256_setr_epi32(7, 6, 5, 4, 3, 2, 1, 0);
        let mut k = 8usize;
        while k < CFFT_HALF {
            let nk_base = CFFT_SIZE - k - 7;
            let ar = _mm256_load_ps(sre.add(k));
            let ai = _mm256_load_ps(sim.add(k));
            let br = _mm256_permutevar8x32_ps(_mm256_loadu_ps(sre.add(nk_base)), rev);
            let bi = _mm256_permutevar8x32_ps(_mm256_loadu_ps(sim.add(nk_base)), rev);

            let er = _mm256_mul_ps(half, _mm256_add_ps(ar, br));
            let ei = _mm256_mul_ps(half, _mm256_sub_ps(ai, bi));
            let dr = _mm256_mul_ps(half, _mm256_sub_ps(ar, br));
            let di = _mm256_mul_ps(half, _mm256_add_ps(ai, bi));

            let tr = _mm256_loadu_ps(r2c_re.add(k));
            let ti = _mm256_loadu_ps(r2c_im.add(k));

            let pr = _mm256_fmsub_ps(tr, dr, _mm256_mul_ps(ti, di));
            let pi = _mm256_fmadd_ps(tr, di, _mm256_mul_ps(ti, dr));

            _mm256_store_ps(dre.add(k), _mm256_add_ps(er, pr));
            _mm256_store_ps(dim.add(k), _mm256_add_ps(ei, pi));

            let nk_re = _mm256_permutevar8x32_ps(_mm256_sub_ps(er, pr), rev);
            let nk_im = _mm256_permutevar8x32_ps(_mm256_sub_ps(pi, ei), rev);
            _mm256_storeu_ps(dre.add(nk_base), nk_re);
            _mm256_storeu_ps(dim.add(nk_base), nk_im);

            k += 8;
        }
    }
}

/// Unpacks a 1024-point complex DFT of `z[n] = x[2n] + i * x[2n + 1]` into bins
/// `0..HALF_BINS` of the 2048-point real DFT (Nyquist is omitted, matching the
/// title's IR partition format).
pub(super) fn r2c_unpack(src: &Spectrum, dst: &mut Spectrum, plan: &FftPlan) {
    #[cfg(target_arch = "x86_64")]
    if has_avx2_fma() {
        // SAFETY: runtime AVX2 + FMA feature check succeeded above.
        unsafe { r2c_unpack_avx2(src, dst, plan) };
        return;
    }
    r2c_unpack_scalar(src, dst, plan);
}

fn c2r_pack_scalar(buf: &mut Spectrum, plan: &FftPlan) {
    buf.im[0] = buf.re[0];
    buf.re[CFFT_HALF] *= 2.0;
    buf.im[CFFT_HALF] *= -2.0;
    for k in 1..CFFT_HALF {
        let nk = CFFT_SIZE - k;
        let (ar, ai) = (buf.re[k], buf.im[k]);
        let (br, bi) = (buf.re[nk], buf.im[nk]);
        let er = ar + br;
        let ei = ai - bi;
        let dr = ar - br;
        let di = ai + bi;
        let (tr, ti) = (plan.r2c_re[k], plan.r2c_im[k]);
        let pr = tr * dr + ti * di;
        let pi = tr * di - ti * dr;
        buf.re[k] = er + pr;
        buf.im[k] = ei + pi;
        buf.re[nk] = er - pr;
        buf.im[nk] = pi - ei;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
unsafe fn c2r_pack_avx2(buf: &mut Spectrum, plan: &FftPlan) {
    use std::arch::x86_64::*;
    const _: () = assert!(CFFT_HALF >= 8 && CFFT_HALF.is_multiple_of(8));
    const _: () = assert!(CFFT_SIZE == 2 * CFFT_HALF);

    buf.im[0] = buf.re[0];
    buf.re[CFFT_HALF] *= 2.0;
    buf.im[CFFT_HALF] *= -2.0;

    for k in 1..8 {
        let nk = CFFT_SIZE - k;
        let (ar, ai) = (buf.re[k], buf.im[k]);
        let (br, bi) = (buf.re[nk], buf.im[nk]);
        let er = ar + br;
        let ei = ai - bi;
        let dr = ar - br;
        let di = ai + bi;
        let (tr, ti) = (plan.r2c_re[k], plan.r2c_im[k]);
        let pr = tr * dr + ti * di;
        let pi = tr * di - ti * dr;
        buf.re[k] = er + pr;
        buf.im[k] = ei + pi;
        buf.re[nk] = er - pr;
        buf.im[nk] = pi - ei;
    }

    let re = buf.re.as_mut_ptr();
    let im = buf.im.as_mut_ptr();
    let r2c_re = plan.r2c_re.as_ptr();
    let r2c_im = plan.r2c_im.as_ptr();

    // SAFETY: `Spectrum` is `#[repr(C, align(32))]` with `CFFT_SIZE == 1024`
    // and `CFFT_HALF == 512`. For `k in {8, 16, ..., 504}`, `[k..k+8]` lies in
    // `8..512` (32-byte aligned) and `nk_base = CFFT_SIZE - k - 7` puts
    // `[nk_base..nk_base+8]` strictly in `513..1017`, completely disjoint from
    // `[k..k+8]` and from `{0, 1..8, 512, 1017..1024}`, so in-place reads and
    // writes never alias or go out of bounds. `plan.r2c_re`/`plan.r2c_im` have
    // length `CFFT_HALF == 512`.
    unsafe {
        let rev = _mm256_setr_epi32(7, 6, 5, 4, 3, 2, 1, 0);
        let mut k = 8usize;
        while k < CFFT_HALF {
            let nk_base = CFFT_SIZE - k - 7;
            let ar = _mm256_load_ps(re.add(k));
            let ai = _mm256_load_ps(im.add(k));
            let br = _mm256_permutevar8x32_ps(_mm256_loadu_ps(re.add(nk_base)), rev);
            let bi = _mm256_permutevar8x32_ps(_mm256_loadu_ps(im.add(nk_base)), rev);

            let er = _mm256_add_ps(ar, br);
            let ei = _mm256_sub_ps(ai, bi);
            let dr = _mm256_sub_ps(ar, br);
            let di = _mm256_add_ps(ai, bi);

            let tr = _mm256_loadu_ps(r2c_re.add(k));
            let ti = _mm256_loadu_ps(r2c_im.add(k));

            let pr = _mm256_fmadd_ps(tr, dr, _mm256_mul_ps(ti, di));
            let pi = _mm256_fmsub_ps(tr, di, _mm256_mul_ps(ti, dr));

            _mm256_store_ps(re.add(k), _mm256_add_ps(er, pr));
            _mm256_store_ps(im.add(k), _mm256_add_ps(ei, pi));

            let nk_re = _mm256_permutevar8x32_ps(_mm256_sub_ps(er, pr), rev);
            let nk_im = _mm256_permutevar8x32_ps(_mm256_sub_ps(pi, ei), rev);
            _mm256_storeu_ps(re.add(nk_base), nk_re);
            _mm256_storeu_ps(im.add(nk_base), nk_im);

            k += 8;
        }
    }
}

/// Packs conjugate-symmetric bins `0..HALF_BINS` (with Nyquist zeroed) in-place
/// into `2 * Z[k]` so an unnormalized 1024-point inverse FFT yields `2 * x[2n]`
/// in `re` and `2 * x[2n + 1]` in `im`, matching `IFFT_SCALE = 2.0 / FFT_SIZE`.
pub(super) fn c2r_pack(buf: &mut Spectrum, plan: &FftPlan) {
    #[cfg(target_arch = "x86_64")]
    if has_avx2_fma() {
        // SAFETY: runtime AVX2 + FMA feature check succeeded above.
        unsafe { c2r_pack_avx2(buf, plan) };
        return;
    }
    c2r_pack_scalar(buf, plan);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fft1024_roundtrip_and_skip_stage0_packing_match() {
        let plan = fft_plan();
        let orig_re: [f32; CFFT_SIZE] = std::array::from_fn(|i| ((i * 17) as f32 * 0.031).sin());
        let orig_im: [f32; CFFT_SIZE] =
            std::array::from_fn(|i| ((i * 11) as f32 * 0.019).cos() * 0.5);
        let inv_cfft = 1.0 / (CFFT_SIZE as f32);

        let mut buf = Box::new(Spectrum {
            re: orig_re,
            im: orig_im,
        });
        bit_reverse_swap(&mut buf, plan);
        fft1024::<false, false>(&mut buf, plan);
        bit_reverse_swap(&mut buf, plan);
        fft1024::<true, false>(&mut buf, plan);
        for i in 0..CFFT_SIZE {
            let err_re = (buf.re[i] * inv_cfft - orig_re[i]).abs();
            let err_im = (buf.im[i] * inv_cfft - orig_im[i]).abs();
            assert!(
                err_re < 1e-4 && err_im < 1e-4,
                "fft1024 roundtrip mismatch at {i}: {err_re}, {err_im}"
            );
        }

        // Verify `pack_zero_padded_input` + `SKIP_STAGE0 = true` equals explicit zero-padded stage 0.
        let samples: [f32; super::super::BLOCK_SIZE] =
            std::array::from_fn(|i| ((i * 23) as f32 * 0.013).sin());
        let mut fast = Box::new(Spectrum::ZERO);
        pack_zero_padded_input(&samples, &mut fast, plan);
        fft1024::<false, true>(&mut fast, plan);

        let mut full = Box::new(Spectrum::ZERO);
        for j in 0..CFFT_HALF {
            full.re[j] = samples[2 * j];
            full.im[j] = samples[2 * j + 1];
        }
        bit_reverse_swap(&mut full, plan);
        fft1024::<false, false>(&mut full, plan);

        assert_eq!(fast.re, full.re);
        assert_eq!(fast.im, full.im);
    }

    #[cfg(target_arch = "x86_64")]
    fn next_rand_f32(state: &mut u64) -> f32 {
        *state ^= *state << 13;
        *state ^= *state >> 7;
        *state ^= *state << 17;
        ((*state >> 40) as f32) * (2.0 / 16_777_216.0) - 1.0
    }

    #[cfg(target_arch = "x86_64")]
    fn assert_spectrum_close(label: &str, scalar: &Spectrum, avx2: &Spectrum, rel_tol: f32) {
        let mut max_err = 0.0f32;
        let mut peak = 0.0f32;
        for i in 0..HALF_BINS {
            max_err = max_err
                .max((scalar.re[i] - avx2.re[i]).abs())
                .max((scalar.im[i] - avx2.im[i]).abs());
            peak = peak
                .max(scalar.re[i].abs())
                .max(scalar.im[i].abs());
        }
        let denom = peak.max(1e-6);
        assert!(
            max_err / denom < rel_tol,
            "{label}: max_err={max_err} peak={peak} rel={}",
            max_err / denom
        );
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn avx2_fft1024_matches_scalar_across_signals() {
        if !has_avx2_fma() {
            return;
        }
        let plan = fft_plan();
        let mut rng = 0x243F_6A88_85A3_08D3_u64;

        let mut impulse = Spectrum::ZERO;
        impulse.re[0] = 1.0;

        let mut shifted_impulse = Spectrum::ZERO;
        shifted_impulse.re[137] = 1.0;
        shifted_impulse.im[512] = -0.75;

        let chirp = Spectrum {
            re: std::array::from_fn(|i| {
                let t = i as f32 / (CFFT_SIZE as f32);
                (std::f32::consts::TAU * (4.0 * t + 120.0 * t * t)).sin()
            }),
            im: std::array::from_fn(|i| {
                let t = i as f32 / (CFFT_SIZE as f32);
                (std::f32::consts::TAU * (7.0 * t + 90.0 * t * t)).cos() * 0.5
            }),
        };

        let mut random = Spectrum::ZERO;
        for i in 0..CFFT_SIZE {
            random.re[i] = next_rand_f32(&mut rng);
            random.im[i] = next_rand_f32(&mut rng);
        }

        let cases = [
            ("impulse", &impulse),
            ("shifted_impulse", &shifted_impulse),
            ("chirp", &chirp),
            ("random", &random),
        ];

        for (name, input) in cases {
            let run_case = |inverse: bool, skip_stage0: bool| {
                let mut scalar = Box::new(input.clone());
                let mut avx2 = Box::new(input.clone());
                let tw = if inverse {
                    &plan.inv_twiddles
                } else {
                    &plan.fwd_twiddles
                };
                match (inverse, skip_stage0) {
                    (false, false) => {
                        fft1024_scalar::<false, false>(&mut scalar, plan);
                        fft1024_early_stages::<false, false>(&mut avx2, tw);
                    }
                    (false, true) => {
                        fft1024_scalar::<false, true>(&mut scalar, plan);
                        fft1024_early_stages::<false, true>(&mut avx2, tw);
                    }
                    (true, false) => {
                        fft1024_scalar::<true, false>(&mut scalar, plan);
                        fft1024_early_stages::<true, false>(&mut avx2, tw);
                    }
                    (true, true) => {
                        fft1024_scalar::<true, true>(&mut scalar, plan);
                        fft1024_early_stages::<true, true>(&mut avx2, tw);
                    }
                }
                // SAFETY: checked `has_avx2_fma()` above.
                unsafe { fft1024_stages_avx2(&mut avx2, tw) };
                assert_spectrum_close(
                    &format!("{name} inv={inverse} skip0={skip_stage0}"),
                    &scalar,
                    &avx2,
                    1e-5,
                );
            };
            run_case(false, false);
            run_case(false, true);
            run_case(true, false);
            run_case(true, true);
        }
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn avx2_r2c_unpack_and_c2r_pack_match_scalar() {
        if !has_avx2_fma() {
            return;
        }
        let plan = fft_plan();
        let mut rng = 0x1319_8A2E_0370_7344_u64;

        let mut impulse_time = [0.0f32; super::super::BLOCK_SIZE];
        impulse_time[0] = 1.0;
        let mut impulse_spec = Box::new(Spectrum::ZERO);
        pack_zero_padded_input(&impulse_time, &mut impulse_spec, plan);
        fft1024::<false, true>(&mut impulse_spec, plan);

        let chirp_time: [f32; super::super::BLOCK_SIZE] = std::array::from_fn(|i| {
            let t = i as f32 / (super::super::BLOCK_SIZE as f32);
            (std::f32::consts::TAU * (3.0 * t + 200.0 * t * t)).sin()
        });
        let mut chirp_spec = Box::new(Spectrum::ZERO);
        pack_zero_padded_input(&chirp_time, &mut chirp_spec, plan);
        fft1024::<false, true>(&mut chirp_spec, plan);

        let mut random_spec = Box::new(Spectrum::ZERO);
        for i in 0..CFFT_SIZE {
            random_spec.re[i] = next_rand_f32(&mut rng);
            random_spec.im[i] = next_rand_f32(&mut rng);
        }

        for (name, src) in [
            ("impulse", impulse_spec.as_ref()),
            ("chirp", chirp_spec.as_ref()),
            ("random", random_spec.as_ref()),
        ] {
            // Compare `r2c_unpack` AVX2 vs scalar.
            let mut unpack_scalar = Box::new(Spectrum::ZERO);
            let mut unpack_avx2 = Box::new(Spectrum::ZERO);
            r2c_unpack_scalar(src, &mut unpack_scalar, plan);
            // SAFETY: checked `has_avx2_fma()` above.
            unsafe { r2c_unpack_avx2(src, &mut unpack_avx2, plan) };

            // Boundary bins `k = 0` and `k = CFFT_HALF` (`512`) must match bit-for-bit.
            assert_eq!(unpack_scalar.re[0].to_bits(), unpack_avx2.re[0].to_bits(), "{name} r2c re[0]");
            assert_eq!(unpack_scalar.im[0].to_bits(), unpack_avx2.im[0].to_bits(), "{name} r2c im[0]");
            assert_eq!(
                unpack_scalar.re[CFFT_HALF].to_bits(),
                unpack_avx2.re[CFFT_HALF].to_bits(),
                "{name} r2c re[512]"
            );
            assert_eq!(
                unpack_scalar.im[CFFT_HALF].to_bits(),
                unpack_avx2.im[CFFT_HALF].to_bits(),
                "{name} r2c im[512]"
            );
            assert_spectrum_close(&format!("{name} r2c_unpack"), &unpack_scalar, &unpack_avx2, 1e-5);

            // Compare `c2r_pack` AVX2 vs scalar on the unpacked spectrum.
            let mut pack_scalar = unpack_scalar.clone();
            let mut pack_avx2 = unpack_scalar.clone();
            c2r_pack_scalar(&mut pack_scalar, plan);
            // SAFETY: checked `has_avx2_fma()` above.
            unsafe { c2r_pack_avx2(&mut pack_avx2, plan) };

            assert_eq!(pack_scalar.re[0].to_bits(), pack_avx2.re[0].to_bits(), "{name} c2r re[0]");
            assert_eq!(pack_scalar.im[0].to_bits(), pack_avx2.im[0].to_bits(), "{name} c2r im[0]");
            assert_eq!(
                pack_scalar.re[CFFT_HALF].to_bits(),
                pack_avx2.re[CFFT_HALF].to_bits(),
                "{name} c2r re[512]"
            );
            assert_eq!(
                pack_scalar.im[CFFT_HALF].to_bits(),
                pack_avx2.im[CFFT_HALF].to_bits(),
                "{name} c2r im[512]"
            );
            assert_spectrum_close(&format!("{name} c2r_pack"), &pack_scalar, &pack_avx2, 1e-5);
        }
    }
}
