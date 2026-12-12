// The entries of `by_hash::NO_SPLIT_LDS`: data only, read by the code there (which says what
// an entry means); not part of the translator's identity (`crate::sources`): each
// program's cache key takes what applies to it (`crate::emit::rules_for`).
&[
    // CS_CalcRasterClassificationListCounts (1024 x 1 x 1: sixteen console waves; 3584 B / 896
    // dwords of LDS: 25 classes x 32-dword stride at bytes 0..3200, plus 25 class totals at
    // bytes 3200..3300). Between every pair of explicit console `s_barrier`s no LDS dword is
    // both read and written across lanes:
    // - 0x0000-0x0f38: thread 0 alone (`v_cmp_eq_u32 v0, 0`) zeroes bytes 0..3200 via 400
    //   `ds_write2_b32` (writes only, single thread, zero reads). Barrier at 0x0f38.
    // - 0x0f38-0x0fac: 25-class loop (`s5 = 0..25`); each console wave `w = tid >> 6` (`0..15`)
    //   counts matching lanes via `s_bcnt1_i32_b64` and lane 0 of that wave writes its disjoint
    //   slot `((s5 << 5) + w) * 4` via `ds_write_b32` (writes only, one writer per dword, zero
    //   reads). Barrier at 0x0fac.
    // - 0x0fac-end: thread 0 alone (`v_cmp_eq_u32 v0, 0`, then `v_cmpx_eq_u32 -1, v0` after only
    //   thread 0 sets `v0 = -1`) runs the 25x16 prefix sum (`ds_read_b32`/`ds_write_b32`) and
    //   reads back the 25 class totals (`ds_read2_b32`/`ds_read_b32` at 3200..3296). Zero
    //   cross-thread LDS traffic.
    // Wave64 cross-lane exchange stays enabled so 64-lane `s_bcnt1_i32_b64` and `v_mbcnt` pair
    // both 32-lane halves exactly.
    0xeae3_498e_6553_afa8,
    // CS_CalcRasterClassificationListCounts (shadow / R32_UINT variant, 1024 x 1 x 1, 3584 B
    // LDS): same LDS layout and three phases separated by `s_barrier` at 0x0f28 and 0x0f9c
    // (thread-0-only 400 `ds_write2_b32` init -> per-(class, wave_id) disjoint `ds_write_b32`
    // counts -> thread-0-only 25x16 prefix sum and readback).
    0x6735_3810_417f_6c19,
    // CS_WriteRasterClassificationResults (shadow / R32_UINT variant, 1024 x 1 x 1, 3584 B
    // LDS): same 896-dword LDS layout, four phases separated by `s_barrier` at 0x0f24, 0x0fac,
    // and 0x104c:
    // - 0x0000-0x0f24: thread 0 alone zeroes bytes 0..3200 via 400 `ds_write2_b32` (writes only).
    // - 0x0f24-0x0fac: 25-class loop; lane 0 of each wave `0..15` writes its disjoint
    //   `((class << 5) + wave_id) * 4` via `ds_write_b32` (writes only, zero reads).
    // - 0x0fac-0x104c: thread 0 alone runs the 25x16 prefix sum and writes 25 class bases at
    //   bytes 3200..3296 (single thread).
    // - 0x104c-end: reads only (2 `ds_read_b32` per class in `0..25`, zero `ds_write`).
    0x4e9b_58cc_637d_9272,
    // CS_WriteRasterClassificationResults (raster variant, 1024 x 1 x 1, 3584 B LDS): same LDS
    // layout and four phases separated by `s_barrier` at 0x0f34, 0x0fbc, and 0x105c (thread-0
    // zeroing -> per-(class, wave_id) disjoint writes -> thread-0 prefix sum -> reads-only
    // scatter).
    0xb8f3_f797_9d6b_bc50,
]
