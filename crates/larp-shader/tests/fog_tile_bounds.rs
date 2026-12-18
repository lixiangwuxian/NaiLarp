// Exercise the replacement's decoded bounds guard on a synthetic fog dispatch.
use larp_shader::gfx10::{self, Fields, Operand};

const GUARD: &[u32] = include!("../src/emit/by_hash/fog_tile_bounds.rs");

fn bounds_compares() -> [(usize, usize); 2] {
    // Stand in for the append and early-exit paths with distinct s_endpgms.
    let end = 0x7b4 - 0x750;
    let mut code = vec![0xbf81_0000_u32; end / 4 + 1];
    code[..GUARD.len()].copy_from_slice(GUARD);
    let bytes: Vec<_> = code.into_iter().flat_map(u32::to_le_bytes).collect();
    let ins = gfx10::decode(&bytes).unwrap();
    assert_eq!(ins.len(), 5);
    assert_eq!(ins[2].name(), Some("s_cbranch_execz"));
    assert_eq!(ins[3].offset, GUARD.len() * 4);
    assert_eq!(ins[4].offset, end);

    std::array::from_fn(|i| {
        assert_eq!(ins[i].name(), Some("v_cmpx_gt_u32"));
        let Fields::Valu(operands) = ins[i].fields(false) else {
            panic!("expected a vector compare");
        };
        let [Operand::Scalar { code, .. }, Operand::Vector { reg, .. }] = operands.src[..] else {
            panic!("expected a scalar dimension and a vector coordinate");
        };
        let dimension = match code {
            12 => 0, // width
            13 => 1, // height
            _ => panic!("unexpected dimension register s{code}"),
        };
        let coordinate = match reg {
            0 => 0, // x
            5 => 1, // y
            _ => panic!("unexpected coordinate register v{reg}"),
        };
        (dimension, coordinate)
    })
}

// An empty EXEC branches around the append. Partial groups fall through
// with the surviving lanes still active.
fn append_lanes(
    compares: [(usize, usize); 2],
    size: [u32; 2],
    tiles: [[u32; 2]; 4],
) -> Option<[bool; 4]> {
    let mut exec = [true; 4];
    for (dimension, coordinate) in compares {
        for (active, tile) in exec.iter_mut().zip(tiles) {
            *active &= size[dimension] > tile[coordinate];
        }
    }
    exec.contains(&true).then_some(exec)
}

#[test]
fn partial_fog_groups_only_reserve_visible_tiles() {
    const SIZES: [u32; 5] = [1, 2, 159, 160, 161];
    let compares = bounds_compares();
    for width in SIZES {
        for height in SIZES {
            let size = [width, height];
            // Move a synthetic straight class boundary past each edge of the grid.
            for axis in 0..2 {
                let n = size[axis];
                for split in [0, 1, 2, n.saturating_sub(1), n, n + 1] {
                    let mut lists = [Vec::new(), Vec::new()];
                    // Include one wholly padded group on each axis to hit the early exit.
                    for y in (0..height + 2).step_by(2) {
                        for x in (0..width + 2).step_by(2) {
                            let tiles = [[x, y], [x + 1, y], [x, y + 1], [x + 1, y + 1]];
                            let Some(exec) = append_lanes(compares, size, tiles) else {
                                continue;
                            };
                            for (active, tile) in exec.into_iter().zip(tiles) {
                                if active {
                                    let class = usize::from(tile[axis] < split);
                                    lists[class].push(tile);
                                }
                            }
                        }
                    }
                    assert_eq!(lists[1].len(), (split.min(n) * size[1 - axis]) as usize);
                    let mut seen = vec![false; (width * height) as usize];
                    for [x, y] in lists.into_iter().flatten() {
                        assert!(
                            x < width && y < height,
                            "tile ({x},{y}) outside {width}x{height}"
                        );
                        let slot = &mut seen[(y * width + x) as usize];
                        assert!(!*slot, "duplicate tile ({x},{y}) in {width}x{height}");
                        *slot = true;
                    }
                    assert!(
                        seen.iter().all(|&present| present),
                        "missing tile in {width}x{height}"
                    );
                }
            }
        }
    }
}

#[test]
fn fog_guard_checks_unsigned_coordinates_before_append() {
    let compares = bounds_compares();
    for axis in 0..2 {
        // -1 and INT_MIN as register bits. A high coordinate on one axis
        // must not alias a visible tile via packing or slot arithmetic.
        let tiles_at = |values: [u32; 4]| {
            values.map(|value| {
                let mut tile = [0, 0];
                tile[axis] = value;
                tile
            })
        };
        assert_eq!(
            append_lanes(
                compares,
                [160, 160],
                tiles_at([159, 160, u32::MAX, 1 << 31])
            ),
            Some([true, false, false, false])
        );

        // Predicate-only limits, independent of supported texture extents.
        // Exercise both sides of the unsigned sign bit and the largest
        // representable bound without allocating a grid or adding one to MAX.
        for (bound, coords, expected) in [
            (0, [0, 1, 1 << 31, u32::MAX], None),
            (
                1 << 31,
                [i32::MAX as u32, 1 << 31, u32::MAX - 1, u32::MAX],
                Some([true, false, false, false]),
            ),
            (
                u32::MAX,
                [i32::MAX as u32, 1 << 31, u32::MAX - 1, u32::MAX],
                Some([true, true, true, false]),
            ),
        ] {
            let mut size = [1, 1];
            size[axis] = bound;
            assert_eq!(append_lanes(compares, size, tiles_at(coords)), expected);
        }
    }
}

#[test]
fn largest_fog_grid_keeps_both_lists_addressable() {
    // D3D12_REQ_TEXTURE2D_U_OR_V_DIMENSION, in texels. The reconstruction
    // dispatch processes 8x8 texels per tile.
    const D3D12_TEXTURE_AXIS: u32 = 16_384;
    let axis = D3D12_TEXTURE_AXIS.div_ceil(8);
    let last = axis - 1;
    let tiles = [[last, last], [axis, last], [last, axis], [u32::MAX, last]];
    assert_eq!(
        append_lanes(bounds_compares(), [axis, axis], tiles),
        Some([true, false, false, false])
    );

    // The shader has a signed 32-bit stride and adds the list-local index
    // to either zero or that stride. Check the last possible entry.
    let axis = i32::try_from(axis).unwrap();
    let stride = axis.checked_mul(axis).unwrap();
    assert_eq!(stride, 4_194_304);
    assert_eq!(stride.checked_add(stride - 1), Some(8_388_607));
}

// These tests pin the table's entries (their spans) and what its comments state (the exit,
// each word's decoded operands); they do not run `replace_code` (padding, the host filter),
// which only acts on code of this program's length and FNV-1a, and the program is not in
// the repo. A change to any entry is a deliberate edit of both the table and its pin here.

/// A stretch of a program's code that `emit::by_hash` replaces, as its data file writes it:
/// a copy of `by_hash::Code`, which a test file cannot reach. A field `code.rs` sets and
/// this copy lacks fails to compile.
struct Code {
    len: usize,
    fnv: u64,
    from: usize,
    to: usize,
    words: &'static [u32],
    every_host: bool,
}

// `code.rs` names this constant, so the file only compiles here with it in scope.
const DEFRAG_SCAN: &[u32] = include!("../src/emit/by_hash/defrag_scan.rs");
const CODE: &[Code] = include!("../src/emit/by_hash/code.rs");

/// The fog classifier's stretches: its code by length and FNV-1a.
fn fog_stretches() -> Vec<&'static Code> {
    CODE.iter()
        .filter(|c| c.len == 2240 && c.fnv == 0x344d_95a2_00f6_26b7)
        .collect()
}

/// The program's exit after its last barrier, which every skip of the append goes to, as the
/// table's comments give it: the tests place an `s_endpgm` there and cannot check it against
/// the program itself.
const EXIT: usize = 0x7b4;

/// What the code from `from` to [`EXIT`] decodes to with `words` at `from` and `s_endpgm`
/// in every word after them: the offset and name of each decoded instruction, in order.
fn reached(from: usize, words: &[u32]) -> Vec<(usize, &'static str)> {
    let mut code = vec![0xbf81_0000_u32; (EXIT - from) / 4 + 1];
    assert!(
        words.len() <= code.len(),
        "stretch at {from:#x} runs past the exit {EXIT:#x}"
    );
    code[..words.len()].copy_from_slice(words);
    let bytes: Vec<_> = code.into_iter().flat_map(u32::to_le_bytes).collect();
    let ins = gfx10::decode(&bytes)
        .unwrap_or_else(|e| panic!("stretch at {from:#x} does not decode: {e:?}"));
    ins.iter()
        .map(|i| (from + i.offset, i.name().unwrap_or("?")))
        .collect()
}

#[test]
fn fog_stretches_fill_their_spans_on_every_host() {
    let spans: Vec<_> = fog_stretches()
        .iter()
        .map(|c| (c.from, c.to, c.words.len()))
        .collect();
    // (from, to, words): spans in bytes, in hex as the table writes them.
    let hex = |s: &[(usize, usize, usize)]| {
        s.iter()
            .map(|(f, t, n)| format!("{f:#x}..{t:#x} {n} words"))
            .collect::<Vec<_>>()
    };
    assert_eq!(
        hex(&spans),
        hex(&[
            (0x708, 0x718, 4),
            (0x750, 0x75c, 3),
            (0x76c, 0x780, 5),
            (0x798, 0x79c, 1)
        ])
    );
    assert!(fog_stretches().iter().all(|c| c.every_host));
}

#[test]
fn both_fog_skips_go_to_the_exit() {
    let s = fog_stretches();
    // The skip of a group with no lane left, then the bounds check's skip.
    assert!(
        s.len() >= 2,
        "the fog classifier's entries are not in the table"
    );
    let first = reached(s[0].from, s[0].words);
    assert_eq!(
        first[0],
        (0x708, "s_cbranch_execz"),
        "first stretch, hex 0x708"
    );
    assert_eq!(
        first.last(),
        Some(&(EXIT, "s_endpgm")),
        "first stretch, exit hex 0x7b4"
    );
    let second = reached(s[1].from, s[1].words);
    assert_eq!(
        second[2],
        (0x758, "s_cbranch_execz"),
        "second stretch, hex 0x758"
    );
    assert_eq!(
        second.last(),
        Some(&(EXIT, "s_endpgm")),
        "second stretch, exit hex 0x7b4"
    );
}

/// The stretches as the code they make, in place, with `s_nop` around them: every word's
/// operands, not only its name (a wrong stride or register reads as another instruction).
#[test]
fn fog_stretches_are_the_bounds_check_in_place() {
    const S_NOP: u32 = 0xbf80_0000;
    let mut code = vec![S_NOP; EXIT / 4 + 1];
    code[EXIT / 4] = 0xbf81_0000; // s_endpgm
    for c in fog_stretches() {
        assert_eq!(
            c.words.len() * 4,
            c.to - c.from,
            "stretch {:#x}..{:#x} is not filled by its words",
            c.from,
            c.to
        );
        code[c.from / 4..c.to / 4].copy_from_slice(c.words);
    }
    let bytes: Vec<_> = code.into_iter().flat_map(u32::to_le_bytes).collect();
    let made: Vec<String> = gfx10::decode(&bytes)
        .unwrap_or_else(|e| panic!("the stretches in place do not decode: {e:?}"))
        .iter()
        .filter(|i| i.name() != Some("s_nop"))
        .map(|i| format!("{:#06x} {}", i.offset, i.text(false)))
        .collect();
    assert_eq!(
        made,
        [
            "0x0708 s_cbranch_execz label_07B4",
            "0x070c s_buffer_load_dwordx2 s[12:13], s[48:51], 0x000b90",
            "0x0714 s_waitcnt lgkmcnt(0)",
            "0x0750 v_cmpx_gt_u32 exec_lo, s12, v0",
            "0x0754 v_cmpx_gt_u32 exec_lo, s13, v5",
            "0x0758 s_cbranch_execz label_07B4",
            "0x076c v_cndmask_b32 v2, 1, 0, s4",
            "0x0774 v_lshl_or_b32 v0, v0, 16, v5",
            "0x077c v_mov_b32 v1, 0",
            "0x0798 s_mul_i32 s4, s12, s13",
            "0x07b4 s_endpgm",
        ]
    );
}
