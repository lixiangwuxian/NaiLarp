//! Render size while DLSS, FSR or DittoSR upscales, in place of the
//! title's own upscaler: one source for the size the upscaler is given
//! and the size the settings menu shows for it.

/// Both sides of the title's render size are multiples of this: it makes
/// targets of a half, a quarter and a sixteenth of the size rounding down
/// and counts the 16-pixel tiles they hold rounding up.
pub const GRID: i32 = 16;

/// The most tiles of [`GRID`] pixels a side of the render size has. The
/// title's lighting lists tiles in a byte each side: 256 at most.
pub const MAX_TILES: i32 = 256;

/// `scale`, or the largest one that keeps both sides of the render size
/// within [`MAX_TILES`]: one scale for the two, so the picture keeps its
/// shape.
pub fn lit_scale(width: i32, height: i32, scale: f64) -> f64 {
    let longest = f64::from(width.max(height).max(1));
    scale.min(f64::from(MAX_TILES * GRID) / longest)
}

/// Each side `scale` of the output's, to the nearest line of the title's
/// grid ([`GRID`]) that is not past the output's.
pub fn scaled_size(width: i32, height: i32, scale: f64) -> (i32, i32) {
    let side = |output: i32| {
        let lines = (f64::from(output) * scale / f64::from(GRID) + 0.5).floor() as i32;
        lines.min(output / GRID).max(1) * GRID
    };
    (side(width), side(height))
}

/// The render size for an output of `width` x `height` at `scale`: the
/// scale held to the lighting's tiles ([`lit_scale`]) and the size on the
/// title's grid ([`scaled_size`]). This is the size DLSS, FSR or DittoSR
/// is given, and the one the settings menu shows.
pub fn render_size(width: i32, height: i32, scale: f64) -> (i32, i32) {
    scaled_size(width, height, lit_scale(width, height, scale))
}

#[cfg(test)]
mod tests {
    use super::{GRID, MAX_TILES, lit_scale, render_size, scaled_size};

    #[test]
    fn a_render_size_stays_within_the_tiles_the_lighting_lists() {
        // #6093: native at 5120x1440 was dark right of x = 4096.
        assert_eq!(render_size(5120, 1440, 1.0), (4096, 1152));
        assert_eq!(render_size(5120, 2880, 1.0), (4096, 2304));
        assert_eq!(render_size(7680, 2160, 2.0 / 3.0), (4096, 1152));
        for (width, height) in [
            (5120, 1440),
            (5120, 2160),
            (5120, 2880),
            (7680, 2160),
            (7680, 4320),
            (2160, 5120),
        ] {
            for scale in [1.0, 0.95, 0.81, 0.8, 0.77, 0.58, 1.0 / 3.0] {
                let (w, h) = render_size(width, height, scale);
                let tile = [(w - 1) / GRID, (h - 1) / GRID];
                assert!(
                    tile.iter().all(|&t| t < MAX_TILES),
                    "{width}x{height} at {scale}: {w}x{h}"
                );
                // What the title lists for the last tile reads back as it.
                let listed = tile[1] << 8 | tile[0];
                assert_eq!([listed & 0xff, listed >> 8], tile);
            }
        }
    }

    #[test]
    fn a_render_size_the_lighting_reaches_is_the_one_asked_for() {
        // The sizes #6093's log has for the modes under native.
        assert_eq!(render_size(5120, 1440, f64::from(0.77f32)), (3936, 1104));
        assert_eq!(
            render_size(5120, 1440, f64::from(2.0f32 / 3.0)),
            (3408, 960)
        );
        assert_eq!(render_size(5120, 1440, f64::from(0.58f32)), (2976, 832));
        assert_eq!(render_size(5120, 1440, 0.5), (2560, 720));
        for (width, height) in [(1920, 1080), (2560, 1440), (3440, 1440), (3840, 2160)] {
            for scale in [1.0, 0.77, 0.5] {
                assert_eq!(lit_scale(width, height, scale), scale);
            }
        }
        assert_eq!(render_size(3840, 2160, 1.0), (3840, 2160));
    }

    #[test]
    fn a_render_size_never_reads_past_the_output() {
        // The nearest grid line above a 1080-line output is 1088, which is
        // more lines than the output has: the size is the line below it.
        assert_eq!(scaled_size(1920, 1080, 1.0), (1920, 1072));
        assert_eq!(render_size(1920, 1080, 1.0), (1920, 1072));
        // Half of a 1080-line output is nearest to 544, which the output holds.
        assert_eq!(render_size(1920, 1080, 0.5), (960, 544));
        // A 16-line output holds one line of the grid.
        assert_eq!(scaled_size(1920, 16, 1.0), (1920, 16));
    }
}
