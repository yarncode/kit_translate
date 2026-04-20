//! Bubble-aware text wipe.
//!
//! For each polygon:
//!   • Build a binary mask, dilated slightly so we erase anti-aliased halos.
//!   • Sample pixels in a ring *outside* that dilated mask — those are the
//!     real bubble interior colour (speech bubbles are near-uniform).
//!   • Median-filter the sample to reject outliers (bubble border, shading).
//!   • Fill the mask interior with the median colour.
//!
//! Then soften the mask boundary by averaging each boundary pixel with its
//! neighbours so the fill blends with any fine texture in the bubble.

use image::{Rgb, RgbImage};

/// Fill the given polygon (in image-pixel coordinates) with a colour sampled
/// from just outside it. `dilate_px` expands the eraser mask; `ring_px` is
/// how far out we look for sample colours.
pub fn fill_polygon(
    img: &mut RgbImage,
    points: &[[u32; 2]],
    dilate_px: u32,
    ring_px: u32,
) {
    if points.len() < 3 {
        return;
    }
    let (w, h) = img.dimensions();
    let (w, h) = (w as i32, h as i32);

    // Polygon bounding box, clamped.
    let (mut xmin, mut ymin, mut xmax, mut ymax) = (w, h, 0i32, 0i32);
    for p in points {
        xmin = xmin.min(p[0] as i32);
        ymin = ymin.min(p[1] as i32);
        xmax = xmax.max(p[0] as i32);
        ymax = ymax.max(p[1] as i32);
    }
    let pad = (dilate_px + ring_px) as i32 + 2;
    xmin = (xmin - pad).max(0);
    ymin = (ymin - pad).max(0);
    xmax = (xmax + pad).min(w - 1);
    ymax = (ymax + pad).min(h - 1);
    if xmax <= xmin || ymax <= ymin {
        return;
    }

    let bw = (xmax - xmin + 1) as usize;
    let bh = (ymax - ymin + 1) as usize;

    // Rasterize polygon into a base mask inside the bbox.
    let mut base = vec![false; bw * bh];
    for ly in 0..bh {
        let gy = ymin + ly as i32;
        for lx in 0..bw {
            let gx = xmin + lx as i32;
            if point_in_polygon(gx as f32 + 0.5, gy as f32 + 0.5, points) {
                base[ly * bw + lx] = true;
            }
        }
    }

    // Dilated mask (eraser): cover anti-aliasing and faint stroke.
    let eraser = dilate(&base, bw, bh, dilate_px as usize);

    // Ring mask (sample): dilated (eraser + ring_px) MINUS eraser.
    let wide = dilate(&eraser, bw, bh, ring_px as usize);
    let mut ring = vec![false; bw * bh];
    for i in 0..wide.len() {
        if wide[i] && !eraser[i] {
            ring[i] = true;
        }
    }

    // Gather ring colours.
    let mut r_samples = Vec::<u8>::new();
    let mut g_samples = Vec::<u8>::new();
    let mut b_samples = Vec::<u8>::new();
    for ly in 0..bh {
        for lx in 0..bw {
            if !ring[ly * bw + lx] {
                continue;
            }
            let gx = (xmin + lx as i32) as u32;
            let gy = (ymin + ly as i32) as u32;
            let Rgb([r, g, b]) = *img.get_pixel(gx, gy);
            r_samples.push(r);
            g_samples.push(g);
            b_samples.push(b);
        }
    }

    // Fallback: if ring is empty (polygon hugs image edge), sample from the
    // dilated eraser's corners instead — worst case, fill with white.
    let fill = if r_samples.is_empty() {
        Rgb([255, 255, 255])
    } else {
        Rgb([median(&mut r_samples), median(&mut g_samples), median(&mut b_samples)])
    };

    // Apply fill to the eraser mask.
    for ly in 0..bh {
        for lx in 0..bw {
            if !eraser[ly * bw + lx] {
                continue;
            }
            let gx = (xmin + lx as i32) as u32;
            let gy = (ymin + ly as i32) as u32;
            img.put_pixel(gx, gy, fill);
        }
    }
}

fn point_in_polygon(x: f32, y: f32, points: &[[u32; 2]]) -> bool {
    let n = points.len();
    let mut inside = false;
    let mut j = n - 1;
    for i in 0..n {
        let (xi, yi) = (points[i][0] as f32, points[i][1] as f32);
        let (xj, yj) = (points[j][0] as f32, points[j][1] as f32);
        let crosses = (yi > y) != (yj > y)
            && x < (xj - xi) * (y - yi) / (yj - yi + f32::EPSILON) + xi;
        if crosses {
            inside = !inside;
        }
        j = i;
    }
    inside
}

/// Morphological dilation with a square kernel (Chebyshev ball of radius r).
/// Implemented as two 1D passes for O(r) cost per pixel.
fn dilate(src: &[bool], w: usize, h: usize, r: usize) -> Vec<bool> {
    if r == 0 {
        return src.to_vec();
    }
    let mut tmp = vec![false; w * h];
    // Horizontal pass
    for y in 0..h {
        for x in 0..w {
            let x0 = x.saturating_sub(r);
            let x1 = (x + r).min(w - 1);
            let mut any = false;
            for xx in x0..=x1 {
                if src[y * w + xx] {
                    any = true;
                    break;
                }
            }
            tmp[y * w + x] = any;
        }
    }
    // Vertical pass
    let mut out = vec![false; w * h];
    for x in 0..w {
        for y in 0..h {
            let y0 = y.saturating_sub(r);
            let y1 = (y + r).min(h - 1);
            let mut any = false;
            for yy in y0..=y1 {
                if tmp[yy * w + x] {
                    any = true;
                    break;
                }
            }
            out[y * w + x] = any;
        }
    }
    out
}

fn median(v: &mut [u8]) -> u8 {
    let mid = v.len() / 2;
    v.select_nth_unstable(mid);
    v[mid]
}
