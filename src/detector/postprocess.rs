//! Convert a DB-style probability map into bounding boxes + polygon contours,
//! mapped back to original-image coordinates.
//!
//! Strategy (no OpenCV dependency):
//!   1. Threshold the probability map.
//!   2. Connected-components labeling (8-connectivity).
//!   3. For each component above a min-area threshold, walk the boundary to
//!      get a contour, then simplify it (Douglas–Peucker).
//!   4. Compute axis-aligned bbox from the contour.
//!   5. Scale every coordinate from network space back to original image.

use ndarray::ArrayView2;
use serde::Serialize;

use crate::recognizer::RecognizedText;

const PROB_THRESHOLD: f32 = 0.30;
const MIN_AREA_PX: usize = 24;
const SIMPLIFY_EPSILON: f32 = 1.5;
/// Dilate boxes outward a touch — DB tends to under-estimate text region.
const UNCLIP_RATIO: f32 = 1.6;

#[derive(Debug, Clone, Serialize, serde::Deserialize)]
pub struct BBox {
    pub x: u32,
    pub y: u32,
    pub w: u32,
    pub h: u32,
}

#[derive(Debug, Clone, Serialize, serde::Deserialize)]
pub struct Polygon {
    /// `[[x, y], ...]` in original-image pixel coordinates.
    pub points: Vec<[u32; 2]>,
}

#[derive(Debug, Clone, Serialize, serde::Deserialize)]
pub struct Detection {
    pub bbox: BBox,
    pub polygon: Polygon,
    pub score: f32,
    /// Filled in by step-2 recognition when a recognizer is loaded; absent
    /// when the server is running detection-only.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub text: Option<RecognizedText>,
    /// Filled in by step-3 translation. Kept separate from `text` so the UI
    /// can show original + translation side-by-side.
    #[serde(skip_serializing_if = "Option::is_none", default)]
    pub translation: Option<String>,
}

pub fn probmap_to_detections(
    map: ArrayView2<f32>,
    scale_w: f32,
    scale_h: f32,
    orig_w: u32,
    orig_h: u32,
) -> Vec<Detection> {
    let (h, w) = (map.shape()[0], map.shape()[1]);

    // Step 1+2: threshold and label connected components.
    let mut labels = vec![0u32; w * h];
    let mut next_label: u32 = 0;
    let mut stack: Vec<(usize, usize)> = Vec::new();

    for y in 0..h {
        for x in 0..w {
            let idx = y * w + x;
            if labels[idx] != 0 || map[[y, x]] < PROB_THRESHOLD {
                continue;
            }
            next_label += 1;
            labels[idx] = next_label;
            stack.push((x, y));
            while let Some((cx, cy)) = stack.pop() {
                for dy in -1i32..=1 {
                    for dx in -1i32..=1 {
                        if dx == 0 && dy == 0 {
                            continue;
                        }
                        let nx = cx as i32 + dx;
                        let ny = cy as i32 + dy;
                        if nx < 0 || ny < 0 || nx >= w as i32 || ny >= h as i32 {
                            continue;
                        }
                        let (nx, ny) = (nx as usize, ny as usize);
                        let nidx = ny * w + nx;
                        if labels[nidx] == 0 && map[[ny, nx]] >= PROB_THRESHOLD {
                            labels[nidx] = next_label;
                            stack.push((nx, ny));
                        }
                    }
                }
            }
        }
    }

    if next_label == 0 {
        return Vec::new();
    }

    // Step 3: bucket pixels per component, compute score, find a starting
    // boundary point, then trace + simplify the boundary.
    let mut components: Vec<ComponentAccum> =
        (0..next_label).map(|_| ComponentAccum::default()).collect();
    for y in 0..h {
        for x in 0..w {
            let lab = labels[y * w + x];
            if lab == 0 {
                continue;
            }
            let acc = &mut components[(lab - 1) as usize];
            acc.area += 1;
            acc.score_sum += map[[y, x]];
            if acc.area == 1 {
                acc.seed = (x, y);
            }
            acc.min_x = acc.min_x.min(x);
            acc.max_x = acc.max_x.max(x);
            acc.min_y = acc.min_y.min(y);
            acc.max_y = acc.max_y.max(y);
        }
    }

    let mut detections = Vec::new();
    for (i, acc) in components.iter().enumerate() {
        if acc.area < MIN_AREA_PX {
            continue;
        }
        let label = (i + 1) as u32;
        let contour = trace_boundary(&labels, w, h, label, acc.seed);
        if contour.len() < 4 {
            continue;
        }
        let simplified = douglas_peucker(&contour, SIMPLIFY_EPSILON);
        let unclipped = unclip_polygon(&simplified, UNCLIP_RATIO);

        let mut points: Vec<[u32; 2]> = Vec::with_capacity(unclipped.len());
        let (mut min_x, mut min_y) = (f32::MAX, f32::MAX);
        let (mut max_x, mut max_y) = (0f32, 0f32);
        for &(px, py) in &unclipped {
            let ox = (px * scale_w).round().clamp(0.0, (orig_w - 1) as f32);
            let oy = (py * scale_h).round().clamp(0.0, (orig_h - 1) as f32);
            min_x = min_x.min(ox);
            min_y = min_y.min(oy);
            max_x = max_x.max(ox);
            max_y = max_y.max(oy);
            points.push([ox as u32, oy as u32]);
        }

        let bbox = BBox {
            x: min_x as u32,
            y: min_y as u32,
            w: (max_x - min_x).max(1.0) as u32,
            h: (max_y - min_y).max(1.0) as u32,
        };

        let score = acc.score_sum / acc.area as f32;
        detections.push(Detection {
            bbox,
            polygon: Polygon { points },
            score,
            text: None,
            translation: None,
        });
    }

    detections.sort_by(|a, b| (a.bbox.y, a.bbox.x).cmp(&(b.bbox.y, b.bbox.x)));
    detections
}

struct ComponentAccum {
    area: usize,
    score_sum: f32,
    seed: (usize, usize),
    min_x: usize,
    max_x: usize,
    min_y: usize,
    max_y: usize,
}

impl Default for ComponentAccum {
    fn default() -> Self {
        Self {
            area: 0,
            score_sum: 0.0,
            seed: (0, 0),
            min_x: usize::MAX,
            max_x: 0,
            min_y: usize::MAX,
            max_y: 0,
        }
    }
}

/// Moore-neighbor boundary tracing. Walks the outline of the component clockwise.
fn trace_boundary(
    labels: &[u32],
    w: usize,
    h: usize,
    label: u32,
    seed: (usize, usize),
) -> Vec<(f32, f32)> {
    // Find leftmost-then-topmost pixel of this label as the canonical start.
    let mut start = seed;
    'outer: for y in 0..h {
        for x in 0..w {
            if labels[y * w + x] == label {
                start = (x, y);
                break 'outer;
            }
        }
    }

    let at = |x: i32, y: i32| -> bool {
        if x < 0 || y < 0 || x >= w as i32 || y >= h as i32 {
            return false;
        }
        labels[y as usize * w + x as usize] == label
    };

    // 8-neighborhood, clockwise from "left" of current direction.
    let neighbors = [
        (-1, 0),  // W
        (-1, -1), // NW
        (0, -1),  // N
        (1, -1),  // NE
        (1, 0),   // E
        (1, 1),   // SE
        (0, 1),   // S
        (-1, 1),  // SW
    ];

    let mut contour: Vec<(f32, f32)> = vec![(start.0 as f32, start.1 as f32)];
    let (sx, sy) = (start.0 as i32, start.1 as i32);
    let mut cur = (sx, sy);
    let mut prev_dir = 6usize; // came from "south" — start search at west.
    let max_iter = (labels.len() * 2).max(64);

    for _ in 0..max_iter {
        let start_dir = (prev_dir + 6) % 8; // back up two, search clockwise
        let mut found: Option<(i32, i32, usize)> = None;
        for k in 0..8 {
            let dir = (start_dir + k) % 8;
            let (dx, dy) = neighbors[dir];
            let nx = cur.0 + dx;
            let ny = cur.1 + dy;
            if at(nx, ny) {
                found = Some((nx, ny, dir));
                break;
            }
        }
        match found {
            Some((nx, ny, dir)) => {
                if (nx, ny) == (sx, sy) && contour.len() > 2 {
                    break;
                }
                contour.push((nx as f32, ny as f32));
                cur = (nx, ny);
                prev_dir = dir;
            }
            None => break, // isolated pixel
        }
    }

    contour
}

/// Iterative Douglas–Peucker polyline simplification.
fn douglas_peucker(points: &[(f32, f32)], epsilon: f32) -> Vec<(f32, f32)> {
    if points.len() < 3 {
        return points.to_vec();
    }
    let n = points.len();
    let mut keep = vec![false; n];
    keep[0] = true;
    keep[n - 1] = true;

    let mut stack = vec![(0usize, n - 1)];
    while let Some((start, end)) = stack.pop() {
        let (mut max_d, mut max_i) = (0.0f32, start);
        for i in (start + 1)..end {
            let d = perp_distance(points[i], points[start], points[end]);
            if d > max_d {
                max_d = d;
                max_i = i;
            }
        }
        if max_d > epsilon {
            keep[max_i] = true;
            stack.push((start, max_i));
            stack.push((max_i, end));
        }
    }

    points
        .iter()
        .enumerate()
        .filter_map(|(i, p)| if keep[i] { Some(*p) } else { None })
        .collect()
}

fn perp_distance(p: (f32, f32), a: (f32, f32), b: (f32, f32)) -> f32 {
    let (dx, dy) = (b.0 - a.0, b.1 - a.1);
    if dx.abs() < 1e-6 && dy.abs() < 1e-6 {
        let (ex, ey) = (p.0 - a.0, p.1 - a.1);
        return (ex * ex + ey * ey).sqrt();
    }
    let num = (dy * p.0 - dx * p.1 + b.0 * a.1 - b.1 * a.0).abs();
    let den = (dx * dx + dy * dy).sqrt();
    num / den
}

/// Expand polygon outward by an unclip ratio (DB paper).
/// Approximated by translating each vertex along the average normal of its
/// adjacent edges by `area * ratio / perimeter`.
fn unclip_polygon(points: &[(f32, f32)], ratio: f32) -> Vec<(f32, f32)> {
    let n = points.len();
    if n < 3 {
        return points.to_vec();
    }
    let area = polygon_area(points).abs();
    let perim = polygon_perimeter(points);
    if perim < 1e-3 {
        return points.to_vec();
    }
    let distance = area * ratio / perim;

    let mut out = Vec::with_capacity(n);
    for i in 0..n {
        let prev = points[(i + n - 1) % n];
        let cur = points[i];
        let next = points[(i + 1) % n];

        let n1 = edge_normal(prev, cur);
        let n2 = edge_normal(cur, next);
        let mut nx = n1.0 + n2.0;
        let mut ny = n1.1 + n2.1;
        let len = (nx * nx + ny * ny).sqrt();
        if len > 1e-6 {
            nx /= len;
            ny /= len;
        }
        out.push((cur.0 + nx * distance, cur.1 + ny * distance));
    }
    out
}

/// Outward normal of edge a→b assuming clockwise polygon (rotate edge -90°).
fn edge_normal(a: (f32, f32), b: (f32, f32)) -> (f32, f32) {
    let (dx, dy) = (b.0 - a.0, b.1 - a.1);
    let len = (dx * dx + dy * dy).sqrt().max(1e-6);
    (dy / len, -dx / len)
}

fn polygon_area(points: &[(f32, f32)]) -> f32 {
    let n = points.len();
    let mut sum = 0.0;
    for i in 0..n {
        let (x1, y1) = points[i];
        let (x2, y2) = points[(i + 1) % n];
        sum += x1 * y2 - x2 * y1;
    }
    sum * 0.5
}

fn polygon_perimeter(points: &[(f32, f32)]) -> f32 {
    let n = points.len();
    let mut sum = 0.0;
    for i in 0..n {
        let (x1, y1) = points[i];
        let (x2, y2) = points[(i + 1) % n];
        let (dx, dy) = (x2 - x1, y2 - y1);
        sum += (dx * dx + dy * dy).sqrt();
    }
    sum
}
