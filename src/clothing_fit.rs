//! Step 2a: Vanilla Clothing Support for Replacement Bodies (`#![no_std]` + `alloc`).
//!
//! Lets replacement bodies (`VaM` / `.glb` body packs) wear native GTA VI vanilla clothing
//! (tops, shirts, jackets, dresses, pants, shorts, skirts, shoes, underwear, accessories) cleanly:
//!
//! 1. **Component Separation (RAGE9-native)**:
//!    - Body hosts are selected strictly from `has_skin == true` (`ped_standard_skin`) components
//!      so vanilla garments (`has_skin == false`) are NEVER hijacked or overwritten.
//!    - Every visible non-head clothing component (`has_skin == false`, `Role != HeadOrHair`) is
//!      preserved in `keep` (untouched in `RD_HIDDEN_MASK`, `COMP_FLAGS`, and `RD_META_ARRAY`),
//!      keeping full native cloth simulation, shadows, and textures intact.
//!    - Unused `has_skin == true` vanilla body components remain hidden so vanilla skin never
//!      pokes out.
//! 2. **RAGE9 Native Under-Clothing UV Body-Cull Bitmask**:
//!    - In `Vanilla Skin (Hybrid)` mode, body hosts already retain their own native `CPedRenderData`
//!      material cbuffer (`0xF6C3FF80` 16×16 UV body-cull bitmask), so RAGE9's pixel shader
//!      automatically culls covered skin pixels under vanilla garments.
//! 3. **3D Clothing-Aware Body Tuck (`ClothingSurfaceGrid`)**:
//!    - Samples live 3D vertex positions + normals of every kept visible clothing component in
//!      bind space and computes smooth inward tuck displacements (`5 mm` clearance inside the
//!      garment shell, with 3-pass edge-weighted Laplacian feathering at necklines, armholes,
//!      waistbands, and hems) so fuller VaM busts/hips/glutes NEVER poke through tight vanilla
//!      tops, pants, dresses, or shoes — while keeping exposed skin 100% original VaM silhouette
//!      and 100% undistorted UVs!
//!    - When nude (0 visible clothing components), `tuck_body_under_clothing` is a complete no-op
//!      (100% bit-for-bit identical to `beta.58` / `beta.62`).

use alloc::collections::BTreeMap;
use alloc::vec;
use alloc::vec::Vec;
use core::sync::atomic::{AtomicBool, Ordering};

/// Global toggle: when `true` (default), vanilla GTA VI clothing components (`!has_skin`) are
/// kept visible on top of replacement bodies and covered VaM vertices are smoothly tucked inside.
/// When `false`, behaves like classic nude/strip-all-clothing mode.
pub static WEAR_VANILLA_CLOTHING: AtomicBool = AtomicBool::new(true);

#[inline]
pub fn wear_vanilla_clothing() -> bool {
    WEAR_VANILLA_CLOTHING.load(Ordering::Relaxed)
}

#[inline]
pub fn set_wear_vanilla_clothing(enabled: bool) {
    WEAR_VANILLA_CLOTHING.store(enabled, Ordering::Relaxed);
}

#[inline]
pub fn toggle_wear_vanilla_clothing() -> bool {
    let next = !wear_vanilla_clothing();
    set_wear_vanilla_clothing(next);
    next
}

/// One sampled 3D vertex from a live visible vanilla GTA VI clothing component (bind space).
#[derive(Clone, Copy, Debug)]
pub struct ClothingSample {
    pub pos: [f32; 3],
    pub nrm: [f32; 3],
}

/// Fast 3D uniform spatial hash grid (`4 cm` cells) over all kept visible vanilla clothing vertices.
pub struct ClothingSurfaceGrid {
    samples: Vec<ClothingSample>,
    cells: BTreeMap<[i32; 3], Vec<u32>>,
}

const CLOTH_GRID_CELL: f32 = 0.04;
/// Minimum normal alignment (`dot(body_nrm, cloth_nrm)`) so opposite-side garments or adjacent
/// limbs/sleeves never pull unrelated skin inward.
const MIN_NORMAL_DOT: f32 = 0.25;
/// Maximum tangent-plane (lateral) distance from a clothing vertex (`2.8 cm`) so loose cuffs or
/// skirt hems do not grab nearby uncovered skin.
const MAX_LATERAL_DIST: f32 = 0.028;
/// Maximum outward protrusion distance (`6.5 cm`) searched along `cloth_nrm`.
const MAX_PROTRUSION: f32 = 0.065;
/// Target inward clearance (`5.0 mm`) inside the garment shell to prevent Z-fighting & anim poke-through.
const TARGET_CLEARANCE: f32 = 0.005;
/// Maximum inward tuck displacement (`6.5 cm`) to prevent inside-out collapse on extreme mismatches.
const MAX_TUCK_PUSH: f32 = 0.065;

impl ClothingSurfaceGrid {
    pub fn build(samples: Vec<ClothingSample>) -> Self {
        let mut cells: BTreeMap<[i32; 3], Vec<u32>> = BTreeMap::new();
        for (i, s) in samples.iter().enumerate() {
            if !s.pos[0].is_finite() || !s.pos[1].is_finite() || !s.pos[2].is_finite() {
                continue;
            }
            cells.entry(Self::cell_of(s.pos)).or_default().push(i as u32);
        }
        Self { samples, cells }
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.samples.is_empty()
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.samples.len()
    }

    #[inline]
    fn cell_of(p: [f32; 3]) -> [i32; 3] {
        let q = |v: f32| {
            let f = v / CLOTH_GRID_CELL;
            let i = f as i32;
            if f < i as f32 { i - 1 } else { i }
        };
        [q(p[0]), q(p[1]), q(p[2])]
    }

    /// Queries the clothing shell for body vertex `p` with unit outward normal `n`.
    /// Returns `Some((penetration_m, cloth_outward_nrm))` if a clothing surface covers `p`
    /// (`penetration_m > 0` means `p` pokes OUTSIDE the garment; `penetration_m < 0` means inside).
    pub fn query_cover(&self, p: [f32; 3], n: [f32; 3]) -> Option<(f32, [f32; 3])> {
        if self.samples.is_empty() {
            return None;
        }
        let nl2 = n[0] * n[0] + n[1] * n[1] + n[2] * n[2];
        if nl2 < 1e-4 {
            return None;
        }
        let c = Self::cell_of(p);
        let max_lat2 = MAX_LATERAL_DIST * MAX_LATERAL_DIST;
        let mut best_score = f32::MAX;
        let mut best: Option<(f32, [f32; 3])> = None;

        // 3×3×3 neighborhood (±4 cm = ±1 cell covers up to 8 cm!)
        for gx in (c[0] - 1)..=(c[0] + 1) {
            for gy in (c[1] - 1)..=(c[1] + 1) {
                for gz in (c[2] - 1)..=(c[2] + 1) {
                    let Some(list) = self.cells.get(&[gx, gy, gz]) else {
                        continue;
                    };
                    for &idx in list {
                        let s = self.samples[idx as usize];
                        let sn2 = s.nrm[0] * s.nrm[0] + s.nrm[1] * s.nrm[1] + s.nrm[2] * s.nrm[2];
                        if sn2 < 1e-4 {
                            continue;
                        }
                        let dot = n[0] * s.nrm[0] + n[1] * s.nrm[1] + n[2] * s.nrm[2];
                        if dot < MIN_NORMAL_DOT {
                            continue;
                        }
                        let dx = p[0] - s.pos[0];
                        let dy = p[1] - s.pos[1];
                        let dz = p[2] - s.pos[2];
                        let pen = dx * s.nrm[0] + dy * s.nrm[1] + dz * s.nrm[2];
                        // Ignore garments far behind or far in front of `p`.
                        if pen > MAX_PROTRUSION || pen < -0.025 {
                            continue;
                        }
                        // Lateral distance squared on the garment's tangent plane.
                        let d2 = dx * dx + dy * dy + dz * dz;
                        let lat2 = (d2 - pen * pen).max(0.0);
                        if lat2 > max_lat2 {
                            continue;
                        }
                        // Prefer the closest lateral match (slight preference for smaller |pen|).
                        let score = lat2 + pen * pen * 0.15;
                        if score < best_score {
                            best_score = score;
                            best = Some((pen, s.nrm));
                        }
                    }
                }
            }
        }
        best
    }
}

/// Statistics returned by [`compute_clothing_tuck_offsets`].
#[derive(Clone, Copy, Debug, Default)]
pub struct ClothingTuckStats {
    pub directly_tucked: usize,
    pub feathered_verts: usize,
    pub max_push_mm: f32,
}

/// Computes per-vertex bind-space inward tuck offsets (`Vec<[f32; 3]>`, 1:1 with `pos_bind`)
/// so fuller replacement-body vertices never clip through kept vanilla GTA VI clothing.
///
/// - Leaves `pos_bind` untouched so `VanillaSurfaceGrid` UV projection stays 100% undistorted!
/// - Applies 3 passes of edge-weighted Laplacian feathering at garment boundaries (necklines,
///   armholes, waistbands, shorts/skirt hems) while clamping directly covered vertices so they
///   never pop back outside the garment.
/// - Returns empty `Vec` when `grid.is_empty()` (zero cost when nude!).
pub fn compute_clothing_tuck_offsets(
    pos_bind: &[[f32; 3]],
    norm_bind: &[[f32; 3]],
    indices: &[u32],
    grid: &ClothingSurfaceGrid,
) -> (Vec<[f32; 3]>, ClothingTuckStats) {
    let vn = pos_bind.len();
    if vn == 0 || grid.is_empty() {
        return (Vec::new(), ClothingTuckStats::default());
    }

    let mut raw_push = vec![[0.0f32; 3]; vn];
    let mut raw_mag = vec![0.0f32; vn];
    let mut directly_tucked = 0usize;
    let mut max_push = 0.0f32;

    for i in 0..vn {
        let p = pos_bind[i];
        let n = norm_bind.get(i).copied().unwrap_or([0.0; 3]);
        if let Some((pen, cn)) = grid.query_cover(p, n) {
            if pen > -TARGET_CLEARANCE {
                let push = (pen + TARGET_CLEARANCE).min(MAX_TUCK_PUSH);
                if push > 1e-4 {
                    raw_push[i] = [-cn[0] * push, -cn[1] * push, -cn[2] * push];
                    raw_mag[i] = push;
                    directly_tucked += 1;
                    if push > max_push {
                        max_push = push;
                    }
                }
            }
        }
    }

    if directly_tucked == 0 {
        return (Vec::new(), ClothingTuckStats::default());
    }

    // Build 1-ring vertex adjacency for smooth 3-pass boundary feathering at necklines/hems.
    let mut adj: Vec<Vec<u32>> = vec![Vec::new(); vn];
    for tri in indices.chunks_exact(3) {
        let (a, b, c) = (tri[0] as usize, tri[1] as usize, tri[2] as usize);
        if a >= vn || b >= vn || c >= vn {
            continue;
        }
        let mut add = |u: usize, v: u32| {
            let list = &mut adj[u];
            if list.len() < 16 && !list.contains(&v) {
                list.push(v);
            }
        };
        add(a, b as u32);
        add(a, c as u32);
        add(b, a as u32);
        add(b, c as u32);
        add(c, a as u32);
        add(c, b as u32);
    }

    // 3 passes of boundary-preserving Laplacian smoothing:
    // - Covered vertices (`raw_mag[i] > 0`) keep at least their full required inward push so
    //   smoothing NEVER lets a breast/hip vertex pop back through the garment!
    // - Uncovered vertices within 3 edge rings of a garment edge blend smoothly (0 -> push) for
    //   a natural contour at necklines, armholes, waistbands, and shorts/dress hems.
    let mut cur = raw_push.clone();
    let mut next = cur.clone();
    for _ in 0..3 {
        for i in 0..vn {
            let nbrs = &adj[i];
            if nbrs.is_empty() {
                next[i] = cur[i];
                continue;
            }
            let mut sx = 0.0f32;
            let mut sy = 0.0f32;
            let mut sz = 0.0f32;
            let mut any_nz = raw_mag[i] > 0.0;
            for &nb in nbrs {
                let v = cur[nb as usize];
                if v[0] != 0.0 || v[1] != 0.0 || v[2] != 0.0 {
                    any_nz = true;
                }
                sx += v[0];
                sy += v[1];
                sz += v[2];
            }
            if !any_nz {
                next[i] = [0.0; 3];
                continue;
            }
            let inv = 1.0 / nbrs.len() as f32;
            let avg = [sx * inv, sy * inv, sz * inv];
            if raw_mag[i] > 0.0 {
                // Blend 50% with neighbors, then enforce minimum inward magnitude along raw_push[i].
                let blended = [
                    0.5 * cur[i][0] + 0.5 * avg[0],
                    0.5 * cur[i][1] + 0.5 * avg[1],
                    0.5 * cur[i][2] + 0.5 * avg[2],
                ];
                let dir = [
                    raw_push[i][0] / raw_mag[i],
                    raw_push[i][1] / raw_mag[i],
                    raw_push[i][2] / raw_mag[i],
                ];
                let proj = blended[0] * dir[0] + blended[1] * dir[1] + blended[2] * dir[2];
                if proj < raw_mag[i] {
                    let deficit = raw_mag[i] - proj;
                    next[i] = [
                        blended[0] + dir[0] * deficit,
                        blended[1] + dir[1] * deficit,
                        blended[2] + dir[2] * deficit,
                    ];
                } else {
                    next[i] = blended;
                }
            } else {
                // Uncovered rim vertex: gentle 45% pull toward covered neighbors.
                next[i] = [
                    0.55 * cur[i][0] + 0.45 * avg[0],
                    0.55 * cur[i][1] + 0.45 * avg[1],
                    0.55 * cur[i][2] + 0.45 * avg[2],
                ];
            }
        }
        core::mem::swap(&mut cur, &mut next);
    }

    let feathered_verts = cur
        .iter()
        .enumerate()
        .filter(|&(i, v)| raw_mag[i] == 0.0 && (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]) > 1e-8)
        .count();

    (
        cur,
        ClothingTuckStats {
            directly_tucked,
            feathered_verts,
            max_push_mm: max_push * 1000.0,
        },
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn empty_clothing_grid_is_zero_cost_noop() {
        let grid = ClothingSurfaceGrid::build(Vec::new());
        let pos = [[0.0, -0.1, 0.2], [0.05, -0.1, 0.2], [0.0, -0.1, 0.25]];
        let nrm = [[0.0, -1.0, 0.0]; 3];
        let (offs, stats) = compute_clothing_tuck_offsets(&pos, &nrm, &[0, 1, 2], &grid);
        assert!(offs.is_empty());
        assert_eq!(stats.directly_tucked, 0);
        assert_eq!(stats.feathered_verts, 0);
    }

    #[test]
    fn protruding_breast_vertex_tucks_5mm_inside_shirt_and_feathers_neckline() {
        // Vanilla shirt front surface at y = -0.12 (outward normal -Y) covering z = [0.10..0.22].
        let mut cloth = Vec::new();
        for iz in 0..=6 {
            for ix in -2..=2 {
                cloth.push(ClothingSample {
                    pos: [ix as f32 * 0.015, -0.12, 0.10 + iz as f32 * 0.02],
                    nrm: [0.0, -1.0, 0.0],
                });
            }
        }
        let grid = ClothingSurfaceGrid::build(cloth);

        // VaM body strip:
        // v0, v1, v2: protruding breast at y = -0.135 (15 mm OUTSIDE shirt at y=-0.12!)
        // v3: exposed upper chest neckline at z = 0.27 (5 cm above shirt hem — uncovered, adjacent to v2)
        // v4: back vertex at y = +0.12 (normal +Y — opposite side, must NEVER be touched!)
        let pos = [
            [0.0, -0.135, 0.14],
            [0.015, -0.135, 0.14],
            [0.0, -0.135, 0.21],
            [0.0, -0.110, 0.27],
            [0.0, 0.120, 0.14],
        ];
        let nrm = [
            [0.0, -1.0, 0.0],
            [0.0, -1.0, 0.0],
            [0.0, -1.0, 0.0],
            [0.0, -1.0, 0.0],
            [0.0, 1.0, 0.0],
        ];
        let idx = [0, 1, 2, 1, 3, 2];
        let (offs, stats) = compute_clothing_tuck_offsets(&pos, &nrm, &idx, &grid);
        assert_eq!(offs.len(), 5);
        assert_eq!(stats.directly_tucked, 3);
        assert_eq!(stats.feathered_verts, 1, "neckline vert v3 should feather smoothly");
        // v0..v2 must be pushed in +Y by >= 20 mm (15 mm protrusion + 5 mm clearance) so y >= -0.115!
        for i in 0..3 {
            let tucked_y = pos[i][1] + offs[i][1];
            assert!(
                tucked_y >= -0.1155,
                "v{i} must sit >= 5mm inside shirt (y >= -0.115), got y={tucked_y}"
            );
        }
        // v3 (neckline) should be gently feathered inward (> 0 mm, < full 20 mm):
        assert!(offs[3][1] > 0.001 && offs[3][1] < 0.018, "neckline feather={:?}", offs[3]);
        // v4 (back) must be completely untouched:
        assert_eq!(offs[4], [0.0, 0.0, 0.0]);
    }
}
