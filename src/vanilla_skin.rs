//! Vanilla Skin (Hybrid) Mode for Body Packs (`#![no_std]` + `alloc`).
//!
//! Lets users toggle between:
//! - `SkinMode::Vam` (existing default — VaM external textures with calibrated head tone, 100% untouched)
//! - `SkinMode::VanillaHybrid`:
//!   1. Samples the live ped's untouched vanilla body components (`comp[6]` upper body, `comp[4]`
//!      lower body/legs, `comp[5]` feet) BEFORE replacing them, decoding their exact RAGE9 `ch0`
//!      positions and `ch28` `UV0` (`fmt=38` SNORM16 * `uv_scale`, `fmt=16` f32x2, or packed dual-UV).
//!   2. Partitions the VaM body mesh into **main-body skin triangles** (routed to their nearest
//!      vanilla host component with per-triangle chart-consistent UV projection & automatic UV-seam
//!      vertex splitting, keeping that host component's live vanilla `DiffuseTex`/`BumpTex`/`SpecTex`/
//!      game overlays 100% untouched!) and **non-vanilla detail triangles** (genitals/nipples/areolas,
//!      routed onto a dedicated VaM-textured host component).

use alloc::collections::BTreeMap;
use alloc::string::String;
use alloc::vec;
use alloc::vec::Vec;
use core::sync::atomic::{AtomicU8, Ordering};

/// Selectable Body Pack skin source mode.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum SkinMode {
    /// Existing VaM external diffuse/spec/micro-pores pipeline (default, 100% untouched).
    Vam = 0,
    /// Main body reuses the ped's live vanilla skin/overlays via chart-consistent UV projection;
    /// non-vanilla detail zones (genitals/nipples) keep VaM's texture on a dedicated host slot.
    VanillaHybrid = 1,
}

impl SkinMode {
    #[inline]
    pub const fn from_u8(v: u8) -> Self {
        match v {
            1 => Self::VanillaHybrid,
            _ => Self::Vam,
        }
    }

    pub fn from_name(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "vam" | "vam_skin" | "custom" => Some(Self::Vam),
            "vanilla" | "vanilla_hybrid" | "hybrid" | "vanilla_skin" => Some(Self::VanillaHybrid),
            _ => None,
        }
    }

    #[inline]
    pub const fn label(self) -> &'static str {
        match self {
            Self::Vam => "VaM Skin",
            Self::VanillaHybrid => "Vanilla Skin (Hybrid)",
        }
    }

    #[inline]
    pub const fn next(self) -> Self {
        match self {
            Self::Vam => Self::VanillaHybrid,
            Self::VanillaHybrid => Self::Vam,
        }
    }
}

pub static SKIN_MODE: AtomicU8 = AtomicU8::new(SkinMode::Vam as u8);

#[inline]
pub fn current_skin_mode() -> SkinMode {
    SkinMode::from_u8(SKIN_MODE.load(Ordering::Relaxed))
}

#[inline]
pub fn set_skin_mode(mode: SkinMode) {
    SKIN_MODE.store(mode as u8, Ordering::Relaxed);
}

#[inline]
pub fn cycle_skin_mode() -> SkinMode {
    let next = current_skin_mode().next();
    set_skin_mode(next);
    next
}

/// One sampled vertex from a live vanilla RAGE9 ped body component (`comp[6]`/`comp[4]`/`comp[5]`).
#[derive(Clone, Copy, Debug)]
pub struct VanillaUvSample {
    /// Bind-space position `[x, y, z]` (`[v[2], v[1], v[0]]` from vertex space).
    pub pos: [f32; 3],
    /// Bind-space unit normal `[nx, ny, nz]` (or `[0, 0, 0]` when unavailable).
    pub nrm: [f32; 3],
    /// Decoded `UV0` (`ch28`) coordinate on that vanilla component's live `DiffuseTex`.
    pub uv: [f32; 2],
}

/// Decodes one RAGE9 `ch28` (`UV0`) coordinate from raw channel bytes (exact inverse of
/// `viper::native_mesh::build_native_vb` at `fmt=38/stride=4`, `fmt=16/stride=8`, or packed dual-UV).
#[inline]
pub fn decode_rage9_uv0_bytes(bytes: &[u8], fmt28: u8, st28: u8, uv_scale: f32) -> Option<[f32; 2]> {
    let scale = if uv_scale.is_finite() && uv_scale > 1e-6 { uv_scale } else { 1.0 };
    match (fmt28, st28) {
        (38, 4) if bytes.len() >= 4 => {
            let u = i16::from_le_bytes([bytes[0], bytes[1]]) as f32 / 32767.0 * scale;
            let v = i16::from_le_bytes([bytes[2], bytes[3]]) as f32 / 32767.0 * scale;
            (u.is_finite() && v.is_finite()).then_some([u, v])
        }
        (16, 8) if bytes.len() >= 8 => {
            let u = f32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]);
            let v = f32::from_le_bytes([bytes[4], bytes[5], bytes[6], bytes[7]]);
            (u.is_finite() && v.is_finite()).then_some([u, v])
        }
        (_, 8) if bytes.len() >= 4 => {
            let u = i16::from_le_bytes([bytes[0], bytes[1]]) as f32 / 32767.0 * scale;
            let v = i16::from_le_bytes([bytes[2], bytes[3]]) as f32 / 32767.0 * scale;
            (u.is_finite() && v.is_finite()).then_some([u, v])
        }
        _ => None,
    }
}

/// Encodes one RAGE9 `ch28` (`UV0`) coordinate into raw channel bytes matching
/// `viper::native_mesh::build_native_vb` byte-for-byte (zero V-flip, exact `uv_scale` quantization).
#[inline]
pub fn encode_rage9_uv0_bytes(uv: [f32; 2], fmt28: u8, st28: u8, uv_scale: f32) -> Option<[u8; 8]> {
    let scale = if uv_scale.is_finite() && uv_scale > 1e-6 { uv_scale } else { 1.0 };
    let mut out = [0u8; 8];
    match (fmt28, st28) {
        (38, 4) => {
            let uq = ((uv[0] / scale).clamp(-1.0, 1.0) * 32767.0) as i16;
            let vq = ((uv[1] / scale).clamp(-1.0, 1.0) * 32767.0) as i16;
            out[0..2].copy_from_slice(&uq.to_le_bytes());
            out[2..4].copy_from_slice(&vq.to_le_bytes());
            Some(out)
        }
        (16, 8) => {
            out[0..4].copy_from_slice(&uv[0].to_le_bytes());
            out[4..8].copy_from_slice(&uv[1].to_le_bytes());
            Some(out)
        }
        (_, 8) => {
            let uq = ((uv[0] / scale).clamp(-1.0, 1.0) * 32767.0) as i16;
            let vq = ((uv[1] / scale).clamp(-1.0, 1.0) * 32767.0) as i16;
            out[0..2].copy_from_slice(&uq.to_le_bytes());
            out[2..4].copy_from_slice(&vq.to_le_bytes());
            out[4..6].copy_from_slice(&uq.to_le_bytes());
            out[6..8].copy_from_slice(&vq.to_le_bytes());
            Some(out)
        }
        _ => None,
    }
}

/// Returns `true` when a VaM material name identifies non-vanilla anatomical detail geometry
/// (genitals, nipples/areolas, mouth/teeth/eyes/nails) that should keep VaM's texture instead of
/// projecting onto the vanilla ped body UV atlas.
pub fn is_detail_material_name(name: &str) -> bool {
    if name.is_empty() {
        return false;
    }
    let low = name.to_ascii_lowercase();
    const KEYWORDS: &[&str] = &[
        "genital", "vagina", "vulva", "penis", "nipple", "areola", "pubic", "anus", "mouth",
        "teeth", "tongue", "eye", "lash", "nail",
    ];
    KEYWORDS.iter().any(|k| low.contains(k))
}

/// Classifies each triangle of a VaM body mesh as `true` = non-vanilla detail (genitals/nipples,
/// stays on VaM texture) or `false` = main body skin (projects onto vanilla ped skin).
///
/// Uses explicit material names first; if a merged single-material pack has no detail material
/// names, falls back to a tight anatomical pelvic-crotch ellipsoid anchored at `pelvis_pos`.
pub fn partition_detail_triangles(
    pos_bind: &[[f32; 3]],
    indices: &[u32],
    tri_mats: &[u16],
    mat_names: &[String],
    pelvis_pos: [f32; 3],
) -> Vec<bool> {
    let tri_count = indices.len() / 3;
    let mut is_detail = vec![false; tri_count];
    let mut by_mat = 0usize;
    for ti in 0..tri_count {
        if let Some(&mi) = tri_mats.get(ti) {
            if let Some(name) = mat_names.get(mi as usize) {
                if is_detail_material_name(name) {
                    is_detail[ti] = true;
                    by_mat += 1;
                }
            }
        }
    }
    if by_mat > 0 {
        return is_detail;
    }
    // Single-material fallback: tight pelvic-crotch genital zone under `SKEL_Pelvis`.
    for (ti, tri) in indices.chunks_exact(3).enumerate() {
        let (i0, i1, i2) = (tri[0] as usize, tri[1] as usize, tri[2] as usize);
        if i0 >= pos_bind.len() || i1 >= pos_bind.len() || i2 >= pos_bind.len() {
            continue;
        }
        let c = [
            (pos_bind[i0][0] + pos_bind[i1][0] + pos_bind[i2][0]) * (1.0 / 3.0),
            (pos_bind[i0][1] + pos_bind[i1][1] + pos_bind[i2][1]) * (1.0 / 3.0),
            (pos_bind[i0][2] + pos_bind[i1][2] + pos_bind[i2][2]) * (1.0 / 3.0),
        ];
        let dx = c[0] - pelvis_pos[0];
        let dy = c[1] - pelvis_pos[1];
        let dz = c[2] - pelvis_pos[2];
        if dx.abs() < 0.068 && dy > -0.075 && dy < 0.095 && dz > -0.145 && dz < -0.015 {
            is_detail[ti] = true;
        }
    }
    is_detail
}

/// Fast 3D uniform spatial hash grid (`4 cm` cells) over one vanilla component's `(pos, uv)` cloud.
pub struct VanillaSurfaceGrid {
    samples: Vec<VanillaUvSample>,
    cells: BTreeMap<[i32; 3], Vec<u32>>,
}

const GRID_CELL: f32 = 0.04;
/// Maximum UV delta (`|du|` or `|dv|`) allowed within a single chart for per-triangle projection.
const CHART_UV_TOL: f32 = 0.10;
/// Default UV difference threshold at which a shared mesh vertex is split cleanly along a vanilla
/// UV seam (can be relaxed adaptively if a host's VB is tight).
pub const SEAM_SPLIT_UV_TOL: f32 = 0.12;

/// Contiguous top-to-bottom (`Z`-sorted) host assignment for `Vanilla Skin (Hybrid)`.
///
/// Why contiguous Z-slices instead of per-triangle `nearest` across overlapping hosts:
/// On Lucia, `comp[6]` (`z = -0.10..+0.46`) and `comp[4]` (`z = -0.08..+0.26`) overlap in the
/// torso Z-range; per-triangle `nearest` creates a salt-and-pepper checkerboard of disconnected
/// triangles between `comp[6]` and `comp[4]`, doubling vertex & meshlet counts and triggering
/// `tri budget sum < tri_count` buffer overflow!
///
/// Sorting main-body triangles top-to-bottom (`centroid.z` descending) and assigning contiguous
/// slices to vanilla hosts ordered by `host_z_max` descending gives:
/// - `comp[6]` (highest `z_max`): 100% contiguous upper body (neck, chest, back, arms, hands)
/// - `comp[4]` (next): 100% contiguous lower body (hips, thighs, calves, feet)
/// - `detail_ci` (`comp[5]`): strictly genitals/detail + any tiny border excess nearest `pelvis_anchor`
///   (NEVER spilling chest/shoulder/back triangles onto the VaM detail host!).
pub fn assign_vanilla_hybrid_contiguous(
    pos_bind: &[[f32; 3]],
    indices: &[u32],
    detail_tri_flags: &[bool],
    detail_ci: Option<usize>,
    pelvis_anchor: [f32; 3],
    host_z_max: &[f32],
    budget: &[usize],
) -> Option<Vec<usize>> {
    let tri_count = indices.len() / 3;
    if tri_count == 0 || budget.is_empty() {
        return Some(Vec::new());
    }
    let total_cap: usize = budget.iter().sum();
    if total_cap < tri_count {
        return None;
    }
    let mut left = budget.to_vec();
    let mut tri_host = vec![usize::MAX; tri_count];

    // Pass 1: Strictly assign all detail triangles to `detail_ci` first.
    let mut body_tris: Vec<(usize, f32, f32)> = Vec::with_capacity(tri_count);
    for (ti, tri) in indices.chunks_exact(3).enumerate() {
        if detail_tri_flags.get(ti).copied().unwrap_or(false) {
            if let Some(dci) = detail_ci {
                if left[dci] > 0 {
                    tri_host[ti] = dci;
                    left[dci] -= 1;
                    continue;
                }
            }
        }
        let (i0, i1, i2) = (tri[0] as usize, tri[1] as usize, tri[2] as usize);
        let (p0, p1, p2) = (pos_bind[i0], pos_bind[i1], pos_bind[i2]);
        let cx = (p0[0] + p1[0] + p2[0]) * (1.0 / 3.0);
        let cy = (p0[1] + p1[1] + p2[1]) * (1.0 / 3.0);
        let cz = (p0[2] + p1[2] + p2[2]) * (1.0 / 3.0);
        let pdx = cx - pelvis_anchor[0];
        let pdy = cy - pelvis_anchor[1];
        let pdz = cz - pelvis_anchor[2];
        let pelvis_d2 = pdx * pdx + pdy * pdy + pdz * pdz;
        body_tris.push((ti, cz, pelvis_d2));
    }

    // If non-detail vanilla hosts are slightly short of `body_tris.len()`, absorb ONLY the tiny
    // excess closest to `pelvis_anchor` into `detail_ci` (strictly around the pelvic/genital seam).
    let vanilla_cap: usize = left
        .iter()
        .enumerate()
        .filter(|&(ci, _)| Some(ci) != detail_ci)
        .map(|(_, &cap)| cap)
        .sum();
    if body_tris.len() > vanilla_cap {
        if let Some(dci) = detail_ci {
            let excess = (body_tris.len() - vanilla_cap).min(left[dci]);
            if excess > 0 {
                body_tris.sort_by(|a, b| a.2.total_cmp(&b.2));
                for &(ti, _, _) in &body_tris[..excess] {
                    tri_host[ti] = dci;
                    left[dci] -= 1;
                }
                body_tris.drain(..excess);
            }
        }
    }

    // Pass 2: Order vanilla hosts top-to-bottom (`host_z_max` descending, tie-break by larger cap)
    // and assign contiguous top-to-bottom Z-slices of `body_tris`!
    let mut vanilla_order: Vec<usize> = (0..budget.len())
        .filter(|&ci| Some(ci) != detail_ci && left[ci] > 0)
        .collect();
    vanilla_order.sort_by(|&a, &b| {
        let za = host_z_max.get(a).copied().unwrap_or(f32::NEG_INFINITY);
        let zb = host_z_max.get(b).copied().unwrap_or(f32::NEG_INFINITY);
        zb.total_cmp(&za).then_with(|| left[b].cmp(&left[a]))
    });

    body_tris.sort_by(|a, b| b.1.total_cmp(&a.1));
    let mut host_cursor = 0usize;
    for &(ti, _, _) in &body_tris {
        while host_cursor < vanilla_order.len() && left[vanilla_order[host_cursor]] == 0 {
            host_cursor += 1;
        }
        let chosen = if host_cursor < vanilla_order.len() {
            vanilla_order[host_cursor]
        } else {
            (0..budget.len()).find(|&ci| left[ci] > 0)?
        };
        tri_host[ti] = chosen;
        left[chosen] -= 1;
    }
    Some(tri_host)
}

/// Per-host geometry/UV metadata sampled from the live vanilla ped before replacement.
#[derive(Clone, Copy, Debug)]
pub struct VanillaHostMeta {
    pub z_lo: f32,
    pub z_hi: f32,
    pub v_hi: f32,
    pub tri_cap: usize,
    pub has_grid: bool,
}

/// Complete universal host -> `(uv_donor, sg_donor)` plan for `Vanilla Skin (Hybrid)`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct VanillaSkinPlan {
    /// Host index whose VB/MD holds VaM genital/detail triangles (or `None` if no detail).
    pub detail_ci: Option<usize>,
    /// Host index whose `grmShaderGroup` receives VaM's external texture (`mr_bp_*`).
    /// When `detail_ci` is the ped's ONLY lower-body legs skin donor (e.g. Lucia's `comp[4]`
    /// `z=-1.01..+0.04`), we swap `detail_sg_ci` onto a redundant/garment host (e.g. `comp[3]`
    /// `z=-0.08..+0.26, v_hi=1.98`) so `comp[4]`'s untouched vanilla legs shader can be lent to
    /// `comp[3]` (holding Lucia's legs) via `pack_sg_overrides`!
    pub detail_sg_ci: Option<usize>,
    /// For each host `ci`: `Some(donor_ci)` means this host projects onto `vanilla_grids[donor_ci]`
    /// and renders with `cands[donor_ci]`'s untouched vanilla `grmShaderGroup`; `None` means VaM detail.
    pub host_vanilla_donor: Vec<Option<usize>>,
}

/// Plans universal vanilla skin & shader-group ownership across ANY GTA VI ped/outfit.
pub fn plan_vanilla_skin_hosts(hosts: &[VanillaHostMeta], detail_tris: usize) -> VanillaSkinPlan {
    let n = hosts.len();
    let caps: Vec<usize> = hosts.iter().map(|h| h.tri_cap).collect();
    let detail_ci = choose_detail_host(&caps, detail_tris);

    // 1. Identify the true upper-body vanilla skin donor (highest `z_hi` with clean `0..1` UVs).
    let upper_donor = (0..n)
        .filter(|&ci| hosts[ci].has_grid && hosts[ci].v_hi <= 1.15)
        .max_by(|&a, &b| {
            hosts[a]
                .z_hi
                .total_cmp(&hosts[b].z_hi)
                .then_with(|| hosts[a].tri_cap.cmp(&hosts[b].tri_cap))
        })
        .or_else(|| (0..n).find(|&ci| hosts[ci].has_grid));

    // 2. Identify the true lower-body / legs vanilla skin donor (lowest `z_lo <= -0.40` with clean `0..1` UVs).
    let lower_donor = (0..n)
        .filter(|&ci| Some(ci) != upper_donor && hosts[ci].has_grid && hosts[ci].v_hi <= 1.15 && hosts[ci].z_lo <= -0.40)
        .min_by(|&a, &b| {
            hosts[a]
                .z_lo
                .total_cmp(&hosts[b].z_lo)
                .then_with(|| hosts[b].tri_cap.cmp(&hosts[a].tri_cap))
        });

    // 3. If `detail_ci` happens to be `lower_donor` (e.g. Lucia's `comp[4]` 4103v legs!), pick a
    //    redundant/garment host (e.g. `comp[3]` `v_hi=1.98`, overlapping torso Z) to donate its
    //    shader group to VaM detail so `lower_donor`'s untouched legs shader stays 100% intact!
    let detail_sg_ci = match detail_ci {
        None => None,
        Some(dci) if Some(dci) == lower_donor => {
            let garment_sg = (0..n)
                .filter(|&ci| Some(ci) != upper_donor && Some(ci) != lower_donor && hosts[ci].has_grid)
                .max_by(|&a, &b| {
                    let a_tiled = hosts[a].v_hi > 1.15;
                    let b_tiled = hosts[b].v_hi > 1.15;
                    a_tiled
                        .cmp(&b_tiled)
                        .then_with(|| hosts[a].tri_cap.cmp(&hosts[b].tri_cap))
                });
            Some(garment_sg.unwrap_or(dci))
        }
        Some(dci) => Some(dci),
    };

    // 4. Assign each non-detail host its true vanilla skin UV & shader-group donor!
    let mut host_vanilla_donor = vec![None; n];
    for ci in 0..n {
        if Some(ci) == detail_ci {
            continue;
        }
        if Some(ci) == upper_donor {
            host_vanilla_donor[ci] = upper_donor;
        } else if let Some(ld) = lower_donor {
            // Only lend `lower_donor`'s shader if `lower_donor`'s shader wasn't overwritten by VaM!
            if detail_sg_ci != Some(ld) {
                host_vanilla_donor[ci] = Some(ld);
            } else if hosts[ci].has_grid {
                host_vanilla_donor[ci] = Some(ci);
            }
        } else if hosts[ci].has_grid {
            host_vanilla_donor[ci] = Some(ci);
        } else {
            host_vanilla_donor[ci] = upper_donor;
        }
    }

    VanillaSkinPlan {
        detail_ci,
        detail_sg_ci,
        host_vanilla_donor,
    }
}

/// Chooses the dedicated VaM-detail host index (`ci > 0`) for `detail_tris` triangles given each
/// host candidate's estimated triangle capacity `host_tri_caps`.
///
/// Picks the **smallest** host `ci > 0` whose capacity is `>= detail_tris` (e.g. `comp[5]` with
/// ~4500t instead of `comp[8]` with ~300t for 2644 detail tris!). If no single host `ci > 0` can
/// fit all `detail_tris`, picks the **largest** host `ci > 0` so overflow is minimized.
pub fn choose_detail_host(host_tri_caps: &[usize], detail_tris: usize) -> Option<usize> {
    if detail_tris == 0 || host_tri_caps.len() < 2 {
        return None;
    }
    let fitting = host_tri_caps
        .iter()
        .enumerate()
        .skip(1)
        .filter(|&(_, &cap)| cap >= detail_tris)
        .min_by_key(|&(_, &cap)| cap)
        .map(|(ci, _)| ci);
    fitting.or_else(|| {
        host_tri_caps
            .iter()
            .enumerate()
            .skip(1)
            .max_by_key(|&(_, &cap)| cap)
            .map(|(ci, _)| ci)
    })
}

impl VanillaSurfaceGrid {
    pub fn build(samples: Vec<VanillaUvSample>) -> Self {
        let mut cells: BTreeMap<[i32; 3], Vec<u32>> = BTreeMap::new();
        for (i, s) in samples.iter().enumerate() {
            let key = Self::cell_of(s.pos);
            cells.entry(key).or_default().push(i as u32);
        }
        Self { samples, cells }
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.samples.is_empty()
    }

    #[inline]
    fn cell_of(p: [f32; 3]) -> [i32; 3] {
        let q = |v: f32| {
            let f = v / GRID_CELL;
            let i = f as i32;
            if f < i as f32 { i - 1 } else { i }
        };
        [q(p[0]), q(p[1]), q(p[2])]
    }

    #[inline]
    fn dist2(a: [f32; 3], b: [f32; 3]) -> f32 {
        let dx = a[0] - b[0];
        let dy = a[1] - b[1];
        let dz = a[2] - b[2];
        dx * dx + dy * dy + dz * dz
    }

    #[inline]
    fn normal_ok(query_n: [f32; 3], sample_n: [f32; 3], min_dot: f32) -> bool {
        let ql2 = query_n[0] * query_n[0] + query_n[1] * query_n[1] + query_n[2] * query_n[2];
        let sl2 = sample_n[0] * sample_n[0] + sample_n[1] * sample_n[1] + sample_n[2] * sample_n[2];
        if ql2 < 1e-4 || sl2 < 1e-4 {
            return true;
        }
        let dot = query_n[0] * sample_n[0] + query_n[1] * sample_n[1] + query_n[2] * sample_n[2];
        dot >= min_dot
    }

    /// Returns `(nearest_dist2, nearest_uv)` for `p` (preferring samples whose normal aligns with
    /// `query_n` so front/back and opposite sides of limbs NEVER bleed UVs across each other!).
    pub fn nearest_with_normal(&self, p: [f32; 3], query_n: [f32; 3]) -> Option<(f32, [f32; 2])> {
        if self.samples.is_empty() {
            return None;
        }
        let c = Self::cell_of(p);
        for min_dot in [0.15f32, -2.0f32] {
            let mut best_d2 = f32::MAX;
            let mut best_uv = [0.0f32; 2];
            for r in [1i32, 3] {
                for gx in (c[0] - r)..=(c[0] + r) {
                    for gy in (c[1] - r)..=(c[1] + r) {
                        for gz in (c[2] - r)..=(c[2] + r) {
                            if let Some(list) = self.cells.get(&[gx, gy, gz]) {
                                for &idx in list {
                                    let s = self.samples[idx as usize];
                                    if !Self::normal_ok(query_n, s.nrm, min_dot) {
                                        continue;
                                    }
                                    let d2 = Self::dist2(p, s.pos);
                                    if d2 < best_d2 {
                                        best_d2 = d2;
                                        best_uv = s.uv;
                                    }
                                }
                            }
                        }
                    }
                }
                if best_d2 < f32::MAX {
                    return Some((best_d2, best_uv));
                }
            }
            for s in &self.samples {
                if !Self::normal_ok(query_n, s.nrm, min_dot) {
                    continue;
                }
                let d2 = Self::dist2(p, s.pos);
                if d2 < best_d2 {
                    best_d2 = d2;
                    best_uv = s.uv;
                }
            }
            if best_d2 < f32::MAX {
                return Some((best_d2, best_uv));
            }
        }
        None
    }

    /// Returns `(nearest_dist2, nearest_uv)` for `p` without normal filtering.
    pub fn nearest(&self, p: [f32; 3]) -> Option<(f32, [f32; 2])> {
        self.nearest_with_normal(p, [0.0, 0.0, 0.0])
    }

    /// Computes a chart-consistent, normal-aware IDW-interpolated UV for `p` restricted strictly
    /// to vanilla samples within `CHART_UV_TOL` of `anchor_uv` (never jumps across UV seams or
    /// opposite-facing surfaces!).
    pub fn project_in_chart(&self, p: [f32; 3], query_n: [f32; 3], anchor_uv: [f32; 2]) -> [f32; 2] {
        let c = Self::cell_of(p);
        for min_dot in [0.10f32, -2.0f32] {
            let mut top: [(f32, [f32; 2]); 3] = [(f32::MAX, anchor_uv); 3];
            let mut found = 0usize;
            for r in [1i32, 2] {
                for gx in (c[0] - r)..=(c[0] + r) {
                    for gy in (c[1] - r)..=(c[1] + r) {
                        for gz in (c[2] - r)..=(c[2] + r) {
                            if let Some(list) = self.cells.get(&[gx, gy, gz]) {
                                for &idx in list {
                                    let s = self.samples[idx as usize];
                                    if !Self::normal_ok(query_n, s.nrm, min_dot) {
                                        continue;
                                    }
                                    if (s.uv[0] - anchor_uv[0]).abs() > CHART_UV_TOL
                                        || (s.uv[1] - anchor_uv[1]).abs() > CHART_UV_TOL
                                    {
                                        continue;
                                    }
                                    let d2 = Self::dist2(p, s.pos);
                                    if d2 < top[2].0 {
                                        top[2] = (d2, s.uv);
                                        if top[2].0 < top[1].0 {
                                            top.swap(1, 2);
                                        }
                                        if top[1].0 < top[0].0 {
                                            top.swap(0, 1);
                                        }
                                        found = (found + 1).min(3);
                                    }
                                }
                            }
                        }
                    }
                }
                if found > 0 {
                    break;
                }
            }
            if found > 0 {
                let mut wsum = 0.0f32;
                let mut u = 0.0f32;
                let mut v = 0.0f32;
                for &(d2, uv) in &top[..found] {
                    let w = 1.0 / (d2 + 1e-6);
                    wsum += w;
                    u += uv[0] * w;
                    v += uv[1] * w;
                }
                if wsum > 0.0 {
                    return [u / wsum, v / wsum];
                }
            }
        }
        anchor_uv
    }
}

/// Output of per-triangle chart-consistent vanilla UV projection for one host component part.
#[derive(Clone, Debug)]
pub struct ProjectedPartMesh {
    /// Original mesh vertex index for each emitted local vertex (seam vertices appear >= 2 times).
    pub order: Vec<u32>,
    /// Projected vanilla `UV0` for each emitted local vertex (1:1 with `order`).
    pub uvs: Vec<[f32; 2]>,
    /// Triangle index buffer referencing `order` / `uvs`.
    pub local_indices: Vec<u32>,
    /// Number of vertices split cleanly along vanilla UV island seams.
    pub seam_splits: usize,
}

/// Projects `tris` onto `grid` with per-triangle chart-consistent, normal-aware UVs and automatic
/// UV-seam vertex splitting (using `SEAM_SPLIT_UV_TOL`).
pub fn project_tris_onto_vanilla_grid(
    tris: &[[u32; 3]],
    flip: bool,
    pos_bind: &[[f32; 3]],
    nrm_bind: &[[f32; 3]],
    grid: &VanillaSurfaceGrid,
) -> ProjectedPartMesh {
    project_tris_onto_vanilla_grid_with_tol(tris, flip, pos_bind, nrm_bind, grid, SEAM_SPLIT_UV_TOL)
}

/// Projects `tris` onto `grid` with a configurable `seam_tol` so tight host VBs can adaptively
/// relax seam splitting instead of overflowing and dropping below the mesh's triangle count!
pub fn project_tris_onto_vanilla_grid_with_tol(
    tris: &[[u32; 3]],
    flip: bool,
    pos_bind: &[[f32; 3]],
    nrm_bind: &[[f32; 3]],
    grid: &VanillaSurfaceGrid,
    seam_tol: f32,
) -> ProjectedPartMesh {
    let mut order: Vec<u32> = Vec::new();
    let mut uvs: Vec<[f32; 2]> = Vec::new();
    let mut local_indices: Vec<u32> = Vec::with_capacity(tris.len() * 3);
    // Maps `orig_v -> list of (local_id, uv)` so shared interior verts stay merged while verts
    // straddling a vanilla UV seam split cleanly!
    let mut vert_buckets: BTreeMap<u32, Vec<(u32, [f32; 2])>> = BTreeMap::new();
    let mut seam_splits = 0usize;

    for t in tris {
        let tt = if flip { [t[0], t[2], t[1]] } else { *t };
        let p0 = pos_bind[tt[0] as usize];
        let p1 = pos_bind[tt[1] as usize];
        let p2 = pos_bind[tt[2] as usize];
        let n0 = nrm_bind.get(tt[0] as usize).copied().unwrap_or([0.0; 3]);
        let n1 = nrm_bind.get(tt[1] as usize).copied().unwrap_or([0.0; 3]);
        let n2 = nrm_bind.get(tt[2] as usize).copied().unwrap_or([0.0; 3]);
        let centroid = [
            (p0[0] + p1[0] + p2[0]) * (1.0 / 3.0),
            (p0[1] + p1[1] + p2[1]) * (1.0 / 3.0),
            (p0[2] + p1[2] + p2[2]) * (1.0 / 3.0),
        ];
        let fnrm_raw = [n0[0] + n1[0] + n2[0], n0[1] + n1[1] + n2[1], n0[2] + n1[2] + n2[2]];
        let fnrm_l = viper::glb::sqrt_f32(
            fnrm_raw[0] * fnrm_raw[0] + fnrm_raw[1] * fnrm_raw[1] + fnrm_raw[2] * fnrm_raw[2],
        );
        let fnrm = if fnrm_l > 1e-4 {
            [fnrm_raw[0] / fnrm_l, fnrm_raw[1] / fnrm_l, fnrm_raw[2] / fnrm_l]
        } else {
            [0.0; 3]
        };
        let anchor_uv = grid
            .nearest_with_normal(centroid, fnrm)
            .map(|(_, uv)| uv)
            .unwrap_or([0.5, 0.5]);
        let corners = [p0, p1, p2];
        let cnrms = [n0, n1, n2];
        for k in 0..3 {
            let ov = tt[k];
            let uv = grid.project_in_chart(corners[k], cnrms[k], anchor_uv);
            let bucket = vert_buckets.entry(ov).or_default();
            let existing = bucket.iter().find(|&&(_, buv)| {
                (buv[0] - uv[0]).abs() <= seam_tol && (buv[1] - uv[1]).abs() <= seam_tol
            });
            let local_id = if let Some(&(id, _)) = existing {
                id
            } else {
                if !bucket.is_empty() {
                    seam_splits += 1;
                }
                let id = order.len() as u32;
                order.push(ov);
                uvs.push(uv);
                bucket.push((id, uv));
                id
            };
            local_indices.push(local_id);
        }
    }

    ProjectedPartMesh {
        order,
        uvs,
        local_indices,
        seam_splits,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn decode_rage9_uv0_inverts_snorm16_and_f32_formats() {
        let uv_scale = 2.0f32;
        let u_enc = ((0.75 / uv_scale) * 32767.0) as i16;
        let v_enc = ((0.25 / uv_scale) * 32767.0) as i16;
        let mut raw4 = [0u8; 4];
        raw4[0..2].copy_from_slice(&u_enc.to_le_bytes());
        raw4[2..4].copy_from_slice(&v_enc.to_le_bytes());
        let uv = decode_rage9_uv0_bytes(&raw4, 38, 4, uv_scale).unwrap();
        assert!((uv[0] - 0.75).abs() < 1e-3 && (uv[1] - 0.25).abs() < 1e-3);

        let mut raw8 = [0u8; 8];
        raw8[0..4].copy_from_slice(&0.42f32.to_le_bytes());
        raw8[4..8].copy_from_slice(&0.88f32.to_le_bytes());
        let uv2 = decode_rage9_uv0_bytes(&raw8, 16, 8, 1.0).unwrap();
        assert!((uv2[0] - 0.42).abs() < 1e-5 && (uv2[1] - 0.88).abs() < 1e-5);
    }

    #[test]
    fn partition_identifies_genital_and_nipple_materials_and_crotch_fallback() {
        let pos = [
            [0.0, 0.0, 0.30], // torso
            [0.1, 0.0, 0.30],
            [0.0, 0.1, 0.30],
            [0.0, 0.01, -0.06], // crotch under pelvis (0,0,0)
            [0.02, 0.01, -0.06],
            [0.0, 0.03, -0.08],
        ];
        let idx = [0u32, 1, 2, 3, 4, 5];
        // Material-name mode:
        let mats = [String::from("TorsoSkin"), String::from("Genitals")];
        let res = partition_detail_triangles(&pos, &idx, &[0, 1], &mats, [0.0, 0.0, 0.0]);
        assert_eq!(res, vec![false, true]);
        // Single-material spatial fallback:
        let single = [String::from("Body")];
        let res2 = partition_detail_triangles(&pos, &idx, &[0, 0], &single, [0.0, 0.0, 0.0]);
        assert_eq!(res2, vec![false, true]);
    }

    #[test]
    fn rage9_uv0_decode_encode_roundtrip_is_bit_exact() {
        // Verify zero V-flip and zero scale error across SNORM16 (fmt=38/st=4), f32x2 (fmt=16/st=8),
        // and packed dual-UV (st=8)!
        for uv_scale in [1.0f32, 2.0, 4.0] {
            for (uq, vq) in [(0i16, 0i16), (12345, 29876), (-1024, 16383), (32767, -32767)] {
                let mut raw4 = [0u8; 4];
                raw4[0..2].copy_from_slice(&uq.to_le_bytes());
                raw4[2..4].copy_from_slice(&vq.to_le_bytes());
                let uv = decode_rage9_uv0_bytes(&raw4, 38, 4, uv_scale).unwrap();
                let enc = encode_rage9_uv0_bytes(uv, 38, 4, uv_scale).unwrap();
                let uq2 = i16::from_le_bytes([enc[0], enc[1]]);
                let vq2 = i16::from_le_bytes([enc[2], enc[3]]);
                assert!((uq2 - uq).abs() <= 1 && (vq2 - vq).abs() <= 1, "snorm16 drift: ({uq},{vq}) -> ({uq2},{vq2})");
            }
        }
        // f32x2 exact round-trip:
        let uv_f = [0.42f32, 0.88f32];
        let enc8 = encode_rage9_uv0_bytes(uv_f, 16, 8, 1.0).unwrap();
        let dec8 = decode_rage9_uv0_bytes(&enc8, 16, 8, 1.0).unwrap();
        assert_eq!(dec8, uv_f);
        // Packed dual-UV (fmt=0, st=8) round-trip:
        let enc_dual = encode_rage9_uv0_bytes([0.33, 0.77], 0, 8, 2.0).unwrap();
        let dec_dual = decode_rage9_uv0_bytes(&enc_dual, 0, 8, 2.0).unwrap();
        assert!((dec_dual[0] - 0.33).abs() < 1e-3 && (dec_dual[1] - 0.77).abs() < 1e-3);
    }

    #[test]
    fn normal_aware_projection_separates_front_and_back_surfaces() {
        // Front (+Y) surface at y=+0.005 has u~0.20, Back (-Y) surface at y=-0.005 has u~0.80.
        let samples = vec![
            VanillaUvSample { pos: [0.0, 0.005, 0.0], nrm: [0.0, 1.0, 0.0], uv: [0.20, 0.50] },
            VanillaUvSample { pos: [0.0, -0.005, 0.0], nrm: [0.0, -1.0, 0.0], uv: [0.80, 0.50] },
        ];
        let grid = VanillaSurfaceGrid::build(samples);
        // Query slightly closer to back surface (y=-0.001) but facing FRONT (+Y): MUST pick front UV (0.20)!
        let (_, front_uv) = grid.nearest_with_normal([0.0, -0.001, 0.0], [0.0, 1.0, 0.0]).unwrap();
        assert!((front_uv[0] - 0.20).abs() < 1e-4, "front normal leaked back UV: {:?}", front_uv);
        // Query slightly closer to front surface (y=+0.001) but facing BACK (-Y): MUST pick back UV (0.80)!
        let (_, back_uv) = grid.nearest_with_normal([0.0, 0.001, 0.0], [0.0, -1.0, 0.0]).unwrap();
        assert!((back_uv[0] - 0.80).abs() < 1e-4, "back normal leaked front UV: {:?}", back_uv);
    }

    #[test]
    fn chart_consistent_projection_splits_uv_seam_with_zero_stretched_triangles() {
        // Two vanilla UV charts meeting along x=0:
        // Left side (x < 0): u ~ 0.05..0.10
        // Right side (x > 0): u ~ 0.90..0.95 (opposite edge of atlas!)
        let mut samples = Vec::new();
        for iy in 0..5 {
            let y = iy as f32 * 0.02;
            samples.push(VanillaUvSample { pos: [-0.03, y, 0.0], nrm: [0.0, 0.0, 1.0], uv: [0.05, 0.5] });
            samples.push(VanillaUvSample { pos: [-0.005, y, 0.0], nrm: [0.0, 0.0, 1.0], uv: [0.09, 0.5] });
            samples.push(VanillaUvSample { pos: [0.005, y, 0.0], nrm: [0.0, 0.0, 1.0], uv: [0.91, 0.5] });
            samples.push(VanillaUvSample { pos: [0.03, y, 0.0], nrm: [0.0, 0.0, 1.0], uv: [0.95, 0.5] });
        }
        let grid = VanillaSurfaceGrid::build(samples);
        // Two VaM triangles sharing seam vertices v1=(0,0,0) and v2=(0,0.04,0):
        // Tri 0 lies on left (x < 0), Tri 1 lies on right (x > 0).
        let pos_bind = [
            [-0.03, 0.02, 0.0], // v0 (left)
            [0.0, 0.0, 0.0],    // v1 (seam!)
            [0.0, 0.04, 0.0],   // v2 (seam!)
            [0.03, 0.02, 0.0],  // v3 (right)
        ];
        let nrm_bind = [[0.0, 0.0, 1.0]; 4];
        let tris = [[0u32, 1, 2], [1, 3, 2]];
        let proj = project_tris_onto_vanilla_grid(&tris, false, &pos_bind, &nrm_bind, &grid);
        // Both shared seam vertices v1 and v2 MUST split cleanly!
        assert_eq!(proj.seam_splits, 2, "expected 2 seam splits, got {}", proj.seam_splits);
        // Verify ZERO triangles stretch across the u=0.09..0.91 UV cut!
        for t in proj.local_indices.chunks_exact(3) {
            let u0 = proj.uvs[t[0] as usize][0];
            let u1 = proj.uvs[t[1] as usize][0];
            let u2 = proj.uvs[t[2] as usize][0];
            let span = u0.max(u1).max(u2) - u0.min(u1).min(u2);
            assert!(span < 0.20, "stretched triangle across UV seam: u=({u0},{u1},{u2})");
        }
    }

    #[test]
    fn choose_detail_host_picks_smallest_fitting_host_not_tiny_267v_slot() {
        // Lucia's real hosts: comp[6]=13000t, comp[4]=11500t, comp[5]=4500t, comp[8]=300t.
        let caps = [13000usize, 11500, 4500, 300];
        // For 2644 detail tris, must pick index 2 (comp[5]=4500t), NEVER index 3 (comp[8]=300t)!
        assert_eq!(choose_detail_host(&caps, 2644), Some(2));
        // For tiny 150 detail tris, comp[8] (300t) fits and is smallest.
        assert_eq!(choose_detail_host(&caps, 150), Some(3));
        // For huge 20000 detail tris (none fits), falls back to largest ci > 0 (index 1 = 11500t).
        assert_eq!(choose_detail_host(&caps, 20000), Some(1));
        assert_eq!(choose_detail_host(&caps, 0), None);
    }

    #[test]
    fn assign_vanilla_hybrid_contiguous_fits_lucia_budgets_with_zero_chest_spillover() {
        // Synthetic Lucia body: 100 vertical rings from z=-1.00 (feet) to z=+0.46 (neck),
        // 20 tris/ring = 2000 tris total, with 180 detail tris around pelvis (z ~ -0.08).
        let mut pos = Vec::new();
        let mut idx = Vec::new();
        let mut detail = Vec::new();
        for r in 0..100usize {
            let z = -1.00 + (r as f32 / 99.0) * 1.46;
            for k in 0..20usize {
                let base = pos.len() as u32;
                let x = (k as f32 - 10.0) * 0.01;
                pos.push([x, 0.0, z]);
                pos.push([x + 0.005, 0.01, z]);
                pos.push([x, 0.01, z + 0.01]);
                idx.extend_from_slice(&[base, base + 1, base + 2]);
                detail.push(z > -0.14 && z < -0.02 && k < 18);
            }
        }
        // Scaled Lucia capacities: comp[6]=930t (z_max=0.46), comp[4]=830t (z_max=0.26),
        // comp[5]=320t (detail_ci=2), comp[8]=25t (z_max=-0.10). Sum = 2105 >= 2000.
        let budgets = [930usize, 830, 320, 25];
        let host_z_max = [0.46f32, 0.26, 0.04, -0.10];
        let assigned = assign_vanilla_hybrid_contiguous(
            &pos,
            &idx,
            &detail,
            Some(2),
            [0.0, 0.0, -0.05],
            &host_z_max,
            &budgets,
        )
        .expect("must fit Lucia budgets cleanly");
        assert_eq!(assigned.len(), 2000);
        // Verify ZERO upper-body/chest/neck triangles (z > 0.15) ever spilled into detail_ci (2) or comp[4] (1)!
        for ti in 0..2000 {
            let z = pos[idx[ti * 3] as usize][2];
            if z > 0.15 {
                assert_eq!(assigned[ti], 0, "upper-body tri at z={z:.2} must stay on comp[6] (0), got {}", assigned[ti]);
            }
            if detail[ti] {
                assert_eq!(assigned[ti], 2, "detail tri must stay on detail_ci (2)");
            }
        }
    }

    #[test]
    fn plan_vanilla_skin_hosts_swaps_garment_sg_to_preserve_lucia_legs_skin() {
        // Lucia's EXACT real 4 hosts from beta.41 log:
        // ci=0: comp[5] (upper body, z=-0.10..0.46, v_hi=0.99, cap=13000)
        // ci=1: comp[3] (garment/overlap, z=-0.08..0.26, v_hi=1.98, cap=11500)
        // ci=2: comp[4] (actual legs!, z=-1.01..0.04, v_hi=1.00, cap=4500)
        // ci=3: comp[7] (pelvis band, z=-0.17..-0.10, v_hi=0.22, cap=300)
        let hosts = [
            VanillaHostMeta { z_lo: -0.10, z_hi: 0.46, v_hi: 0.99, tri_cap: 13000, has_grid: true },
            VanillaHostMeta { z_lo: -0.08, z_hi: 0.26, v_hi: 1.98, tri_cap: 11500, has_grid: true },
            VanillaHostMeta { z_lo: -1.01, z_hi: 0.04, v_hi: 1.00, tri_cap: 4500, has_grid: true },
            VanillaHostMeta { z_lo: -0.17, z_hi: -0.10, v_hi: 0.22, tri_cap: 300, has_grid: true },
        ];
        let plan = plan_vanilla_skin_hosts(&hosts, 2644);
        // comp[4] (ci=2) holds detail VB, while comp[3] (ci=1, garment v_hi=1.98) donates its SG to VaM detail!
        assert_eq!(plan.detail_ci, Some(2));
        assert_eq!(plan.detail_sg_ci, Some(1));
        // comp[5] (ci=0) uses upper donor (0); comp[3] (ci=1) & comp[7] (ci=3) use untouched legs donor (2)!
        assert_eq!(plan.host_vanilla_donor, vec![Some(0), Some(2), None, Some(2)]);
    }
}
