//! VIper Bus Soft-Body Surface Contract (`mr_get_body_surface`, `mr_flush_soft_surface`,
//! `mr:body_pack_changed`) for zero-circular-dependency cross-mod soft-tissue physics (`spicy-manager`).
//!
//! Safety & Concurrency:
//! - `MrBodySurfaceDesc` lives at a stable `'static` address and is guarded by an `AtomicU32`
//!   `generation` seqlock:
//!   - **Odd** `generation`: rebuilding or tearing down — readers MUST NOT dereference part pointers.
//!   - **Even** `generation`: valid snapshot — readers read `g0 = generation.load(Acquire)`,
//!     verify `(g0 & 1) == 0`, copy descriptor fields, and verify `generation.load(Acquire) == g0`.
//! - Backing `Vec`s (`pos_bind`, `nrm_bind`, `region_mask`, `tri_indices`) are only replaced/dropped
//!   AFTER the seqlock has transitioned past the old snapshot.
//! - `mr_flush_soft_surface` executes `sga_flush::flush_buffer_quiet` (Layer 1/2 in-place refresh
//!   ONLY — NEVER `remade=true` on game-owned buffers!).

use alloc::string::String;
use alloc::vec;
use alloc::vec::Vec;
use core::cell::UnsafeCell;
use core::sync::atomic::{AtomicU32, Ordering, fence};

/// Current ABI version returned by `mr_get_body_surface(ped_addr) -> (abi_ver, desc_ptr)`.
pub const MR_BODY_SURFACE_ABI_VER: i64 = 1;

/// Current ABI version returned by `mr_get_genital_rig(ped_addr) -> (abi_ver, desc_ptr)`.
pub const MR_GENITAL_RIG_ABI_VER: i64 = 1;

/// Maximum per-ped swapped body parts exposed in `MrBodySurfaceDesc::parts` (`comp[4]`, `comp[5]`, `comp[6]`, + 1 spare).
pub const MR_BODY_SURFACE_MAX_PARTS: usize = 4;

/// Maximum spare GPU-skinned genital bone slots exposed in `MrGenitalRigDesc::bones`.
pub const MR_GENITAL_RIG_MAX_BONES: usize = 18;

pub const GENITAL_ROLE_MAJORA_L: u8 = 0;
pub const GENITAL_ROLE_MAJORA_R: u8 = 1;
pub const GENITAL_ROLE_MINORA_L: u8 = 2;
pub const GENITAL_ROLE_MINORA_R: u8 = 3;
pub const GENITAL_ROLE_CLITORIS: u8 = 4;
pub const GENITAL_ROLE_VAGINA: u8 = 5;

// Per-vertex anatomical soft-tissue region bitmask (`MrBodyPartDesc::region_mask_ptr`).
pub const REGION_VAGINA_CANAL: u8 = 1 << 0; // 1
pub const REGION_LABIA_MINORA: u8 = 1 << 1; // 2
pub const REGION_LABIA_MAJORA: u8 = 1 << 2; // 4
pub const REGION_ANUS: u8 = 1 << 3; // 8
pub const REGION_BREAST_L: u8 = 1 << 4; // 16
pub const REGION_BREAST_R: u8 = 1 << 5; // 32
pub const REGION_GLUTE_L: u8 = 1 << 6; // 64
pub const REGION_GLUTE_R: u8 = 1 << 7; // 128

/// Per-part live GPU vertex buffer & bind-pose reference geometry descriptor (`#[repr(C)]`, ABI v1).
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct MrBodyPartDesc {
    pub comp_idx: u32,
    pub vert_count: u32,
    pub tri_index_count: u32,
    pub is_discrete: u8,
    pub axes: [u8; 3],
    pub vb_sga: usize,
    pub vb_cpu: usize,
    pub vb_bytes_len: usize,
    pub geom_addr: usize,
    pub pos_off: usize,
    pub nrm_off: usize,
    pub vb_lo: [f32; 3],
    pub vb_scale: [f32; 3],
    pub pos_bind_ptr: *const [f32; 3],
    pub nrm_bind_ptr: *const [f32; 3],
    pub region_mask_ptr: *const u8,
    pub tri_indices_ptr: *const u32,
}

impl MrBodyPartDesc {
    pub const fn empty() -> Self {
        Self {
            comp_idx: 0,
            vert_count: 0,
            tri_index_count: 0,
            is_discrete: 0,
            axes: [2, 1, 0],
            vb_sga: 0,
            vb_cpu: 0,
            vb_bytes_len: 0,
            geom_addr: 0,
            pos_off: 0,
            nrm_off: 0,
            vb_lo: [0.0; 3],
            vb_scale: [1.0; 3],
            pos_bind_ptr: core::ptr::null(),
            nrm_bind_ptr: core::ptr::null(),
            region_mask_ptr: core::ptr::null(),
            tri_indices_ptr: core::ptr::null(),
        }
    }
}

/// Seqlock-protected top-level body surface descriptor (`#[repr(C)]`, ABI v1).
///
/// Readers MUST check `generation` before and after reading:
/// - Odd `generation`: rebuilding / tearing down (do not use).
/// - Even `generation`: valid snapshot; `ped_addr != 0 && part_count > 0` indicates an active pack.
#[repr(C)]
pub struct MrBodySurfaceDesc {
    pub generation: AtomicU32,
    pub abi_ver: u32,
    pub part_count: u32,
    pub _pad0: u32,
    pub ped_addr: usize,
    pub parts: [MrBodyPartDesc; MR_BODY_SURFACE_MAX_PARTS],
}

// SAFETY: Mutated exclusively on the game script thread under the `generation` seqlock;
// external readers follow the seqlock protocol.
unsafe impl Sync for MrBodySurfaceDesc {}

struct SurfaceCell(UnsafeCell<MrBodySurfaceDesc>);
unsafe impl Sync for SurfaceCell {}

static SURFACE_DESC: SurfaceCell = SurfaceCell(UnsafeCell::new(MrBodySurfaceDesc {
    generation: AtomicU32::new(0),
    abi_ver: MR_BODY_SURFACE_ABI_VER as u32,
    part_count: 0,
    _pad0: 0,
    ped_addr: 0,
    parts: [MrBodyPartDesc::empty(); MR_BODY_SURFACE_MAX_PARTS],
}));

/// Owned CPU backing storage for one published part's reference arrays.
pub struct SoftPartBacking {
    pub comp_idx: u32,
    pub vb_sga: usize,
    pub vb_cpu: usize,
    pub vb_bytes_len: usize,
    pub geom_addr: usize,
    pub pos_off: usize,
    pub nrm_off: usize,
    pub vert_count: u32,
    pub axes: [u8; 3],
    pub vb_lo: [f32; 3],
    pub vb_scale: [f32; 3],
    pub is_discrete: u8,
    pub pos_bind: Vec<[f32; 3]>,
    pub nrm_bind: Vec<[f32; 3]>,
    pub region_mask: Vec<u8>,
    pub tri_indices: Vec<u32>,
}

struct BackingCell(UnsafeCell<Vec<SoftPartBacking>>);
unsafe impl Sync for BackingCell {}

static SURFACE_BACKING: BackingCell = BackingCell(UnsafeCell::new(Vec::new()));

/// Formats a compact per-part region-mask summary for diagnostics logging on install.
pub fn summarize_regions(parts: &[SoftPartBacking]) -> String {
    use alloc::format;
    let mut segs: Vec<String> = Vec::with_capacity(parts.len());
    for p in parts {
        let mut canal = 0usize;
        let mut minora = 0usize;
        let mut majora = 0usize;
        let mut anus = 0usize;
        let mut breast = 0usize;
        let mut glute = 0usize;
        for &m in &p.region_mask {
            if (m & REGION_VAGINA_CANAL) != 0 { canal += 1; }
            if (m & REGION_LABIA_MINORA) != 0 { minora += 1; }
            if (m & REGION_LABIA_MAJORA) != 0 { majora += 1; }
            if (m & REGION_ANUS) != 0 { anus += 1; }
            if (m & (REGION_BREAST_L | REGION_BREAST_R)) != 0 { breast += 1; }
            if (m & (REGION_GLUTE_L | REGION_GLUTE_R)) != 0 { glute += 1; }
        }
        segs.push(format!(
            "comp[{}](v={},disc={},canal={},minora={},majora={},anus={},breast={},glute={})",
            p.comp_idx, p.vert_count, p.is_discrete, canal, minora, majora, anus, breast, glute
        ));
    }
    segs.join(" ")
}

/// Publishes a live body pack's per-part soft-body surface descriptors under the seqlock.
/// Returns the stable pointer to `MrBodySurfaceDesc`.
pub fn publish_surface(ped_addr: usize, mut parts: Vec<SoftPartBacking>) -> usize {
    if parts.len() > MR_BODY_SURFACE_MAX_PARTS {
        parts.truncate(MR_BODY_SURFACE_MAX_PARTS);
    }
    unsafe {
        let desc = &mut *SURFACE_DESC.0.get();
        // Enter write section: even -> odd.
        let prev = desc.generation.load(Ordering::Relaxed);
        let odd = (prev + 1) | 1;
        desc.generation.store(odd, Ordering::Release);
        fence(Ordering::SeqCst);

        // Move new backing into static storage first so its heap addresses are stable,
        // keeping the old backing alive until after the seqlock closes.
        let backing_slot = &mut *SURFACE_BACKING.0.get();
        let old_backing = core::mem::replace(backing_slot, parts);

        desc.abi_ver = MR_BODY_SURFACE_ABI_VER as u32;
        desc.ped_addr = ped_addr;
        desc.part_count = backing_slot.len() as u32;
        desc.parts = [MrBodyPartDesc::empty(); MR_BODY_SURFACE_MAX_PARTS];
        for (i, b) in backing_slot.iter().enumerate() {
            desc.parts[i] = MrBodyPartDesc {
                comp_idx: b.comp_idx,
                vert_count: b.vert_count,
                tri_index_count: b.tri_indices.len() as u32,
                is_discrete: b.is_discrete,
                axes: b.axes,
                vb_sga: b.vb_sga,
                vb_cpu: b.vb_cpu,
                vb_bytes_len: b.vb_bytes_len,
                geom_addr: b.geom_addr,
                pos_off: b.pos_off,
                nrm_off: b.nrm_off,
                vb_lo: b.vb_lo,
                vb_scale: b.vb_scale,
                pos_bind_ptr: b.pos_bind.as_ptr(),
                nrm_bind_ptr: b.nrm_bind.as_ptr(),
                region_mask_ptr: b.region_mask.as_ptr(),
                tri_indices_ptr: b.tri_indices.as_ptr(),
            };
        }

        // Leave write section: odd -> even.
        fence(Ordering::SeqCst);
        desc.generation.store(odd.wrapping_add(1), Ordering::Release);
        drop(old_backing);
        desc as *const MrBodySurfaceDesc as usize
    }
}

/// Clears the published soft-body surface under the seqlock (when restoring/unloading/rebuilding).
/// Pass `ped_addr = 0` to clear unconditionally, or a specific ped address to clear only if it matches.
pub fn clear_surface(ped_addr: usize) {
    unsafe {
        let desc = &mut *SURFACE_DESC.0.get();
        if ped_addr != 0 && desc.ped_addr != ped_addr {
            return;
        }
        if desc.ped_addr == 0 && desc.part_count == 0 {
            return;
        }
        let prev = desc.generation.load(Ordering::Relaxed);
        let odd = (prev + 1) | 1;
        desc.generation.store(odd, Ordering::Release);
        fence(Ordering::SeqCst);

        desc.ped_addr = 0;
        desc.part_count = 0;
        desc.parts = [MrBodyPartDesc::empty(); MR_BODY_SURFACE_MAX_PARTS];

        fence(Ordering::SeqCst);
        desc.generation.store(odd.wrapping_add(1), Ordering::Release);

        let backing_slot = &mut *SURFACE_BACKING.0.get();
        backing_slot.clear();
    }
    clear_genital_rig(ped_addr);
}

// ---------------------------------------------------------------------------
// GPU-Skinned 18-Bone Genital Rig Contract (`mr_get_genital_rig`, ABI v1)
// ---------------------------------------------------------------------------

/// One GPU-skinned genital bone slot (`#[repr(C)]`, ABI v1).
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MrGenitalBoneSlot {
    pub bone_tag: u32,
    pub role: u8,      // 0=MajoraL, 1=MajoraR, 2=MinoraL, 3=MinoraR, 4=Clitoris, 5=Vagina
    pub chain_idx: u8, // 0..3 front-to-back
    pub _pad: [u8; 2],
    pub bind_pos_pelvis: [f32; 3],
}

impl MrGenitalBoneSlot {
    pub const fn empty() -> Self {
        Self {
            bone_tag: 0,
            role: 0,
            chain_idx: 0,
            _pad: [0; 2],
            bind_pos_pelvis: [0.0; 3],
        }
    }
}

/// Seqlock-protected 18-bone GPU-skinned genital rig descriptor (`#[repr(C)]`, ABI v1).
#[repr(C)]
pub struct MrGenitalRigDesc {
    pub generation: AtomicU32, // seqlock: odd=updating, even=valid
    pub abi_ver: u32,          // 1
    pub bone_count: u32,       // <= 18
    pub _pad0: u32,
    pub ped_addr: usize,
    pub bones: [MrGenitalBoneSlot; MR_GENITAL_RIG_MAX_BONES],
}

unsafe impl Sync for MrGenitalRigDesc {}

struct GenitalRigCell(UnsafeCell<MrGenitalRigDesc>);
unsafe impl Sync for GenitalRigCell {}

static GENITAL_RIG_DESC: GenitalRigCell = GenitalRigCell(UnsafeCell::new(MrGenitalRigDesc {
    generation: AtomicU32::new(0),
    abi_ver: MR_GENITAL_RIG_ABI_VER as u32,
    bone_count: 0,
    _pad0: 0,
    ped_addr: 0,
    bones: [MrGenitalBoneSlot::empty(); MR_GENITAL_RIG_MAX_BONES],
}));

/// Publishes the 18-bone GPU-skinned genital rig descriptor under its seqlock.
pub fn publish_genital_rig(ped_addr: usize, slots: &[MrGenitalBoneSlot]) -> usize {
    let n = slots.len().min(MR_GENITAL_RIG_MAX_BONES);
    unsafe {
        let desc = &mut *GENITAL_RIG_DESC.0.get();
        let prev = desc.generation.load(Ordering::Relaxed);
        let odd = (prev + 1) | 1;
        desc.generation.store(odd, Ordering::Release);
        fence(Ordering::SeqCst);

        desc.abi_ver = MR_GENITAL_RIG_ABI_VER as u32;
        desc.ped_addr = ped_addr;
        desc.bone_count = n as u32;
        desc.bones = [MrGenitalBoneSlot::empty(); MR_GENITAL_RIG_MAX_BONES];
        for i in 0..n {
            desc.bones[i] = slots[i];
        }

        fence(Ordering::SeqCst);
        desc.generation.store(odd.wrapping_add(1), Ordering::Release);
        desc as *const MrGenitalRigDesc as usize
    }
}

/// Clears the published genital rig descriptor under its seqlock.
pub fn clear_genital_rig(ped_addr: usize) {
    unsafe {
        let desc = &mut *GENITAL_RIG_DESC.0.get();
        if ped_addr != 0 && desc.ped_addr != ped_addr {
            return;
        }
        if desc.ped_addr == 0 && desc.bone_count == 0 {
            return;
        }
        let prev = desc.generation.load(Ordering::Relaxed);
        let odd = (prev + 1) | 1;
        desc.generation.store(odd, Ordering::Release);
        fence(Ordering::SeqCst);

        desc.ped_addr = 0;
        desc.bone_count = 0;
        desc.bones = [MrGenitalBoneSlot::empty(); MR_GENITAL_RIG_MAX_BONES];

        fence(Ordering::SeqCst);
        desc.generation.store(odd.wrapping_add(1), Ordering::Release);
    }
}

/// VIper Bus handler for `mr_get_genital_rig(ped_addr: i64) -> (abi_ver: i64, desc_ptr: i64)`.
pub fn get_genital_rig_for_ped(ped_addr: i64) -> (i64, i64) {
    if ped_addr <= 0 {
        return (MR_GENITAL_RIG_ABI_VER, 0);
    }
    unsafe {
        let desc = &*GENITAL_RIG_DESC.0.get();
        let g = desc.generation.load(Ordering::Acquire);
        if (g & 1) != 0 {
            return (MR_GENITAL_RIG_ABI_VER, 0);
        }
        if desc.ped_addr == ped_addr as usize && desc.bone_count > 0 {
            (MR_GENITAL_RIG_ABI_VER, desc as *const MrGenitalRigDesc as i64)
        } else {
            (MR_GENITAL_RIG_ABI_VER, 0)
        }
    }
}

/// Result of auto-skinning VaM genitalia vertices onto spare `crSkeleton` bones.
#[derive(Clone, Debug, Default)]
pub struct GenitalRigBuildResult {
    pub slots: Vec<MrGenitalBoneSlot>,
    pub majora_v: usize,
    pub minora_v: usize,
    pub canal_v: usize,
}

/// Computes the 18 pelvis-local genital cluster centroids (`MajoraL/R 0..3`, `MinoraL/R 0..3`,
/// `Clitoris`, `Vagina`), appends `spare_bone_tags` to `asset_bone_ids`, and auto-skins every
/// `REGION_LABIA_MAJORA | REGION_LABIA_MINORA | REGION_VAGINA_CANAL` vertex in `wsorted` with
/// smooth inverse-distance weights + smooth perimeter falloff into `pelvis_joint_idx`.
pub fn build_and_skin_genital_rig(
    pos_bind: &[[f32; 3]],
    soft_masks: &[u8],
    vmsk_raw: Option<&[u16]>,
    pelvis_pos: [f32; 3],
    pelvis_joint_idx: u16,
    spare_bone_tags: &[u32],
    asset_bone_ids: &mut Vec<u32>,
    wsorted: &mut [([f32; 4], [u16; 4])],
) -> GenitalRigBuildResult {
    const VMSK_CLITORIS: u16 = 1 << 8;
    let k = spare_bone_tags.len().min(MR_GENITAL_RIG_MAX_BONES);
    if k == 0 || pos_bind.len() != soft_masks.len() || pos_bind.len() != wsorted.len() {
        return GenitalRigBuildResult::default();
    }

    // Collect pelvis-local positions per anatomical region/side.
    let mut majora_l: Vec<[f32; 3]> = Vec::new();
    let mut majora_r: Vec<[f32; 3]> = Vec::new();
    let mut minora_l: Vec<[f32; 3]> = Vec::new();
    let mut minora_r: Vec<[f32; 3]> = Vec::new();
    let mut clit_pts: Vec<[f32; 3]> = Vec::new();
    let mut canal_pts: Vec<[f32; 3]> = Vec::new();

    for (i, &p) in pos_bind.iter().enumerate() {
        let m = soft_masks[i];
        if (m & (REGION_LABIA_MAJORA | REGION_LABIA_MINORA | REGION_VAGINA_CANAL)) == 0 {
            continue;
        }
        let rel = [p[0] - pelvis_pos[0], p[1] - pelvis_pos[1], p[2] - pelvis_pos[2]];
        if (m & REGION_LABIA_MAJORA) != 0 {
            if rel[0] >= 0.0 { majora_l.push(rel); } else { majora_r.push(rel); }
        }
        if (m & REGION_LABIA_MINORA) != 0 {
            if rel[0] >= 0.0 { minora_l.push(rel); } else { minora_r.push(rel); }
            if vmsk_raw.and_then(|s| s.get(i).copied()).is_some_and(|b| (b & VMSK_CLITORIS) != 0) {
                clit_pts.push(rel);
            }
        }
        if (m & REGION_VAGINA_CANAL) != 0 {
            canal_pts.push(rel);
        }
    }

    if majora_l.is_empty() && majora_r.is_empty() && minora_l.is_empty() && minora_r.is_empty() && canal_pts.is_empty() {
        return GenitalRigBuildResult::default();
    }

    let mean_pt = |pts: &[[f32; 3]], fallback: [f32; 3]| -> [f32; 3] {
        if pts.is_empty() {
            return fallback;
        }
        let mut s = [0.0f32; 3];
        for p in pts {
            s[0] += p[0];
            s[1] += p[1];
            s[2] += p[2];
        }
        let inv = 1.0 / pts.len() as f32;
        [s[0] * inv, s[1] * inv, s[2] * inv]
    };

    // Partition a lip point cloud into 4 anterior (-Y) -> posterior (+Y) quartile centroids.
    let quartiles_4 = |pts: &[[f32; 3]], fallback_x: f32| -> [[f32; 3]; 4] {
        if pts.is_empty() {
            return [
                [fallback_x, -0.04, -0.10],
                [fallback_x, -0.02, -0.11],
                [fallback_x, 0.00, -0.11],
                [fallback_x, 0.02, -0.10],
            ];
        }
        let mut y_min = f32::MAX;
        let mut y_max = f32::MIN;
        for p in pts {
            y_min = y_min.min(p[1]);
            y_max = y_max.max(p[1]);
        }
        let span = (y_max - y_min).max(1e-4);
        let overall = mean_pt(pts, [fallback_x, -0.01, -0.10]);
        let mut out = [overall; 4];
        for q in 0..4usize {
            let lo = y_min + span * (q as f32 * 0.25);
            let hi = if q == 3 { y_max + 1e-4 } else { y_min + span * ((q + 1) as f32 * 0.25) };
            let mut sum = [0.0f32; 3];
            let mut cnt = 0usize;
            for p in pts {
                if p[1] >= lo && p[1] < hi {
                    sum[0] += p[0];
                    sum[1] += p[1];
                    sum[2] += p[2];
                    cnt += 1;
                }
            }
            if cnt > 0 {
                let inv = 1.0 / cnt as f32;
                out[q] = [sum[0] * inv, sum[1] * inv, sum[2] * inv];
            } else {
                let y_mid = y_min + span * ((q as f32 + 0.5) * 0.25);
                out[q] = [overall[0], y_mid, overall[2]];
            }
        }
        out
    };

    let maj_l_c = quartiles_4(&majora_l, 0.022);
    let maj_r_c = quartiles_4(&majora_r, -0.022);
    let min_l_c = quartiles_4(&minora_l, 0.010);
    let min_r_c = quartiles_4(&minora_r, -0.010);

    // Clitoris fallback: anterior midpoint of MinoraL[0] and MinoraR[0].
    let clit_fallback = [
        0.0,
        0.5 * (min_l_c[0][1] + min_r_c[0][1]) - 0.008,
        0.5 * (min_l_c[0][2] + min_r_c[0][2]) + 0.005,
    ];
    let clit_c = mean_pt(&clit_pts, clit_fallback);
    let canal_fallback = [
        0.0,
        0.5 * (min_l_c[2][1] + min_r_c[2][1]),
        0.5 * (min_l_c[2][2] + min_r_c[2][2]) + 0.015,
    ];
    let canal_c = mean_pt(&canal_pts, canal_fallback);

    // Canonical 18-slot specification matching the locked ABI order.
    let spec: [(u8, u8, [f32; 3]); MR_GENITAL_RIG_MAX_BONES] = [
        (GENITAL_ROLE_MAJORA_L, 0, maj_l_c[0]),
        (GENITAL_ROLE_MAJORA_L, 1, maj_l_c[1]),
        (GENITAL_ROLE_MAJORA_L, 2, maj_l_c[2]),
        (GENITAL_ROLE_MAJORA_L, 3, maj_l_c[3]),
        (GENITAL_ROLE_MAJORA_R, 0, maj_r_c[0]),
        (GENITAL_ROLE_MAJORA_R, 1, maj_r_c[1]),
        (GENITAL_ROLE_MAJORA_R, 2, maj_r_c[2]),
        (GENITAL_ROLE_MAJORA_R, 3, maj_r_c[3]),
        (GENITAL_ROLE_MINORA_L, 0, min_l_c[0]),
        (GENITAL_ROLE_MINORA_L, 1, min_l_c[1]),
        (GENITAL_ROLE_MINORA_L, 2, min_l_c[2]),
        (GENITAL_ROLE_MINORA_L, 3, min_l_c[3]),
        (GENITAL_ROLE_MINORA_R, 0, min_r_c[0]),
        (GENITAL_ROLE_MINORA_R, 1, min_r_c[1]),
        (GENITAL_ROLE_MINORA_R, 2, min_r_c[2]),
        (GENITAL_ROLE_MINORA_R, 3, min_r_c[3]),
        (GENITAL_ROLE_CLITORIS, 0, clit_c),
        (GENITAL_ROLE_VAGINA, 0, canal_c),
    ];

    let base_ji = asset_bone_ids.len();
    let mut slots = Vec::with_capacity(k);
    for idx in 0..k {
        let tag = spare_bone_tags[idx];
        asset_bone_ids.push(tag);
        let (role, chain_idx, bind_pos_pelvis) = spec[idx];
        slots.push(MrGenitalBoneSlot {
            bone_tag: tag,
            role,
            chain_idx,
            _pad: [0; 2],
            bind_pos_pelvis,
        });
    }

    // Measure max lateral half-width of Majora so perimeter falloff into SKEL_Pelvis is seamless.
    let mut maj_max_x = 0.035f32;
    for p in majora_l.iter().chain(majora_r.iter()) {
        maj_max_x = maj_max_x.max(p[0].abs());
    }

    let mut majora_v = 0usize;
    let mut minora_v = 0usize;
    let mut canal_v = 0usize;

    for i in 0..pos_bind.len() {
        let m = soft_masks[i];
        if (m & (REGION_LABIA_MAJORA | REGION_LABIA_MINORA | REGION_VAGINA_CANAL)) == 0 {
            continue;
        }
        let rel = [
            pos_bind[i][0] - pelvis_pos[0],
            pos_bind[i][1] - pelvis_pos[1],
            pos_bind[i][2] - pelvis_pos[2],
        ];
        let is_clit = vmsk_raw
            .and_then(|s| s.get(i).copied())
            .is_some_and(|b| (b & VMSK_CLITORIS) != 0);

        // Determine candidate bone slot indices & perimeter pelvis blend factor.
        let (cand_roles, pelvis_blend): (&[u8], f32) = if (m & REGION_VAGINA_CANAL) != 0 {
            canal_v += 1;
            (&[GENITAL_ROLE_VAGINA][..], 0.0)
        } else if is_clit {
            minora_v += 1;
            (&[GENITAL_ROLE_CLITORIS, GENITAL_ROLE_MINORA_L, GENITAL_ROLE_MINORA_R][..], 0.0)
        } else if (m & REGION_LABIA_MINORA) != 0 {
            minora_v += 1;
            if rel[0] >= 0.0 {
                (&[GENITAL_ROLE_MINORA_L][..], 0.05)
            } else {
                (&[GENITAL_ROLE_MINORA_R][..], 0.05)
            }
        } else {
            majora_v += 1;
            // Smooth perimeter blend into SKEL_Pelvis as |dx| approaches outer majora margin (zero tearing!).
            let frac = ((rel[0].abs() - 0.015) / (maj_max_x - 0.015).max(0.01)).clamp(0.0, 1.0);
            let pb = 0.55 * frac * frac;
            if rel[0] >= 0.0 {
                (&[GENITAL_ROLE_MAJORA_L][..], pb)
            } else {
                (&[GENITAL_ROLE_MAJORA_R][..], pb)
            }
        };

        // Pick top-2 nearest slots matching `cand_roles` (fallback to nearest slot overall if k < 18).
        let mut best: [(usize, f32); 2] = [(usize::MAX, f32::MAX); 2];
        for (si, s) in slots.iter().enumerate() {
            if !cand_roles.contains(&s.role) {
                continue;
            }
            let dx = rel[0] - s.bind_pos_pelvis[0];
            let dy = rel[1] - s.bind_pos_pelvis[1];
            let dz = rel[2] - s.bind_pos_pelvis[2];
            let d2 = dx * dx + dy * dy + dz * dz;
            if d2 < best[0].1 {
                best[1] = best[0];
                best[0] = (si, d2);
            } else if d2 < best[1].1 {
                best[1] = (si, d2);
            }
        }
        if best[0].0 == usize::MAX {
            // Fallback when k < 18 and this role's slot wasn't available.
            for (si, s) in slots.iter().enumerate() {
                let dx = rel[0] - s.bind_pos_pelvis[0];
                let dy = rel[1] - s.bind_pos_pelvis[1];
                let dz = rel[2] - s.bind_pos_pelvis[2];
                let d2 = dx * dx + dy * dy + dz * dz;
                if d2 < best[0].1 {
                    best[0] = (si, d2);
                }
            }
        }
        if best[0].0 == usize::MAX {
            continue;
        }

        const EPS2: f32 = 0.00015; // ~12 mm smooth Gaussian/IDW kernel
        let mut w0 = 1.0 / (best[0].1 + EPS2);
        let mut w1 = if best[1].0 != usize::MAX {
            1.0 / (best[1].1 + EPS2)
        } else {
            0.0
        };
        let wsum = (w0 + w1).max(1e-6);
        let gen_scale = (1.0 - pelvis_blend).clamp(0.0, 1.0);
        w0 = (w0 / wsum) * gen_scale;
        w1 = (w1 / wsum) * gen_scale;

        let mut ws = [0.0f32; 4];
        let mut js = [pelvis_joint_idx; 4];
        let mut idx = 0usize;
        if w0 > 1e-4 {
            ws[idx] = w0;
            js[idx] = (base_ji + best[0].0) as u16;
            idx += 1;
        }
        if w1 > 1e-4 && best[1].0 != usize::MAX {
            ws[idx] = w1;
            js[idx] = (base_ji + best[1].0) as u16;
            idx += 1;
        }
        if pelvis_blend > 1e-4 && idx < 4 {
            ws[idx] = pelvis_blend;
            js[idx] = pelvis_joint_idx;
        }
        // Sort descending by weight & renormalize to 1.0.
        for a in 0..4 {
            for b in (a + 1)..4 {
                if ws[b] > ws[a] {
                    ws.swap(a, b);
                    js.swap(a, b);
                }
            }
        }
        let norm: f32 = ws.iter().sum();
        if norm > 1e-6 {
            for w in &mut ws {
                *w /= norm;
            }
            wsorted[i] = (ws, js);
        }
    }

    GenitalRigBuildResult {
        slots,
        majora_v,
        minora_v,
        canal_v,
    }
}

/// VIper Bus handler for `mr_get_body_surface(ped_addr: i64) -> (abi_ver: i64, desc_ptr: i64)`.
pub fn get_surface_for_ped(ped_addr: i64) -> (i64, i64) {
    if ped_addr <= 0 {
        return (MR_BODY_SURFACE_ABI_VER, 0);
    }
    unsafe {
        let desc = &*SURFACE_DESC.0.get();
        let g = desc.generation.load(Ordering::Acquire);
        if (g & 1) != 0 {
            return (MR_BODY_SURFACE_ABI_VER, 0);
        }
        if desc.ped_addr == ped_addr as usize && desc.part_count > 0 {
            (MR_BODY_SURFACE_ABI_VER, desc as *const MrBodySurfaceDesc as i64)
        } else {
            (MR_BODY_SURFACE_ABI_VER, 0)
        }
    }
}

/// VIper Bus handler for `mr_flush_soft_surface(ped_addr: i64, part_mask: i64) -> bool`.
///
/// Calls `sga_flush::flush_buffer_quiet` (Layer 1/2 in-place refresh ONLY — NEVER `remade=true`!)
/// for each selected part (`part_mask == 0 || part_mask == -1` flushes all parts; otherwise bit `i`
/// selects `parts[i]`, or bit `comp_idx` if `part_mask` matches a component bit above `part_count`).
pub fn flush_soft_surface(ped_addr: i64, part_mask: i64) -> bool {
    if ped_addr <= 0 {
        return false;
    }
    unsafe {
        let desc = &*SURFACE_DESC.0.get();
        let g0 = desc.generation.load(Ordering::Acquire);
        if (g0 & 1) != 0 || desc.ped_addr != ped_addr as usize || desc.part_count == 0 {
            return false;
        }
        let n = (desc.part_count as usize).min(MR_BODY_SURFACE_MAX_PARTS);
        let flush_all = part_mask == 0 || part_mask == -1;
        let mut touched = false;
        for i in 0..n {
            let p = desc.parts[i];
            let bit_i = 1i64.checked_shl(i as u32).unwrap_or(0);
            let bit_comp = 1i64.checked_shl(p.comp_idx).unwrap_or(0);
            let selected = flush_all || ((part_mask & bit_i) != 0) || ((part_mask & bit_comp) != 0);
            if !selected || p.vb_sga == 0 {
                continue;
            }
            let _ = crate::sga_flush::flush_buffer_quiet(p.vb_sga, "mr_soft_surface_flush");
            touched = true;
        }
        let g1 = desc.generation.load(Ordering::Acquire);
        touched && g0 == g1
    }
}

/// Parses raw `u16` per-vertex region bitmasks from a `masks.bin` (`VMSK` v1) sidecar file.
pub fn parse_vmsk_raw_bits(bytes: &[u8], expected_verts: usize) -> Option<Vec<u16>> {
    const HDR_LEN: usize = 32;
    const REC_LEN: usize = 8;
    if bytes.len() < HDR_LEN || &bytes[0..4] != b"VMSK" {
        return None;
    }
    let version = u16::from_le_bytes([bytes[4], bytes[5]]);
    if version != 1 {
        return None;
    }
    let vert_count = u32::from_le_bytes([bytes[8], bytes[9], bytes[10], bytes[11]]) as usize;
    if vert_count != expected_verts || bytes.len() < HDR_LEN + vert_count * REC_LEN {
        return None;
    }
    let mut out = Vec::with_capacity(vert_count);
    for i in 0..vert_count {
        let base = HDR_LEN + i * REC_LEN;
        out.push(u16::from_le_bytes([bytes[base], bytes[base + 1]]));
    }
    Some(out)
}

/// Classifies per-vertex anatomical soft-tissue region bitmasks (`REGION_*`) using:
/// 1. Optional `masks.bin` (`VMSK` v1) raw `u16` flags (`LABIA_MAJORA`, `LABIA_MINORA`, `CLITORIS`,
///    `VAGINA_CANAL`, `ANUS`).
/// 2. Weighted skeleton joint names (`Breast`/`Pectoral` L/R, `Glute`/`Butt` L/R).
/// 3. Automatic pelvis-local AABB classification in GTA bind space (`X`=L+/R-, `Y`=Back+/Front-, `Z`=Up+/Down-).
pub fn classify_soft_regions(
    pos_bind: &[[f32; 3]],
    wsorted: &[([f32; 4], [u16; 4])],
    joint_names: &[String],
    vmsk_raw: Option<&[u16]>,
    pelvis_pos: [f32; 3],
) -> Vec<u8> {
    const VMSK_LABIA_MAJORA: u16 = 1 << 6;
    const VMSK_LABIA_MINORA: u16 = 1 << 7;
    const VMSK_CLITORIS: u16 = 1 << 8;
    const VMSK_VAGINA_CANAL: u16 = 1 << 9;
    const VMSK_ANUS: u16 = 1 << 10;

    // Pre-classify joint indices by name for O(1) lookup per vertex.
    let joint_flags: Vec<u8> = joint_names
        .iter()
        .map(|name| {
            let lower = name.to_ascii_lowercase();
            let is_left = lower.contains("_l_")
                || lower.starts_with("l_")
                || lower.starts_with("lpectoral")
                || lower.starts_with("lbutt")
                || lower.ends_with("_l")
                || lower.contains("left");
            let is_right = lower.contains("_r_")
                || lower.starts_with("r_")
                || lower.starts_with("rpectoral")
                || lower.starts_with("rbutt")
                || lower.ends_with("_r")
                || lower.contains("right");
            if lower.contains("breast") || lower.contains("pectoral") {
                if is_left {
                    REGION_BREAST_L
                } else if is_right {
                    REGION_BREAST_R
                } else {
                    0
                }
            } else if lower.contains("glute") || lower.contains("butt") {
                if is_left {
                    REGION_GLUTE_L
                } else if is_right {
                    REGION_GLUTE_R
                } else {
                    0
                }
            } else {
                0
            }
        })
        .collect();

    let has_vmsk = vmsk_raw.is_some();
    let n = pos_bind.len();
    let mut out = vec![0u8; n];
    for i in 0..n {
        let mut m = 0u8;

        // 1. Optional `masks.bin` (`VMSK` v1) exact genitalia/anus flags.
        if let Some(raw) = vmsk_raw.and_then(|s| s.get(i).copied()) {
            if (raw & VMSK_VAGINA_CANAL) != 0 {
                m |= REGION_VAGINA_CANAL;
            }
            if (raw & (VMSK_LABIA_MINORA | VMSK_CLITORIS)) != 0 {
                m |= REGION_LABIA_MINORA;
            }
            if (raw & VMSK_LABIA_MAJORA) != 0 {
                m |= REGION_LABIA_MAJORA;
            }
            if (raw & VMSK_ANUS) != 0 {
                m |= REGION_ANUS;
            }
        }

        // 2. Bone-weight breast/glute classification.
        if let Some(&(ws, js)) = wsorted.get(i) {
            for k in 0..4 {
                if ws[k] >= 0.15 {
                    if let Some(&jf) = joint_flags.get(js[k] as usize) {
                        m |= jf;
                    }
                }
            }
        }

        // 3. Pelvis-local AABB classification in GTA bind space (`X`=L+/R-, `Y`=Back+/Front-, `Z`=Up+).
        let p = pos_bind[i];
        let dx = p[0] - pelvis_pos[0];
        let dy = p[1] - pelvis_pos[1];
        let dz = p[2] - pelvis_pos[2];

        // Breasts (anterior chest, if not already tagged by breast bones).
        if (m & (REGION_BREAST_L | REGION_BREAST_R)) == 0
            && (0.24..=0.48).contains(&dz)
            && dy <= -0.05
            && dx.abs() <= 0.22
        {
            m |= if dx >= 0.0 { REGION_BREAST_L } else { REGION_BREAST_R };
        }

        // Glutes (posterior pelvis, excluding midline genitalia/anus cleft, if not already tagged by glute bones).
        if (m & (REGION_GLUTE_L
            | REGION_GLUTE_R
            | REGION_VAGINA_CANAL
            | REGION_LABIA_MINORA
            | REGION_LABIA_MAJORA
            | REGION_ANUS))
            == 0
            && (-0.18..=0.08).contains(&dz)
            && dy >= 0.05
            && (0.03..=0.24).contains(&dx.abs())
        {
            m |= if dx >= 0.0 { REGION_GLUTE_L } else { REGION_GLUTE_R };
        }

        // Genitalia / Anus AABB fallback only when `masks.bin` is absent.
        if !has_vmsk && (-0.18..=-0.02).contains(&dz) && dx.abs() <= 0.06 {
            if (-0.08..=0.03).contains(&dy) {
                m |= REGION_LABIA_MAJORA | REGION_LABIA_MINORA | REGION_VAGINA_CANAL;
            } else if (0.03..=0.12).contains(&dy) {
                m |= REGION_ANUS;
            }
        }

        out[i] = m;
    }
    out
}

/// Extracts `vb_lo` (header words 24..27) and `vb_scale` (header words 28..31) from a built RAGE9
/// 128-byte SoA vertex buffer header.
pub fn extract_vb_quantization(vb_bytes: &[u8]) -> ([f32; 3], [f32; 3]) {
    if vb_bytes.len() < 128 {
        return ([0.0; 3], [1.0; 3]);
    }
    let rf = |word: usize| -> f32 {
        let o = word * 4;
        f32::from_le_bytes([vb_bytes[o], vb_bytes[o + 1], vb_bytes[o + 2], vb_bytes[o + 3]])
    };
    ([rf(24), rf(25), rf(26)], [rf(28), rf(29), rf(30)])
}

/// Picks a non-position, non-normal byte offset (`>= 0`) inside a built RAGE9 SoA vertex buffer
/// for `HostPatch::live()` fingerprinting so live `ch0` (position) and `ch4` (normal) soft-tissue
/// writes NEVER trigger a false stream-out rebuild!
///
/// Prefers `ch28` (UV0), then `ch16` (blend weights), then `ch20` (blend indices), then `0`
/// (the 128-byte SoA channel-offset header, which is also untouched by `ch0`/`ch4` vertex writes).
pub fn choose_vb_fingerprint_offset(channel_offsets: &[u32; 52], vb_len: usize) -> usize {
    for &ch in &[28usize, 16, 20, 24] {
        let off = channel_offsets[ch] as usize;
        if off >= 128 && off.saturating_add(64) <= vb_len {
            return off;
        }
    }
    0
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn seqlock_publish_query_and_clear_roundtrip() {
        let ped = 0x2624_886C0usize;
        let part = SoftPartBacking {
            comp_idx: 6,
            vb_sga: 0x1370_00000,
            vb_cpu: 0x1370_10000,
            vb_bytes_len: 1024,
            geom_addr: 0x1370_20000,
            pos_off: 128,
            nrm_off: 256,
            vert_count: 3,
            axes: [2, 1, 0],
            vb_lo: [-0.5, -0.5, -1.0],
            vb_scale: [1e-7, 1e-7, 1e-5],
            is_discrete: 0,
            pos_bind: vec![[0.0, 0.0, 0.0], [0.1, 0.0, 0.0], [0.0, 0.1, 0.0]],
            nrm_bind: vec![[0.0, 0.0, 1.0]; 3],
            region_mask: vec![REGION_BREAST_L, REGION_BREAST_R, REGION_GLUTE_L],
            tri_indices: vec![0, 1, 2],
        };

        let ptr = publish_surface(ped, vec![part]);
        assert_ne!(ptr, 0);

        // Wrong ped returns (1, 0); matching ped returns (1, ptr).
        assert_eq!(get_surface_for_ped(0x1111), (MR_BODY_SURFACE_ABI_VER, 0));
        let (ver, got_ptr) = get_surface_for_ped(ped as i64);
        assert_eq!(ver, MR_BODY_SURFACE_ABI_VER);
        assert_eq!(got_ptr as usize, ptr);

        unsafe {
            let desc = &*(got_ptr as *const MrBodySurfaceDesc);
            let gen = desc.generation.load(Ordering::Acquire);
            assert_eq!(gen & 1, 0, "published seqlock generation must be even");
            assert_eq!(desc.part_count, 1);
            assert_eq!(desc.parts[0].comp_idx, 6);
            assert_eq!(desc.parts[0].vert_count, 3);
            assert_eq!(desc.parts[0].tri_index_count, 3);
            assert_eq!(*desc.parts[0].region_mask_ptr.add(0), REGION_BREAST_L);
            assert_eq!(*desc.parts[0].region_mask_ptr.add(1), REGION_BREAST_R);
            assert_eq!(*desc.parts[0].tri_indices_ptr.add(2), 2);
        }

        // Clearing a different ped leaves it intact; clearing our ped invalidates it.
        clear_surface(0x9999);
        assert_eq!(get_surface_for_ped(ped as i64).1 as usize, ptr);

        clear_surface(ped);
        assert_eq!(get_surface_for_ped(ped as i64), (MR_BODY_SURFACE_ABI_VER, 0));
        unsafe {
            let desc = &*(ptr as *const MrBodySurfaceDesc);
            assert_eq!(desc.generation.load(Ordering::Acquire) & 1, 0);
            assert_eq!(desc.part_count, 0);
            assert_eq!(desc.ped_addr, 0);
        }
    }

    #[test]
    fn classify_soft_regions_combines_vmsk_bones_and_aabb() {
        let pelvis = [0.0, 0.0, 0.0];
        let pos_bind = vec![
            [0.08, -0.10, 0.35],  // Left breast (bone + AABB)
            [-0.08, -0.10, 0.35], // Right breast (AABB)
            [0.09, 0.10, -0.05],  // Left glute (bone)
            [-0.09, 0.10, -0.05], // Right glute (AABB)
            [0.0, 0.0, -0.10],    // Vagina canal + labia minora (VMSK)
            [0.0, 0.05, -0.10],   // Anus (VMSK)
        ];
        let joint_names = vec![
            String::from("SKEL_Pelvis"),
            String::from("MH_L_Breast"),
            String::from("MH_L_Glute"),
        ];
        let wsorted = vec![
            ([0.8, 0.2, 0.0, 0.0], [1, 0, 0, 0]),
            ([1.0, 0.0, 0.0, 0.0], [0, 0, 0, 0]),
            ([0.7, 0.3, 0.0, 0.0], [2, 0, 0, 0]),
            ([1.0, 0.0, 0.0, 0.0], [0, 0, 0, 0]),
            ([1.0, 0.0, 0.0, 0.0], [0, 0, 0, 0]),
            ([1.0, 0.0, 0.0, 0.0], [0, 0, 0, 0]),
        ];
        let vmsk_raw = vec![
            0u16,
            0,
            0,
            0,
            (1 << 9) | (1 << 7), // VAGINA_CANAL | LABIA_MINORA
            1 << 10,             // ANUS
        ];
        let masks = classify_soft_regions(
            &pos_bind,
            &wsorted,
            &joint_names,
            Some(&vmsk_raw),
            pelvis,
        );
        assert_eq!(masks[0], REGION_BREAST_L);
        assert_eq!(masks[1], REGION_BREAST_R);
        assert_eq!(masks[2], REGION_GLUTE_L);
        assert_eq!(masks[3], REGION_GLUTE_R);
        assert_eq!(masks[4], REGION_VAGINA_CANAL | REGION_LABIA_MINORA);
        assert_eq!(masks[5], REGION_ANUS);
    }

    #[test]
    fn vb_fingerprint_offset_skips_position_and_normal_channels() {
        let mut offs = [0u32; 52];
        offs[0] = 128;  // ch0 positions
        offs[4] = 512;  // ch4 normals
        offs[28] = 1024; // ch28 UV0
        let fp_off = choose_vb_fingerprint_offset(&offs, 2048);
        assert_eq!(fp_off, 1024);
        assert_ne!(fp_off, offs[0] as usize);
        assert_ne!(fp_off, offs[4] as usize);
    }

    #[test]
    fn genital_rig_seqlock_and_auto_skinning_roundtrip() {
        let ped = 0x2624_886C0usize;
        let pelvis = [0.0, 0.0, 0.0];
        let pos_bind = vec![
            [0.025, -0.04, -0.10], // MajoraL front
            [0.025, 0.02, -0.10],  // MajoraL back
            [-0.025, -0.04, -0.10],// MajoraR front
            [0.010, -0.03, -0.11], // MinoraL
            [-0.010, -0.03, -0.11],// MinoraR
            [0.000, -0.04, -0.10], // Clitoris
            [0.000, 0.00, -0.09],  // Vagina canal
            [0.000, 0.00, 0.30],   // Torso (untouched)
        ];
        let soft_masks = vec![
            REGION_LABIA_MAJORA,
            REGION_LABIA_MAJORA,
            REGION_LABIA_MAJORA,
            REGION_LABIA_MINORA,
            REGION_LABIA_MINORA,
            REGION_LABIA_MINORA,
            REGION_VAGINA_CANAL,
            0,
        ];
        let vmsk_raw = vec![
            1 << 6,
            1 << 6,
            1 << 6,
            1 << 7,
            1 << 7,
            1 << 8, // CLITORIS
            1 << 9, // VAGINA_CANAL
            0,
        ];
        let mut asset_bone_ids = vec![0x2E28u32]; // SKEL_Pelvis at joint 0
        let mut wsorted = vec![([1.0, 0.0, 0.0, 0.0], [0u16; 4]); pos_bind.len()];
        let spare_tags: Vec<u32> = (0x9001u32..0x9001 + 18).collect();

        let res = build_and_skin_genital_rig(
            &pos_bind,
            &soft_masks,
            Some(&vmsk_raw),
            pelvis,
            0,
            &spare_tags,
            &mut asset_bone_ids,
            &mut wsorted,
        );
        assert_eq!(res.slots.len(), 18);
        assert_eq!(asset_bone_ids.len(), 1 + 18);
        assert_eq!(res.majora_v, 3);
        assert_eq!(res.minora_v, 3);
        assert_eq!(res.canal_v, 1);

        // Torso vertex stays 100% SKEL_Pelvis (joint 0).
        assert_eq!(wsorted[7].1[0], 0);
        assert!((wsorted[7].0[0] - 1.0).abs() < 1e-5);
        // Genital vertices are now weighted onto the appended spare bones (joint >= 1) and sum to 1.0.
        for vi in 0..7 {
            assert!(wsorted[vi].1[0] >= 1, "vert {vi} should bind to a spare genital bone");
            let sum: f32 = wsorted[vi].0.iter().sum();
            assert!((sum - 1.0).abs() < 1e-4, "vert {vi} weights must sum to 1.0, got {sum}");
        }

        // Publish & query via seqlock.
        let ptr = publish_genital_rig(ped, &res.slots);
        assert_ne!(ptr, 0);
        assert_eq!(get_genital_rig_for_ped(0x1234), (MR_GENITAL_RIG_ABI_VER, 0));
        let (abi, got) = get_genital_rig_for_ped(ped as i64);
        assert_eq!(abi, MR_GENITAL_RIG_ABI_VER);
        assert_eq!(got as usize, ptr);
        unsafe {
            let desc = &*(got as *const MrGenitalRigDesc);
            assert_eq!(desc.generation.load(Ordering::Acquire) & 1, 0);
            assert_eq!(desc.bone_count, 18);
            assert_eq!(desc.bones[0].role, GENITAL_ROLE_MAJORA_L);
            assert_eq!(desc.bones[16].role, GENITAL_ROLE_CLITORIS);
            assert_eq!(desc.bones[17].role, GENITAL_ROLE_VAGINA);
        }
        clear_genital_rig(ped);
        assert_eq!(get_genital_rig_for_ped(ped as i64), (MR_GENITAL_RIG_ABI_VER, 0));
    }
}
