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

/// Maximum per-ped swapped body parts exposed in `MrBodySurfaceDesc::parts` (`comp[4]`, `comp[5]`, `comp[6]`, + 1 spare).
pub const MR_BODY_SURFACE_MAX_PARTS: usize = 4;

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
}
