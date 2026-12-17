//! Custom Body & Character Pack Loader (`mods\body_packs\<name>\body_pack.json`).
//!
//! Provides:
//! - Permissive `body_pack.json` v1 scanner (`<game>\mods\body_packs\*\body_pack.json`).
//! - Direct 560+ GTA VI skeleton bone resolution (`joaat_lower(joint_name)` first, falling back to
//!   `viper::glb::retarget_joint_name`) unlocking fingers, facial `FB_*` bones, and extended bones.
//! - Hybrid Body-Only mode (keeps retail GTA VI Head, `FaceEngine` expressions, and strand hair
//!   untouched while swapping body meshes) AND Full Character mode, with targeted sub-mesh support
//!   down to `64` vertices.
//! - 3-TXD PBR atlas injection (`DiffuseTex`, `BumpTex`, `SpecTex`) via `ped_tex`.
//! - Safe 100 ms wardrobe-rebuild watchdog (`worn_body_signature` + `HostPatch::live()`) so
//!   changing outfits or clothing cleanly re-binds active Hybrid packs with zero dangling writes.

use alloc::collections::BTreeMap;
use alloc::format;
use alloc::string::{String, ToString};
use alloc::vec;
use alloc::vec::Vec;

use viper::glb::{GlbAsset, JsonVal, NativeMeshPack, parse_json, retarget_joint_name};
use viper::native_mesh::{
    HASH_ALT_DIFFUSE, MODEL_BONE_PALETTE, PedComponentGuard, ShaderTextureBackup, SoaTemplate,
    TextureBindings, bind_shader_group_texture_hashes, bind_shader_group_textures,
    bind_to_vertex_space, build_color_palette, build_native_vb, build_rage_meshlet_buf,
    find_cached_palette_maps_for_want, glb_joint_positions, hide_ped_components_keep,
    inspect_geometry, inspect_model, map_to_palette, model_palette, ped_draw_handler,
    ped_skeleton, plausible, render_data_ptrs, resolve_runtime_texture_ptr, restore_ped_components,
    skeleton_bone_index, sort_triangles_spatially, GlbToBind,
};
use viper::textures::RuntimeTexture;
use viper::{Game, Ped};
use viper_rt::layout::game::native_mesh as nm;
use viper_rt::sys::WidePath;

use crate::ped_tex;
use crate::tex_decode;

/// GTA VI `1.0.2.1` protagonist model archetype keys (`[ped + 0x20] -> +0x60`).
pub const JASON_MODEL_KEY: u64 = 0xFBF1_DAE4_1545_B75D;
pub const LUCIA_MODEL_KEY: u64 = 0x6B13_B6B4_3F95_9856;

/// Minimum vertex count for targeted pack sub-meshes (relaxes the default 1000-vert cap).
pub const TARGETED_SLOT_MIN_VERTS: u32 = 64;

/// Maximum GPU PBR atlas dimension accepted for body packs (`4096x4096`).
pub const MAX_PACK_TEX_DIM: u32 = 4096;

const MAX_MANIFEST_BYTES: usize = 2 * 1024 * 1024;
const MAX_ASSET_BYTES: usize = 64 * 1024 * 1024;
const MAX_PED_COMPS: usize = 48;

/// GTA VI 32-bit lowercase Jenkins one-at-a-time bone/asset hash (`joaat_lower`).
pub const fn joaat_lower(s: &str) -> u32 {
    let b = s.as_bytes();
    let mut h: u32 = 0;
    let mut i = 0;
    while i < b.len() {
        let mut c = b[i];
        if c >= b'A' && c <= b'Z' {
            c += 32;
        }
        h = h.wrapping_add(c as u32);
        h = h.wrapping_add(h << 10);
        h ^= h >> 6;
        i += 1;
    }
    h = h.wrapping_add(h << 3);
    h ^= h >> 11;
    h = h.wrapping_add(h << 15);
    h
}

/// Safe readable-memory check using `viper::native_vehicle::is_readable`.
#[inline]
fn readable(addr: usize, len: usize) -> bool {
    plausible(addr) && viper::native_vehicle::is_readable(addr, len)
}

#[inline]
fn try_read<T: Copy>(addr: usize) -> Option<T> {
    let size = core::mem::size_of::<T>();
    if !readable(addr, size) {
        return None;
    }
    Some(unsafe { core::ptr::read_unaligned(addr as *const T) })
}

#[inline]
fn try_write<T: Copy>(addr: usize, val: T) -> bool {
    let size = core::mem::size_of::<T>();
    if !plausible(addr) {
        return false;
    }
    let Some(r) = viper_rt::sys::query(addr) else {
        return false;
    };
    if !r.writable() || addr.saturating_add(size) > r.base.saturating_add(r.size) {
        return false;
    }
    unsafe { core::ptr::write_unaligned(addr as *mut T, val) };
    true
}

// =================================================================================================
// SFW `body_pack.json` v1 Manifest & Scanner
// =================================================================================================

/// Swap mode declared in `body_pack.json` (or overridden by user toggle in the menu).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PackMode {
    /// Keep retail GTA VI Head, `FaceEngine` expressions, and strand hair; swap body drawables.
    Hybrid,
    /// Swap full character (head + body).
    Full,
}

impl PackMode {
    pub const fn label(self) -> &'static str {
        match self {
            Self::Hybrid => "Hybrid (Keep Head+Hair)",
            Self::Full => "Full (Head+Body)",
        }
    }

    pub fn parse(s: &str) -> Self {
        if s.eq_ignore_ascii_case("full") {
            Self::Full
        } else {
            Self::Hybrid
        }
    }
}

/// Target character archetype hint declared in `body_pack.json`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PackPedTarget {
    Female,
    Male,
    Any,
}

impl PackPedTarget {
    pub const fn label(self) -> &'static str {
        match self {
            Self::Female => "Female (Lucia)",
            Self::Male => "Male (Jason)",
            Self::Any => "Any Ped",
        }
    }

    pub fn parse(s: &str) -> Self {
        if s.eq_ignore_ascii_case("male") {
            Self::Male
        } else if s.eq_ignore_ascii_case("female") {
            Self::Female
        } else {
            Self::Any
        }
    }
}

/// PBR texture references inside `body_pack.json`.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct PackTextures {
    pub diffuse: Option<String>,
    pub bump: Option<String>,
    pub spec: Option<String>,
    pub atlas_resolution: [u32; 2],
}

/// Optional geometry summary from `body_pack.json`.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct PackStats {
    pub vertex_count: usize,
    pub triangle_count: usize,
    pub bone_count: usize,
}

/// Permissively parsed SFW `body_pack.json` v1 manifest.
/// Extra keys outside the standard SFW schema are silently ignored for full cross-tool compatibility.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BodyPackManifest {
    pub schema_version: u32,
    pub name: String,
    pub mode: PackMode,
    pub ped_target: PackPedTarget,
    pub glb_path: String,
    pub textures: PackTextures,
    pub neck_match_rgb: Option<[u8; 3]>,
    pub neck_match_hex: String,
    pub stats: PackStats,
}

impl BodyPackManifest {
    pub fn parse_json(src: &str, fallback_name: &str) -> Result<Self, String> {
        let root = parse_json(src).map_err(|_| String::from("invalid body_pack.json syntax"))?;
        let schema_version = root.get("schema_version").and_then(JsonVal::as_u32).unwrap_or(1);
        if schema_version != 1 {
            return Err(format!("unsupported body_pack.json schema_version {schema_version}"));
        }

        let explicit_name = root.get("name").and_then(JsonVal::as_str).unwrap_or("").trim();
        let preset_name = root.get("preset_name").and_then(JsonVal::as_str).unwrap_or("").trim();
        let source_pkg = root.get("source_package").and_then(JsonVal::as_str).unwrap_or("").trim();
        let name = if !explicit_name.is_empty() {
            explicit_name.to_string()
        } else if !source_pkg.is_empty() && !preset_name.is_empty() {
            format!("{source_pkg} ({preset_name})")
        } else if !preset_name.is_empty() {
            preset_name.to_string()
        } else if !source_pkg.is_empty() {
            source_pkg.to_string()
        } else {
            fallback_name.to_string()
        };

        let mode = root
            .get("mode")
            .and_then(JsonVal::as_str)
            .map(PackMode::parse)
            .unwrap_or(PackMode::Hybrid);
        let ped_target = root
            .get("ped_target")
            .and_then(JsonVal::as_str)
            .map(PackPedTarget::parse)
            .unwrap_or(PackPedTarget::Any);
        let glb_path = root
            .get("glb_path")
            .and_then(JsonVal::as_str)
            .filter(|s| !s.trim().is_empty())
            .unwrap_or("body.glb")
            .to_string();

        let mut textures = PackTextures::default();
        if let Some(t) = root.get("textures") {
            textures.diffuse = t.get("diffuse").and_then(JsonVal::as_str).map(ToString::to_string);
            textures.bump = t.get("bump").and_then(JsonVal::as_str).map(ToString::to_string);
            textures.spec = t.get("spec").and_then(JsonVal::as_str).map(ToString::to_string);
            if let Some(arr) = t.get("atlas_resolution").and_then(JsonVal::as_arr) {
                if arr.len() >= 2 {
                    if let (Some(w), Some(h)) = (arr[0].as_u32(), arr[1].as_u32()) {
                        textures.atlas_resolution = [w, h];
                    }
                }
            }
        }

        let neck_match_rgb = root
            .get("neck_match_rgb")
            .and_then(JsonVal::as_arr)
            .and_then(|a| {
                if a.len() >= 3 {
                    Some([
                        a[0].as_u32()?.min(255) as u8,
                        a[1].as_u32()?.min(255) as u8,
                        a[2].as_u32()?.min(255) as u8,
                    ])
                } else {
                    None
                }
            });
        let neck_match_hex = match neck_match_rgb {
            Some([r, g, b]) => format!("#{r:02X}{g:02X}{b:02X}"),
            None => String::from("n/a"),
        };

        let mut stats = PackStats::default();
        if let Some(s) = root.get("stats") {
            stats.vertex_count = s.get("vertex_count").and_then(JsonVal::as_usize).unwrap_or(0);
            stats.triangle_count = s.get("triangle_count").and_then(JsonVal::as_usize).unwrap_or(0);
            stats.bone_count = s.get("bone_count").and_then(JsonVal::as_usize).unwrap_or(0);
        }

        Ok(Self {
            schema_version,
            name,
            mode,
            ped_target,
            glb_path,
            textures,
            neck_match_rgb,
            neck_match_hex,
            stats,
        })
    }
}

/// A discovered body pack directory (`<game>\mods\body_packs\<folder_name>\`).
#[derive(Clone, Debug)]
pub struct DiscoveredPack {
    pub folder_name: String,
    pub dir_u16: Vec<u16>,
    pub manifest: BodyPackManifest,
}

impl DiscoveredPack {
    fn resolve_asset_path(&self, rel: &str) -> WidePath {
        let cleaned = rel.replace('/', "\\");
        WidePath::join(&[&self.dir_u16], &cleaned)
    }

    fn load_glb_bytes(&self) -> Result<Vec<u8>, String> {
        let p = self.resolve_asset_path(&self.manifest.glb_path);
        viper_rt::sys::read_file(&p, MAX_ASSET_BYTES)
            .ok_or_else(|| format!("missing GLB file '{}'", self.manifest.glb_path))
    }

    fn load_texture_rgba(&self, rel: Option<&str>) -> Option<(u32, u32, Vec<u8>)> {
        let rel = rel?;
        let p = self.resolve_asset_path(rel);
        let bytes = viper_rt::sys::read_file(&p, MAX_ASSET_BYTES)?;
        let decoded = tex_decode::decode_image_rgba8_max(&bytes, MAX_PACK_TEX_DIM)?;
        let mut flat = Vec::with_capacity(decoded.pixels.len() * 4);
        for px in &decoded.pixels {
            flat.extend_from_slice(px);
        }
        Some((decoded.width, decoded.height, flat))
    }
}

/// Scans `<game>\mods\body_packs\*\body_pack.json` deterministically.
pub fn scan_installed_packs() -> Vec<DiscoveredPack> {
    let exe = viper_rt::sys::exe_dir();
    if exe.is_empty() {
        return Vec::new();
    }
    let root_rel = "mods\\body_packs";
    let root_path = WidePath::join(&[&exe], root_rel);
    let Some(entries) = viper_rt::sys::list_dir(&root_path) else {
        return Vec::new();
    };
    let mut found = Vec::new();
    for entry in entries {
        if !entry.is_dir || entry.name.starts_with('.') {
            continue;
        }
        let sub_rel = format!("{root_rel}\\{}", entry.name);
        let dir_wp = WidePath::join(&[&exe], &sub_rel);
        let dir_u16: Vec<u16> = dir_wp
            .units()
            .iter()
            .copied()
            .take_while(|&u| u != 0)
            .collect();
        let manifest_wp = WidePath::join(&[&dir_u16], "body_pack.json");
        let Some(raw) = viper_rt::sys::read_file(&manifest_wp, MAX_MANIFEST_BYTES) else {
            continue;
        };
        let Ok(text) = core::str::from_utf8(&raw) else {
            continue;
        };
        match BodyPackManifest::parse_json(text, &entry.name) {
            Ok(manifest) => found.push(DiscoveredPack {
                folder_name: entry.name,
                dir_u16,
                manifest,
            }),
            Err(why) => {
                viper::log!("body_packs: skipped {sub_rel} ({why})");
            }
        }
    }
    found.sort_by(|a, b| a.folder_name.cmp(&b.folder_name));
    found
}

// =================================================================================================
// Direct 560+ GTA VI Bone Resolution & Hybrid/Full Component Classifier
// =================================================================================================

/// Statistics from direct 560+ GTA VI bone resolution.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct DirectBoneStats {
    pub total_joints: usize,
    pub direct_hits: usize,
    pub retarget_hits: usize,
    pub unresolved: usize,
}

impl DirectBoneStats {
    pub fn bound_count(&self) -> usize {
        self.direct_hits + self.retarget_hits
    }
}

fn strip_joint_prefix(name: &str) -> &str {
    let s = name.trim();
    if let Some((_, tail)) = s.rsplit_once(':') {
        return tail;
    }
    if let Some((_, tail)) = s.rsplit_once('|') {
        return tail;
    }
    s
}

/// Resolves every joint in a `.glb` asset directly against ALL 560+ GTA VI skeleton bones first
/// (`joaat_lower(joint_name)` -> `has_bone(id)`), falling back to `retarget_joint_name` only when
/// an exact GTA VI bone name isn't present.
///
/// Unlocks fingers (`SKEL_L/R_Finger00..43`), facial (`FB_Jaw`, `FB_L/R_Eyeball`, `FB_Tongue00..03`),
/// and extended GTA VI `1.0.2.1` skeleton bones natively for every community `.glb`!
pub fn resolve_glb_joints_direct<F>(
    joint_names: &[String],
    mut has_bone: F,
) -> (Vec<Option<u32>>, DirectBoneStats)
where
    F: FnMut(u32) -> bool,
{
    let mut ids = Vec::with_capacity(joint_names.len());
    let mut stats = DirectBoneStats {
        total_joints: joint_names.len(),
        ..Default::default()
    };
    for raw in joint_names {
        let exact_id = joaat_lower(raw);
        if has_bone(exact_id) {
            ids.push(Some(exact_id));
            stats.direct_hits += 1;
            continue;
        }
        let stripped = strip_joint_prefix(raw);
        if stripped != raw {
            let stripped_id = joaat_lower(stripped);
            if has_bone(stripped_id) {
                ids.push(Some(stripped_id));
                stats.direct_hits += 1;
                continue;
            }
        }
        if let Some(retargeted) = retarget_joint_name(stripped) {
            if has_bone(retargeted) {
                ids.push(Some(retargeted));
                stats.retarget_hits += 1;
                continue;
            }
        }
        ids.push(None);
        stats.unresolved += 1;
    }
    (ids, stats)
}

/// Semantic role of a live ped component inferred from its bone palette.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ComponentRole {
    /// Head, face, eyes, teeth, ears, or hair (preserved untouched in Hybrid mode!).
    HeadOrHair,
    /// Torso, limbs, hands, or targeted body sub-meshes (swapped in Hybrid & Full modes).
    Body,
    /// Unskinned or auxiliary prop/accessory with no recognized body or head bones.
    Accessory,
}

const HEAD_ONLY_BONE_IDS: &[u32] = &[
    joaat_lower("skel_head"),
    joaat_lower("bm_head"),
    joaat_lower("fb_jaw"),
    joaat_lower("fb_l_eyeball"),
    joaat_lower("fb_r_eyeball"),
    joaat_lower("fb_tongue00"),
    joaat_lower("fb_teeth_root_top"),
    joaat_lower("fb_teeth_root_bot"),
    joaat_lower("earrig_l_canal"),
    joaat_lower("earrig_r_canal"),
    joaat_lower("skel_neck0"),
    joaat_lower("skel_neck1"),
    joaat_lower("skel_neck2"),
];

const BODY_BONE_IDS: &[u32] = &[
    nm::BONE_PELVIS,
    nm::BONE_SPINE0,
    nm::BONE_SPINE1,
    nm::BONE_SPINE2,
    nm::BONE_SPINE3,
    joaat_lower("skel_l_thigh"),
    joaat_lower("skel_r_thigh"),
    joaat_lower("skel_l_calf"),
    joaat_lower("skel_r_calf"),
    joaat_lower("skel_l_clavicle"),
    joaat_lower("skel_r_clavicle"),
    joaat_lower("skel_l_upperarm"),
    joaat_lower("skel_r_upperarm"),
    joaat_lower("skel_l_forearm"),
    joaat_lower("skel_r_forearm"),
    joaat_lower("skel_l_hand"),
    joaat_lower("skel_r_hand"),
];

/// Classifies a ped component slot from its live bone palette and vertex count.
pub fn classify_component_slot(palette: &[u32], vert_count: u32) -> ComponentRole {
    let mut has_head = false;
    let mut has_body = false;
    for &id in palette {
        if BODY_BONE_IDS.contains(&id) {
            has_body = true;
            break;
        }
        if HEAD_ONLY_BONE_IDS.contains(&id) {
            has_head = true;
        }
    }
    if has_body {
        ComponentRole::Body
    } else if has_head {
        ComponentRole::HeadOrHair
    } else if vert_count >= TARGETED_SLOT_MIN_VERTS && !palette.is_empty() {
        ComponentRole::Body
    } else {
        ComponentRole::Accessory
    }
}

/// Computes the exact component indices to keep visible (`hide_ped_components_keep`) for `mode`.
pub fn compute_keep_indices(
    roles: &[(usize, ComponentRole)],
    hosts_used: &[usize],
    mode: PackMode,
) -> Vec<usize> {
    let mut keep = Vec::new();
    for &h in hosts_used {
        if !keep.contains(&h) {
            keep.push(h);
        }
    }
    if mode == PackMode::Hybrid {
        for &(idx, role) in roles {
            if role == ComponentRole::HeadOrHair && !keep.contains(&idx) {
                keep.push(idx);
            }
        }
    }
    keep.sort_unstable();
    keep
}

// =================================================================================================
// Wardrobe-Rebuild Watchdog (pure testable state machine)
// =================================================================================================

/// FNV-1a 64-bit signature of a ped's currently worn drawables (`comp_count`, HD/MID drawables,
/// hidden mask). Changes immediately whenever outfits/clothes are changed!
pub fn hash_body_signature(comp_count: usize, drw_ptrs: &[usize], hidden_mask: [u32; 2]) -> u64 {
    let mut h: u64 = 0xCBF2_9CE4_8422_2325;
    let mix = |h: &mut u64, v: u64| {
        *h ^= v;
        *h = h.wrapping_mul(0x0000_0100_0000_01B3);
    };
    mix(&mut h, comp_count as u64);
    mix(&mut h, ((hidden_mask[1] as u64) << 32) | (hidden_mask[0] as u64));
    for &p in drw_ptrs {
        mix(&mut h, p as u64);
    }
    h
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WatchdogDecision {
    Healthy,
    RebindNow,
    BackoffWait,
}

#[derive(Clone, Copy, Debug, Default)]
pub struct WatchdogState {
    pub last_sig: u64,
    pub reapply_count: u32,
    pub consecutive_failures: u32,
    pub last_attempt_ms: u64,
}

impl WatchdogState {
    pub fn evaluate(
        &mut self,
        swap_present: bool,
        swap_live: bool,
        cur_sig: u64,
        now_ms: u64,
    ) -> WatchdogDecision {
        if swap_present && swap_live && cur_sig != 0 && cur_sig == self.last_sig {
            self.consecutive_failures = 0;
            return WatchdogDecision::Healthy;
        }
        let min_gap_ms: u64 = match self.consecutive_failures {
            0 => 0,
            1 => 250,
            2 => 600,
            _ => 1500,
        };
        if min_gap_ms > 0 && now_ms.saturating_sub(self.last_attempt_ms) < min_gap_ms {
            return WatchdogDecision::BackoffWait;
        }
        self.last_attempt_ms = now_ms;
        WatchdogDecision::RebindNow
    }

    pub fn note_success(&mut self, sig: u64, was_reapply: bool) {
        self.last_sig = sig;
        self.consecutive_failures = 0;
        if was_reapply {
            self.reapply_count = self.reapply_count.saturating_add(1);
        }
    }

    pub fn note_failure(&mut self) {
        self.consecutive_failures = self.consecutive_failures.saturating_add(1);
    }
}

// =================================================================================================
// Live GPU Swap Handle (`HostPatch` + `PedPackSwap`) & `BodyPackManager`
// =================================================================================================

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TargetSlot {
    Lucia = 0,
    Jason = 1,
    NearestNpc = 2,
}

impl TargetSlot {
    pub const ALL: [Self; 3] = [Self::Lucia, Self::Jason, Self::NearestNpc];

    pub const fn label(self) -> &'static str {
        match self {
            Self::Lucia => "Lucia",
            Self::Jason => "Jason",
            Self::NearestNpc => "Nearest NPC",
        }
    }

    pub const fn index(self) -> usize {
        self as usize
    }
}

struct HostPatch {
    vb_cpu: usize,
    vb_backup: Vec<u8>,
    md_cpu: usize,
    md_backup: Vec<u8>,
    vcl: usize,
    vcl_offsets: [u32; 52],
    vcl_count: u32,
    meshlet_data: usize,
    md_header: u64,
    installed_header: u64,
    installed_vb_head: [u8; 64],
}

impl HostPatch {
    fn live(&self) -> bool {
        let Some(hdr) = try_read::<u64>(self.meshlet_data + nm::MD_HEADER) else {
            return false;
        };
        if hdr != self.installed_header {
            return false;
        }
        let Some(head) = try_read::<[u8; 64]>(self.vb_cpu) else {
            return false;
        };
        head == self.installed_vb_head
    }

    fn restore(&self) {
        if !self.live() {
            return;
        }
        unsafe {
            core::ptr::copy_nonoverlapping(
                self.vb_backup.as_ptr(),
                self.vb_cpu as *mut u8,
                self.vb_backup.len(),
            );
            core::ptr::copy_nonoverlapping(
                self.md_backup.as_ptr(),
                self.md_cpu as *mut u8,
                self.md_backup.len(),
            );
        }
        for ch in 0..52 {
            let _ = try_write(self.vcl + nm::VCL_OFFSETS + ch * 4, self.vcl_offsets[ch]);
        }
        let _ = try_write(self.vcl + nm::VCL_VERT_COUNT, self.vcl_count);
        let _ = try_write(self.meshlet_data + nm::MD_HEADER, self.md_header);
    }
}

struct LoadedPackAssets {
    folder_name: String,
    asset: GlbAsset,
    tex_diffuse: Option<RuntimeTexture>,
    tex_bump: Option<RuntimeTexture>,
    tex_spec: Option<RuntimeTexture>,
    pbr_count: u8,
}

struct PedPackSwap {
    ped_addr: usize,
    parts: Vec<HostPatch>,
    host_sgs: Vec<usize>,
    sga_bufs: Vec<(usize, &'static str)>,
    shader_guard: crate::shader_restore::ShaderSlotGuard,
    comp_guard: Option<PedComponentGuard>,
    orig_palette_ptr: usize,
    orig_pal_ids: Option<Vec<u32>>,
    palmap_backup: Vec<(usize, Vec<u16>)>,
    tex_backup: ShaderTextureBackup,
    tex_bound: bool,
    bone_stats: DirectBoneStats,
    swapped_verts: usize,
    swapped_tris: usize,
}

impl PedPackSwap {
    fn is_live(&self) -> bool {
        !self.parts.is_empty() && self.parts.iter().all(HostPatch::live)
    }

    fn restore_if_live(&mut self) {
        for &sg in &self.host_sgs {
            ped_tex::clear_pack_sg(sg);
        }
        if self.is_live() {
            for p in &self.parts {
                p.restore();
            }
            if let Some(ref orig_ids) = self.orig_pal_ids {
                if readable(self.orig_palette_ptr, orig_ids.len() * 4) {
                    for (k, &id) in orig_ids.iter().enumerate() {
                        let _ = try_write(self.orig_palette_ptr + k * 4, id);
                    }
                }
            }
            for (pmap, orig) in &self.palmap_backup {
                if readable(*pmap, orig.len() * 2) {
                    for (k, &bi) in orig.iter().enumerate() {
                        let _ = try_write(*pmap + k * 2, bi);
                    }
                }
            }
            if !self.sga_bufs.is_empty() {
                let _ = crate::sga_flush::flush_buffers(&self.sga_bufs, "body_pack_restore");
            }
            let _ = self.shader_guard.restore();
            if let Some(ref guard) = self.comp_guard {
                restore_ped_components(guard);
            }
        } else {
            self.shader_guard.discard();
        }
        self.sga_bufs.clear();
        self.tex_backup.slots.clear();
        self.parts.clear();
        self.host_sgs.clear();
        self.comp_guard = None;
    }
}

fn ped_model_key(ped_addr: usize) -> u64 {
    let Some(arch) = try_read::<usize>(ped_addr + 0x20) else {
        return 0;
    };
    if !plausible(arch) {
        return 0;
    }
    try_read::<u64>(arch + 0x60).unwrap_or(0)
}

fn read_worn_body_signature(ped: &Ped<'_>) -> u64 {
    let dh = ped_draw_handler(ped);
    if !plausible(dh) {
        return 0;
    }
    let rds = render_data_ptrs(dh);
    let Some(&rd_ptr) = rds.first() else {
        return 0;
    };
    let comp_count = try_read::<u32>(rd_ptr + nm::RD_COMP_COUNT).unwrap_or(0) as usize;
    if comp_count == 0 || comp_count > MAX_PED_COMPS {
        return 0;
    }
    let entries_ptr = try_read::<usize>(rd_ptr + nm::RD_COMP_ENTRIES).unwrap_or(0);
    if !plausible(entries_ptr) {
        return 0;
    }
    let hidden = try_read::<[u32; 2]>(rd_ptr + nm::RD_HIDDEN_MASK).unwrap_or([0; 2]);
    let mut ptrs = Vec::with_capacity(comp_count * 2);
    for i in 0..comp_count {
        let entry = entries_ptr + i * nm::COMP_ENTRY_STRIDE;
        ptrs.push(try_read::<usize>(entry + nm::COMP_DRW_HD).unwrap_or(0));
        ptrs.push(try_read::<usize>(entry + nm::COMP_DRW_MID).unwrap_or(0));
    }
    hash_body_signature(comp_count, &ptrs, hidden)
}

fn install_pack_on_ped(
    ped: &Ped<'_>,
    loaded: &LoadedPackAssets,
    mode: PackMode,
) -> Option<PedPackSwap> {
    let ped_addr = ped.entity().address();
    let dh = ped_draw_handler(ped);
    let skel = ped_skeleton(ped);
    if !plausible(dh) || !plausible(skel) {
        return None;
    }
    let rds = render_data_ptrs(dh);
    let &rd_ptr = rds.first()?;
    let comp_count = try_read::<u32>(rd_ptr + nm::RD_COMP_COUNT).unwrap_or(0) as usize;
    if comp_count == 0 || comp_count > MAX_PED_COMPS {
        return None;
    }
    let entries_ptr = try_read::<usize>(rd_ptr + nm::RD_COMP_ENTRIES).unwrap_or(0);
    if !plausible(entries_ptr) {
        return None;
    }

    let asset = &loaded.asset;
    if asset.positions.is_empty() || asset.indices.len() < 3 {
        return None;
    }

    // 1. Direct 560+ GTA VI bone resolution (joaat_lower first, retarget fallback).
    let (joint_ids, bone_stats) = resolve_glb_joints_direct(&asset.joint_names, |id| {
        skeleton_bone_index(skel, id).is_some()
    });
    let nj = joint_ids.len().max(1);
    let pelvis_idx = skeleton_bone_index(skel, nm::BONE_PELVIS).map(|i| i as usize);
    let targets: Vec<Option<usize>> = joint_ids
        .iter()
        .map(|opt| {
            opt.and_then(|id| skeleton_bone_index(skel, id))
                .map(|i| i as usize)
                .or(pelvis_idx)
        })
        .collect();

    let parents = viper::bone_rig::skeleton_parents(skel);
    let binds = viper::bone_rig::bind_object_positions(skel);
    let glb_joints = glb_joint_positions(asset);

    let mut pairs: Vec<([f32; 3], [f32; 3])> = Vec::new();
    for (j, &bidx_opt) in targets.iter().enumerate() {
        if joint_ids.get(j).copied().flatten().is_some() {
            if let (Some(&gp), Some(bidx)) = (glb_joints.get(j), bidx_opt) {
                if let Some(Some(bp)) = binds.get(bidx).copied() {
                    pairs.push((gp, bp));
                }
            }
        }
    }
    let map = GlbToBind::fit(&pairs).unwrap_or(GlbToBind {
        axis: [0, 1, 2],
        sign: [1.0, 1.0, 1.0],
        scale: 1.0,
        t: [0.0; 3],
        err: 0.0,
    });

    // 2. Inspect live ped components, classify HeadOrHair vs Body, and collect viable hosts.
    struct Cand {
        idx: usize,
        model: usize,
        gd: viper::native_mesh::GeometryDesc,
        vcl: usize,
        vert_cap: u32,
        map: Vec<u16>,
        cost: Vec<f32>,
        sgs: Vec<usize>,
    }

    let mut roles: Vec<(usize, ComponentRole)> = Vec::with_capacity(comp_count);
    let mut cands: Vec<Cand> = Vec::new();

    for i in 0..comp_count {
        let entry = entries_ptr + i * nm::COMP_ENTRY_STRIDE;
        let drw = [nm::COMP_DRW_HD, nm::COMP_DRW_MID, nm::COMP_DRW_LOW]
            .into_iter()
            .filter_map(|off| try_read::<usize>(entry + off))
            .find(|&p| plausible(p))
            .unwrap_or(0);
        if !plausible(drw) {
            continue;
        }
        let lod0 = try_read::<usize>(drw + nm::DRAWABLE_LODS).unwrap_or(0);
        let models = if plausible(lod0) {
            try_read::<usize>(lod0 + nm::LOD_MODELS).unwrap_or(0)
        } else {
            0
        };
        let model = if plausible(models) {
            try_read::<usize>(models).unwrap_or(0)
        } else {
            0
        };
        if !plausible(model) {
            continue;
        }
        let Some(md) = inspect_model(model) else {
            continue;
        };
        if md.geom_count == 0 {
            continue;
        }
        let geoms = try_read::<usize>(model + nm::MODEL_GEOMS).unwrap_or(0);
        let geom = if plausible(geoms) {
            try_read::<usize>(geoms).unwrap_or(0)
        } else {
            0
        };
        let Some(gd) = inspect_geometry(geom) else {
            continue;
        };
        let vcl = try_read::<usize>(gd.vb + nm::VB_CHANNEL_LAYOUT).unwrap_or(0);
        if !plausible(vcl) || !plausible(gd.meshlet_data) || !plausible(gd.meshlet_buf) {
            continue;
        }
        let vert_cap = try_read::<u32>(vcl + nm::VCL_VERT_COUNT).unwrap_or(0) >> 10;
        let pal = model_palette(model);
        let role = classify_component_slot(&pal, vert_cap);
        roles.push((i, role));

        if mode == PackMode::Hybrid && role == ComponentRole::HeadOrHair {
            continue;
        }
        if vert_cap < TARGETED_SLOT_MIN_VERTS || pal.is_empty() {
            continue;
        }
        let st20 = try_read::<u8>(vcl + nm::VCL_STRIDES + 20).unwrap_or(0);
        if st20 == 4 && pal.len() > 256 {
            continue;
        }

        let (m, _) = map_to_palette(skel, &pal, &targets, &parents, &binds);
        let cost: Vec<f32> = targets
            .iter()
            .map(|t| map_to_palette(skel, &pal, core::slice::from_ref(t), &parents, &binds).1)
            .collect();
        let mut sgs = Vec::new();
        for sg_off in [nm::COMP_SG_HD, nm::COMP_SG_MID, nm::COMP_SG_LOW] {
            if let Some(sgp) = try_read::<usize>(entry + sg_off) {
                if plausible(sgp) && !sgs.contains(&sgp) {
                    sgs.push(sgp);
                }
            }
        }
        if let Some(drw_sg) = try_read::<usize>(drw + nm::DRAWABLE_SHADER_GROUP) {
            if plausible(drw_sg) && !sgs.contains(&drw_sg) {
                sgs.push(drw_sg);
            }
        }
        cands.push(Cand {
            idx: i,
            model,
            gd,
            vcl,
            vert_cap,
            map: m,
            cost,
            sgs,
        });
    }

    if cands.is_empty() {
        return None;
    }

    // 3. Single-host own_palette optimization when the roomiest body host covers all needed bones.
    let needed_ids: Vec<u32> = joint_ids
        .iter()
        .map(|opt| opt.unwrap_or(nm::BONE_PELVIS))
        .collect();
    let mut unique_pal = needed_ids.clone();
    unique_pal.sort_unstable();
    unique_pal.dedup();

    let mut single_own_pal: Option<(usize, usize, Vec<u32>, Vec<u16>, Vec<u16>)> = None;
    let mut preferred_single_ci: Option<usize> = None;
    if let Some((best_ci, best_cand)) = cands
        .iter()
        .enumerate()
        .filter(|(_, c)| (c.vert_cap as usize) >= asset.positions.len())
        .max_by_key(|(_, c)| c.vert_cap)
    {
        let orig_pal = model_palette(best_cand.model);
        if orig_pal.len() >= unique_pal.len() && !unique_pal.is_empty() {
            let orig_u16: Vec<u16> = orig_pal
                .iter()
                .map(|&id| skeleton_bone_index(skel, id).unwrap_or(-1) as u16)
                .collect();
            let own_u16: Vec<u16> = unique_pal
                .iter()
                .map(|&id| skeleton_bone_index(skel, id).unwrap_or(0) as u16)
                .collect();
            preferred_single_ci = Some(best_ci);
            single_own_pal = Some((best_cand.idx, best_cand.model, unique_pal.clone(), orig_u16, own_u16));
        }
    }
    if let Some(best_ci) = preferred_single_ci {
        cands[best_ci].map = needed_ids
            .iter()
            .map(|id| unique_pal.iter().position(|p| p == id).unwrap_or(0) as u16)
            .collect();
        cands[best_ci].cost = vec![0.0f32; nj];
    }

    // 4. Vertex-space attributes & triangle host assignment.
    let n = asset.positions.len();
    let vs: Vec<[f32; 3]> = asset
        .positions
        .iter()
        .map(|&p| bind_to_vertex_space(map.apply(p)))
        .collect();
    let nvs: Vec<[f32; 3]> = (0..n)
        .map(|i| map.apply_dir(asset.normals.get(i).copied().unwrap_or([0.0, 1.0, 0.0])))
        .collect();
    let mut wsorted: Vec<([f32; 4], [u16; 4])> = Vec::with_capacity(n);
    for i in 0..n {
        let w = asset.weights.get(i).copied().unwrap_or([1.0, 0.0, 0.0, 0.0]);
        let j = asset.joints.get(i).copied().unwrap_or([0; 4]);
        let mut order = [0usize, 1, 2, 3];
        order.sort_by(|&a, &b| w[b].partial_cmp(&w[a]).unwrap_or(core::cmp::Ordering::Equal));
        let mut ws = order.map(|k| w[k]);
        let js = order.map(|k| j[k]);
        if ws[0] <= 0.0 {
            ws = [1.0, 0.0, 0.0, 0.0];
        }
        wsorted.push((ws, js));
    }

    let has_tex = loaded.tex_diffuse.is_some();
    let palette = (!has_tex && !asset.colors.is_empty()).then(|| build_color_palette(&asset.colors));
    let uvs: Vec<[f32; 2]> = match palette.as_ref() {
        Some((_, slots)) => slots.iter().map(|&k| [(k as f32 + 0.5) / 256.0, 0.5]).collect(),
        None => asset.uvs.clone(),
    };
    let flip = map.mirrors();

    let caps: Vec<f32> = cands.iter().map(|c| c.vert_cap as f32).collect();
    let max_cap = caps.iter().copied().fold(1.0f32, f32::max);
    let mut tri_host: Vec<usize> = Vec::with_capacity(asset.indices.len() / 3);
    for t in asset.indices.chunks_exact(3) {
        if let Some(best_ci) = preferred_single_ci {
            tri_host.push(best_ci);
            continue;
        }
        let mut best = (f32::MAX, 0usize);
        for (ci, c) in cands.iter().enumerate() {
            let mut worst = 0.0f32;
            for &v in t {
                let (ws, js) = wsorted[v as usize];
                for k in 0..4 {
                    if ws[k] > 0.0 {
                        worst = worst.max(c.cost.get(js[k] as usize).copied().unwrap_or(1e9));
                    }
                }
            }
            let score = worst - 0.5 * caps[ci] / max_cap;
            if score < best.0 {
                best = (score, ci);
            }
        }
        tri_host.push(best.1);
    }

    // 5. Build and patch in-place `0x4042` SoA VB + Morton GPU `MeshletData`.
    let mut parts: Vec<HostPatch> = Vec::new();
    let mut hosts_used: Vec<usize> = Vec::new();
    let mut sgs_all: Vec<usize> = Vec::new();
    let mut swapped_verts = 0usize;
    let mut swapped_tris = 0usize;

    for (ci, cand) in cands.iter().enumerate() {
        let tris: Vec<[u32; 3]> = asset
            .indices
            .chunks_exact(3)
            .zip(&tri_host)
            .filter(|(_, &h)| h == ci)
            .map(|(t, _)| [t[0], t[1], t[2]])
            .collect();
        if tris.is_empty() {
            continue;
        }
        let mut remap: BTreeMap<u32, u32> = BTreeMap::new();
        let mut order: Vec<u32> = Vec::new();
        let mut local_idx: Vec<u32> = Vec::with_capacity(tris.len() * 3);
        for t in &tris {
            let tt = if flip { [t[0], t[2], t[1]] } else { *t };
            for v in tt {
                let id = *remap.entry(v).or_insert_with(|| {
                    order.push(v);
                    (order.len() - 1) as u32
                });
                local_idx.push(id);
            }
        }
        let sub = |i: &u32| *i as usize;
        let p_vs: Vec<[f32; 3]> = order.iter().map(|i| vs[sub(i)]).collect();
        let p_n: Vec<[f32; 3]> = order.iter().map(|i| nvs[sub(i)]).collect();
        let p_uv: Vec<[f32; 2]> = order
            .iter()
            .map(|i| uvs.get(sub(i)).copied().unwrap_or([0.0, 0.0]))
            .collect();
        let p_col: Vec<[u8; 4]> = order
            .iter()
            .map(|i| asset.colors.get(sub(i)).copied().unwrap_or([255, 255, 255, 255]))
            .collect();
        let p_w: Vec<[f32; 4]> = order.iter().map(|i| wsorted[sub(i)].0).collect();
        let p_idx: Vec<[u16; 4]> = order
            .iter()
            .map(|i| wsorted[sub(i)].1.map(|j| cand.map.get(j as usize).copied().unwrap_or(0)))
            .collect();

        let Some(tpl) = (unsafe { SoaTemplate::from_live(cand.gd.vdecl, cand.gd.vb) }) else {
            for p in parts.drain(..) {
                p.restore();
            }
            return None;
        };
        let Some(built) = build_native_vb(&tpl, &p_vs, &p_n, &p_uv, &p_col, &p_idx, &p_w) else {
            for p in parts.drain(..) {
                p.restore();
            }
            return None;
        };
        let mut packed = asset.clone();
        packed.positions = p_vs;
        packed.indices = local_idx;
        sort_triangles_spatially(&packed.positions, &mut packed.indices);
        let pack = NativeMeshPack::from_glb(&packed, |_| 0);
        let Some((md_words, md_hdr)) = build_rage_meshlet_buf(&pack) else {
            for p in parts.drain(..) {
                p.restore();
            }
            return None;
        };
        let md_bytes =
            unsafe { core::slice::from_raw_parts(md_words.as_ptr() as *const u8, md_words.len() * 4) };

        let n0 = cand.vert_cap as usize;
        let mut vb_len = 128usize;
        for ch in 0..52usize {
            if (cand.gd.attr_mask & (1u64 << ch)) != 0 {
                let off = try_read::<u32>(cand.vcl + nm::VCL_OFFSETS + ch * 4).unwrap_or(0) as usize;
                let st = try_read::<u8>(cand.vcl + nm::VCL_STRIDES + ch).unwrap_or(0) as usize;
                vb_len = vb_len.max(off + st * n0);
            }
        }
        let md_cpu = try_read::<usize>(cand.gd.meshlet_buf + nm::SGA_BUF_CPU_PTR).unwrap_or(0);
        let md_len =
            try_read::<u32>(cand.gd.meshlet_buf + nm::SGA_BUF_ELEM_COUNT).unwrap_or(0) as usize * 4;
        if built.bytes.len() > vb_len
            || md_bytes.len() > md_len
            || !plausible(md_cpu)
            || !plausible(cand.gd.vb_gpu_addr)
        {
            for p in parts.drain(..) {
                p.restore();
            }
            return None;
        }

        let mut vcl_offsets = [0u32; 52];
        for ch in 0..52 {
            vcl_offsets[ch] = try_read::<u32>(cand.vcl + nm::VCL_OFFSETS + ch * 4).unwrap_or(0);
        }
        let vcl_count = try_read::<u32>(cand.vcl + nm::VCL_VERT_COUNT).unwrap_or(0);
        let mut installed_vb_head = [0u8; 64];
        let head_n = built.bytes.len().min(64);
        installed_vb_head[..head_n].copy_from_slice(&built.bytes[..head_n]);

        let patch = HostPatch {
            vb_cpu: cand.gd.vb_gpu_addr,
            vb_backup: unsafe {
                core::slice::from_raw_parts(cand.gd.vb_gpu_addr as *const u8, vb_len)
            }
            .to_vec(),
            md_cpu,
            md_backup: unsafe { core::slice::from_raw_parts(md_cpu as *const u8, md_len) }.to_vec(),
            vcl: cand.vcl,
            vcl_offsets,
            vcl_count,
            meshlet_data: cand.gd.meshlet_data,
            md_header: cand.gd.meshlet_header,
            installed_header: md_hdr,
            installed_vb_head,
        };
        unsafe {
            core::ptr::copy_nonoverlapping(
                built.bytes.as_ptr(),
                cand.gd.vb_gpu_addr as *mut u8,
                built.bytes.len(),
            );
            core::ptr::copy_nonoverlapping(md_bytes.as_ptr(), md_cpu as *mut u8, md_bytes.len());
        }
        for ch in 0..52 {
            if built.channel_offsets[ch] != 0 {
                let _ = try_write(
                    cand.vcl + nm::VCL_OFFSETS + ch * 4,
                    built.channel_offsets[ch],
                );
            }
        }
        let _ = try_write(
            cand.vcl + nm::VCL_VERT_COUNT,
            (built.vert_count << 10) | (vcl_count & 0x3FF),
        );
        let _ = try_write(cand.gd.meshlet_data + nm::MD_HEADER, md_hdr);

        parts.push(patch);
        hosts_used.push(cand.idx);
        swapped_verts += order.len();
        swapped_tris += tris.len();
        for &sg in &cand.sgs {
            if !sgs_all.contains(&sg) {
                sgs_all.push(sg);
            }
        }
    }

    if parts.is_empty() {
        return None;
    }

    // 6. Patch single-host own_palette + cached palette maps cleanly.
    let mut orig_palette_ptr = 0usize;
    let mut orig_pal_ids: Option<Vec<u32>> = None;
    let mut palmap_backup: Vec<(usize, Vec<u16>)> = Vec::new();
    if let Some((comp_idx, model, pal, orig_u16, own_u16)) = single_own_pal {
        if hosts_used.contains(&comp_idx) && plausible(model) {
            orig_palette_ptr = try_read::<usize>(model + MODEL_BONE_PALETTE).unwrap_or(0);
            let pmaps = find_cached_palette_maps_for_want(dh, &orig_u16);
            for &m in &pmaps {
                if readable(m, own_u16.len() * 2) {
                    let mut orig = Vec::with_capacity(own_u16.len());
                    for k in 0..own_u16.len() {
                        orig.push(try_read::<u16>(m + k * 2).unwrap_or(0));
                    }
                    for (k, &bi) in own_u16.iter().enumerate() {
                        let _ = try_write(m + k * 2, bi);
                    }
                    palmap_backup.push((m, orig));
                }
            }
            if readable(orig_palette_ptr, pal.len() * 4) {
                let mut saved = Vec::with_capacity(pal.len());
                for k in 0..pal.len() {
                    saved.push(try_read::<u32>(orig_palette_ptr + k * 4).unwrap_or(0));
                }
                for (k, &id) in pal.iter().enumerate() {
                    let _ = try_write(orig_palette_ptr + k * 4, id);
                }
                orig_pal_ids = Some(saved);
            }
        }
    }

    // 7. Flush patched VB/Meshlet buffers to GPU (Vodka/Darner upload), pin original shader
    //    texture slots before binding custom PBR textures, and hide superseded body components
    //    while keeping retail Head/Face/Hair in Hybrid mode!
    let (sga_bufs, _) = crate::sga_flush::flush_ped_components(ped, &hosts_used, "body_pack");
    let mut shader_guard = crate::shader_restore::ShaderSlotGuard::default();
    shader_guard.capture_groups(&sgs_all, &crate::shader_restore::PED_SAMPLER_HASHES);
    let keep = compute_keep_indices(&roles, &hosts_used, mode);
    let comp_guard = hide_ped_components_keep(ped, &keep);

    viper::log!(
        "body_packs: installed '{}' on ped={:#x} mode={:?} hosts={:?} keep={:?} verts={} tris={} bones={}/{}",
        loaded.folder_name,
        ped_addr,
        mode,
        hosts_used,
        keep,
        swapped_verts,
        swapped_tris,
        bone_stats.bound_count(),
        bone_stats.total_joints,
    );

    Some(PedPackSwap {
        ped_addr,
        parts,
        host_sgs: sgs_all,
        sga_bufs,
        shader_guard,
        comp_guard,
        orig_palette_ptr,
        orig_pal_ids,
        palmap_backup,
        tex_backup: ShaderTextureBackup::default(),
        tex_bound: false,
        bone_stats,
        swapped_verts,
        swapped_tris,
    })
}

fn tick_swap_textures(g: &Game<'_>, swap: &mut PedPackSwap, loaded: &LoadedPackAssets) {
    if swap.tex_bound {
        return;
    }
    let Some(diff_rt) = loaded.tex_diffuse else {
        swap.tex_bound = true;
        return;
    };
    if !diff_rt.is_ready(g)
        || loaded.tex_bump.is_some_and(|t| !t.is_ready(g))
        || loaded.tex_spec.is_some_and(|t| !t.is_ready(g))
    {
        return;
    }
    let Some(diff_ptr) = resolve_runtime_texture_ptr(g, diff_rt) else {
        return;
    };
    let bump_ptr = loaded
        .tex_bump
        .and_then(|t| resolve_runtime_texture_ptr(g, t))
        .unwrap_or(0);
    let spec_ptr = loaded
        .tex_spec
        .and_then(|t| resolve_runtime_texture_ptr(g, t))
        .unwrap_or(0);

    let bindings = TextureBindings {
        diffuse: Some(diff_ptr),
        bump: (bump_ptr != 0).then_some(bump_ptr),
        spec: (spec_ptr != 0).then_some(spec_ptr),
    };
    for &sg in &swap.host_sgs {
        let _ = bind_shader_group_textures(sg, bindings, &mut swap.tex_backup);
        let _ = bind_shader_group_texture_hashes(sg, &[HASH_ALT_DIFFUSE], diff_ptr, &mut swap.tex_backup);
        ped_tex::set_pack_sg(sg, diff_ptr, bump_ptr, spec_ptr);
        ped_tex::apply(sg, diff_ptr, bump_ptr, spec_ptr);
    }
    let _ = swap.shader_guard.snapshot_bound();
    swap.tex_bound = true;
}

struct ActiveSlot {
    pack_folder: String,
    mode: PackMode,
    pinned_npc_addr: usize,
    neck_hex: String,
    swap: Option<PedPackSwap>,
    watchdog: WatchdogState,
}

/// Live diagnostics snapshot for the in-game `Body Packs` menu.
#[derive(Clone, Debug, Default)]
pub struct PackDiagnostics {
    pub discovered_count: usize,
    pub active_slots: usize,
    pub total_watchdog_reapplies: u32,
    pub primary_summary: String,
    pub primary_detail: String,
}

pub struct BodyPackManager {
    packs: Vec<DiscoveredPack>,
    cache: Vec<LoadedPackAssets>,
    slots: [Option<ActiveSlot>; 3],
    pub full_mode: bool,
    scanned_once: bool,
    last_tick_ms: u64,
}

impl BodyPackManager {
    pub fn new() -> Self {
        Self {
            packs: Vec::new(),
            cache: Vec::new(),
            slots: [None, None, None],
            full_mode: false,
            scanned_once: false,
            last_tick_ms: 0,
        }
    }

    pub fn effective_mode(&self) -> PackMode {
        if self.full_mode {
            PackMode::Full
        } else {
            PackMode::Hybrid
        }
    }

    pub fn rescan(&mut self) -> usize {
        self.packs = scan_installed_packs();
        self.scanned_once = true;
        viper::log!("body_packs: scanned {} pack(s) in mods\\body_packs", self.packs.len());
        self.packs.len()
    }

    pub fn ensure_scanned(&mut self) {
        if !self.scanned_once {
            self.rescan();
        }
    }

    pub fn packs(&self) -> &[DiscoveredPack] {
        &self.packs
    }

    pub fn active_folder_for(&self, slot: TargetSlot) -> Option<&str> {
        self.slots[slot.index()].as_ref().map(|s| s.pack_folder.as_str())
    }

    pub fn has_active(&self) -> bool {
        self.slots.iter().any(Option::is_some)
    }

    fn ensure_loaded(&mut self, g: &Game<'_>, pack_idx: usize) -> Result<usize, String> {
        let pack = self
            .packs
            .get(pack_idx)
            .ok_or_else(|| String::from("invalid pack index"))?
            .clone();
        if let Some(ci) = self.cache.iter().position(|c| c.folder_name == pack.folder_name) {
            return Ok(ci);
        }

        let glb_bytes = pack.load_glb_bytes()?;
        let asset = GlbAsset::from_bytes(&glb_bytes)
            .map_err(|_| format!("failed to parse GLB '{}'", pack.manifest.glb_path))?;

        let mut pbr_count = 0u8;
        let tex_diffuse = pack
            .load_texture_rgba(pack.manifest.textures.diffuse.as_deref())
            .and_then(|(w, h, rgba)| {
                let name = format!("mr_bp_{}_d", pack.folder_name);
                g.create_texture(&name, w, h, &rgba).ok()
            })
            .inspect(|_| pbr_count += 1);
        let tex_bump = pack
            .load_texture_rgba(pack.manifest.textures.bump.as_deref())
            .and_then(|(w, h, rgba)| {
                let name = format!("mr_bp_{}_n", pack.folder_name);
                g.create_texture(&name, w, h, &rgba).ok()
            })
            .inspect(|_| pbr_count += 1);
        let tex_spec = pack
            .load_texture_rgba(pack.manifest.textures.spec.as_deref())
            .and_then(|(w, h, rgba)| {
                let name = format!("mr_bp_{}_s", pack.folder_name);
                g.create_texture(&name, w, h, &rgba).ok()
            })
            .inspect(|_| pbr_count += 1);

        self.cache.push(LoadedPackAssets {
            folder_name: pack.folder_name,
            asset,
            tex_diffuse,
            tex_bump,
            tex_spec,
            pbr_count,
        });
        Ok(self.cache.len() - 1)
    }

    pub fn apply_pack(
        &mut self,
        g: &Game<'_>,
        pack_idx: usize,
        target: TargetSlot,
    ) -> Result<String, String> {
        // Ensure `ped_tex` per-draw hook is active (safe no-op if already installed).
        let _ = ped_tex::install();

        let pack = self
            .packs
            .get(pack_idx)
            .ok_or_else(|| String::from("pack index out of range"))?
            .clone();
        let mode = self.effective_mode();
        let ci = self.ensure_loaded(g, pack_idx)?;

        self.clear_slot(target);

        let mut pinned_npc_addr = 0usize;
        if target == TargetSlot::NearestNpc {
            if let Some(npc) = find_nearest_npc(g) {
                pinned_npc_addr = npc.entity().address();
            } else {
                return Err(String::from("no live nearby NPC found within 15 m"));
            }
        }

        let mut slot_rec = ActiveSlot {
            pack_folder: pack.folder_name.clone(),
            mode,
            pinned_npc_addr,
            neck_hex: pack.manifest.neck_match_hex.clone(),
            swap: None,
            watchdog: WatchdogState::default(),
        };

        let now_ms = g.now_ms();
        if let Some(ped) = resolve_target_ped(g, target, pinned_npc_addr) {
            let sig = read_worn_body_signature(&ped);
            if let Some(mut sw) = install_pack_on_ped(&ped, &self.cache[ci], mode) {
                tick_swap_textures(g, &mut sw, &self.cache[ci]);
                slot_rec.watchdog.note_success(sig, false);
                slot_rec.swap = Some(sw);
            } else {
                slot_rec.watchdog.last_attempt_ms = now_ms;
                slot_rec.watchdog.note_failure();
            }
        }

        let status = if let Some(ref sw) = slot_rec.swap {
            format!(
                "Applied '{}' to {} ({}, {}v, {}/{} bones)",
                pack.folder_name,
                target.label(),
                mode.label(),
                sw.swapped_verts,
                sw.bone_stats.bound_count(),
                sw.bone_stats.total_joints,
            )
        } else {
            format!(
                "Queued '{}' for {} (waiting for live character)",
                pack.folder_name,
                target.label()
            )
        };
        self.slots[target.index()] = Some(slot_rec);
        Ok(status)
    }

    pub fn clear_slot(&mut self, target: TargetSlot) {
        if let Some(mut prev) = self.slots[target.index()].take() {
            if let Some(mut sw) = prev.swap.take() {
                sw.restore_if_live();
            }
        }
    }

    pub fn clear_all(&mut self) {
        for slot in TargetSlot::ALL {
            self.clear_slot(slot);
        }
    }

    /// 100 ms throttled tick: binds pending async PBR textures and runs the wardrobe-rebuild watchdog.
    pub fn tick(&mut self, g: &Game<'_>) {
        if !self.has_active() {
            return;
        }
        let now_ms = g.now_ms();
        if self.last_tick_ms != 0 && now_ms.saturating_sub(self.last_tick_ms) < 100 {
            return;
        }
        self.last_tick_ms = now_ms;

        for target in TargetSlot::ALL {
            let si = target.index();
            let Some(slot) = self.slots[si].as_mut() else {
                continue;
            };
            let Some(ci) = self.cache.iter().position(|c| c.folder_name == slot.pack_folder) else {
                continue;
            };
            let loaded = &self.cache[ci];

            let Some(ped) = resolve_target_ped(g, target, slot.pinned_npc_addr) else {
                slot.swap = None;
                continue;
            };
            let ped_addr = ped.entity().address();

            if let Some(ref mut sw) = slot.swap {
                tick_swap_textures(g, sw, loaded);
            }

            let cur_sig = read_worn_body_signature(&ped);
            let swap_present = slot.swap.is_some();
            let swap_live = slot
                .swap
                .as_ref()
                .is_some_and(|sw| sw.ped_addr == ped_addr && sw.is_live());

            match slot.watchdog.evaluate(swap_present, swap_live, cur_sig, now_ms) {
                WatchdogDecision::Healthy | WatchdogDecision::BackoffWait => {}
                WatchdogDecision::RebindNow => {
                    let was_reapply = swap_present || slot.watchdog.last_sig != 0;
                    if let Some(mut old) = slot.swap.take() {
                        old.restore_if_live();
                    }
                    if let Some(mut fresh) = install_pack_on_ped(&ped, loaded, slot.mode) {
                        tick_swap_textures(g, &mut fresh, loaded);
                        slot.watchdog.note_success(cur_sig, was_reapply);
                        slot.swap = Some(fresh);
                        if was_reapply {
                            viper::log!(
                                "body_packs: watchdog rebound '{}' on {} (reapply #{})",
                                slot.pack_folder,
                                target.label(),
                                slot.watchdog.reapply_count
                            );
                        }
                    } else {
                        slot.watchdog.note_failure();
                    }
                }
            }
        }
    }

    pub fn diagnostics(&self) -> PackDiagnostics {
        let mut active_slots = 0usize;
        let mut total_reapplies = 0u32;
        let mut primary_summary = String::from("None active");
        let mut primary_detail = String::from("Place packs in mods\\body_packs\\<name>\\body_pack.json");

        for target in TargetSlot::ALL {
            if let Some(ref slot) = self.slots[target.index()] {
                active_slots += 1;
                total_reapplies = total_reapplies.saturating_add(slot.watchdog.reapply_count);
                if active_slots == 1 {
                    let pbr = self
                        .cache
                        .iter()
                        .find(|c| c.folder_name == slot.pack_folder)
                        .map(|c| c.pbr_count)
                        .unwrap_or(0);
                    primary_summary = format!("{} -> {}", target.label(), slot.pack_folder);
                    primary_detail = if let Some(ref sw) = slot.swap {
                        format!(
                            "{} | {}v/{}t | Bones {}/{} | PBR {}/3 | Neck {} | Watchdog {}",
                            slot.mode.label(),
                            sw.swapped_verts,
                            sw.swapped_tris,
                            sw.bone_stats.bound_count(),
                            sw.bone_stats.total_joints,
                            pbr,
                            slot.neck_hex,
                            slot.watchdog.reapply_count,
                        )
                    } else {
                        format!(
                            "Waiting for live {} | Neck {} | Watchdog {}",
                            target.label(),
                            slot.neck_hex,
                            slot.watchdog.reapply_count,
                        )
                    };
                }
            }
        }

        PackDiagnostics {
            discovered_count: self.packs.len(),
            active_slots,
            total_watchdog_reapplies: total_reapplies,
            primary_summary,
            primary_detail,
        }
    }
}

fn resolve_target_ped<'g>(
    g: &'g Game<'g>,
    target: TargetSlot,
    pinned_npc_addr: usize,
) -> Option<Ped<'g>> {
    match target {
        TargetSlot::Lucia | TargetSlot::Jason => {
            let want_model = if target == TargetSlot::Lucia {
                LUCIA_MODEL_KEY
            } else {
                JASON_MODEL_KEY
            };
            if let Ok(me) = g.player() {
                if me.is_alive() && ped_model_key(me.entity().address()) == want_model {
                    return Some(*me);
                }
            }
            for ped in g.peds() {
                if ped.is_alive() && ped_model_key(ped.entity().address()) == want_model {
                    return Some(ped);
                }
            }
            None
        }
        TargetSlot::NearestNpc => {
            if pinned_npc_addr < 0x1_0000 {
                return None;
            }
            for ped in g.peds() {
                if ped.is_alive() && ped.entity().address() == pinned_npc_addr {
                    return Some(ped);
                }
            }
            None
        }
    }
}

fn find_nearest_npc<'g>(g: &'g Game<'g>) -> Option<Ped<'g>> {
    let me = g.player().ok()?;
    let me_addr = me.entity().address();
    let mp = me.position().ok()?;
    let mut best: Option<(f32, Ped<'g>)> = None;
    for ped in g.peds() {
        if !ped.is_alive() {
            continue;
        }
        let addr = ped.entity().address();
        if addr == me_addr || addr < 0x1_0000 {
            continue;
        }
        let Ok(pp) = ped.position() else { continue };
        let dx = pp.x - mp.x;
        let dy = pp.y - mp.y;
        let dz = pp.z - mp.z;
        let d2 = dx * dx + dy * dy + dz * dz;
        if d2 <= 15.0 * 15.0 && best.as_ref().is_none_or(|(bd, _)| d2 < *bd) {
            best = Some((d2, ped));
        }
    }
    best.map(|(_, p)| p)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn permissive_body_pack_manifest_parses_sfw_fields_and_ignores_extra_keys() {
        let json = r#"{
            "schema_version": 1,
            "name": "Athletic Custom Character",
            "mode": "hybrid",
            "ped_target": "female",
            "glb_path": "body.glb",
            "textures": {
                "diffuse": "tex_diffuse.png",
                "bump": "tex_bump.png",
                "spec": "tex_spec.png",
                "atlas_resolution": [2048, 2048]
            },
            "neck_match_rgb": [201, 154, 125],
            "stats": {
                "vertex_count": 12480,
                "triangle_count": 24100,
                "bone_count": 84
            },
            "extra_third_party_section": {
                "ignored_key": [1, 2, 3],
                "nested": { "flag": true }
            }
        }"#;

        let m = BodyPackManifest::parse_json(json, "fallback").expect("valid manifest");
        assert_eq!(m.name, "Athletic Custom Character");
        assert_eq!(m.mode, PackMode::Hybrid);
        assert_eq!(m.ped_target, PackPedTarget::Female);
        assert_eq!(m.glb_path, "body.glb");
        assert_eq!(m.textures.diffuse.as_deref(), Some("tex_diffuse.png"));
        assert_eq!(m.textures.bump.as_deref(), Some("tex_bump.png"));
        assert_eq!(m.textures.spec.as_deref(), Some("tex_spec.png"));
        assert_eq!(m.textures.atlas_resolution, [2048, 2048]);
        assert_eq!(m.neck_match_rgb, Some([201, 154, 125]));
        assert_eq!(m.neck_match_hex, "#C99A7D");
        assert_eq!(m.stats.vertex_count, 12480);
        assert_eq!(m.stats.triangle_count, 24100);
        assert_eq!(m.stats.bone_count, 84);
    }

    #[test]
    fn direct_560_bone_resolver_binds_fingers_facial_and_extended_bones() {
        let skel_bones = [
            "SKEL_Pelvis",
            "SKEL_Spine0",
            "SKEL_Spine3",
            "SKEL_Head",
            "SKEL_L_Finger01",
            "SKEL_R_Finger43",
            "FB_Jaw",
            "FB_L_Eyeball",
            "FB_Tongue01",
            "SKEL_L_Clavicle",
        ];
        let skel_ids: Vec<u32> = skel_bones.iter().map(|s| joaat_lower(s)).collect();

        let glb_joints: Vec<String> = vec![
            "SKEL_Pelvis".into(),
            "SKEL_L_Finger01".into(),
            "SKEL_R_Finger43".into(),
            "FB_Jaw".into(),
            "FB_L_Eyeball".into(),
            "mixamorig:SKEL_Head".into(),
            "Hips".into(),
            "NonExistentCustomBone".into(),
        ];

        let (resolved, stats) = resolve_glb_joints_direct(&glb_joints, |id| skel_ids.contains(&id));
        assert_eq!(stats.total_joints, 8);
        assert_eq!(stats.direct_hits, 6);
        assert_eq!(stats.retarget_hits, 1);
        assert_eq!(stats.unresolved, 1);
        assert_eq!(resolved[1], Some(joaat_lower("SKEL_L_Finger01")));
        assert_eq!(resolved[3], Some(joaat_lower("FB_Jaw")));
        assert_eq!(resolved[5], Some(joaat_lower("SKEL_Head")));
        assert_eq!(resolved[6], Some(nm::BONE_PELVIS));
        assert_eq!(resolved[7], None);
    }

    #[test]
    fn hybrid_mode_preserves_head_and_supports_low_vert_targeted_submeshes() {
        let head_pal = [joaat_lower("SKEL_Head"), joaat_lower("FB_Jaw")];
        let torso_pal = [nm::BONE_PELVIS, nm::BONE_SPINE2];
        let submesh_pal = [nm::BONE_PELVIS, joaat_lower("SKEL_L_Hand")];
        let accessory_pal: [u32; 0] = [];

        assert_eq!(classify_component_slot(&head_pal, 4200), ComponentRole::HeadOrHair);
        assert_eq!(classify_component_slot(&torso_pal, 9000), ComponentRole::Body);
        // Sub-1000-vert (>= 64) targeted skinned sub-mesh must classify as Body!
        assert_eq!(classify_component_slot(&submesh_pal, 240), ComponentRole::Body);
        assert_eq!(classify_component_slot(&accessory_pal, 120), ComponentRole::Accessory);

        let roles = [
            (0usize, ComponentRole::HeadOrHair),
            (1, ComponentRole::HeadOrHair),
            (2, ComponentRole::Body),
            (3, ComponentRole::Body),
        ];
        assert_eq!(compute_keep_indices(&roles, &[2], PackMode::Hybrid), vec![0, 1, 2]);
        assert_eq!(compute_keep_indices(&roles, &[2], PackMode::Full), vec![2]);
    }

    #[test]
    fn wardrobe_rebuild_watchdog_rebinds_on_outfit_change_and_backs_off_failures() {
        let mut wd = WatchdogState::default();
        let sig_a = hash_body_signature(6, &[0x1000, 0x2000, 0x3000], [0, 0]);
        let sig_b = hash_body_signature(6, &[0x1000, 0x8888, 0x3000], [0, 0]);
        assert_ne!(sig_a, sig_b);

        assert_eq!(wd.evaluate(false, false, sig_a, 1000), WatchdogDecision::RebindNow);
        wd.note_success(sig_a, false);
        assert_eq!(wd.reapply_count, 0);
        assert_eq!(wd.evaluate(true, true, sig_a, 1100), WatchdogDecision::Healthy);

        // Outfit change updates drawable signature -> RebindNow!
        assert_eq!(wd.evaluate(true, true, sig_b, 1200), WatchdogDecision::RebindNow);
        wd.note_success(sig_b, true);
        assert_eq!(wd.reapply_count, 1);

        // Stream-out invalidates `swap_live` -> failure backoff engages cleanly.
        assert_eq!(wd.evaluate(true, false, sig_b, 1300), WatchdogDecision::RebindNow);
        wd.note_failure();
        assert_eq!(wd.evaluate(false, false, sig_b, 1400), WatchdogDecision::BackoffWait);
        assert_eq!(wd.evaluate(false, false, sig_b, 1600), WatchdogDecision::RebindNow);
    }
}
