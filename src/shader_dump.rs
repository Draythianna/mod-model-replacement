//! Read-only dumps of what a ped piece is shaded with, to compare a body pack / custom model piece
//! against the retail skin piece next to it: the scalar shader parameters (`grcInstanceData`
//! constant buffer) and the ped's per-component material block (`*(dh + 0x5C0) + comp * 0x80`,
//! uploaded as cbuffer `0xF6C3FF80` by `sub_144E2F530`). Nothing here writes.

use alloc::format;
use alloc::string::String;
use alloc::vec::Vec;

use viper::native_mesh::plausible;
use viper_rt::layout::game::native_mesh as nm;

const MAX_SHADERS: usize = 8;
/// `CPedDrawHandler` per-component material blocks (`dh + 0x5C0`), `0x80` bytes each.
const DH_COMP_MATERIALS: usize = 0x5C0;
const COMP_MATERIAL_STRIDE: usize = 0x80;

#[inline]
unsafe fn rd<T: Copy>(addr: usize) -> T {
    core::ptr::read_unaligned(addr as *const T)
}

fn readable(addr: usize, len: usize) -> bool {
    plausible(addr) && crate::live_ptrs::is_readable(addr, len)
}

/// `(param hash, values)` of every float parameter of the first shader of `sg` that has a
/// readable parameter table (layout as `viper::native_mesh` reads it: instance `+0x08 -> *cbuf`,
/// `+0x20 -> infos`; infos `u8 pictures @ +1`, `u8 count @ +4`, then `u64` per parameter: low
/// `u32` = hash, high word: type in bits 0..8 (3 = float), byte offset in bits 8..22, `float4`
/// count in bits 22..).
pub(crate) fn shader_scalar_params(sg: usize) -> Vec<(u32, Vec<f32>)> {
    let mut out = Vec::new();
    if !readable(sg, 0x20) {
        return out;
    }
    let sh_arr = unsafe { rd::<usize>(sg + nm::SG_SHADERS) };
    let sh_cnt = (unsafe { rd::<u16>(sg + nm::SG_COUNT) } as usize).min(MAX_SHADERS);
    if !readable(sh_arr, sh_cnt.max(1) * 8) {
        return out;
    }
    for si in 0..sh_cnt {
        let shader = unsafe { rd::<usize>(sh_arr + si * 8) };
        if !readable(shader, 0x20) {
            continue;
        }
        let data = unsafe { rd::<usize>(shader + nm::SHADER_DATA) };
        for base in [shader, data] {
            if !readable(base, 0x28) {
                continue;
            }
            let block = unsafe { rd::<usize>(base + 0x08) };
            let pinfo = unsafe { rd::<usize>(base + 0x20) };
            if !readable(block, 8) || !readable(pinfo, 8) {
                continue;
            }
            let cbuf = unsafe { rd::<usize>(block) };
            if !readable(cbuf, 0x40) {
                continue;
            }
            let pictures = unsafe { rd::<u8>(pinfo + 1) } as usize;
            let count = unsafe { rd::<u8>(pinfo + 4) } as usize;
            if pictures == 0 || pictures > 30 || count < pictures || count > 120 || !readable(pinfo, 8 + 8 * count) {
                continue;
            }
            let pics_ok = (0..pictures).all(|i| (unsafe { rd::<u64>(pinfo + 8 + i * 8) } >> 32) as usize == 4 * i);
            if !pics_ok {
                continue;
            }
            for i in pictures..count {
                let w = unsafe { rd::<u64>(pinfo + 8 + i * 8) };
                let word = (w >> 32) as u32;
                if word & 0xFF != 3 {
                    continue;
                }
                let offset = ((word >> 8) & 0x3FFF) as usize;
                let room = ((word >> 22) as usize).clamp(1, 4);
                if offset + room * 4 > 0x4000 || !readable(cbuf + offset, room * 4) {
                    continue;
                }
                let vals: Vec<f32> = (0..room).map(|k| unsafe { rd::<f32>(cbuf + offset + k * 4) }).collect();
                out.push((w as u32, vals));
            }
            return out;
        }
    }
    out
}

/// The 32 floats of component `comp`'s material block on draw handler `dh`.
pub(crate) fn comp_material_block(dh: usize, comp: usize) -> Option<Vec<f32>> {
    if !readable(dh + DH_COMP_MATERIALS, 8) {
        return None;
    }
    let base = unsafe { rd::<usize>(dh + DH_COMP_MATERIALS) };
    let at = base.checked_add(comp * COMP_MATERIAL_STRIDE)?;
    if !readable(at, COMP_MATERIAL_STRIDE) {
        return None;
    }
    Some((0..COMP_MATERIAL_STRIDE / 4).map(|k| unsafe { rd::<f32>(at + k * 4) }).collect())
}

/// The texture bound to sampler `hash` on the first shader of `sg` that has it, and its first
/// 0x60 bytes in hex (for comparing a mod texture's format/flags with a retail one).
pub(crate) fn texture_slot_dump(sg: usize, hash: u32) -> Option<(usize, String)> {
    if !readable(sg, 0x20) {
        return None;
    }
    let sh_arr = unsafe { rd::<usize>(sg + nm::SG_SHADERS) };
    let sh_cnt = (unsafe { rd::<u16>(sg + nm::SG_COUNT) } as usize).min(MAX_SHADERS);
    if !readable(sh_arr, sh_cnt.max(1) * 8) {
        return None;
    }
    for si in 0..sh_cnt {
        let sh = unsafe { rd::<usize>(sh_arr + si * 8) };
        if !readable(sh, 0x20) {
            continue;
        }
        let Some(slot) = viper::native_mesh::shader_var_slot(sh, hash, 0) else { continue };
        let data = unsafe { rd::<usize>(sh + nm::SHADER_DATA) };
        let tex = crate::sga_flush::safe_instance_get_texture_view(data, slot).unwrap_or(0);
        if !readable(tex, 0x60) {
            continue;
        }
        let bytes: Vec<String> = (0..0x60).map(|k| format!("{:02x}", unsafe { rd::<u8>(tex + k) })).collect();
        return Some((tex, bytes.join("")));
    }
    None
}

/// One line: `hash=v[,v..]` per parameter.
pub(crate) fn format_params(params: &[(u32, Vec<f32>)]) -> String {
    let mut s = String::new();
    for (h, v) in params {
        let vals: Vec<String> = v.iter().map(|x| format!("{x:.3}")).collect();
        s.push_str(&format!("{h:08x}={} ", vals.join(",")));
    }
    s
}

/// One line of floats.
pub(crate) fn format_floats(v: &[f32]) -> String {
    let vals: Vec<String> = v.iter().map(|x| format!("{x:.3}")).collect();
    vals.join(",")
}
