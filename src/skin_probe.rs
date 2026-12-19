//! Pack-free skin shading probe (test only, off by default), for the skin shading verification
//! run on the retail player ped:
//!
//! - `bp_probe_textures = true` makes one runtime RGBA texture the way body packs do and logs its
//!   texture object header next to the retail skin's own textures (colour, bump, spec and the
//!   three skin-only slots), so their format/flag bytes can be compared.
//! - `bp_probe_zero_skin = true` binds the zero texture (what body packs bind there) onto the
//!   skin-only slots of the retail ped's own skin shaders; `false` restores the retail textures.
//!
//! Both are read from `viper_model_replacement.toml` and act on retail Lucia: the player when she is the
//! player, else the first Lucia ped in the world (e.g. one spawned with debugctl).

use alloc::format;
use alloc::string::String;
use alloc::vec::Vec;
use core::sync::atomic::{AtomicBool, AtomicU32, Ordering::Relaxed};

use viper::native_mesh::{
    ShaderTextureBackup, bind_shader_group_texture_hashes, ped_draw_handler, plausible, render_data_ptrs,
    resolve_runtime_texture_ptr,
};
use viper::textures::RuntimeTexture;
use viper::Game;
use viper_rt::layout::game::native_mesh as nm;

use crate::avatar_swap::collect_sg_texture_hashes;
use crate::shader_dump::{format_params, shader_scalar_params, texture_slot_dump};

pub static PROBE_TEXTURES: AtomicBool = AtomicBool::new(false);
pub static PROBE_ZERO_SKIN: AtomicBool = AtomicBool::new(false);
/// Bumped whenever a probe key is (re)read, so the probe logs again.
pub static PROBE_GEN: AtomicU32 = AtomicU32::new(0);

/// The sampler slots only the skin shader has.
pub(crate) const SKIN_ONLY_HASHES: [u32; 3] = [0x5078_6037, 0xF758_9342, 0x7190_CD19];
const HASH_DIFFUSE_TEX: u32 = 0xC8E8_C282;
const HASH_BUMP_TEX: u32 = 0xD7C3_8241;
const HASH_SPEC_TEX: u32 = 0xC1C0_1CC4;
const MAX_COMPS: usize = 32;

#[derive(Default)]
pub struct SkinProbe {
    rgba: Option<RuntimeTexture>,
    zero: Option<RuntimeTexture>,
    logged_gen: u32,
    zero_bound: bool,
    zero_dh: usize,
    backup: ShaderTextureBackup,
}

fn readable(addr: usize, len: usize) -> bool {
    plausible(addr) && viper::native_vehicle::is_readable(addr, len)
}

fn hex(addr: usize, len: usize) -> String {
    if !readable(addr, len) {
        return String::from("-");
    }
    let mut s = String::with_capacity(len * 2);
    for k in 0..len {
        s.push_str(&format!("{:02x}", unsafe { core::ptr::read_unaligned((addr + k) as *const u8) }));
    }
    s
}

/// The texture object's first 0xC0 bytes (incl. the view at +0x50), then 0x40 bytes behind each
/// of its first eight pointer-looking qwords and those of the view (+0x50..+0x68) (where a view keeps its resource/format descriptor).
fn texture_dump(tex: usize) -> String {
    let mut s = format!("obj {}", hex(tex, 0xC0));
    for q in (0..8).chain([10, 11, 12]) {
        let p = unsafe { core::ptr::read_unaligned((tex + q * 8) as *const usize) };
        if readable(p, 0x40) {
            s.push_str(&format!(" | +{:#x}->{p:#x} {}", q * 8, hex(p, 0x40)));
        }
    }
    s
}

/// Every shader group of the ped's pieces that has the skin-only slots, with its component.
fn skin_sgs(dh: usize) -> Vec<(usize, usize)> {
    all_sgs(dh).into_iter().filter(|(_, _, h)| SKIN_ONLY_HASHES.iter().any(|x| h.contains(x))).map(|(c, s, _)| (c, s)).collect()
}

/// Every shader group of the ped's pieces (render table, HD/MID/LOW), with its component and
/// texture sampler hashes.
fn all_sgs(dh: usize) -> Vec<(usize, usize, Vec<u32>)> {
    let mut out: Vec<(usize, usize, Vec<u32>)> = Vec::new();
    for rdp in render_data_ptrs(dh) {
        let Some(cc) = readable(rdp + nm::RD_COMP_COUNT, 4)
            .then(|| unsafe { core::ptr::read_unaligned((rdp + nm::RD_COMP_COUNT) as *const u32) } as usize)
        else {
            continue;
        };
        let ep = unsafe { core::ptr::read_unaligned((rdp + nm::RD_COMP_ENTRIES) as *const usize) };
        if !readable(ep, cc.min(MAX_COMPS).max(1) * nm::COMP_ENTRY_STRIDE) {
            continue;
        }
        for c in 0..cc.min(MAX_COMPS) {
            for off in [nm::COMP_SG_HD, nm::COMP_SG_MID, nm::COMP_SG_LOW] {
                let sg = unsafe { core::ptr::read_unaligned((ep + c * nm::COMP_ENTRY_STRIDE + off) as *const usize) };
                if !readable(sg, 0x20) || out.iter().any(|(_, s, _)| *s == sg) {
                    continue;
                }
                out.push((c, sg, collect_sg_texture_hashes(sg)));
            }
        }
    }
    out
}

impl SkinProbe {
    pub fn tick(&mut self, g: &Game<'_>) {
        let want_tex = PROBE_TEXTURES.load(Relaxed);
        let want_zero = PROBE_ZERO_SKIN.load(Relaxed);
        if !want_tex && !want_zero && !self.zero_bound {
            return;
        }
        let Some(lucia) = crate::body_packs::probe_lucia(g) else { return };
        let dh = ped_draw_handler(&lucia);
        if !plausible(dh) {
            return;
        }
        let solid = |name: &str, px: [u8; 4]| {
            let v: Vec<u8> = (0..16).flat_map(|_| px).collect();
            g.create_texture(name, 4, 4, &v).ok()
        };
        if self.rgba.is_none() {
            self.rgba = solid("mr_probe_rgba", [200, 150, 120, 255]);
        }
        if self.zero.is_none() {
            self.zero = solid("mr_probe_zero", crate::body_packs::ZERO_MASK_RGBA);
        }
        let (Some(rgba), Some(zero)) = (self.rgba, self.zero) else { return };
        if !rgba.is_ready(g) || !zero.is_ready(g) {
            return;
        }
        for t in [rgba, zero] {
            if let Some(d) = t.dict(g) {
                d.hold(g, true);
            }
        }
        let gen = PROBE_GEN.load(Relaxed);
        let sgs = skin_sgs(dh);

        if want_tex && self.logged_gen != gen {
            self.logged_gen = gen;
            for (name, t) in [("rgba", rgba), ("zero", zero)] {
                if let Some(p) = resolve_runtime_texture_ptr(g, t) {
                    viper::log!("skin_probe: ours {name} tex {p:#x}: {}", texture_dump(p));
                }
            }
            viper::log!(
                "skin_probe: lucia {:#x} dh {dh:#x} rds {:x?} skin sgs (comp, sg) {:x?}",
                lucia.entity().address(),
                render_data_ptrs(dh),
                sgs,
            );
            for (c, sg, h) in all_sgs(dh) {
                viper::log!("skin_probe: comp[{c}] sg {sg:#x} textures={h:08x?}");
            }
            for &(c, sg) in sgs.iter().take(6) {
                viper::log!(
                    "skin_probe: comp[{c}] sg {sg:#x} params: {} textures={:08x?}",
                    format_params(&shader_scalar_params(sg)),
                    collect_sg_texture_hashes(sg),
                );
                for h in [HASH_DIFFUSE_TEX, HASH_BUMP_TEX, HASH_SPEC_TEX].into_iter().chain(SKIN_ONLY_HASHES) {
                    if let Some((t, _)) = texture_slot_dump(sg, h) {
                        viper::log!("skin_probe: comp[{c}] retail {h:08x} tex {t:#x}: {}", texture_dump(t));
                    }
                }
            }
        }

        if want_zero && (!self.zero_bound || self.zero_dh != dh) {
            if self.zero_bound {
                self.backup.restore();
                self.backup = ShaderTextureBackup::default();
            }
            let Some(zp) = resolve_runtime_texture_ptr(g, zero) else { return };
            let mut n = 0;
            for &(_, sg) in &sgs {
                n += bind_shader_group_texture_hashes(sg, &SKIN_ONLY_HASHES, zp, &mut self.backup);
            }
            self.zero_bound = true;
            self.zero_dh = dh;
            viper::log!("skin_probe: zero texture ON on {n} skin-only slots of {} retail skin sgs", sgs.len());
        } else if !want_zero && self.zero_bound {
            let n = self.backup.slots.len();
            self.backup.restore();
            self.backup = ShaderTextureBackup::default();
            self.zero_bound = false;
            viper::log!("skin_probe: zero texture OFF, {n} retail skin-only slots restored");
        }
    }
}
