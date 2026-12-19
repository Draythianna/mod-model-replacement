//! Keeps every piece of the original character (body, clothes, accessories and, on request, strand
//! hair) from drawing while a replacement is shown, and keeps it that way when the game rebuilds
//! the outfit.
//!
//! `CPedMesh_DrawComponent` (`0x1427A5B30`, called once per component by `0x1427A6860`) skips
//! component `i` of a `CPedRenderData` when ANY of these holds:
//! - bit 0 of the render-table entry flags is clear (`*(rd + 0x48) + i * 0x60 + 0x4B`); the render
//!   table is overwritten from the main table (`*(rd + 0x30) + i * 0x50`, same `+0x4B` byte) every
//!   frame by `CPedRenderData_SyncMainToRenderTable` (`0x14523B0A0`), so both are written here;
//! - bit `i` of the hidden-component mask (`rd + 0x38C`, `[u32; 2]`) is set;
//! - in the cloth/second pass (`a11`), bit `0x01` of `RD_META_ARRAY[i]` byte `+0x0A` is set.
//!
//! Strand hair is drawn after the component loop by `0x1427A5830` and gated on `rd + 0x384`
//! (`RD_HAIR_ACTIVE_MASK`). The game rewrites all of these when it rebuilds a ped's outfit (for
//! example `CPedRenderData_BuildHairGrooms` ORs bits into `+0x38C`, and new entries start with
//! flag bit 0 set), which is why a one-shot hide is not enough: [`HideOriginal::enforce`] runs
//! every frame and [`HideOriginal::restore`] undoes only the bits it changed.

use alloc::vec::Vec;

use viper::native_mesh::{plausible, render_data_ptrs};
use viper_rt::layout::game::native_mesh as nm;

use crate::avatar_swap::{COMP_MAIN_STRIDE, RD_COMP_ENTRIES_MAIN, RD_HAIR_ACTIVE_MASK};

const MAX_COMPONENTS: usize = 64;
/// `RD_META_ARRAY` entry size and the byte `CPedMesh_DrawComponent` tests for the cloth pass skip.
const META_STRIDE: usize = 16;
const META_SKIP_BYTE: usize = 0x0A;
const META_SKIP_CLOTH: u8 = 0x01;

#[inline]
unsafe fn rd<T: Copy>(addr: usize) -> T {
    core::ptr::read_unaligned(addr as *const T)
}

#[inline]
unsafe fn wr<T: Copy>(addr: usize, val: T) {
    core::ptr::write_unaligned(addr as *mut T, val);
}

fn readable(addr: usize, len: usize) -> bool {
    plausible(addr) && crate::live_ptrs::is_readable(addr, len)
}

/// Entry counts of the two component tables (`CPedRenderData_SyncMainToRenderTable` `0x14523B0A0`
/// is called with `rcx = rd + 0x40`, `rdx = rd + 0x28`; each table is `{.., u32 count @ +4,
/// entries* @ +8}`). The render table grows only when that sync runs, so while the game adds a
/// piece (a rifle holstered on the back) the component count at `+0x1C` can already be larger
/// than the render table: writing up to `+0x1C` went past its end (crash).
const RD_MAIN_TABLE_COUNT: usize = 0x2C;
const RD_RENDER_TABLE_COUNT: usize = 0x44;

/// The tables of one `CPedRenderData` as they were when we started hiding on it. If the game swaps
/// any of them out (an outfit rebuild), the old addresses are forgotten, never written again.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct RdLayout {
    rdp: usize,
    count: usize,
    main: usize,
    main_count: usize,
    render: usize,
    render_count: usize,
    meta: usize,
}

impl RdLayout {
    /// The layout from plain reads (no checks): only for a render data the handler holds now,
    /// compared against a layout that [`Self::read`] validated.
    fn read_plain(rdp: usize) -> Self {
        let count = (unsafe { rd::<u32>(rdp + nm::RD_COMP_COUNT) } as usize).min(MAX_COMPONENTS);
        Self {
            rdp,
            count,
            main: unsafe { rd::<usize>(rdp + RD_COMP_ENTRIES_MAIN) },
            main_count: (unsafe { rd::<u32>(rdp + RD_MAIN_TABLE_COUNT) } as usize).min(count),
            render: unsafe { rd::<usize>(rdp + nm::RD_COMP_ENTRIES) },
            render_count: (unsafe { rd::<u32>(rdp + RD_RENDER_TABLE_COUNT) } as usize).min(count),
            meta: unsafe { rd::<usize>(rdp + nm::RD_META_ARRAY) },
        }
    }

    fn read(rdp: usize) -> Option<Self> {
        if !readable(rdp, 0x400) {
            return None;
        }
        let count = (unsafe { rd::<u32>(rdp + nm::RD_COMP_COUNT) } as usize).min(MAX_COMPONENTS);
        let main = unsafe { rd::<usize>(rdp + RD_COMP_ENTRIES_MAIN) };
        let render = unsafe { rd::<usize>(rdp + nm::RD_COMP_ENTRIES) };
        let meta = unsafe { rd::<usize>(rdp + nm::RD_META_ARRAY) };
        let main_count = (unsafe { rd::<u32>(rdp + RD_MAIN_TABLE_COUNT) } as usize).min(count);
        let render_count = (unsafe { rd::<u32>(rdp + RD_RENDER_TABLE_COUNT) } as usize).min(count);
        let ok = |p: usize, n: usize, stride: usize| n > 0 && readable(p, n * stride);
        Some(Self {
            rdp,
            count,
            main: if ok(main, main_count, COMP_MAIN_STRIDE) { main } else { 0 },
            main_count,
            render: if ok(render, render_count, nm::COMP_ENTRY_STRIDE) { render } else { 0 },
            render_count,
            meta: if ok(meta, count, META_STRIDE) { meta } else { 0 },
        })
    }
}

impl RdLayout {
    /// Same table addresses and counts as `validated`. A table [`Self::read`] found unreadable is
    /// stored as 0, so it never matches a plain read and is checked again each frame (rare).
    fn same_tables(&self, validated: &RdLayout) -> bool {
        *self == *validated
    }
}

/// What we changed on one `CPedRenderData`, so that restore puts back exactly that.
#[derive(Debug)]
struct RdHide {
    layout: RdLayout,
    /// Entry flag bytes whose bit 0 we cleared.
    flags: Vec<usize>,
    /// Meta skip bytes whose bit `0x01` we set.
    meta: Vec<usize>,
    /// Hidden-mask bits we set.
    mask_bits: [u32; 2],
    /// Hidden-mask bits we cleared on kept components (the game hid them, e.g. skin under a
    /// shirt or a weapon sling, which took the custom model's parts with them).
    shown_bits: [u32; 2],
    /// Kept components' entry flag bytes whose bit 0 we set.
    shown_flags: Vec<usize>,
    /// The hair mask before we zeroed it.
    hair: Option<[u32; 2]>,
}

/// Which components of a ped stay visible: everything else is kept hidden.
#[derive(Debug, Default)]
pub(crate) struct HideOriginal {
    rds: Vec<RdHide>,
    hide_hair: bool,
}

/// The new hidden mask: `cur` with every component below `count` set, except those in `keep`.
pub(crate) fn hidden_mask_for(cur: [u32; 2], count: usize, keep: &[usize]) -> [u32; 2] {
    let mut m = cur;
    for i in 0..count.min(MAX_COMPONENTS) {
        if !keep.contains(&i) {
            m[i >> 5] |= 1u32 << (i & 31);
        }
    }
    m
}

impl HideOriginal {
    pub(crate) fn new(hide_hair: bool) -> Self {
        Self { rds: Vec::new(), hide_hair }
    }

    pub(crate) fn is_active(&self) -> bool {
        !self.rds.is_empty()
    }

    /// Hides every component of the ped behind `dh` except `keep`, on every render data the
    /// handler has now. Cheap when nothing changed (reads only). Returns how many fields it had to
    /// write (non-zero after the game re-showed something).
    pub(crate) fn enforce(&mut self, dh: usize, keep: &[usize]) -> usize {
        if !plausible(dh) {
            return 0;
        }
        let rds = crate::live_ptrs::render_data_ptrs(dh);
        // A render data the handler no longer holds may be freed: forget it, never touch it.
        self.rds.retain(|h| rds.contains(&h.layout.rdp));
        let mut writes = 0usize;
        for rdp in rds {
            // Unchanged tables since they were validated: no per-frame system calls (each is tens
            // of microseconds under VODKA/LARP). A changed table is validated again.
            let known = self.rds.iter().find(|h| h.layout.rdp == rdp).map(|h| h.layout);
            let layout = match known {
                Some(k) if RdLayout::read_plain(rdp).same_tables(&k) => k,
                _ => {
                    let Some(l) = RdLayout::read(rdp) else {
                        continue;
                    };
                    l
                }
            };
            let idx = match self.rds.iter().position(|h| h.layout.rdp == rdp) {
                Some(i) if self.rds[i].layout == layout => i,
                Some(i) => {
                    // Rebuilt tables: the saved addresses are stale. Start over on the new ones
                    // (the hidden-mask bits we set are still ours to clear on restore).
                    let mask_bits = self.rds[i].mask_bits;
                    let shown_bits = self.rds[i].shown_bits;
                    let hair = self.rds[i].hair;
                    self.rds[i] = RdHide {
                        layout,
                        flags: Vec::new(),
                        meta: Vec::new(),
                        mask_bits,
                        shown_bits,
                        shown_flags: Vec::new(),
                        hair,
                    };
                    i
                }
                None => {
                    self.rds.push(RdHide {
                        layout,
                        flags: Vec::new(),
                        meta: Vec::new(),
                        mask_bits: [0, 0],
                        shown_bits: [0, 0],
                        shown_flags: Vec::new(),
                        hair: None,
                    });
                    self.rds.len() - 1
                }
            };
            let h = &mut self.rds[idx];
            for i in 0..layout.count {
                if keep.contains(&i) {
                    // A kept component carries the replacement: the game must not hide it.
                    for (table, n, stride) in [
                        (layout.main, layout.main_count, COMP_MAIN_STRIDE),
                        (layout.render, layout.render_count, nm::COMP_ENTRY_STRIDE),
                    ] {
                        if table == 0 || i >= n {
                            continue;
                        }
                        let a = table + i * stride + nm::COMP_FLAGS;
                        let cur = unsafe { rd::<u8>(a) };
                        if cur & 1 == 0 {
                            unsafe { wr::<u8>(a, cur | 1) };
                            if !h.shown_flags.contains(&a) {
                                h.shown_flags.push(a);
                            }
                            writes += 1;
                        }
                    }
                    continue;
                }
                for (table, n, stride) in [
                    (layout.main, layout.main_count, COMP_MAIN_STRIDE),
                    (layout.render, layout.render_count, nm::COMP_ENTRY_STRIDE),
                ] {
                    if table == 0 || i >= n {
                        continue;
                    }
                    let a = table + i * stride + nm::COMP_FLAGS;
                    let cur = unsafe { rd::<u8>(a) };
                    if cur & 1 != 0 {
                        unsafe { wr::<u8>(a, cur & !1) };
                        if !h.flags.contains(&a) {
                            h.flags.push(a);
                        }
                        writes += 1;
                    }
                }
                if layout.meta != 0 && i < layout.main_count.min(layout.render_count) {
                    let a = layout.meta + i * META_STRIDE + META_SKIP_BYTE;
                    let cur = unsafe { rd::<u8>(a) };
                    if cur & META_SKIP_CLOTH == 0 {
                        unsafe { wr::<u8>(a, cur | META_SKIP_CLOTH) };
                        if !h.meta.contains(&a) {
                            h.meta.push(a);
                        }
                        writes += 1;
                    }
                }
            }
            let cur = unsafe { rd::<[u32; 2]>(rdp + nm::RD_HIDDEN_MASK) };
            let want = shown_mask_for(hidden_mask_for(cur, layout.count, keep), keep);
            if want != cur {
                h.mask_bits[0] |= want[0] & !cur[0];
                h.mask_bits[1] |= want[1] & !cur[1];
                h.shown_bits[0] |= cur[0] & !want[0];
                h.shown_bits[1] |= cur[1] & !want[1];
                unsafe { wr::<[u32; 2]>(rdp + nm::RD_HIDDEN_MASK, want) };
                writes += 1;
            }
            if self.hide_hair {
                let cur = unsafe { rd::<[u32; 2]>(rdp + RD_HAIR_ACTIVE_MASK) };
                if cur != [0, 0] {
                    if h.hair.is_none() {
                        h.hair = Some(cur);
                    }
                    unsafe { wr::<[u32; 2]>(rdp + RD_HAIR_ACTIVE_MASK, [0, 0]) };
                    writes += 1;
                }
            }
        }
        writes
    }

    /// Shows again what [`Self::enforce`] hid, on render data that `dh` still holds with the same
    /// tables. Only the bits we changed are put back.
    pub(crate) fn restore(&mut self, dh: usize) {
        let rds = if plausible(dh) { render_data_ptrs(dh) } else { Vec::new() };
        for h in self.rds.drain(..) {
            if !rds.contains(&h.layout.rdp) {
                continue;
            }
            let same = RdLayout::read(h.layout.rdp).is_some_and(|l| l == h.layout);
            if same {
                for a in h.flags {
                    let cur = unsafe { rd::<u8>(a) };
                    unsafe { wr::<u8>(a, cur | 1) };
                }
                for a in h.meta {
                    let cur = unsafe { rd::<u8>(a) };
                    unsafe { wr::<u8>(a, cur & !META_SKIP_CLOTH) };
                }
                for a in h.shown_flags {
                    let cur = unsafe { rd::<u8>(a) };
                    unsafe { wr::<u8>(a, cur & !1) };
                }
            }
            let rdp = h.layout.rdp;
            if (h.mask_bits != [0, 0] || h.shown_bits != [0, 0]) && readable(rdp + nm::RD_HIDDEN_MASK, 8) {
                let cur = unsafe { rd::<[u32; 2]>(rdp + nm::RD_HIDDEN_MASK) };
                let next = [
                    (cur[0] & !h.mask_bits[0]) | h.shown_bits[0],
                    (cur[1] & !h.mask_bits[1]) | h.shown_bits[1],
                ];
                unsafe { wr::<[u32; 2]>(rdp + nm::RD_HIDDEN_MASK, next) };
            }
            if let Some(orig) = h.hair {
                if readable(rdp + RD_HAIR_ACTIVE_MASK, 8)
                    && unsafe { rd::<[u32; 2]>(rdp + RD_HAIR_ACTIVE_MASK) } == [0, 0]
                {
                    unsafe { wr::<[u32; 2]>(rdp + RD_HAIR_ACTIVE_MASK, orig) };
                }
            }
        }
    }
}

/// What a [`HideOriginal`] changed, as the visibility the ped had before it: handed to the custom
/// model build so the original stays hidden while it builds (CrAcKy: Jason showed for the ~8 s of
/// the build) and the build still sees, and later restores, the true originals.
#[derive(Debug, Default, Clone)]
pub(crate) struct PreHide {
    /// Entry flag byte addresses whose bit 0 the hide cleared, with their component.
    flags: Vec<(usize, usize)>,
    /// Components the build must see as hidden anyway (Strip clothes: the clothes it hides).
    build_hidden: Vec<usize>,
    /// Per render data: hidden-mask bits the hide set and bits it cleared.
    masks: Vec<(usize, [u32; 2], [u32; 2])>,
    /// Per render data: the strand-hair mask before the hide zeroed it.
    hair: Vec<(usize, [u32; 2])>,
}

impl PreHide {
    /// Whether the entry whose flag byte is at `flag_addr` (now `cur`) drew before the hide, as
    /// the build should see it.
    pub(crate) fn was_visible(&self, flag_addr: usize, cur: u8) -> bool {
        cur & 1 != 0 || self.flags.iter().any(|&(a, c)| a == flag_addr && !self.build_hidden.contains(&c))
    }

    /// Components the build sees as hidden although they drew (they stay so in the backup).
    pub(crate) fn hide_for_build(&mut self, comps: impl IntoIterator<Item = usize>) {
        self.build_hidden.extend(comps);
    }

    /// Turns a visibility backup taken while hidden into the one from before the hide: entry
    /// flags and hidden mask as they were.
    pub(crate) fn unhide_backup(&self, b: &mut viper::native_mesh::RenderDataBackup) {
        for (entry, orig) in b.entry_flags.iter_mut() {
            if self.flags.iter().any(|&(a, _)| a == *entry + nm::COMP_FLAGS) {
                *orig |= 1;
            }
        }
        if let Some(&(_, set, cleared)) = self.masks.iter().find(|m| m.0 == b.render_data) {
            b.hidden_mask = [(b.hidden_mask[0] & !set[0]) | cleared[0], (b.hidden_mask[1] & !set[1]) | cleared[1]];
        }
    }

    /// The strand-hair mask of render data `rdp` from before the hide, if the hide zeroed it.
    pub(crate) fn hair_before(&self, rdp: usize) -> Option<[u32; 2]> {
        self.hair.iter().find(|h| h.0 == rdp).map(|h| h.1)
    }
}

impl HideOriginal {
    /// The visibility from before this hide (see [`PreHide`]).
    pub(crate) fn pre_hide(&self) -> PreHide {
        let mut p = PreHide::default();
        for h in &self.rds {
            let l = h.layout;
            p.flags.extend(h.flags.iter().map(|&a| {
                let comp = if l.main != 0 && a >= l.main && a < l.main + l.main_count * COMP_MAIN_STRIDE {
                    (a - l.main) / COMP_MAIN_STRIDE
                } else if l.render != 0 && a >= l.render {
                    (a - l.render) / nm::COMP_ENTRY_STRIDE
                } else {
                    usize::MAX
                };
                (a, comp)
            }));
            p.masks.push((h.layout.rdp, h.mask_bits, h.shown_bits));
            if let Some(hair) = h.hair {
                p.hair.push((h.layout.rdp, hair));
            }
        }
        p
    }

    /// Puts back only the cloth-pass skip bits (the entry flags keep the pieces hidden): the
    /// custom model build syncs that array from the lender itself.
    pub(crate) fn restore_meta_only(&mut self) {
        for h in &mut self.rds {
            for a in h.meta.drain(..) {
                if readable(a, 1) {
                    let cur = unsafe { rd::<u8>(a) };
                    unsafe { wr::<u8>(a, cur & !META_SKIP_CLOTH) };
                }
            }
        }
    }

    /// Drops what this hide changed without restoring it: another owner (the custom model's
    /// own visibility guard, given [`Self::pre_hide`]) restores the originals now.
    pub(crate) fn hand_off(&mut self) {
        self.rds.clear();
    }
}

/// `cur` with the bits of every component in `keep` cleared (they must draw).
pub(crate) fn shown_mask_for(cur: [u32; 2], keep: &[usize]) -> [u32; 2] {
    let mut m = cur;
    for &i in keep.iter().filter(|&&i| i < MAX_COMPONENTS) {
        m[i >> 5] &= !(1u32 << (i & 31));
    }
    m
}

#[cfg(test)]
mod tests {
    use super::{PreHide, hidden_mask_for, shown_mask_for};
    use alloc::vec;
    use viper::native_mesh::RenderDataBackup;
    use viper_rt::layout::game::native_mesh as nm;

    #[test]
    fn pre_hide_hands_the_true_originals_to_the_build() {
        // Components 0 and 1 drew; the hide cleared their flags (main table entries at 0x1000 and
        // 0x1050), set their hidden-mask bits and zeroed the hair mask. Component 2 was already
        // hidden by the game and stays so.
        let rdp = 0x8000;
        let pre = PreHide {
            flags: vec![(0x1000 + nm::COMP_FLAGS, 0), (0x1050 + nm::COMP_FLAGS, 1)],
            build_hidden: vec![],
            masks: vec![(rdp, [0b011, 0], [0, 0])],
            hair: vec![(rdp, [0x84e09, 0])],
        };
        assert!(pre.was_visible(0x1000 + nm::COMP_FLAGS, 0x10));
        assert!(!pre.was_visible(0x10A0 + nm::COMP_FLAGS, 0x10));
        assert!(pre.was_visible(0x10A0 + nm::COMP_FLAGS, 0x11));
        // Strip clothes: component 1 is clothing; the build sees it hidden, the backup still
        // restores it.
        let mut strip = pre.clone();
        strip.hide_for_build([1]);
        assert!(strip.was_visible(0x1000 + nm::COMP_FLAGS, 0x10));
        assert!(!strip.was_visible(0x1050 + nm::COMP_FLAGS, 0x30));
        // The build's guard saw everything hidden.
        let mut b = RenderDataBackup {
            render_data: rdp,
            hidden_mask: [0b111, 0],
            low_lod_count: 0,
            entry_flags: vec![(0x1000, 0x10), (0x1050, 0x30), (0x10A0, 0x10)],
        };
        pre.unhide_backup(&mut b);
        assert_eq!(b.entry_flags, vec![(0x1000, 0x11), (0x1050, 0x31), (0x10A0, 0x10)]);
        assert_eq!(b.hidden_mask, [0b100, 0]);
        assert_eq!(pre.hair_before(rdp), Some([0x84e09, 0]));
        assert_eq!(pre.hair_before(0x9000), None);
        // Another render data is left alone.
        let mut other = RenderDataBackup { render_data: 0x9000, hidden_mask: [0b111, 0], ..b.clone() };
        other.entry_flags.clear();
        pre.unhide_backup(&mut other);
        assert_eq!(other.hidden_mask, [0b111, 0]);
    }

    #[test]
    fn kept_components_are_never_left_hidden() {
        // The game hid component 3 (skin under a shirt / sling); it carries the replacement.
        assert_eq!(shown_mask_for(hidden_mask_for([0b1000, 0], 4, &[3]), &[3]), [0b0111, 0]);
        assert_eq!(shown_mask_for([u32::MAX, u32::MAX], &[0, 40]), [u32::MAX - 1, u32::MAX - (1 << 8)]);
    }

    #[test]
    fn hidden_mask_sets_every_component_but_the_kept_ones() {
        assert_eq!(hidden_mask_for([0, 0], 4, &[]), [0b1111, 0]);
        assert_eq!(hidden_mask_for([0, 0], 4, &[1, 3]), [0b0101, 0]);
        // Bits the game already set stay set; components past 32 land in the second word.
        assert_eq!(hidden_mask_for([0x8000_0000, 0], 34, &[0]), [0xFFFF_FFFE, 0b11]);
        // Never past 64 components.
        assert_eq!(hidden_mask_for([0, 0], 200, &[]), [u32::MAX, u32::MAX]);
    }
}
