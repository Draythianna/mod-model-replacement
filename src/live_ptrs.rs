//! The player's draw handler and render data without a system call per frame.
//!
//! `viper::native_mesh::{ped_draw_handler, render_data_ptrs}` check every pointer with
//! `VirtualQuery`, about six calls per use, and MR used them several times a frame. Under
//! VODKA/LARP each call costs tens of microseconds to milliseconds (CrAcKy and bobinson: 1-6 fps
//! with a custom model or a body pack on). Here the raw pointers are read plainly from the live
//! entity each time and the checked versions run only when one of them changed.
//!
//! Every remaining check in MR goes through [`is_readable`], which counts them for the perf line.

use alloc::vec::Vec;
use core::sync::atomic::{AtomicU32, AtomicUsize, Ordering::Relaxed};

use viper::native_mesh::plausible;
use viper::Ped;
use viper_rt::layout::game::{self as g, native_mesh as nm};

/// Memory checks (system calls) made since the last [`take_checks`].
static CHECKS: AtomicU32 = AtomicU32::new(0);

/// `viper::native_vehicle::is_readable`, counted.
pub(crate) fn is_readable(addr: usize, len: usize) -> bool {
    CHECKS.fetch_add(1, Relaxed);
    viper::native_vehicle::is_readable(addr, len)
}

/// The checks counted so far, and starts over.
pub(crate) fn take_checks() -> u32 {
    CHECKS.swap(0, Relaxed)
}

const SLOTS: usize = 4;
/// `(ped, raw draw handler, validated draw handler)` per recently seen ped.
static DH_CACHE: [[AtomicUsize; 3]; SLOTS] = [const { [const { AtomicUsize::new(0) }; 3] }; SLOTS];
static DH_NEXT: AtomicUsize = AtomicUsize::new(0);
/// `(dh, raw render, raw main, validated first, validated second)` per recently seen handler.
static RD_CACHE: [[AtomicUsize; 5]; SLOTS] = [const { [const { AtomicUsize::new(0) }; 5] }; SLOTS];
static RD_NEXT: AtomicUsize = AtomicUsize::new(0);

#[inline]
unsafe fn rd<T: Copy>(addr: usize) -> T {
    core::ptr::read_unaligned(addr as *const T)
}

/// `viper::native_mesh::ped_draw_handler`, checked only when the entity's drawable pointer changed.
pub(crate) fn ped_draw_handler(ped: &Ped<'_>) -> usize {
    let e = ped.entity();
    if !e.is_alive() {
        return 0;
    }
    let p = e.address();
    if !plausible(p) {
        return 0;
    }
    // The entity is live (pool lookup): its own field is safe to read.
    let raw = unsafe { rd::<usize>(p + g::ENTITY_DRAWABLE) };
    for e in &DH_CACHE {
        if e[0].load(Relaxed) == p && e[1].load(Relaxed) == raw {
            return e[2].load(Relaxed);
        }
    }
    CHECKS.fetch_add(2, Relaxed);
    let dh = viper::native_mesh::ped_draw_handler(ped);
    let i = DH_NEXT.fetch_add(1, Relaxed) % SLOTS;
    DH_CACHE[i][0].store(p, Relaxed);
    DH_CACHE[i][1].store(raw, Relaxed);
    DH_CACHE[i][2].store(dh, Relaxed);
    dh
}

/// `viper::native_mesh::render_data_ptrs`, checked only when one of the handler's pointers changed.
/// `dh` must come from [`ped_draw_handler`] (a live, checked handler).
pub(crate) fn render_data_ptrs(dh: usize) -> Vec<usize> {
    if !plausible(dh) {
        return Vec::new();
    }
    let r = unsafe { rd::<usize>(dh + nm::DH_RENDER_DATA_RENDER) };
    let m = unsafe { rd::<usize>(dh + nm::DH_RENDER_DATA_MAIN) };
    for e in &RD_CACHE {
        if e[0].load(Relaxed) == dh && e[1].load(Relaxed) == r && e[2].load(Relaxed) == m {
            return [e[3].load(Relaxed), e[4].load(Relaxed)].into_iter().filter(|&x| x != 0).collect();
        }
    }
    CHECKS.fetch_add(4, Relaxed);
    let out = viper::native_mesh::render_data_ptrs(dh);
    let i = RD_NEXT.fetch_add(1, Relaxed) % SLOTS;
    RD_CACHE[i][0].store(dh, Relaxed);
    RD_CACHE[i][1].store(r, Relaxed);
    RD_CACHE[i][2].store(m, Relaxed);
    RD_CACHE[i][3].store(out.first().copied().unwrap_or(0), Relaxed);
    RD_CACHE[i][4].store(out.get(1).copied().unwrap_or(0), Relaxed);
    out
}
