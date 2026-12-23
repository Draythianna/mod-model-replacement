//! The camera of the menu and the wardrobe screen: it frames the character on the part being
//! changed while holding the character still.
//!
//! Controller (Xbox & DualSense): Right Stick orbits around the character (left/right) and moves
//! the camera up/down; LT/RT (L2/R2) zooms out/in.
//! Keyboard: Insert/Delete orbit, Home/End zoom in/out, Numpad 9/3 (or Shift + Home/End) move up/down.

use alloc::rc::Rc;
use alloc::vec::Vec;
use core::cell::RefCell;
use core::f32::consts::PI;
use core::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, AtomicUsize, Ordering};

use viper::{Camera, Error, Flow, Game, Key, Ped, Result, ScriptHandle, Vec3};
use viper_rt::command::{self as raw, Args};
use viper_rt::keys::{self, KeyState, KeyTable};
use viper_rt::layout::{Command, Site};

#[cfg(all(target_os = "windows", target_arch = "x86_64"))]
fn code_is(rva: u32, want: &[u8; 16]) -> bool {
    let base = viper_rt::hooks::game_base();
    if base < 0x1_0000 {
        return false;
    }
    let addr = base.wrapping_add(rva as usize);
    if !crate::live_ptrs::is_readable(addr, 16) {
        return false;
    }
    // SAFETY: verified readable across all 16 bytes via `live_ptrs::is_readable`.
    unsafe { core::ptr::read_unaligned(addr as *const [u8; 16]) == *want }
}

#[cfg(not(all(target_os = "windows", target_arch = "x86_64")))]
fn code_is(_rva: u32, _want: &[u8; 16]) -> bool {
    false
}

/// `(Handle entity, bool)`: holds an entity where it is, or lets go of it.
const FREEZE: Command = Command {
    name: "FREEZE_ENTITY",
    hash: 0x294E_68AB_8261_0485,
    handler: Site { name: "FREEZE_ENTITY", rva: 0x03C0_8A00, bytes: &FREEZE_CODE },
    id: Site { name: "FREEZE_ENTITY_ID", rva: 0x03C0_8A4B, bytes: &[0x48, 0xb9, 0x85, 0x04, 0x61, 0x82, 0xab, 0x68, 0x4e, 0x29] },
};
const FREEZE_CODE: [u8; 16] =
    [0x56, 0x57, 0x48, 0x83, 0xec, 0x38, 0x83, 0x79, 0x10, 0x00, 0x48, 0x89, 0xce, 0x78, 0x39, 0x48];

/// `f32 x2` analog triggers (`left_trigger`, `right_trigger` in `0.0..=1.0`) on each game pad
/// device (`PAD_DEVICES`, written by `0x0439_EEF0`: `vmovss [rdi + idx*4 + 0x48], xmm0`).
#[cfg(all(target_os = "windows", target_arch = "x86_64"))]
const PAD_DEVICE_TRIGGERS: usize = 0x48;

/// Run Studio Camera tick every frame (`g.every(0)`) with QPC microsecond `dt` + exponential damping.
const TICK_MS: u64 = 0;
const FOV: f32 = 45.0;
/// Radians per second at full Right Stick X / Ins-Del deflection (~138 deg/s).
const ORBIT_SPEED: f32 = 2.4;
/// Fractional distance change per second at full trigger / Home-End deflection.
const ZOOM_SPEED: f32 = 1.2;
/// Base vertical camera speed (meters per second at ~1.5 m distance).
const HEIGHT_SPEED: f32 = 1.0;
const MIN_ZOOM: f32 = 0.35;
const MAX_ZOOM: f32 = 2.5;
const MIN_DISTANCE: f32 = 0.45;
const MAX_DISTANCE: f32 = 6.5;
/// Target height bounds relative to the ped's center (roughly feet to top of head).
const MIN_HEIGHT: f32 = -0.95;
const MAX_HEIGHT: f32 = 0.85;
/// How long the camera gets to come on before it is asked for again.
const SHOWN_MS: u64 = 700;
const STICK_DEAD_ZONE: f32 = 0.20;
const TRIGGER_DEAD_ZONE: f32 = 0.08;
/// Exponential damping rates (1/sec): responsive `18.0` for direct orbit/zoom, silky `10.0` for preset transitions.
const DAMP_ORBIT_ZOOM: f32 = 18.0;
const DAMP_PRESET: f32 = 10.0;

/// Fast `no_std` exponential decay `exp(-x)` for `x >= 0` (accurate to `< 1e-5` across `[0, 12]`).
#[inline]
pub fn exp_neg(x: f32) -> f32 {
    if !x.is_finite() || x <= 0.0 {
        return 1.0;
    }
    if x >= 12.0 {
        return 0.0;
    }
    // Range reduction: e^(-x) = (e^(-x/8))^8 using 4th-order Taylor on `t = x/8 <= 1.5` (wait: use /16 so t <= 0.75!).
    let t = x * 0.0625;
    let t2 = t * t;
    let e = 1.0 - t + 0.5 * t2 - (1.0 / 6.0) * t2 * t + (1.0 / 24.0) * t2 * t2
        - (1.0 / 120.0) * t2 * t2 * t;
    let e2 = e * e;
    let e4 = e2 * e2;
    let e8 = e4 * e4;
    (e8 * e8).clamp(0.0, 1.0)
}

/// Frame-rate-independent exponential smoothing factor `alpha = 1 - exp(-k * dt)`.
#[inline]
pub fn exp_alpha(k: f32, dt: f32) -> f32 {
    (1.0 - exp_neg(k * dt.clamp(0.001, 0.05))).clamp(0.0, 1.0)
}

/// Smooth cubic response curve for analog sticks (preserves endpoints `±1.0` and `0.0`).
#[inline]
pub fn cubic_stick(v: f32) -> f32 {
    let c = v.clamp(-1.0, 1.0);
    0.35 * c + 0.65 * c * c * c
}

/// Lock-free flag: when `true` (user is on a continuous slider row), `LT`/`RT` act purely as
/// slider Fine/Fast speed modifiers and NEVER zoom the Studio Camera (`LB`/`RB` zoom instead!).
static TRIGGER_ZOOM_SUPPRESSED: AtomicBool = AtomicBool::new(false);

pub fn set_trigger_zoom_suppressed(suppressed: bool) {
    TRIGGER_ZOOM_SUPPRESSED.store(suppressed, Ordering::Release);
}

#[inline]
pub fn is_trigger_zoom_suppressed() -> bool {
    TRIGGER_ZOOM_SUPPRESSED.load(Ordering::Acquire)
}

/// Lock-free mouse orbit/pan/zoom delta accumulators fed by Studio UI WndProc when dragging
/// outside the left panel (in milliradians / millimeters / permille so atomics stay integer-safe).
static MOUSE_ORBIT_MRAD: AtomicU32 = AtomicU32::new(0);
static MOUSE_HEIGHT_MM: AtomicU32 = AtomicU32::new(0);
static MOUSE_ZOOM_PM: AtomicU32 = AtomicU32::new(0);

#[inline]
fn atomic_add_f32_scaled(cell: &AtomicU32, delta: f32, scale: f32) {
    if !delta.is_finite() || delta == 0.0 {
        return;
    }
    let d = (delta * scale) as i32;
    if d != 0 {
        cell.fetch_add(d as u32, Ordering::Relaxed);
    }
}

/// Feeds incremental mouse camera control (orbit radians, height meters, zoom fraction) from WndProc.
pub fn push_mouse_delta(orbit_rad: f32, height_m: f32, zoom_frac: f32) {
    atomic_add_f32_scaled(&MOUSE_ORBIT_MRAD, orbit_rad, 1000.0);
    atomic_add_f32_scaled(&MOUSE_HEIGHT_MM, height_m, 1000.0);
    atomic_add_f32_scaled(&MOUSE_ZOOM_PM, zoom_frac, 1000.0);
}

fn take_mouse_delta() -> (f32, f32, f32) {
    let o = MOUSE_ORBIT_MRAD.swap(0, Ordering::Relaxed) as i32 as f32 * 0.001;
    let h = MOUSE_HEIGHT_MM.swap(0, Ordering::Relaxed) as i32 as f32 * 0.001;
    let z = MOUSE_ZOOM_PM.swap(0, Ordering::Relaxed) as i32 as f32 * 0.001;
    (o, h, z)
}

/// What the camera looks at: height over the middle of the body, distance, and whether from behind.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Focus(pub f32, pub f32, pub bool);

pub const WHOLE: Focus = Focus(0.0, 2.9, false);
/// Where each section is on the body. The first that fits wins.
const FOCUS: &[(&str, Focus)] = &[
    ("Hair / Chest hair", Focus(0.22, 1.3, false)),
    ("Hair / Body hair", Focus(0.1, 2.6, false)),
    ("Hair / Armpit hair", Focus(0.35, 1.3, false)),
    ("Hair / Leg hair", Focus(-0.45, 1.7, false)),
    ("Hair", Focus(0.66, 0.9, false)),
    ("Makeup / Body", Focus(0.1, 2.6, false)),
    ("Makeup", Focus(0.64, 0.75, false)),
    ("Body parts / Nipples", Focus(0.2, 0.75, false)),
    ("Body parts / Genitals", Focus(-0.04, 0.95, false)),
    ("Body parts / Teeth", Focus(0.6, 0.6, false)),
    ("Body parts / Eyes", Focus(0.66, 0.6, false)),
    ("Body parts / Head", Focus(0.64, 0.95, false)),
    ("Body parts / Ears", Focus(0.66, 0.8, false)),
    ("Body parts / Nails", Focus(-0.1, 1.5, false)),
    ("Body parts / Upper body", Focus(0.3, 1.6, false)),
    ("Body parts / Lower body", Focus(-0.4, 1.9, false)),
    ("Body shape / Breast & chest", Focus(0.22, 1.2, false)),
    ("Body shape / Belly", Focus(0.12, 1.3, false)),
    ("Body shape / Obliques", Focus(0.10, 1.35, false)),
    ("Body shape / Butt", Focus(-0.08, 1.3, true)),
    ("Body shape / Hips", Focus(-0.05, 1.5, false)),
    ("Body shape / Back", Focus(0.3, 1.6, true)),
    ("Body shape / Thighs", Focus(-0.35, 1.5, false)),
    ("Body shape / Calves", Focus(-0.65, 1.4, false)),
    ("Body shape / Neck", Focus(0.5, 0.95, false)),
    ("Body shape / Shoulders", Focus(0.42, 1.3, false)),
    ("Body shape / Upper arms", Focus(0.28, 1.5, false)),
    ("Body shape / Forearms", Focus(0.05, 1.6, false)),
    ("Tattoos / Arms", Focus(0.2, 1.7, false)),
    ("Tattoos / Hands", Focus(-0.08, 1.3, false)),
    ("Tattoos / Legs", Focus(-0.5, 1.9, false)),
    ("Tattoos / Back", Focus(0.3, 1.5, true)),
    ("Tattoos / Torso / Butt", Focus(-0.08, 1.3, true)),
    ("Tattoos / Torso", Focus(0.25, 1.4, false)),
    ("Tattoos / Face", Focus(0.64, 0.75, false)),
    ("Tattoos / Head", Focus(0.7, 0.9, true)),
    ("Tattoos / Neck", Focus(0.52, 0.8, false)),
    ("Piercings", Focus(0.64, 0.75, false)),
    ("Headwear", Focus(0.7, 1.1, false)),
    ("Eyewear", Focus(0.66, 0.8, false)),
    ("Face wear", Focus(0.64, 0.9, false)),
    ("Jewelry / Piercings", Focus(0.64, 0.75, false)),
    ("Jewelry / Necklaces", Focus(0.42, 1.0, false)),
    ("Jewelry / Anklets", Focus(-0.85, 1.2, false)),
    ("Jewelry", Focus(0.0, 1.7, false)),
    ("Hands", Focus(-0.08, 1.4, false)),
    ("Tops", Focus(0.28, 1.8, false)),
    ("Outerwear", Focus(0.2, 2.1, false)),
    ("Bottoms", Focus(-0.4, 2.0, false)),
    ("Underwear / Socks", Focus(-0.8, 1.4, false)),
    ("Underwear", Focus(0.05, 2.2, false)),
    ("Footwear", Focus(-0.85, 1.3, false)),
    ("Bags", Focus(0.25, 1.9, true)),
    ("Belts", Focus(0.0, 1.2, false)),
];

/// What to look at for the section at `place`.
pub fn focus(place: &str) -> Focus {
    FOCUS.iter().find(|f| place == f.0 || place.strip_prefix(f.0).is_some_and(|r| r.starts_with(" / "))).map_or(WHOLE, |f| f.1)
}

/// Raw controller analog axes + buttons used for Studio Camera and slider scrubbing
/// (works uniformly across Xbox XInput, DualSense GameInput, and GTA VI `PAD_DEVICES`).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct UnifiedPad {
    /// Combined `XINPUT_GAMEPAD_*` button bitmask (`BTN_DPAD_LEFT/RIGHT`, `BTN_LB/RB`, `BTN_X`, etc.).
    pub buttons: u16,
    /// Right stick X (`-1.0` left .. `+1.0` right).
    pub rx: f32,
    /// Right stick Y (`-1.0` down .. `+1.0` up).
    pub ry: f32,
    /// Left trigger (`LT` / `L2`, `0.0..=1.0`).
    pub lt: f32,
    /// Right trigger (`RT` / `R2`, `0.0..=1.0`).
    pub rt: f32,
}

#[derive(Clone, Copy, Debug, Default, PartialEq)]
struct PadAxes {
    /// Right stick X (`-1.0` left .. `+1.0` right).
    rx: f32,
    /// Right stick Y (`-1.0` down .. `+1.0` up).
    ry: f32,
    /// Left trigger (`LT` / `L2`, `0.0..=1.0`): zoom out.
    lt: f32,
    /// Right trigger (`RT` / `R2`, `0.0..=1.0`): zoom in.
    rt: f32,
    /// `LB` / `L1` shoulder button held (alternate zoom out when `LT`/`RT` are slider modifiers).
    lb: bool,
    /// `RB` / `R1` shoulder button held (alternate zoom in when `LT`/`RT` are slider modifiers).
    rb: bool,
}

impl From<UnifiedPad> for PadAxes {
    #[inline]
    fn from(p: UnifiedPad) -> Self {
        Self {
            rx: p.rx,
            ry: p.ry,
            lt: p.lt,
            rt: p.rt,
            lb: (p.buttons & viper_rt::pad::BTN_LB) != 0,
            rb: (p.buttons & viper_rt::pad::BTN_RB) != 0,
        }
    }
}

/// Combined camera control input for one tick (after deadzones & clamping to `[-1, 1]`).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
struct CameraInput {
    /// Horizontal orbit around the character (`-1.0..=1.0`).
    orbit: f32,
    /// Vertical height pan (`-1.0` down .. `+1.0` up).
    height: f32,
    /// Distance change (`-1.0` zoom in / closer .. `+1.0` zoom out / farther).
    zoom: f32,
}

/// Pure camera rig state (orbit angle, vertical height offset, zoom multiplier, smoothed pose).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
struct Rig {
    /// Target orbit yaw around the character relative to `front` (`0` = front, `PI` = behind).
    orbit: f32,
    /// User vertical height offset added to `focus.0`.
    height_offset: f32,
    /// Distance multiplier applied to `focus.1`.
    zoom: f32,
    /// Smoothed `[height, distance, orbit]`.
    at: Option<[f32; 3]>,
}

impl Rig {
    fn reset_for(&mut self, focus: Focus) {
        self.zoom = 1.0;
        self.height_offset = 0.0;
        self.orbit = if focus.2 { PI } else { 0.0 };
    }

    /// Advances orbit, vertical height offset, and zoom by `dt` seconds using frame-rate-independent
    /// exponential damping (`k = 16.0` for active user orbit/zoom, `k = 10.0` for preset framing)
    /// and returns smoothed `[height, distance, orbit]`.
    fn step(&mut self, focus: Focus, input: CameraInput, dt: f32) -> [f32; 3] {
        self.step_with_mouse(focus, input, (0.0, 0.0, 0.0), dt)
    }

    fn step_with_mouse(
        &mut self,
        focus: Focus,
        input: CameraInput,
        mouse: (f32, f32, f32),
        dt: f32,
    ) -> [f32; 3] {
        let dt = dt.clamp(0.0005, 0.05);
        let zoom_base = if self.zoom <= 0.0 { 1.0 } else { self.zoom };
        let zoom_mul = (1.0 + input.zoom.clamp(-1.0, 1.0) * ZOOM_SPEED * dt + mouse.2).clamp(0.5, 1.5);
        self.zoom = (zoom_base * zoom_mul).clamp(MIN_ZOOM, MAX_ZOOM);

        let goal_distance = (focus.1 * self.zoom).clamp(MIN_DISTANCE, MAX_DISTANCE);
        if focus.1 > 0.0 {
            self.zoom = (goal_distance / focus.1).clamp(MIN_ZOOM, MAX_ZOOM);
        }

        let height_speed = HEIGHT_SPEED * (goal_distance / 1.5).clamp(0.45, 1.35);
        let min_off = MIN_HEIGHT - focus.0;
        let max_off = MAX_HEIGHT - focus.0;
        self.height_offset = (self.height_offset
            + input.height.clamp(-1.0, 1.0) * height_speed * dt
            + mouse.1)
            .clamp(min_off, max_off);
        let goal_height = (focus.0 + self.height_offset).clamp(MIN_HEIGHT, MAX_HEIGHT);

        self.orbit = wrap(self.orbit + input.orbit.clamp(-1.0, 1.0) * ORBIT_SPEED * dt + mouse.0);

        let active_input = input.orbit.abs() > 1e-3
            || input.height.abs() > 1e-3
            || input.zoom.abs() > 1e-3
            || mouse.0.abs() > 1e-4
            || mouse.1.abs() > 1e-4
            || mouse.2.abs() > 1e-4;
        let a_preset = exp_alpha(DAMP_PRESET, dt);
        let a_fast = exp_alpha(DAMP_ORBIT_ZOOM, dt);
        let a = if active_input { a_fast } else { a_preset };

        let goal = [goal_height, goal_distance, self.orbit];
        let at = match self.at {
            None => goal,
            Some(cur) => [
                cur[0] + (goal[0] - cur[0]) * a,
                cur[1] + (goal[1] - cur[1]) * a,
                wrap(cur[2] + wrap(goal[2] - cur[2]) * a_fast),
            ],
        };
        self.at = Some(at);
        at
    }
}

/// Computes `(camera_pos, target_pos)` for a ped at `pos` facing `front` with smoothed `[height, distance, orbit]`.
fn camera_pose(pos: Vec3, front: f32, at: [f32; 3]) -> (Vec3, Vec3) {
    let angle = wrap(front + at[2]);
    let ahead = viper_rt::math::forward(angle);
    // Keep the character right of center so the menu/wardrobe list sits cleanly on the left.
    let aside = Vec3::new(ahead.y, -ahead.x, 0.0) * (at[1] * 0.16);
    let target = Vec3::new(pos.x, pos.y, pos.z + at[0]) + aside;
    let from = target + ahead * at[1] + Vec3::new(0.0, 0.0, at[1] * 0.05);
    (from, target)
}

#[derive(Default)]
struct State {
    on: bool,
    cam: Option<Camera>,
    focus: Option<Focus>,
    rig: Rig,
    /// The character's base facing direction captured when the camera starts.
    front: Option<f32>,
    /// Whom the camera is for, if it isn't the player.
    target: Option<ScriptHandle>,
    held: Vec<ScriptHandle>,
    /// When the camera was last put on screen.
    shown: u64,
    /// Last timestamp (ms) we synced the mirrored script camera when `S_CAM_FINAL_SET` is active.
    last_look_ms: u64,
    /// Last monotonic QPC timestamp (microseconds) for silky 60-240 Hz `dt`.
    last_us: u64,
    /// Focus generation counter bumped whenever `focus` / `target` changes so `render_hook`
    /// transitions smoothly on focus changes and resets cleanly on open/close.
    focus_gen: u32,
    running: bool,
}

#[derive(Clone, Default)]
pub struct Shared(Rc<RefCell<State>>);

fn freeze(who: ScriptHandle, on: bool) {
    let mut a = Args::new();
    a.handle(who).bool(on);
    // SAFETY: (Handle entity, bool); inside VIper's hook, where actions and timers run. The code
    // was checked before anything was held.
    unsafe { raw::call(&FREEZE, &a, 0) };
}

impl Shared {
    /// Looks at a part of the player until [`Shared::off`].
    pub fn look(&self, g: &Game<'_>, focus: Focus) {
        let Ok(mut s) = self.0.try_borrow_mut() else { return };
        if s.focus != Some(focus) {
            s.rig.reset_for(focus);
            s.focus = Some(focus);
            s.focus_gen = s.focus_gen.wrapping_add(1).max(1);
        }
        s.on = true;
        if s.running {
            return;
        }
        s.running = true;
        s.last_us = viper_rt::sys::now_us();
        let me = self.0.clone();
        g.every(TICK_MS, move |g| {
            let Ok(mut s) = me.try_borrow_mut() else { return Ok(Flow::Continue) };
            if !s.on {
                s.running = false;
                return Ok(Flow::Stop);
            }
            if let Err(e) = s.tick(g) {
                viper::log!("camera: {e}");
            }
            Ok(Flow::Continue)
        });
    }

    /// Opportunistically advances the camera from `SharedMenu::tick` when `S_CAM_FINAL_SET`
    /// render-frame hook is unavailable, keeping script-camera fallback responsive.
    pub fn tick_if_fallback(&self, g: &Game<'_>) {
        if render_hook::is_installed() {
            return;
        }
        let Ok(mut s) = self.0.try_borrow_mut() else { return };
        if s.on {
            let _ = s.tick(g);
        }
    }

    /// Whom to look at (`None`: the player).
    pub fn aim(&self, target: Option<ScriptHandle>) {
        let Ok(mut s) = self.0.try_borrow_mut() else { return };
        if s.target != target {
            s.target = target;
            s.rig.at = None;
            s.front = None;
            s.focus_gen = s.focus_gen.wrapping_add(1).max(1);
        }
    }

    pub fn off(&self, g: &Game<'_>) {
        let Ok(mut s) = self.0.try_borrow_mut() else { return };
        s.on = false;
        s.focus = None;
        s.rig.at = None;
        s.front = None;
        set_trigger_zoom_suppressed(false);
        render_hook::set_inactive();
        s.let_go(g);
        let Some(old) = s.cam.take() else { return };
        if let Err(e) = g.stop_rendering_cameras(250) {
            viper::log!("camera: {e}");
        }
        // Let the blend back finish before the camera goes.
        g.after(400, move |_| {
            old.destroy();
            Ok(())
        });
    }
}

/// An angle between -pi and pi.
fn wrap(a: f32) -> f32 {
    viper_rt::math::wrap_angle(a)
}

#[inline]
fn stronger_f32(a: f32, b: f32) -> f32 {
    if b.abs() > a.abs() { b } else { a }
}

#[inline]
fn finite_unit(v: f32) -> f32 {
    if v.is_finite() { v.clamp(-1.0, 1.0) } else { 0.0 }
}

#[inline]
fn finite_trigger(v: f32) -> f32 {
    if v.is_finite() { v.clamp(0.0, 1.0) } else { 0.0 }
}

/// Applies a per-axis stick deadzone and smoothly rescales the active range to `0.0..=1.0`.
fn apply_deadzone(v: f32, deadzone: f32) -> f32 {
    let v = finite_unit(v);
    let a = v.abs();
    if a <= deadzone {
        0.0
    } else {
        ((a - deadzone) / (1.0 - deadzone)).copysign(v)
    }
}

/// Applies a trigger deadzone and smoothly rescales the active range to `0.0..=1.0`.
fn apply_trigger_deadzone(v: f32, deadzone: f32) -> f32 {
    let v = finite_trigger(v);
    if v <= deadzone {
        0.0
    } else {
        (v - deadzone) / (1.0 - deadzone)
    }
}

fn combine_pad_axes(a: PadAxes, b: PadAxes) -> PadAxes {
    PadAxes {
        rx: stronger_f32(a.rx, b.rx),
        ry: stronger_f32(a.ry, b.ry),
        lt: a.lt.max(b.lt),
        rt: a.rt.max(b.rt),
        lb: a.lb || b.lb,
        rb: a.rb || b.rb,
    }
}

fn combine_unified_pad(a: UnifiedPad, b: UnifiedPad) -> UnifiedPad {
    UnifiedPad {
        buttons: a.buttons | b.buttons,
        rx: stronger_f32(a.rx, b.rx),
        ry: stronger_f32(a.ry, b.ry),
        lt: a.lt.max(b.lt),
        rt: a.rt.max(b.rt),
    }
}

/// Combines keyboard keys and raw controller axes into camera movement input.
///
/// When `trigger_zoom_suppressed` is `true` (active slider row), `LT`/`RT` are reserved exclusively
/// as slider Fine/Fast speed modifiers and do NOT zoom the camera; `LB`/`RB` zoom out/in instead!
fn combine_input_with_opts(table: &KeyTable, pad: PadAxes, trigger_zoom_suppressed: bool) -> CameraInput {
    let key = |a: Key, b: Key| f32::from(u8::from(table.is_down(b))) - f32::from(u8::from(table.is_down(a)));
    let shift = table.is_down(Key::Shift);
    let kb_orbit = key(Key::Insert, Key::Delete);
    let kb_zoom = if shift { 0.0 } else { key(Key::Home, Key::End) };
    let kb_height = (key(Key::Numpad3, Key::Numpad9) + if shift { key(Key::End, Key::Home) } else { 0.0 }).clamp(-1.0, 1.0);

    let pad_orbit = cubic_stick(apply_deadzone(pad.rx, STICK_DEAD_ZONE));
    let pad_height = cubic_stick(apply_deadzone(pad.ry, STICK_DEAD_ZONE));
    let pad_zoom = if trigger_zoom_suppressed {
        // Reserve LT/RT exclusively for slider Fine/Fast speed modifiers; allow LB/RB to zoom!
        let lb = if pad.lb { 0.75 } else { 0.0 };
        let rb = if pad.rb { 0.75 } else { 0.0 };
        lb - rb
    } else {
        let pad_lt = apply_trigger_deadzone(pad.lt, TRIGGER_DEAD_ZONE);
        let pad_rt = apply_trigger_deadzone(pad.rt, TRIGGER_DEAD_ZONE);
        // LT/L2 zooms out (+), RT/R2 zooms in (-).
        pad_lt - pad_rt
    };

    CameraInput {
        orbit: (kb_orbit + pad_orbit).clamp(-1.0, 1.0),
        height: (kb_height + pad_height).clamp(-1.0, 1.0),
        zoom: (kb_zoom + pad_zoom).clamp(-1.0, 1.0),
    }
}

fn combine_input(table: &KeyTable, pad: PadAxes) -> CameraInput {
    combine_input_with_opts(table, pad, false)
}

/// Whether any keyboard camera or movement key is physically held down (used ONLY to suppress
/// LARP's fake keyboard-to-pad `PAD_DEVICES` mirror — NEVER silences real XInput or GameInput
/// controllers, and NEVER triggers on unrelated keys like CapsLock, NumLock, or mouse buttons!).
fn keyboard_camera_busy(table: &KeyTable) -> bool {
    const CAMERA_AND_MOVE_KEYS: [Key; 16] = [
        Key::W,
        Key::A,
        Key::S,
        Key::D,
        Key::Q,
        Key::E,
        Key::Insert,
        Key::Delete,
        Key::Home,
        Key::End,
        Key::Numpad3,
        Key::Numpad9,
        Key::Up,
        Key::Down,
        Key::Left,
        Key::Right,
    ];
    CAMERA_AND_MOVE_KEYS.iter().any(|&k| table.is_down(k))
}

/// Reads Right Stick, LT/RT, and buttons (`LB`/`RB`/`DPAD`/`X`) from the game's own pad devices
/// (`PAD_DEVICES`), which carry whatever controller the runtime feeds the game — including native
/// DualSense and Xbox pads — even while an open mod menu disables game control actions.
#[cfg(all(target_os = "windows", target_arch = "x86_64"))]
fn read_game_device_unified() -> UnifiedPad {
    use viper_rt::layout::game as g;
    if !viper_rt::link::is_linked() {
        return UnifiedPad::default();
    }
    let vtable = viper_rt::link::game_addr(g::PAD_DEVICE_VTABLE);
    let mut out = UnifiedPad::default();
    if let Some(dev_pad) = viper_rt::pad::read_game_devices() {
        out.buttons |= dev_pad.buttons;
    }
    for i in 0..g::PAD_DEVICE_COUNT {
        let dev = viper_rt::link::game_addr(g::PAD_DEVICES) + i * g::PAD_DEVICE_STRIDE;
        // SAFETY: static pad-device array of the linked game image; verified by vtable match.
        unsafe {
            use core::ptr::read_volatile as rd;
            if rd(dev as *const usize) != vtable {
                continue;
            }
            if rd((dev + g::PAD_DEVICE_CONNECTED) as *const u8) != 1 {
                continue;
            }
            let lt = finite_trigger(rd((dev + PAD_DEVICE_TRIGGERS) as *const f32));
            let rt = finite_trigger(rd((dev + PAD_DEVICE_TRIGGERS + 4) as *const f32));
            let rx = finite_unit(rd((dev + g::PAD_DEVICE_STICKS + 8) as *const f32));
            // The game negates stick Y when writing PAD_DEVICE_STICKS (`0x007A_44EB..0x007A_450A`).
            let ry = finite_unit(-rd((dev + g::PAD_DEVICE_STICKS + 12) as *const f32));
            out = combine_unified_pad(out, UnifiedPad { buttons: 0, rx, ry, lt, rt });
        }
    }
    out
}

#[cfg(not(all(target_os = "windows", target_arch = "x86_64")))]
fn read_game_device_unified() -> UnifiedPad {
    UnifiedPad::default()
}

/// Bitmask of XInput user indices `0..4` that answered connected on the last probe.
/// Polling disconnected XInput slots on Windows 11 triggers synchronous kernel HID re-enumeration
/// stalls (0.5–3 ms per slot -> up to 12 ms stutter per render frame for DualSense users!).
/// Connected slots are polled at full 60–240 Hz; disconnected slots re-probe only every 2,000 ms!
static XINPUT_CONNECTED_MASK: AtomicU32 = AtomicU32::new(0);
static XINPUT_LAST_PROBE_MS: AtomicU64 = AtomicU64::new(0);
static GAMEINPUT_MISS_UNTIL_MS: AtomicU64 = AtomicU64::new(0);

#[inline]
fn poll_xinput_and_gameinput_fast(
    now_ms: u64,
    mut out: UnifiedPad,
    allow_disconnected_reprobe: bool,
) -> UnifiedPad {
    if viper_rt::win32::focused_window().is_some() {
        let last_probe = XINPUT_LAST_PROBE_MS.load(Ordering::Relaxed);
        let probe_period = if allow_disconnected_reprobe { 2_000 } else { 30_000 };
        let probe_all = last_probe == 0 || now_ms.saturating_sub(last_probe) >= probe_period;
        let mask = if probe_all {
            XINPUT_LAST_PROBE_MS.store(now_ms.max(1), Ordering::Relaxed);
            0xFu32
        } else {
            XINPUT_CONNECTED_MASK.load(Ordering::Relaxed)
        };
        if mask != 0 {
            let mut next_mask = XINPUT_CONNECTED_MASK.load(Ordering::Relaxed);
            for user_index in 0..4u32 {
                let bit = 1u32 << user_index;
                if (mask & bit) == 0 {
                    continue;
                }
                if let Some(st) = viper_rt::win32::xinput_get_state(user_index) {
                    next_mask |= bit;
                    let gp = st.gamepad;
                    let pad = UnifiedPad {
                        buttons: gp.buttons,
                        rx: finite_unit(f32::from(gp.thumb_rx) / 32767.0),
                        ry: finite_unit(f32::from(gp.thumb_ry) / 32767.0),
                        lt: finite_trigger(f32::from(gp.left_trigger) / 255.0),
                        rt: finite_trigger(f32::from(gp.right_trigger) / 255.0),
                    };
                    out = combine_unified_pad(out, pad);
                } else {
                    next_mask &= !bit;
                }
            }
            XINPUT_CONNECTED_MASK.store(next_mask, Ordering::Relaxed);
        }
    }
    if now_ms >= GAMEINPUT_MISS_UNTIL_MS.load(Ordering::Relaxed) {
        if let Some(gi) = viper_rt::pad::read_gameinput() {
            let pad = UnifiedPad {
                buttons: viper_rt::pad::gameinput_to_xinput(gi.buttons),
                rx: finite_unit(gi.right_x),
                ry: finite_unit(gi.right_y),
                lt: finite_trigger(gi.left_trigger),
                rt: finite_trigger(gi.right_trigger),
            };
            out = combine_unified_pad(out, pad);
        } else {
            GAMEINPUT_MISS_UNTIL_MS.store(now_ms.saturating_add(30_000), Ordering::Relaxed);
        }
    }
    out
}

/// Unified controller reader merging XInput, VIper bus buttons, GameInput, and GTA VI `PAD_DEVICES`.
/// Works identically across Xbox, DualSense, GameInput, and LARP/VODKA/Darner pads for both Studio
/// Camera and slider D-Pad/LT/RT controls.
///
/// NOTE: Real hardware controllers (`xinput_get_state` and lock-free `read_gameinput`) are NEVER
/// gated by `keyboard_busy` — only `PAD_DEVICES` (which may carry LARP's keyboard stand-in) is!
pub fn read_unified_pad(now_ms: u64, keyboard_busy: bool) -> UnifiedPad {
    let mut out = UnifiedPad::default();
    let gp_state = viper_rt::pad::read_game_pad(now_ms);
    out.buttons |= gp_state.buttons;
    out.lt = out.lt.max(f32::from(gp_state.left_trigger) / 255.0);
    out.rt = out.rt.max(f32::from(gp_state.right_trigger) / 255.0);
    out = poll_xinput_and_gameinput_fast(now_ms, out, true);
    if !keyboard_busy {
        out = combine_unified_pad(out, read_game_device_unified());
    }
    out
}

/// Fast zero-stall 60–240 Hz render-thread controller read merging connected hardware XInput,
/// free-threaded `IGameInput`, and GTA VI `PAD_DEVICES` volatile state — ZERO disconnected-slot
/// XInput HID stalls!
fn read_unified_pad_60hz(now_ms: u64, keyboard_busy: bool) -> UnifiedPad {
    let out = if !keyboard_busy {
        read_game_device_unified()
    } else {
        UnifiedPad::default()
    };
    poll_xinput_and_gameinput_fast(now_ms, out, false)
}

impl State {
    fn let_go(&mut self, g: &Game<'_>) {
        for old in self.held.drain(..) {
            if g.entity_from_handle(old).is_ok() {
                freeze(old, false);
            }
        }
    }

    fn subject<'g>(&self, g: &'g Game<'_>) -> Result<Ped<'g>> {
        match self.target {
            Some(who) => g.ped_from_handle(who).ok_or(Error::EntityGone),
            None => Ok(*g.player()?),
        }
    }

    /// Holds the player still, whoever they are now, and the character the camera is for.
    fn hold(&mut self, g: &Game<'_>) {
        if !code_is(FREEZE.handler.rva, &FREEZE_CODE) {
            return;
        }
        let Ok(me) = g.player() else { return };
        let mut want: Vec<ScriptHandle> = Vec::new();
        for p in [Some(*me), self.target.and_then(|h| g.ped_from_handle(h))].into_iter().flatten() {
            if !p.vehicle().is_ok_and(|v| v.is_some()) {
                want.extend(p.entity().handle().ok());
            }
        }
        if self.held != want {
            self.let_go(g);
            for &who in &want {
                freeze(who, true);
            }
            self.held = want;
        }
    }

    fn tick(&mut self, g: &Game<'_>) -> Result<()> {
        let now = g.now_ms();
        let now_us = viper_rt::sys::now_us();
        let dt = if self.last_us != 0 && now_us > self.last_us {
            ((now_us - self.last_us) as f32 * 1e-6).clamp(0.001, 0.05)
        } else {
            1.0 / 60.0
        };
        self.last_us = now_us;
        let Some(focus) = self.focus else { return Ok(()) };
        let me = self.subject(g)?;
        let (pos, heading) = (me.position()?, me.heading()?);
        let front = *self.front.get_or_insert(heading);
        self.hold(g);

        // Publish subject anchor & focus to the true 60–240 Hz `S_CAM_FINAL_SET` + `S_CAM_TO_VIEW`
        // dual render hooks! When BOTH hooks are active, NO script camera (`g.create_camera` /
        // `cam.look_at`) is created (matching Modmee `creator.inc:4206`), eliminating 100 ms
        // script-camera fights and delivering true display-refresh-rate silky orbit/zoom/pan!
        render_hook::publish_anchor(pos, front, focus, self.focus_gen);

        if render_hook::has_direct_view_override(now_us) {
            if let Some(old) = self.cam.take() {
                let _ = g.stop_rendering_cameras(0);
                old.destroy();
            }
            return Ok(());
        }

        let hook_live = render_hook::is_firing(now_us);
        let (from, target) = if hook_live {
            if let Some(mirrored) = render_hook::read_mirrored_pose() {
                mirrored
            } else {
                let at = self.rig.at.unwrap_or([focus.0, focus.1, if focus.2 { PI } else { 0.0 }]);
                camera_pose(pos, front, at)
            }
        } else {
            let table = keys::read_game_keyboard();
            let pad = PadAxes::from(read_unified_pad(now, keyboard_camera_busy(&table)));
            let input = combine_input_with_opts(&table, pad, is_trigger_zoom_suppressed());
            let mouse = take_mouse_delta();
            let at = self.rig.step_with_mouse(focus, input, mouse, dt);
            camera_pose(pos, front, at)
        };

        let cam = match self.cam {
            Some(c) => c,
            None => {
                if g.cameras_rendering() {
                    // A scene of the game, or our own camera going away: later.
                    return Ok(());
                }
                let view = g.gameplay_camera();
                let c = g.create_camera(from, view.rotation, FOV)?;
                c.look_at(from, target)?;
                if let Err(e) = g.render_cameras(&c, 250) {
                    c.destroy();
                    return Err(e);
                }
                viper::log!("camera: on");
                self.shown = now;
                self.last_look_ms = now;
                self.cam = Some(c);
                c
            }
        };
        // When `S_CAM_FINAL_SET` drives `0x0A02_CF40` directly on every display frame, only sync
        // the backing script camera every 100 ms for streaming/frustum alignment (zero script fight!).
        if !hook_live || now.saturating_sub(self.last_look_ms) >= 100 {
            self.last_look_ms = now;
            if cam.look_at(from, target).is_err() {
                // The game took the camera away (a cutscene, a loading screen).
                viper::log!("camera: gone");
                self.cam = None;
            } else if now > self.shown + SHOWN_MS && !g.cameras_rendering() {
                // The game went back to its own camera by itself.
                viper::log!("camera: the game switched it off; on again");
                self.shown = now;
                g.render_cameras(&cam, 0)?;
            }
        }
        Ok(())
    }
}

// =================================================================================================
// Dual Per-Render-Frame Studio Camera & DOF Focus Lock:
//   1. `0x05DB_2BD0` (`S_CAM_FINAL_SET`) — game camera manager -> `CV_FINAL_RVA` (`0x0A02_CF40`)
//   2. `0x00A8_1B08` (`S_CAM_TO_VIEW`)   — `CV_FINAL_RVA` handed to renderer on EVERY display frame
// Adapted from `Modmee/modmee-character-editor` (`creator.inc:4205-4562`, GPL-3.0-or-later).
// Active ONLY while Studio Camera is open; cleanly skips if another mod already owns either site.
// =================================================================================================

#[cfg(all(target_os = "windows", target_arch = "x86_64"))]
mod render_hook {
    use super::*;
    use core::ffi::c_void;
    use viper_rt::hooks;

    const RVA_CAM_FINAL_SET: u32 = 0x05DB_2BD0;
    const PROLOGUE_CAM_FINAL_SET: &[u8] = &[
        0x48, 0x89, 0xCA, 0x48, 0x8D, 0x0D, 0x66, 0xA3, 0x27, 0x04, 0xE9, 0xD1, 0xCC, 0x5F, 0xFF,
    ];
    /// Mid-function site where GTA VI hands `0x0A02_CF40` (`CV_FINAL_RVA`) to the renderer each frame:
    /// `lea rdx, [rip+0x095ab431] ; mov rcx, rdi ; call 0x053AF8B0` (15 bytes -> resumes at `+15`).
    const RVA_CAM_TO_VIEW: u32 = 0x00A8_1B08;
    const PROLOGUE_CAM_TO_VIEW: &[u8] = &[
        0x48, 0x8D, 0x15, 0x31, 0xB4, 0x5A, 0x09, 0x48, 0x89, 0xF9, 0xE8, 0x99, 0xDD, 0x92, 0x04,
    ];
    const CV_FINAL_RVA: usize = 0x0A02_CF40;
    const CV_COPY_RVA: usize = 0x053A_F8B0;

    static HOOK_INSTALLED: AtomicBool = AtomicBool::new(false);
    static HOOK2_INSTALLED: AtomicBool = AtomicBool::new(false);
    static ACTIVE: AtomicBool = AtomicBool::new(false);
    static GAME_BASE: AtomicUsize = AtomicUsize::new(0);
    static CV_FINAL_ADDR: AtomicUsize = AtomicUsize::new(0);
    static CV_COPY_ADDR: AtomicUsize = AtomicUsize::new(0);
    static CAM_TO_VIEW_RESUME: AtomicUsize = AtomicUsize::new(0);

    // Seqlock: script thread -> render thread (subject anchor & focus).
    static ANCHOR_SEQ: AtomicU32 = AtomicU32::new(0);
    static POS_X: AtomicU32 = AtomicU32::new(0);
    static POS_Y: AtomicU32 = AtomicU32::new(0);
    static POS_Z: AtomicU32 = AtomicU32::new(0);
    static FRONT_BITS: AtomicU32 = AtomicU32::new(0);
    static FOCUS_H: AtomicU32 = AtomicU32::new(0);
    static FOCUS_D: AtomicU32 = AtomicU32::new(0);
    static FOCUS_BEHIND: AtomicU32 = AtomicU32::new(0);
    static FOCUS_GEN: AtomicU32 = AtomicU32::new(0);

    // Seqlock: render thread -> script thread (mirrored live camera pose for fallback `cam.look_at`).
    static MIRROR_SEQ: AtomicU32 = AtomicU32::new(0);
    static MIRROR_VALID: AtomicBool = AtomicBool::new(false);
    static MIRROR_FX: AtomicU32 = AtomicU32::new(0);
    static MIRROR_FY: AtomicU32 = AtomicU32::new(0);
    static MIRROR_FZ: AtomicU32 = AtomicU32::new(0);
    static MIRROR_TX: AtomicU32 = AtomicU32::new(0);
    static MIRROR_TY: AtomicU32 = AtomicU32::new(0);
    static MIRROR_TZ: AtomicU32 = AtomicU32::new(0);

    // Seqlock: cached orthonormal studio camera frame shared safely between `S_CAM_FINAL_SET` and
    // `S_CAM_TO_VIEW` so concurrent or same-frame callbacks NEVER double-step `RENDER_RIG`!
    static STAMP_SEQ: AtomicU32 = AtomicU32::new(0);
    static STAMP_VALID: AtomicBool = AtomicBool::new(false);
    static STAMP_DATA: [AtomicU32; 13] = [const { AtomicU32::new(0) }; 13];
    static IN_CAM_STEP: AtomicBool = AtomicBool::new(false);
    static LAST_STEP_US: AtomicU64 = AtomicU64::new(0);

    static LAST_HOOK_US: AtomicU64 = AtomicU64::new(0);
    static LAST_HOOK2_US: AtomicU64 = AtomicU64::new(0);
    static mut RENDER_RIG: Rig = Rig { orbit: 0.0, height_offset: 0.0, zoom: 1.0, at: None };
    static mut LAST_FOCUS_GEN: u32 = 0;
    static mut SMOOTH_POS: [f32; 3] = [0.0; 3];
    static mut SMOOTH_POS_INIT: bool = false;

    #[inline]
    fn sqrt_f32(x: f32) -> f32 {
        if x <= 0.0 || !x.is_finite() {
            return 0.0;
        }
        let mut g = x * 0.5 + 0.5;
        for _ in 0..7 {
            g = 0.5 * (g + x / g);
        }
        g
    }

    #[inline]
    pub fn is_installed() -> bool {
        HOOK_INSTALLED.load(Ordering::Acquire) || HOOK2_INSTALLED.load(Ordering::Acquire)
    }

    /// Returns `true` when either `S_CAM_FINAL_SET` or `S_CAM_TO_VIEW` is installed and actively
    /// firing (heartbeat updated within the last `250 ms`).
    #[inline]
    pub fn is_firing(now_us: u64) -> bool {
        let h1 = HOOK_INSTALLED.load(Ordering::Acquire) && {
            let t = LAST_HOOK_US.load(Ordering::Acquire);
            t != 0 && now_us.saturating_sub(t) <= 250_000
        };
        let h2 = HOOK2_INSTALLED.load(Ordering::Acquire) && {
            let t = LAST_HOOK2_US.load(Ordering::Acquire);
            t != 0 && now_us.saturating_sub(t) <= 250_000
        };
        h1 || h2
    }

    /// Returns `true` when BOTH `S_CAM_FINAL_SET` and `S_CAM_TO_VIEW` are installed and `S_CAM_TO_VIEW`
    /// is actively firing on display frames -> NO script camera (`g.create_camera`) is needed!
    #[inline]
    pub fn has_direct_view_override(now_us: u64) -> bool {
        if !HOOK_INSTALLED.load(Ordering::Acquire) || !HOOK2_INSTALLED.load(Ordering::Acquire) {
            return false;
        }
        let t2 = LAST_HOOK2_US.load(Ordering::Acquire);
        t2 != 0 && now_us.saturating_sub(t2) <= 250_000
    }

    pub fn publish_anchor(pos: Vec3, front: f32, focus: Focus, focus_gen: u32) {
        ANCHOR_SEQ.fetch_add(1, Ordering::AcqRel);
        POS_X.store(pos.x.to_bits(), Ordering::Relaxed);
        POS_Y.store(pos.y.to_bits(), Ordering::Relaxed);
        POS_Z.store(pos.z.to_bits(), Ordering::Relaxed);
        FRONT_BITS.store(front.to_bits(), Ordering::Relaxed);
        FOCUS_H.store(focus.0.to_bits(), Ordering::Relaxed);
        FOCUS_D.store(focus.1.to_bits(), Ordering::Relaxed);
        FOCUS_BEHIND.store(u32::from(focus.2), Ordering::Relaxed);
        FOCUS_GEN.store(focus_gen, Ordering::Relaxed);
        ANCHOR_SEQ.fetch_add(1, Ordering::Release);
        ACTIVE.store(true, Ordering::Release);
    }

    pub fn read_mirrored_pose() -> Option<(Vec3, Vec3)> {
        if !MIRROR_VALID.load(Ordering::Acquire) {
            return None;
        }
        let s0 = MIRROR_SEQ.load(Ordering::Acquire);
        if (s0 & 1) != 0 {
            return None;
        }
        let from = Vec3::new(
            f32::from_bits(MIRROR_FX.load(Ordering::Relaxed)),
            f32::from_bits(MIRROR_FY.load(Ordering::Relaxed)),
            f32::from_bits(MIRROR_FZ.load(Ordering::Relaxed)),
        );
        let tgt = Vec3::new(
            f32::from_bits(MIRROR_TX.load(Ordering::Relaxed)),
            f32::from_bits(MIRROR_TY.load(Ordering::Relaxed)),
            f32::from_bits(MIRROR_TZ.load(Ordering::Relaxed)),
        );
        if MIRROR_SEQ.load(Ordering::Acquire) != s0 {
            return None;
        }
        if (from.x + from.y + from.z + tgt.x + tgt.y + tgt.z).is_finite() {
            Some((from, tgt))
        } else {
            None
        }
    }

    pub fn set_inactive() {
        ACTIVE.store(false, Ordering::Release);
        MIRROR_VALID.store(false, Ordering::Release);
        STAMP_VALID.store(false, Ordering::Release);
        LAST_STEP_US.store(0, Ordering::Relaxed);
        if IN_CAM_STEP
            .compare_exchange(false, true, Ordering::Acquire, Ordering::Relaxed)
            .is_ok()
        {
            unsafe {
                RENDER_RIG.at = None;
                LAST_FOCUS_GEN = 0;
                SMOOTH_POS_INIT = false;
            }
            IN_CAM_STEP.store(false, Ordering::Release);
        }
    }

    #[inline]
    fn write_stamp_cache(right: [f32; 3], fwd: [f32; 3], up: [f32; 3], from: Vec3, dist: f32) {
        let vals = [
            right[0], right[1], right[2],
            fwd[0], fwd[1], fwd[2],
            up[0], up[1], up[2],
            from.x, from.y, from.z,
            dist,
        ];
        STAMP_SEQ.fetch_add(1, Ordering::AcqRel);
        for (i, &v) in vals.iter().enumerate() {
            STAMP_DATA[i].store(v.to_bits(), Ordering::Relaxed);
        }
        STAMP_SEQ.fetch_add(1, Ordering::Release);
        STAMP_VALID.store(true, Ordering::Release);
    }

    #[inline]
    fn read_stamp_cache() -> Option<([f32; 3], [f32; 3], [f32; 3], [f32; 3], f32)> {
        if !STAMP_VALID.load(Ordering::Acquire) {
            return None;
        }
        let s0 = STAMP_SEQ.load(Ordering::Acquire);
        if (s0 & 1) != 0 {
            return None;
        }
        let mut vals = [0.0f32; 13];
        for (i, slot) in vals.iter_mut().enumerate() {
            *slot = f32::from_bits(STAMP_DATA[i].load(Ordering::Relaxed));
        }
        if STAMP_SEQ.load(Ordering::Acquire) != s0 {
            return None;
        }
        Some((
            [vals[0], vals[1], vals[2]],
            [vals[3], vals[4], vals[5]],
            [vals[6], vals[7], vals[8]],
            [vals[9], vals[10], vals[11]],
            vals[12],
        ))
    }

    /// Thread-safe, zero-double-step Studio Camera integrator & `0x0A02_CF40` writer shared by
    /// BOTH `S_CAM_FINAL_SET` (`0x05DB_2BD0`) and `S_CAM_TO_VIEW` (`0x00A8_1B08`).
    unsafe fn step_and_stamp_frame(
        final_frame: usize,
        now_us: u64,
        now_ms: u64,
        cached_pad: Option<UnifiedPad>,
    ) {
        if !ACTIVE.load(Ordering::Acquire) {
            return;
        }

        // Advance `RENDER_RIG` at most once per display frame (`>= 1.5 ms` = up to 666 Hz!) and
        // serialize cleanly if `S_CAM_FINAL_SET` and `S_CAM_TO_VIEW` ever run on different threads.
        let prev_step = LAST_STEP_US.load(Ordering::Acquire);
        let need_step = prev_step == 0 || now_us.saturating_sub(prev_step) >= 1_500 || !STAMP_VALID.load(Ordering::Acquire);
        if need_step
            && IN_CAM_STEP
                .compare_exchange(false, true, Ordering::Acquire, Ordering::Relaxed)
                .is_ok()
        {
            let s0 = ANCHOR_SEQ.load(Ordering::Acquire);
            if (s0 & 1) == 0 {
                let px = f32::from_bits(POS_X.load(Ordering::Relaxed));
                let py = f32::from_bits(POS_Y.load(Ordering::Relaxed));
                let pz = f32::from_bits(POS_Z.load(Ordering::Relaxed));
                let front = f32::from_bits(FRONT_BITS.load(Ordering::Relaxed));
                let focus = Focus(
                    f32::from_bits(FOCUS_H.load(Ordering::Relaxed)),
                    f32::from_bits(FOCUS_D.load(Ordering::Relaxed)),
                    FOCUS_BEHIND.load(Ordering::Relaxed) != 0,
                );
                let fgen = FOCUS_GEN.load(Ordering::Relaxed);
                if ANCHOR_SEQ.load(Ordering::Acquire) == s0
                    && (px + py + pz + front + focus.0 + focus.1).is_finite()
                    && focus.1 > 0.1
                {
                    let prev_us = LAST_STEP_US.swap(now_us, Ordering::AcqRel);
                    let gap_us = now_us.saturating_sub(prev_us);
                    let dt = if prev_us == 0 || gap_us > 250_000 {
                        1.0 / 60.0
                    } else {
                        (gap_us as f32 * 1e-6).clamp(0.0005, 0.05)
                    };

                    if fgen != LAST_FOCUS_GEN {
                        RENDER_RIG.reset_for(focus);
                        LAST_FOCUS_GEN = fgen;
                    }

                    let jump_sq = if SMOOTH_POS_INIT {
                        let dx = px - SMOOTH_POS[0];
                        let dy = py - SMOOTH_POS[1];
                        let dz = pz - SMOOTH_POS[2];
                        dx * dx + dy * dy + dz * dz
                    } else {
                        f32::INFINITY
                    };
                    if !SMOOTH_POS_INIT || gap_us > 400_000 || jump_sq > 1.5 {
                        SMOOTH_POS = [px, py, pz];
                        SMOOTH_POS_INIT = true;
                    } else {
                        let ap = exp_alpha(20.0, dt);
                        SMOOTH_POS[0] += (px - SMOOTH_POS[0]) * ap;
                        SMOOTH_POS[1] += (py - SMOOTH_POS[1]) * ap;
                        SMOOTH_POS[2] += (pz - SMOOTH_POS[2]) * ap;
                    }

                    let table = keys::read_game_keyboard();
                    let kb_cam_busy = keyboard_camera_busy(&table);
                    let up = if !kb_cam_busy {
                        cached_pad.unwrap_or_else(|| read_unified_pad_60hz(now_ms, false))
                    } else {
                        read_unified_pad_60hz(now_ms, true)
                    };
                    let pad = PadAxes::from(up);
                    let input = combine_input_with_opts(&table, pad, is_trigger_zoom_suppressed());
                    let mouse = take_mouse_delta();
                    let at = RENDER_RIG.step_with_mouse(focus, input, mouse, dt);
                    let smooth_pos = Vec3::new(SMOOTH_POS[0], SMOOTH_POS[1], SMOOTH_POS[2]);
                    let (from, target) = camera_pose(smooth_pos, front, at);

                    MIRROR_SEQ.fetch_add(1, Ordering::AcqRel);
                    MIRROR_FX.store(from.x.to_bits(), Ordering::Relaxed);
                    MIRROR_FY.store(from.y.to_bits(), Ordering::Relaxed);
                    MIRROR_FZ.store(from.z.to_bits(), Ordering::Relaxed);
                    MIRROR_TX.store(target.x.to_bits(), Ordering::Relaxed);
                    MIRROR_TY.store(target.y.to_bits(), Ordering::Relaxed);
                    MIRROR_TZ.store(target.z.to_bits(), Ordering::Relaxed);
                    MIRROR_SEQ.fetch_add(1, Ordering::Release);
                    MIRROR_VALID.store(true, Ordering::Release);

                    let f_raw = [target.x - from.x, target.y - from.y, target.z - from.z];
                    let fl = sqrt_f32(f_raw[0] * f_raw[0] + f_raw[1] * f_raw[1] + f_raw[2] * f_raw[2]);
                    if fl > 1e-4 {
                        let fwd = [f_raw[0] / fl, f_raw[1] / fl, f_raw[2] / fl];
                        let mut right = [fwd[1], -fwd[0], 0.0];
                        let rl = sqrt_f32(right[0] * right[0] + right[1] * right[1]);
                        if rl > 1e-4 {
                            right[0] /= rl;
                            right[1] /= rl;
                            let up_v = [
                                right[1] * fwd[2] - right[2] * fwd[1],
                                right[2] * fwd[0] - right[0] * fwd[2],
                                right[0] * fwd[1] - right[1] * fwd[0],
                            ];
                            write_stamp_cache(right, fwd, up_v, from, at[1].max(0.25));
                        }
                    }
                }
            }
            IN_CAM_STEP.store(false, Ordering::Release);
        }

        let Some((right, fwd, up, from, focus_dist)) = read_stamp_cache() else {
            return;
        };

        let m = final_frame as *mut f32;
        let w = (m.add(15) as *const u32).read_unaligned();
        let ox = 32.0 * ((w & 0xFFFF) as i16 as f32);
        let oy = 32.0 * ((w >> 16) as i16 as f32);
        for i in 0..3 {
            m.add(i).write_unaligned(right[i]);
            m.add(4 + i).write_unaligned(fwd[i]);
            m.add(8 + i).write_unaligned(up[i]);
        }
        m.add(12).write_unaligned(from[0] - ox);
        m.add(13).write_unaligned(from[1] - oy);
        m.add(14).write_unaligned(from[2]);
        m.add(20).write_unaligned(FOV);
        m.add(21).write_unaligned(0.05);

        // Lock DOF focus plane cleanly onto the character & disable motion blur so close-up face
        // sculpting is razor-sharp with zero camera focus hunting!
        for i in 16..20 {
            m.add(i).write_unaligned(0.5);
        }
        m.add(23).write_unaligned(1.0);
        m.add(24).write_unaligned(1.5);
        m.add(25).write_unaligned(1.0);
        m.add(26).write_unaligned(90.0);
        m.add(27).write_unaligned(1.0);
        m.add(28).write_unaligned(3.5); // steady studio aperture
        m.add(29).write_unaligned(focus_dist); // exact focus plane on subject
        m.add(30).write_unaligned(1.0);
        m.add(31).write_unaligned(100.0);
        m.add(32).write_unaligned(300.0);
        for i in 33..=40 {
            m.add(i).write_unaligned(0.0);
        }
    }

    unsafe extern "win64" fn hook_cam_final_set(src_frame: usize) {
        let base = GAME_BASE.load(Ordering::Relaxed);
        if base == 0 {
            return;
        }
        let final_frame = base + CV_FINAL_RVA;
        let copy_fn: unsafe extern "win64" fn(usize, usize) =
            core::mem::transmute(base + CV_COPY_RVA);
        copy_fn(final_frame, src_frame);

        let now_us = viper_rt::sys::now_us();
        LAST_HOOK_US.store(now_us, Ordering::Release);

        let now_ms = viper_rt::sys::now_ms();
        step_and_stamp_frame(final_frame, now_us, now_ms, None);
    }

    unsafe extern "win64" fn on_cam_to_view() {
        let final_frame = CV_FINAL_ADDR.load(Ordering::Relaxed);
        if final_frame == 0 {
            return;
        }
        let now_us = viper_rt::sys::now_us();
        LAST_HOOK2_US.store(now_us, Ordering::Release);
        let now_ms = viper_rt::sys::now_ms();
        step_and_stamp_frame(final_frame, now_us, now_ms, None);
    }

    /// Mid-function 15-byte hook stub for `S_CAM_TO_VIEW` (`0x00A8_1B08`):
    /// - 2-instruction zero-overhead bypass when Studio Camera is closed (`ACTIVE == 0`).
    /// - When `ACTIVE == 1`, calls `on_cam_to_view()` with strict 16-byte Win64 stack alignment
    ///   (`sub rsp, 0x20`) right before handing `CV_FINAL_RVA` (`0x0A02_CF40`) to `CV_COPY_RVA(rdi, ...)`.
    #[unsafe(naked)]
    unsafe extern "win64" fn stub_cam_to_view() {
        core::arch::naked_asm!(
            "movzx eax, byte ptr [rip + {active}]",
            "test al, al",
            "jz 2f",
            "sub rsp, 0x20",
            "call {cb}",
            "add rsp, 0x20",
            "2:",
            "mov rdx, qword ptr [rip + {cv_final}]",
            "mov rcx, rdi",
            "call qword ptr [rip + {cv_copy}]",
            "jmp qword ptr [rip + {resume}]",
            active = sym ACTIVE,
            cb = sym on_cam_to_view,
            cv_final = sym CV_FINAL_ADDR,
            cv_copy = sym CV_COPY_ADDR,
            resume = sym CAM_TO_VIEW_RESUME,
        );
    }

    pub fn install() {
        let base = hooks::game_base();
        let size = hooks::game_size();
        if base == 0 || size == 0 {
            return;
        }
        GAME_BASE.store(base, Ordering::Release);
        CV_FINAL_ADDR.store(base + CV_FINAL_RVA, Ordering::Release);
        CV_COPY_ADDR.store(base + CV_COPY_RVA, Ordering::Release);
        CAM_TO_VIEW_RESUME.store(base + RVA_CAM_TO_VIEW as usize + PROLOGUE_CAM_TO_VIEW.len(), Ordering::Release);

        let res1 = unsafe {
            hooks::detour_prologue(
                base,
                size,
                RVA_CAM_FINAL_SET,
                PROLOGUE_CAM_FINAL_SET,
                hook_cam_final_set as *const c_void,
                None,
            )
        };
        if matches!(res1, Ok(Some(_))) {
            HOOK_INSTALLED.store(true, Ordering::Release);
        }

        let mut jmp15 = [0x90u8; 15];
        jmp15[0] = 0xFF;
        jmp15[1] = 0x25;
        jmp15[2..6].copy_from_slice(&[0u8; 4]);
        let to = (stub_cam_to_view as *const () as usize as u64).to_le_bytes();
        jmp15[6..14].copy_from_slice(&to);
        let res2 = unsafe {
            hooks::patch_bytes(base, size, RVA_CAM_TO_VIEW, PROLOGUE_CAM_TO_VIEW, &jmp15, true)
        };
        if matches!(res2, Ok(hooks::HookStatus::Installed)) {
            HOOK2_INSTALLED.store(true, Ordering::Release);
        }

        viper::log!(
            "camera: dual 60-240 Hz render hooks ready (S_CAM_FINAL_SET={:?}, S_CAM_TO_VIEW={:?})",
            HOOK_INSTALLED.load(Ordering::Acquire),
            HOOK2_INSTALLED.load(Ordering::Acquire),
        );
    }

    pub fn shutdown() {
        set_inactive();
        HOOK_INSTALLED.store(false, Ordering::Release);
        HOOK2_INSTALLED.store(false, Ordering::Release);
    }
}

#[cfg(not(all(target_os = "windows", target_arch = "x86_64")))]
mod render_hook {
    use super::*;
    pub fn is_installed() -> bool {
        false
    }
    pub fn is_firing(_now_us: u64) -> bool {
        false
    }
    pub fn has_direct_view_override(_now_us: u64) -> bool {
        false
    }
    pub fn publish_anchor(_pos: Vec3, _front: f32, _focus: Focus, _focus_gen: u32) {}
    pub fn read_mirrored_pose() -> Option<(Vec3, Vec3)> {
        None
    }
    pub fn set_inactive() {}
    pub fn install() {}
    pub fn shutdown() {}
}

pub fn install() {
    render_hook::install();
}

pub fn shutdown() {
    render_hook::shutdown();
}

#[cfg(test)]
mod tests {
    use super::*;

    fn empty_keys() -> KeyTable {
        KeyTable([0; 256])
    }

    fn keys_with(keys: &[Key]) -> KeyTable {
        let mut buf = [0u8; 256];
        for &k in keys {
            buf[k.vk() as usize] = 0x80;
        }
        KeyTable(buf)
    }

    #[test]
    fn deadzone_filters_drift_and_rescales_smoothly() {
        assert_eq!(apply_deadzone(0.0, STICK_DEAD_ZONE), 0.0);
        assert_eq!(apply_deadzone(0.19, STICK_DEAD_ZONE), 0.0);
        assert_eq!(apply_deadzone(-0.20, STICK_DEAD_ZONE), 0.0);
        assert_eq!(apply_deadzone(f32::NAN, STICK_DEAD_ZONE), 0.0);
        assert_eq!(apply_deadzone(f32::INFINITY, STICK_DEAD_ZONE), 0.0);
        assert!((apply_deadzone(1.0, STICK_DEAD_ZONE) - 1.0).abs() < 1e-6);
        assert!((apply_deadzone(-1.0, STICK_DEAD_ZONE) + 1.0).abs() < 1e-6);
        let mid = apply_deadzone(0.60, STICK_DEAD_ZONE);
        assert!((mid - 0.5).abs() < 1e-5, "expected 0.5, got {mid}");

        assert_eq!(apply_trigger_deadzone(0.05, TRIGGER_DEAD_ZONE), 0.0);
        assert_eq!(apply_trigger_deadzone(f32::NAN, TRIGGER_DEAD_ZONE), 0.0);
        assert!((apply_trigger_deadzone(1.0, TRIGGER_DEAD_ZONE) - 1.0).abs() < 1e-6);
    }

    #[test]
    fn combine_pad_axes_picks_strongest_source_across_xbox_and_dualsense() {
        let xinput = PadAxes { rx: 0.0, ry: 0.0, lt: 0.0, rt: 0.0, lb: false, rb: false };
        let dualsense = PadAxes { rx: -0.75, ry: 0.6, lt: 0.0, rt: 0.9, lb: false, rb: false };
        let merged = combine_pad_axes(xinput, dualsense);
        assert_eq!(merged, dualsense);

        let stronger_x = PadAxes { rx: 0.85, ry: -0.2, lt: 0.5, rt: 0.1, lb: true, rb: false };
        let merged2 = combine_pad_axes(dualsense, stronger_x);
        assert!((merged2.rx - 0.85).abs() < 1e-6);
        assert!((merged2.ry - 0.6).abs() < 1e-6);
        assert!((merged2.lt - 0.5).abs() < 1e-6);
        assert!((merged2.rt - 0.9).abs() < 1e-6);
        assert!(merged2.lb && !merged2.rb);
    }

    #[test]
    fn controller_and_keyboard_inputs_map_orbit_height_and_zoom() {
        // Right stick right/up + RT (zoom in)
        let pad = PadAxes { rx: 1.0, ry: 1.0, lt: 0.0, rt: 1.0, lb: false, rb: false };
        let inp = combine_input(&empty_keys(), pad);
        assert!((inp.orbit - 1.0).abs() < 1e-6);
        assert!((inp.height - 1.0).abs() < 1e-6);
        assert!((inp.zoom + 1.0).abs() < 1e-6); // RT zooms in (negative distance delta)

        // LT zooms out (positive distance delta)
        let inp_lt = combine_input(&empty_keys(), PadAxes { lt: 1.0, ..PadAxes::default() });
        assert!((inp_lt.zoom - 1.0).abs() < 1e-6);

        // When trigger zoom is suppressed (on a slider row), LT & RT NEVER zoom the camera,
        // while Right Stick still orbits/pans and LB/RB smoothly zoom out/in!
        let sup_lt = combine_input_with_opts(
            &empty_keys(),
            PadAxes { rx: 0.8, lt: 1.0, rt: 0.0, ..PadAxes::default() },
            true,
        );
        assert_eq!(sup_lt.zoom, 0.0, "LT must not zoom camera while suppressed on slider row");
        assert!(sup_lt.orbit > 0.3, "Right stick orbit stays live while LT is held");

        let sup_rt = combine_input_with_opts(
            &empty_keys(),
            PadAxes { rt: 1.0, ..PadAxes::default() },
            true,
        );
        assert_eq!(sup_rt.zoom, 0.0, "RT must not zoom camera while suppressed on slider row");

        let sup_lb = combine_input_with_opts(
            &empty_keys(),
            PadAxes { lb: true, ..PadAxes::default() },
            true,
        );
        assert!(sup_lb.zoom > 0.5, "LB zooms out when trigger zoom is suppressed");

        let sup_rb = combine_input_with_opts(
            &empty_keys(),
            PadAxes { rb: true, ..PadAxes::default() },
            true,
        );
        assert!(sup_rb.zoom < -0.5, "RB zooms in when trigger zoom is suppressed");

        // Keyboard Home zooms in, End zooms out
        let kb_in = combine_input(&keys_with(&[Key::Home]), PadAxes::default());
        assert!((kb_in.zoom + 1.0).abs() < 1e-6);
        assert_eq!(kb_in.height, 0.0);

        // Shift + Home / End and Num9 / Num3 move height up / down without zooming
        let kb_shift_up = combine_input(&keys_with(&[Key::Shift, Key::Home]), PadAxes::default());
        assert!((kb_shift_up.height - 1.0).abs() < 1e-6);
        assert_eq!(kb_shift_up.zoom, 0.0);

        let kb_num_down = combine_input(&keys_with(&[Key::Numpad3]), PadAxes::default());
        assert!((kb_num_down.height + 1.0).abs() < 1e-6);
    }

    #[test]
    fn rig_orbits_smoothly_and_wraps_shortest_arc_across_pi() {
        let mut rig = Rig::default();
        let butt = focus("Body shape / Butt");
        assert!(butt.2, "Butt focus should start from behind");
        rig.reset_for(butt);
        assert!((rig.orbit - PI).abs() < 1e-6);

        // First tick initializes at PI
        let at0 = rig.step(butt, CameraInput::default(), 0.033);
        assert!((at0[2] - PI).abs() < 1e-6);

        // Orbit right across +PI -> -PI boundary; shortest-arc smoothing must stay near +/-PI
        let at1 = rig.step(butt, CameraInput { orbit: 1.0, ..CameraInput::default() }, 0.1);
        assert!(at1[2].abs() > 2.5, "orbit wrapped wrong way: {}", at1[2]);
    }

    #[test]
    fn rig_clamps_zoom_and_height_without_dead_lag() {
        let mut rig = Rig::default();
        let breast = focus("Body shape / Breast & chest");
        rig.reset_for(breast);

        // Zoom in heavily with RT -> clamped at MIN_DISTANCE / MIN_ZOOM
        for _ in 0..80 {
            rig.step(breast, CameraInput { zoom: -1.0, ..CameraInput::default() }, 0.05);
        }
        let zoomed_in = rig.step(breast, CameraInput::default(), 0.05);
        assert!(zoomed_in[1] >= MIN_DISTANCE - 1e-4);
        assert!(zoomed_in[1] < breast.1 * 0.6);

        // Immediately zooming out with LT must move distance up on the very first step
        let before_zoom = rig.zoom;
        rig.step(breast, CameraInput { zoom: 1.0, ..CameraInput::default() }, 0.05);
        assert!(rig.zoom > before_zoom);

        // Pan up heavily -> clamped at MAX_HEIGHT
        for _ in 0..80 {
            rig.step(breast, CameraInput { height: 1.0, ..CameraInput::default() }, 0.05);
        }
        assert!((breast.0 + rig.height_offset - MAX_HEIGHT).abs() < 1e-4);

        // Immediately panning down must reduce height_offset right away (no accumulated overshoot)
        let before_h = rig.height_offset;
        rig.step(breast, CameraInput { height: -1.0, ..CameraInput::default() }, 0.05);
        assert!(rig.height_offset < before_h);

        // Pan down heavily -> clamped at MIN_HEIGHT
        for _ in 0..120 {
            rig.step(breast, CameraInput { height: -1.0, ..CameraInput::default() }, 0.05);
        }
        assert!((breast.0 + rig.height_offset - MIN_HEIGHT).abs() < 1e-4);
    }

    #[test]
    fn camera_pose_orbits_and_raises_target_z() {
        let pos = Vec3::new(10.0, 20.0, 5.0);
        let (from_front, target_front) = camera_pose(pos, 0.0, [0.2, 1.5, 0.0]);
        let (from_back, target_back) = camera_pose(pos, 0.0, [0.2, 1.5, PI]);
        // At heading 0, forward is +Y; front camera sits at +Y, back camera sits at -Y
        assert!(from_front.y > pos.y + 1.0);
        assert!(from_back.y < pos.y - 1.0);
        assert!((target_front.z - (pos.z + 0.2)).abs() < 1e-5);
        assert!((target_back.z - (pos.z + 0.2)).abs() < 1e-5);

        let (from_high, target_high) = camera_pose(pos, 0.0, [0.7, 1.5, 0.0]);
        assert!(target_high.z > target_front.z + 0.49);
        assert!(from_high.z > from_front.z + 0.49);
    }

    #[test]
    fn exponential_damping_is_framerate_independent() {
        // Two 16.67 ms steps (60 Hz) must match four 8.33 ms steps (120 Hz) and one 33.33 ms step (30 Hz)!
        let step_n = |n: usize, total: f32| -> f32 {
            let dt = total / n as f32;
            let a = exp_alpha(DAMP_ORBIT_ZOOM, dt);
            let mut v = 0.0f32;
            for _ in 0..n {
                v += (1.0 - v) * a;
            }
            v
        };
        let v30 = step_n(1, 1.0 / 30.0);
        let v60 = step_n(2, 1.0 / 30.0);
        let v120 = step_n(4, 1.0 / 30.0);
        let v240 = step_n(8, 1.0 / 30.0);
        assert!((v30 - v60).abs() < 1e-4, "30Hz={v30} vs 60Hz={v60}");
        assert!((v60 - v120).abs() < 1e-4, "60Hz={v60} vs 120Hz={v120}");
        assert!((v120 - v240).abs() < 1e-4, "120Hz={v120} vs 240Hz={v240}");
        // Cubic stick curve preserves endpoints and softens light deflections.
        assert!((cubic_stick(1.0) - 1.0).abs() < 1e-6);
        assert!((cubic_stick(-1.0) + 1.0).abs() < 1e-6);
        assert!(cubic_stick(0.5) < 0.35 && cubic_stick(0.5) > 0.20);
    }

    #[test]
    fn per_frame_120hz_rig_integration_is_smooth_and_monotonic() {
        let mut rig = Rig::default();
        rig.reset_for(WHOLE);
        let dt = 1.0 / 120.0;
        let mut prev_orbit = rig.step(WHOLE, CameraInput::default(), dt)[2];
        let mut deltas = Vec::new();
        for _ in 0..60 {
            let at = rig.step(WHOLE, CameraInput { orbit: 0.8, ..CameraInput::default() }, dt);
            let d = wrap(at[2] - prev_orbit);
            assert!(d > 0.0 && d < 0.05, "expected smooth positive micro-step, got {d}");
            deltas.push(d);
            prev_orbit = at[2];
        }
        // After exponential spin-up (frames 30..60), adjacent frame deltas must stay within 5% of each other (zero staircase!).
        for w in deltas[30..].windows(2) {
            let ratio = (w[1] - w[0]).abs() / w[0].max(1e-5);
            assert!(ratio < 0.05, "choppy step jump detected: {} -> {}", w[0], w[1]);
        }
    }

    #[test]
    fn keyboard_camera_busy_ignores_unrelated_vks_and_only_gates_camera_keys() {
        // CapsLock (0x14), NumLock (0x90), mouse buttons (0x01..0x06), F8 (0x77) must NOT silence pads!
        let mut raw = [0u8; 256];
        for vk in [0x01usize, 0x02, 0x14, 0x77, 0x90, 0xA0] {
            raw[vk] = 0x80;
        }
        assert!(!keyboard_camera_busy(&KeyTable(raw)));
        // Actual keyboard camera keys (Insert, Home, W, etc.) DO report busy (to suppress LARP's fake pad mirror).
        assert!(keyboard_camera_busy(&keys_with(&[Key::Insert])));
        assert!(keyboard_camera_busy(&keys_with(&[Key::Home])));
        assert!(keyboard_camera_busy(&keys_with(&[Key::W])));
    }
}
