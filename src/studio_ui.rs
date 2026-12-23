//! Interactive Studio Slider view builder & continuous drag/scrub math for the 680 px `Screen.hx`
//! UI (`FACE_SCULPT_CAT`, `SLIDER_CAT`, `HEIGHT_EDIT`, `HEAD_SCALE_EDIT`, `JIGGLE_EDIT`,
//! `ALIGN_EDIT`).

use alloc::format;
use alloc::string::String;
use alloc::vec::Vec;

use viper::menu::{Row, RowKind};

use crate::screen;
use crate::studio_mouse::PanelLayout;

/// Normalized metadata for one interactive graphical slider row.
#[derive(Clone, Debug)]
pub struct SliderSpec {
    pub label: String,
    pub value_text: String,
    pub cur: f32,
    pub min: f32,
    pub max: f32,
    pub vanilla: f32,
    pub step: f32,
}

impl SliderSpec {
    #[inline]
    pub fn norm01(&self) -> f32 {
        slider_norm(self.cur, self.min, self.max)
    }

    #[inline]
    pub fn zero_norm01(&self) -> f32 {
        slider_norm(self.vanilla, self.min, self.max)
    }
}

/// Converts a value in `[min, max]` to `[0.0, 1.0]`.
#[inline]
pub fn slider_norm(val: f32, min: f32, max: f32) -> f32 {
    let span = max - min;
    if !span.is_finite() || span.abs() < 1e-9 {
        return 0.5;
    }
    ((val - min) / span).clamp(0.0, 1.0)
}

/// Converts a normalized `[0.0, 1.0]` position back to `[min, max]`.
#[inline]
pub fn slider_from_norm(norm01: f32, min: f32, max: f32) -> f32 {
    let n = if norm01.is_finite() { norm01.clamp(0.0, 1.0) } else { 0.5 };
    (min + n * (max - min)).clamp(min, max)
}

/// Turns the menu's Left/Right presses on a slider row into slider steps. The VIper menu reads
/// every input the player uses (D-pad, left stick, arrow keys, any pad the game sees) and repeats
/// a held direction (350 ms, then every 90 ms), so this is the only slider input besides the mouse:
/// a tap is one step, and while the same direction keeps repeating the step grows from 1x to 4x
/// over 1.2 s.
#[derive(Clone, Copy, Debug, Default)]
pub struct SideRepeat {
    dir: i8,
    start_ms: u64,
    last_ms: u64,
}

impl SideRepeat {
    /// A press counts as part of a hold when it follows the previous one this quickly.
    pub const HOLD_GAP_MS: u64 = 250;

    /// The step for one Left (`right == false`) or Right press at `now_ms`, in slider steps
    /// (signed), with `mod_mult` = 0.2 fine / 1 / 3 fast.
    pub fn step(&mut self, right: bool, now_ms: u64, mod_mult: f32) -> f32 {
        let dir: i8 = if right { 1 } else { -1 };
        let held = dir == self.dir && self.last_ms != 0 && now_ms.saturating_sub(self.last_ms) <= Self::HOLD_GAP_MS;
        if !held {
            self.start_ms = now_ms;
        }
        self.dir = dir;
        self.last_ms = now_ms;
        let hold_ms = now_ms.saturating_sub(self.start_ms);
        let ramp = (hold_ms.saturating_sub(300) as f32 / 1200.0).clamp(0.0, 1.0);
        let speed = 1.0 + 3.0 * ramp * ramp;
        f32::from(dir) * speed * mod_mult
    }

    pub fn reset(&mut self) {
        *self = Self::default();
    }
}

/// Active mouse slider-drag session state.
#[derive(Clone, Copy, Debug, Default)]
pub struct SliderDrag {
    pub row: Option<usize>,
    pub anchor_x: f32,
    pub anchor_norm: f32,
    pub fine_was_held: bool,
}

impl SliderDrag {
    pub fn clear(&mut self) {
        self.row = None;
        self.fine_was_held = false;
    }

    pub fn begin(&mut self, row: usize, sx: f32, cur_norm: f32, fine: bool) -> f32 {
        self.row = Some(row);
        self.anchor_x = sx;
        self.fine_was_held = fine;
        if fine {
            self.anchor_norm = cur_norm;
            cur_norm
        } else {
            let n = PanelLayout::slider_norm_from_x(sx);
            self.anchor_norm = n;
            n
        }
    }

    pub fn update(&mut self, sx: f32, cur_norm: f32, fine: bool) -> f32 {
        if fine != self.fine_was_held {
            // Re-anchor smoothly when toggling Shift mid-drag so there is zero jump!
            self.anchor_x = sx;
            self.anchor_norm = cur_norm;
            self.fine_was_held = fine;
        }
        PanelLayout::drag_norm(sx, self.anchor_x, self.anchor_norm, fine)
    }
}

/// Computes the scroll window top index (`0..=n.saturating_sub(screen::ROWS)`).
#[inline]
pub fn scroll_top(selected: usize, total: usize) -> usize {
    selected
        .saturating_sub(screen::ROWS / 2)
        .min(total.saturating_sub(screen::ROWS))
}

/// Cleanly trims long labels with a single `"…"` ellipsis so 20pt text inside the 340 px slider
/// label column never overflows into the slider track (zero Scaleform `textWidth` / `setTextFormat` needed!).
pub fn fit_label(s: &str, max_chars: usize) -> String {
    let mut it = s.chars();
    let mut out = String::new();
    for _ in 0..max_chars {
        match it.next() {
            Some(c) => out.push(c),
            None => return out,
        }
    }
    if it.next().is_some() {
        out.pop();
        out.push('…');
    }
    out
}

/// Builds a `screen::View` for any Studio Slider / Wardrobe page, returning `(top, view)`.
pub fn build_view(
    title: &str,
    sub: &str,
    search: &str,
    rows: &[Row],
    sliders: &[Option<SliderSpec>],
    selected: usize,
    hints: &str,
) -> (usize, screen::View) {
    let n = rows.len();
    let at = if n == 0 { 0 } else { selected.min(n - 1) };
    let top = scroll_top(at, n);
    let mut encoded: Vec<String> = Vec::with_capacity(screen::ROWS);
    for (offset, r) in rows.iter().skip(top).take(screen::ROWS).enumerate() {
        let global = top + offset;
        if let Some(Some(spec)) = sliders.get(global) {
            let lbl = fit_label(&spec.label, 28);
            encoded.push(screen::encode_slider_row(
                &lbl,
                &spec.value_text,
                spec.norm01(),
                spec.zero_norm01(),
            ));
        } else if let RowKind::Toggle(on) = r.kind {
            let lbl = fit_label(&r.label, 38);
            encoded.push(screen::encode_toggle_row(&lbl, on));
        } else if r.detail == "ON" || r.detail == "OFF" {
            let lbl = fit_label(&r.label, 38);
            encoded.push(screen::encode_toggle_row(&lbl, r.detail == "ON"));
        } else {
            let lbl = fit_label(&r.label, 38);
            encoded.push(screen::encode_normal_row(&lbl, &r.detail, false));
        }
    }
    let about = rows
        .get(at)
        .map_or_else(String::new, |r| r.description.clone());
    let view = screen::View {
        title: title.to_uppercase(),
        sub: String::from(sub),
        search: String::from(search),
        counter: format!("{}/{n}", if n == 0 { 0 } else { at + 1 }),
        rows: encoded.join("\n"),
        highlighted: if n == 0 { -1 } else { (at - top) as i32 },
        style: String::new(),
        about,
        hints: String::from(hints),
    };
    (top, view)
}

#[cfg(test)]
mod tests {
    use super::*;
    use alloc::vec;

    #[test]
    fn slider_norm_roundtrips_and_handles_asymmetric_ranges() {
        // Height 0.50x..2.00x with vanilla 1.00x -> zero_norm01 = 1/3.
        let spec = SliderSpec {
            label: String::from("Body Height Scale"),
            value_text: String::from("1.00x"),
            cur: 1.00,
            min: 0.50,
            max: 2.00,
            vanilla: 1.00,
            step: 0.02,
        };
        assert!((spec.zero_norm01() - (1.0 / 3.0)).abs() < 1e-5);
        assert!((slider_from_norm(spec.norm01(), 0.50, 2.00) - 1.00).abs() < 1e-5);
        assert!((slider_from_norm(0.0, 0.50, 2.00) - 0.50).abs() < 1e-5);
        assert!((slider_from_norm(1.0, 0.50, 2.00) - 2.00).abs() < 1e-5);
    }

    #[test]
    fn slider_drag_reanchors_cleanly_when_shift_toggles_mid_drag() {
        let mut drag = SliderDrag::default();
        let start_x = PanelLayout::TRACK_X + PanelLayout::TRACK_W * 0.5;
        let n0 = drag.begin(0, start_x, 0.5, false);
        assert!((n0 - 0.5).abs() < 1e-5);
        // Press Shift at the same position -> stays at 0.50 with zero jump!
        let n1 = drag.update(start_x, n0, true);
        assert!((n1 - 0.5).abs() < 1e-5);
        // Move +105 px (half track) while Shift held -> moves only +0.05 (0.1x sensitivity).
        let n2 = drag.update(start_x + 105.0, n1, true);
        assert!((n2 - 0.55).abs() < 1e-5);
    }

    #[test]
    fn side_presses_step_once_per_tap_and_speed_up_while_held() {
        let mut r = SideRepeat::default();
        // Separate taps: exactly one step each, either way.
        assert_eq!(r.step(true, 1000, 1.0), 1.0);
        assert_eq!(r.step(true, 1600, 1.0), 1.0);
        assert_eq!(r.step(false, 1700, 1.0), -1.0);
        // Fine and fast modifiers.
        assert!((r.step(true, 3000, 0.2) - 0.2).abs() < 1e-6);
        assert!((r.step(true, 4000, 3.0) - 3.0).abs() < 1e-6);
        // A hold: the menu repeats after 350 ms, then every 90 ms; steps grow to 4x.
        let mut t = 10_000;
        assert_eq!(r.step(false, t, 1.0), -1.0);
        t += 350;
        let mut last = r.step(false, t, 1.0);
        assert!(last <= -1.0);
        for _ in 0..20 {
            t += 90;
            let s = r.step(false, t, 1.0);
            assert!(s <= last + 1e-6, "steps only grow while held: {s} after {last}");
            last = s;
        }
        assert!((last + 4.0).abs() < 1e-3, "full speed after 1.5 s: {last}");
        // Letting go and tapping again starts over.
        assert_eq!(r.step(false, t + 600, 1.0), -1.0);
    }

    #[test]
    fn build_view_encodes_slider_and_toggle_rows_cleanly() {
        let rows = vec![
            Row::action("Body Height Scale").detail("< 1.25x >"),
            Row::toggle("Reset scale during intimacy", true),
        ];
        let sliders = vec![
            Some(SliderSpec {
                label: String::from("Body Height Scale"),
                value_text: String::from("1.25x"),
                cur: 1.25,
                min: 0.50,
                max: 2.00,
                vanilla: 1.00,
                step: 0.02,
            }),
            None,
        ];
        let (top, view) = build_view("Height scale", "Lucia", "", &rows, &sliders, 0, "Hints");
        assert_eq!(top, 0);
        let lines: Vec<&str> = view.rows.lines().collect();
        assert_eq!(lines.len(), 2);
        assert!(lines[0].contains("\ts\t0.5000\t0.3333"));
        assert_eq!(lines[1], "Reset scale during intimacy\t\ton");
    }
}
