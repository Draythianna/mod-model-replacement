//! The modern wide Studio screen (`screen.gfx`, made from `screen/Screen.hx`): a 680 px dark glass
//! panel on the left over the live character, with auto-downscaling non-truncating labels,
//! interactive single-row graphical slider bars (`kind == "s"`), scrollbar thumb, and a 60 FPS
//! mouse cursor overlay (`root.wr_cursor`). The movie is loaded once and then only hidden:
//! unloading it can hang the game.

use alloc::format;
use alloc::rc::Rc;
use alloc::string::String;
use core::cell::RefCell;

use viper::{Flow, Game, Movie, MovieArg};

static MOVIE: &[u8] = include_bytes!("screen.gfx");
/// Rows on screen at once (matches `Screen.hx::ROWS`).
pub const ROWS: usize = 10;

/// The size of the game's UI, in the pixels of its movies.
pub fn size() -> (f64, f64) {
    // SAFETY: only called from timers and menu events, which run on the home thread in the hook.
    let (w, h) = unsafe { viper_rt::ui::ui_size() }.unwrap_or((1920.0, 1080.0));
    (f64::from(w), f64::from(h))
}

#[inline]
fn sanitize(s: &str) -> String {
    s.replace(['\t', '\n', '\r'], " ")
}

/// Encodes one interactive graphical slider row for `Screen.hx::wr_set`:
/// `label \t valueText \t s \t norm01 \t zeroNorm01`.
pub fn encode_slider_row(label: &str, value_text: &str, norm01: f32, zero_norm01: f32) -> String {
    let n = if norm01.is_finite() { norm01.clamp(0.0, 1.0) } else { 0.5 };
    let z = if zero_norm01.is_finite() { zero_norm01.clamp(0.0, 1.0) } else { 0.5 };
    format!("{}\t{}\ts\t{:.4}\t{:.4}", sanitize(label), sanitize(value_text), n, z)
}

/// Encodes one toggle row with an ON/OFF pill badge for `Screen.hx::wr_set`.
pub fn encode_toggle_row(label: &str, on: bool) -> String {
    format!("{}\t\t{}", sanitize(label), if on { "on" } else { "off" })
}

/// Encodes one normal action/submenu/piece row for `Screen.hx::wr_set`.
pub fn encode_normal_row(label: &str, detail: &str, worn: bool) -> String {
    format!("{}\t{}\t{}", sanitize(label), sanitize(detail), u8::from(worn))
}

#[derive(Clone, Default, PartialEq)]
pub struct View {
    pub title: String,
    pub sub: String,
    pub search: String,
    pub counter: String,
    /// One line each: `label \t detail \t 1|0|on|off` or `label \t value \t s \t norm01 \t zero01`.
    pub rows: String,
    pub highlighted: i32,
    /// `name \t 2/5`, or nothing.
    pub style: String,
    pub about: String,
    pub hints: String,
}

#[derive(Default)]
struct Screen {
    movie: Option<Movie>,
    failed: bool,
    retry_misses: u8,
    want: Option<View>,
    shown: Option<View>,
    running: bool,
    last_cursor: Option<(i32, i32, bool)>,
}

#[derive(Clone, Default)]
pub struct Shared(Rc<RefCell<Screen>>);

impl Shared {
    /// Whether the screen can't be shown in this game.
    pub fn failed(&self) -> bool {
        self.0.try_borrow().is_ok_and(|s| s.failed)
    }

    /// Whether the screen is currently visible.
    pub fn is_shown(&self) -> bool {
        self.0.try_borrow().is_ok_and(|s| s.want.is_some() && !s.failed)
    }

    pub fn show(&self, g: &Game<'_>, view: View) {
        let Ok(mut s) = self.0.try_borrow_mut() else { return };
        s.want = Some(view);
        if s.movie.is_none() && !s.failed {
            match g.load_movie(MOVIE) {
                Ok(m) => s.movie = Some(m),
                Err(e) => {
                    viper::log!("screen: {e}");
                    s.failed = true;
                }
            }
        }
        s.update(g);
        if s.want != s.shown && !s.failed && !s.running {
            // The movie's first frame hasn't run yet.
            s.running = true;
            let me = self.0.clone();
            g.every(50, move |g| {
                let Ok(mut s) = me.try_borrow_mut() else { return Ok(Flow::Continue) };
                s.update(g);
                if s.want != s.shown && !s.failed {
                    return Ok(Flow::Continue);
                }
                s.running = false;
                Ok(Flow::Stop)
            });
        }
    }

    /// Updates the Scaleform cursor overlay (`1920x1080` virtual stage coords) without redrawing
    /// the panel list.
    pub fn set_cursor(&self, g: &Game<'_>, x: f64, y: f64, on: bool) {
        let Ok(mut s) = self.0.try_borrow_mut() else { return };
        if s.shown.is_none() || s.failed {
            return;
        }
        let key = (x as i32, y as i32, on);
        if s.last_cursor == Some(key) {
            return;
        }
        let Some(m) = s.movie.as_mut() else { return };
        if !m.ready(g) {
            return;
        }
        let args = [MovieArg::Num(x), MovieArg::Num(y), MovieArg::Bool(on)];
        if m.call(g, "root.wr_cursor", &args).is_ok() {
            s.last_cursor = Some(key);
        }
    }

    pub fn hide(&self, g: &Game<'_>) {
        let Ok(mut s) = self.0.try_borrow_mut() else { return };
        s.want = None;
        s.last_cursor = None;
        s.update(g);
    }
}

impl Screen {
    fn update(&mut self, g: &Game<'_>) {
        if self.want == self.shown {
            return;
        }
        let Some(m) = self.movie.as_mut() else { return };
        if !m.ready(g) {
            return;
        }
        let Some(v) = &self.want else {
            let _ = m.call(g, "root.wr_hide", &[]);
            m.hide(g);
            self.shown = None;
            self.last_cursor = None;
            return;
        };
        let args = [
            MovieArg::Num(size().0 / 1920.0),
            MovieArg::Str(&v.title),
            MovieArg::Str(&v.sub),
            MovieArg::Str(&v.search),
            MovieArg::Str(&v.counter),
            MovieArg::Str(&v.rows),
            MovieArg::Int(v.highlighted),
            MovieArg::Str(&v.style),
            MovieArg::Str(&v.about),
            MovieArg::Str(&v.hints),
        ];
        match m.call(g, "root.wr_set", &args).and_then(|_| m.show(g)) {
            Ok(()) => {
                self.retry_misses = 0;
                if self.shown.is_none() {
                    viper::log!("screen: shown");
                }
                self.shown = self.want.clone();
                if let Some((cx, cy, on)) = self.last_cursor {
                    let cargs = [MovieArg::Num(f64::from(cx)), MovieArg::Num(f64::from(cy)), MovieArg::Bool(on)];
                    let _ = m.call(g, "root.wr_cursor", &cargs);
                }
            }
            Err(e) => {
                // Allow up to 12 ticks (~600 ms) for Scaleform's frame-1 AS3 `Screen.main()` to
                // finish attaching `root.wr_set` before giving up permanently.
                if self.shown.is_none() && self.retry_misses < 12 {
                    self.retry_misses = self.retry_misses.saturating_add(1);
                } else {
                    viper::log!("screen: {e}");
                    self.failed = true;
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn slider_row_encoding_sanitizes_and_clamps_norm() {
        let row = encode_slider_row("Jaw\tWidth\n", "+1.2 mm", 1.5, -0.2);
        let parts: alloc::vec::Vec<&str> = row.split('\t').collect();
        assert_eq!(parts.len(), 5);
        assert_eq!(parts[0], "Jaw Width ");
        assert_eq!(parts[1], "+1.2 mm");
        assert_eq!(parts[2], "s");
        assert_eq!(parts[3], "1.0000");
        assert_eq!(parts[4], "0.0000");

        let mid = encode_slider_row("Chin Forward", "0.0 mm", f32::NAN, 0.5);
        let mp: alloc::vec::Vec<&str> = mid.split('\t').collect();
        assert_eq!(mp[3], "0.5000");
        assert_eq!(mp[4], "0.5000");
    }

    #[test]
    fn toggle_and_normal_row_encoding_formats_tags() {
        assert_eq!(encode_toggle_row("Uncapped", true), "Uncapped\t\ton");
        assert_eq!(encode_toggle_row("Uncapped", false), "Uncapped\t\toff");
        assert_eq!(encode_normal_row("Shirt", "4 styles", true), "Shirt\t4 styles\t1");
    }
}
