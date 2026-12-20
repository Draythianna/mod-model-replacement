//! The wardrobe screen (`screen.gfx`, made from `screen/Screen.hx`): a list on the left over the
//! picture of the character. The movie is loaded once and then only hidden: unloading it can hang
//! the game.

use alloc::rc::Rc;
use alloc::string::String;
use core::cell::RefCell;

use viper::{Flow, Game, Movie, MovieArg};

static MOVIE: &[u8] = include_bytes!("screen.gfx");
/// Rows on screen at once.
pub const ROWS: usize = 9;

/// The size of the game's UI, in the pixels of its movies.
pub fn size() -> (f64, f64) {
    // SAFETY: only called from timers and menu events, which run on the home thread in the hook.
    let (w, h) = unsafe { viper_rt::ui::ui_size() }.unwrap_or((1920.0, 1080.0));
    (f64::from(w), f64::from(h))
}

#[derive(Clone, Default, PartialEq)]
pub struct View {
    pub title: String,
    pub sub: String,
    pub search: String,
    pub counter: String,
    /// `label \t detail \t 1 if worn`, a line each.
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
    want: Option<View>,
    shown: Option<View>,
    running: bool,
}

#[derive(Clone, Default)]
pub struct Shared(Rc<RefCell<Screen>>);

impl Shared {
    /// Whether the screen can't be shown in this game.
    pub fn failed(&self) -> bool {
        self.0.try_borrow().is_ok_and(|s| s.failed)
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

    pub fn hide(&self, g: &Game<'_>) {
        let Ok(mut s) = self.0.try_borrow_mut() else { return };
        s.want = None;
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
                if self.shown.is_none() {
                    viper::log!("screen: shown");
                }
                self.shown = self.want.clone();
            }
            Err(e) => {
                viper::log!("screen: {e}");
                self.failed = true;
            }
        }
    }
}
