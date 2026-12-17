//! Reading `.glb` / `.vrm` / `.fbx` model files (an `.fbx` is converted to a cached `.glb` first): the whole file up to the framework's model limit
//! (`replace::MAX_GLB_BYTES`), or a logged reason, and for a file that is too big a message the
//! player sees once (e.g. "Nardoragon.glb is 74 MB; the limit is 256 MB").

use alloc::string::String;
use alloc::vec::Vec;
use core::cell::RefCell;

use viper::replace;
use viper_rt::sys::ReadError;

/// Model files reported as too big this session (each shown once) and the messages not shown yet.
struct Notes {
    seen: Vec<String>,
    pending: Vec<String>,
}

struct Cell(RefCell<Notes>);
// SAFETY: the mod runs on the game's script thread only.
unsafe impl Sync for Cell {}

static NOTES: Cell = Cell(RefCell::new(Notes { seen: Vec::new(), pending: Vec::new() }));

/// The file's name without its folder.
fn file_name(full: &str) -> &str {
    full.rsplit(['\\', '/']).next().unwrap_or(full)
}

/// The text shown to the player for `full` being `size` bytes (limit `max`).
pub fn too_big_text(full: &str, size: u64, max: usize) -> String {
    const MIB: u64 = 1024 * 1024;
    crate::TR.f(
        "notify.model_too_big",
        &[
            ("file", file_name(full)),
            ("size", &alloc::format!("{}", size.div_ceil(MIB))),
            ("limit", &alloc::format!("{}", max as u64 / MIB)),
        ],
    )
}

/// Reads the model file at `full` (a full path, see `replace::resolve_glb_path`). `what` names
/// the caller in the log. A file over the limit is logged and queued for [`take_notes`].
pub fn read(full: &str, what: &str) -> Result<Vec<u8>, ReadError> {
    let r = replace::read_glb(full);
    match r {
        Ok(_) => {}
        Err(ReadError::NotFound) => viper::log!("model-replacement: {what}: '{full}' not found"),
        Err(e @ ReadError::TooBig { size, max }) => {
            viper::log!("model-replacement: {what}: '{full}' {e}");
            let mut n = NOTES.0.borrow_mut();
            if !n.seen.iter().any(|s| s == full) {
                n.seen.push(String::from(full));
                n.pending.push(too_big_text(full, size, max));
            }
        }
    }
    r
}

/// Conversions done this session: `.fbx` path as given -> the `.glb` path to load instead.
struct Converted(RefCell<Vec<(String, String)>>);
// SAFETY: the mod runs on the game's script thread only.
unsafe impl Sync for Converted {}
static CONVERTED: Converted = Converted(RefCell::new(Vec::new()));

fn is_fbx_name(path: &str) -> bool {
    path.len() >= 4 && path.as_bytes()[path.len() - 4..].eq_ignore_ascii_case(b".fbx")
}

/// Forgets this session's conversions, so the next use converts the `.fbx` files again (after
/// editing one: "Rescan" in the picker).
pub fn forget_conversions() {
    CONVERTED.0.borrow_mut().clear();
}

/// The file to load for `path`. A `.glb` / `.vrm` is returned as it is. An `.fbx` is converted
/// (once per session) to `<name>.fbx.glb` next to it, and that path is returned; if the
/// conversion fails the reason is logged and the `.fbx` path is returned (the load then fails
/// with its own message). Textures that are not inside the FBX are read from the same folder.
pub fn prepare(path: &str) -> String {
    if !is_fbx_name(path) {
        return String::from(path);
    }
    if let Some((_, out)) = CONVERTED.0.borrow().iter().find(|(p, _)| p == path) {
        return out.clone();
    }
    // Whatever happens below, do not try this file again this session (until a rescan): a failed
    // conversion retried every frame would stall the game.
    CONVERTED.0.borrow_mut().push((String::from(path), String::from(path)));
    let full = replace::resolve_glb_path(path);
    let Ok(bytes) = read(&full, "fbx") else {
        return String::from(path);
    };
    let dir = match full.rfind(['\\', '/']) {
        Some(i) => String::from(&full[..=i]),
        None => String::new(),
    };
    // Textures that are not inside the FBX are looked up in a folder named like the model
    // (`beast.fbx` -> `beast/`), then next to the model. A name the FBX gives with a different
    // extension (`body.tga` when only `body.png` exists) is matched by its base name.
    let stem = {
        let f = &full[dir.len()..];
        String::from(&f[..f.len().saturating_sub(4)])
    };
    let read_at = |rel: &str| -> Option<Vec<u8>> {
        let wide: Vec<u16> = alloc::format!("{dir}{rel}").encode_utf16().collect();
        let wp = viper_rt::sys::WidePath::join(&[&wide], "");
        viper_rt::sys::read_file(&wp, 64 << 20)
    };
    let load = |name: &str| -> Option<Vec<u8>> {
        let base = match name.rfind('.') {
            Some(i) => &name[..i],
            None => name,
        };
        for folder in [alloc::format!("{stem}/"), String::new()] {
            if let Some(d) = read_at(&alloc::format!("{folder}{name}")) {
                return Some(d);
            }
            for ext in ["png", "PNG", "jpg", "jpeg", "JPG"] {
                if let Some(d) = read_at(&alloc::format!("{folder}{base}.{ext}")) {
                    return Some(d);
                }
            }
        }
        None
    };
    let glb = match crate::fbx::fbx_to_glb(&bytes, &load) {
        Ok(g) => g,
        Err(e) => {
            viper::log!("model-replacement: can't convert '{full}': {e}");
            return String::from(path);
        }
    };
    let out_full = alloc::format!("{full}.glb");
    let wide: Vec<u16> = out_full.encode_utf16().collect();
    let wp = viper_rt::sys::WidePath::join(&[&wide], "");
    if !viper_rt::sys::write_file_atomic(&wp, &glb) {
        viper::log!("model-replacement: can't write the converted model '{out_full}'");
        return String::from(path);
    }
    let out = alloc::format!("{path}.glb");
    viper::log!("model-replacement: converted '{full}' to '{out_full}' ({} bytes)", glb.len());
    if let Some(e) = CONVERTED.0.borrow_mut().iter_mut().find(|(p, _)| p == path) {
        e.1 = out.clone();
    }
    out
}

/// Messages about too-big model files not shown to the player yet.
pub fn take_notes() -> Vec<String> {
    core::mem::take(&mut NOTES.0.borrow_mut().pending)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn too_big_message_names_the_file_and_sizes() {
        let t = too_big_text("C:\\Games\\GTA6\\mods\\models\\Nardoragon.glb", 74 * 1024 * 1024 + 5, 256 << 20);
        assert_eq!(t, "Nardoragon.glb is 75 MB; the limit is 256 MB");
        assert_eq!(file_name("a/b/x.vrm"), "x.vrm");
    }
}
