//! Pure `#![no_std]` + `alloc` Autodesk `.fbx` loader (Binary 7100–7700+ with zlib decompression
//! AND ASCII fallback) with automatic external `<stem>/` subfolder texture discovery.
//!
//! Converts `.fbx` static props and skinned skeletal avatars directly into `viper::glb::GlbAsset`
//! (glTF Y-up coordinate space) so `.fbx` works seamlessly across VIper's native GPU ped-mesh
//! pipeline, multi-material UV atlas builder, vehicle swap, NPC swap, body packs, and D3D12
//! overlay fallback renderer — with zero OS/CRT imports.

use alloc::collections::BTreeMap;
use alloc::string::{String, ToString};
use alloc::vec;
use alloc::vec::Vec;

use viper::glb::{CoordSystem, EmbeddedImage, GlbAsset, GlbError, GlbMaterial};

use crate::fallback_raster::{cos_f32, sin_f32, sqrt_f32};

/// Magic prefix of every Autodesk Binary FBX file (21 bytes including NUL terminator).
const FBX_BINARY_MAGIC: &[u8; 21] = b"Kaydara FBX Binary  \0";
/// Maximum zlib-inflated size of a single FBX binary property array (64 MiB).
const MAX_ARRAY_INFLATE_BYTES: usize = 64 * 1024 * 1024;
/// Maximum external texture file size read from `<stem>/` (32 MiB).
const MAX_EXT_TEX_BYTES: usize = 32 * 1024 * 1024;
/// Maximum binary/ASCII tree recursion depth to guard against malformed inputs.
const MAX_NODE_DEPTH: usize = 48;

/// Returns `true` if `path` ends with `.fbx` (case-insensitive).
#[inline]
pub fn is_fbx_path(path: &str) -> bool {
    let b = path.as_bytes();
    b.len() >= 4 && b[b.len() - 4..].eq_ignore_ascii_case(b".fbx")
}

/// Returns `true` if `bytes` look like either a Binary FBX or ASCII FBX document.
pub fn looks_like_fbx(bytes: &[u8]) -> bool {
    if bytes.len() >= 27 && &bytes[..21] == FBX_BINARY_MAGIC {
        return true;
    }
    // Check ASCII FBX markers in the leading 512 bytes.
    let head_len = bytes.len().min(512);
    if let Ok(head) = core::str::from_utf8(&bytes[..head_len]) {
        if head.contains("FBXHeaderExtension")
            || head.contains("; FBX")
            || (head.contains("Objects:") && head.contains("Geometry:"))
        {
            return true;
        }
    }
    false
}

/// Builds the ordered list of directories to search for external textures referenced by `fbx_path`:
/// 1. `<dir>/<stem>` (e.g. `apple.fbx` -> `apple/`)
/// 2. `<dir>/<stem>.fbm` (Blender / Autodesk FBX extracted-media convention)
/// 3. `<dir>/textures`
/// 4. `<dir>` (same folder as the `.fbx`)
pub fn build_fbx_texture_search_dirs(fbx_path: &str) -> Vec<String> {
    let sep = if fbx_path.contains('\\') || !fbx_path.contains('/') {
        '\\'
    } else {
        '/'
    };
    let (dir, file) = match fbx_path.rfind(['\\', '/']) {
        Some(idx) => (&fbx_path[..idx], &fbx_path[idx + 1..]),
        None => ("", fbx_path),
    };
    let stem = match file.rfind('.') {
        Some(idx) if idx > 0 => &file[..idx],
        _ => file,
    };

    let join = |base: &str, child: &str| -> String {
        if base.is_empty() {
            child.to_string()
        } else {
            let trimmed = base.trim_end_matches(['\\', '/']);
            let mut s = String::with_capacity(trimmed.len() + 1 + child.len());
            s.push_str(trimmed);
            s.push(sep);
            s.push_str(child);
            s
        }
    };

    let mut out = Vec::with_capacity(4);
    if !stem.is_empty() {
        out.push(join(dir, stem));
        let mut fbm = String::with_capacity(stem.len() + 4);
        fbm.push_str(stem);
        fbm.push_str(".fbm");
        out.push(join(dir, &fbm));
    }
    out.push(join(dir, "textures"));
    if !dir.is_empty() {
        out.push(dir.trim_end_matches(['\\', '/']).to_string());
    }
    out
}

/// Returns `true` if `name` has an image extension we can decode in `#![no_std]`
/// (`.png`, `.jpg`, `.jpeg`, `.tga`, `.bmp`).
pub fn is_decodable_image_name(name: &str) -> bool {
    let lower = name.to_ascii_lowercase();
    lower.ends_with(".png")
        || lower.ends_with(".jpg")
        || lower.ends_with(".jpeg")
        || lower.ends_with(".tga")
        || lower.ends_with(".bmp")
}

/// Returns the MIME type for a texture filename.
fn mime_for_filename(name: &str) -> &'static str {
    let lower = name.to_ascii_lowercase();
    if lower.ends_with(".jpg") || lower.ends_with(".jpeg") {
        "image/jpeg"
    } else if lower.ends_with(".tga") {
        "image/x-tga"
    } else if lower.ends_with(".bmp") {
        "image/bmp"
    } else {
        "image/png"
    }
}

/// Extracts the filename after the last `/` or `\`.
fn path_basename(p: &str) -> &str {
    match p.rfind(['\\', '/']) {
        Some(i) => &p[i + 1..],
        None => p,
    }
}

/// Extracts the stem (before the last `.`) of a basename.
fn file_stem(name: &str) -> &str {
    match name.rfind('.') {
        Some(i) if i > 0 => &name[..i],
        _ => name,
    }
}

fn looks_like_normal_filename(lower: &str) -> bool {
    lower.contains("normal")
        || lower.contains("nrm")
        || lower.contains("norm")
        || lower.contains("bump")
        || lower.contains("_n.")
        || lower.contains("_nm.")
        || lower.contains("-n.")
}

fn looks_like_utility_filename(lower: &str) -> bool {
    looks_like_normal_filename(lower)
        || lower.contains("rough")
        || lower.contains("metal")
        || lower.contains("spec")
        || lower.contains("_ao.")
        || lower.contains("ambient")
        || lower.contains("occlusion")
        || lower.contains("height")
        || lower.contains("disp")
        || lower.contains("opacity")
        || lower.contains("alpha")
        || lower.contains("mask")
        || lower.contains("emissive")
        || lower.contains("glow")
}

fn looks_like_diffuse_filename(lower: &str) -> bool {
    !looks_like_utility_filename(lower)
        && (lower.contains("diffuse")
            || lower.contains("albedo")
            || lower.contains("basecolor")
            || lower.contains("base_color")
            || lower.contains("base-color")
            || lower.contains("color")
            || lower.contains("colour")
            || lower.contains("_col.")
            || lower.contains("_d.")
            || lower.contains("_bc.")
            || lower.contains("_diff"))
}

/// Matches a referenced FBX texture path (or falls back to keyword/first-image heuristics)
/// against a list of filenames inside one candidate directory (`<stem>/`, `<stem>.fbm/`, etc.).
pub fn match_fbx_texture_file(
    referenced: Option<&str>,
    available_files: &[String],
    want_normal: bool,
    allow_fallback: bool,
) -> Option<String> {
    if let Some(ref_path) = referenced {
        let base = path_basename(ref_path.trim());
        if !base.is_empty() {
            // 1. Exact case-insensitive filename match (decodable format preferred).
            if let Some(found) = available_files
                .iter()
                .find(|f| f.eq_ignore_ascii_case(base) && is_decodable_image_name(f))
            {
                return Some(found.clone());
            }
            // 2. Same stem with a decodable image extension (e.g. FBX points to `apple.tga` or
            //    `apple.psd`, while user placed `apple.png` inside `apple/`!).
            let wanted_stem = file_stem(base);
            if !wanted_stem.is_empty() {
                if let Some(found) = available_files.iter().find(|f| {
                    is_decodable_image_name(f) && file_stem(f).eq_ignore_ascii_case(wanted_stem)
                }) {
                    return Some(found.clone());
                }
            }
        }
    }

    if !allow_fallback {
        return None;
    }

    let images: Vec<&String> = available_files
        .iter()
        .filter(|f| is_decodable_image_name(f))
        .collect();
    if images.is_empty() {
        return None;
    }

    if want_normal {
        images
            .iter()
            .find(|f| looks_like_normal_filename(&f.to_ascii_lowercase()))
            .map(|f| (*f).clone())
    } else {
        images
            .iter()
            .find(|f| looks_like_diffuse_filename(&f.to_ascii_lowercase()))
            .or_else(|| {
                images
                    .iter()
                    .find(|f| !looks_like_utility_filename(&f.to_ascii_lowercase()))
            })
            .map(|f| (*f).clone())
    }
}

// =================================================================================================
// Unified FBX DOM (`FbxNode` / `FbxProp`) for both Binary and ASCII FBX
// =================================================================================================

#[derive(Debug, Clone)]
enum FbxProp {
    Int(i64),
    Float(f64),
    Str(String),
    Bytes(Vec<u8>),
    F64Arr(Vec<f64>),
    I32Arr(Vec<i32>),
    I64Arr(Vec<i64>),
}

impl FbxProp {
    fn as_i64(&self) -> Option<i64> {
        match self {
            Self::Int(v) => Some(*v),
            Self::Float(v) => Some(*v as i64),
            _ => None,
        }
    }

    fn as_f64(&self) -> Option<f64> {
        match self {
            Self::Float(v) => Some(*v),
            Self::Int(v) => Some(*v as f64),
            _ => None,
        }
    }

    fn as_str(&self) -> Option<&str> {
        match self {
            Self::Str(s) => Some(s.as_str()),
            _ => None,
        }
    }

    fn as_f64_vec(&self) -> Option<Vec<f64>> {
        match self {
            Self::F64Arr(v) => Some(v.clone()),
            Self::I32Arr(v) => Some(v.iter().map(|&x| x as f64).collect()),
            Self::I64Arr(v) => Some(v.iter().map(|&x| x as f64).collect()),
            _ => None,
        }
    }

    fn as_i32_vec(&self) -> Option<Vec<i32>> {
        match self {
            Self::I32Arr(v) => Some(v.clone()),
            Self::I64Arr(v) => Some(v.iter().map(|&x| x as i32).collect()),
            Self::F64Arr(v) => Some(v.iter().map(|&x| x as i32).collect()),
            _ => None,
        }
    }
}

#[derive(Debug, Clone)]
struct FbxNode {
    name: String,
    props: Vec<FbxProp>,
    children: Vec<FbxNode>,
}

impl FbxNode {
    fn child(&self, name: &str) -> Option<&FbxNode> {
        self.children.iter().find(|c| c.name == name)
    }

    fn children_named<'a>(&'a self, name: &'a str) -> impl Iterator<Item = &'a FbxNode> + 'a {
        self.children.iter().filter(move |c| c.name == name)
    }
}

fn should_skip_subtree(name: &str) -> bool {
    matches!(
        name,
        "AnimationCurve" | "AnimationCurveNode" | "AnimationLayer" | "AnimationStack" | "Takes"
    )
}

// =================================================================================================
// Binary FBX Parser (v7100 – v7700+, 32-bit & 64-bit offsets, zlib array decompression)
// =================================================================================================

fn rd_u32(b: &[u8], o: usize) -> Option<u32> {
    Some(u32::from_le_bytes(b.get(o..o + 4)?.try_into().ok()?))
}

fn rd_u64(b: &[u8], o: usize) -> Option<u64> {
    Some(u64::from_le_bytes(b.get(o..o + 8)?.try_into().ok()?))
}

fn parse_binary_prop(bytes: &[u8], pos: &mut usize) -> Option<FbxProp> {
    let code = *bytes.get(*pos)?;
    *pos += 1;
    match code {
        b'Y' => {
            let v = i16::from_le_bytes(bytes.get(*pos..*pos + 2)?.try_into().ok()?);
            *pos += 2;
            Some(FbxProp::Int(v as i64))
        }
        b'C' => {
            let v = *bytes.get(*pos)?;
            *pos += 1;
            Some(FbxProp::Int((v & 1) as i64))
        }
        b'I' => {
            let v = i32::from_le_bytes(bytes.get(*pos..*pos + 4)?.try_into().ok()?);
            *pos += 4;
            Some(FbxProp::Int(v as i64))
        }
        b'F' => {
            let v = f32::from_le_bytes(bytes.get(*pos..*pos + 4)?.try_into().ok()?);
            *pos += 4;
            Some(FbxProp::Float(v as f64))
        }
        b'D' => {
            let v = f64::from_le_bytes(bytes.get(*pos..*pos + 8)?.try_into().ok()?);
            *pos += 8;
            Some(FbxProp::Float(v))
        }
        b'L' => {
            let v = i64::from_le_bytes(bytes.get(*pos..*pos + 8)?.try_into().ok()?);
            *pos += 8;
            Some(FbxProp::Int(v))
        }
        b'S' => {
            let len = rd_u32(bytes, *pos)? as usize;
            *pos += 4;
            let slice = bytes.get(*pos..*pos + len)?;
            *pos += len;
            Some(FbxProp::Str(String::from_utf8_lossy(slice).into_owned()))
        }
        b'R' => {
            let len = rd_u32(bytes, *pos)? as usize;
            *pos += 4;
            let slice = bytes.get(*pos..*pos + len)?;
            *pos += len;
            Some(FbxProp::Bytes(slice.to_vec()))
        }
        b'f' | b'd' | b'i' | b'l' | b'b' | b'c' => {
            let count = rd_u32(bytes, *pos)? as usize;
            let encoding = rd_u32(bytes, *pos + 4)?;
            let comp_len = rd_u32(bytes, *pos + 8)? as usize;
            *pos += 12;
            let payload = bytes.get(*pos..*pos + comp_len)?;
            *pos += comp_len;

            let elem_sz = match code {
                b'f' | b'i' => 4usize,
                b'd' | b'l' => 8usize,
                _ => 1usize,
            };
            let expected = count.checked_mul(elem_sz)?;
            if expected > MAX_ARRAY_INFLATE_BYTES {
                return None;
            }
            let owned: Vec<u8>;
            let raw: &[u8] = if encoding == 0 {
                payload
            } else if encoding == 1 {
                owned = miniz_oxide::inflate::decompress_to_vec_zlib_with_limit(
                    payload,
                    expected.max(4096),
                )
                .ok()?;
                &owned
            } else {
                return None;
            };
            if raw.len() < expected {
                return None;
            }
            match code {
                b'f' => {
                    let mut v = Vec::with_capacity(count);
                    for ch in raw[..expected].chunks_exact(4) {
                        v.push(f32::from_le_bytes([ch[0], ch[1], ch[2], ch[3]]) as f64);
                    }
                    Some(FbxProp::F64Arr(v))
                }
                b'd' => {
                    let mut v = Vec::with_capacity(count);
                    for ch in raw[..expected].chunks_exact(8) {
                        v.push(f64::from_le_bytes([
                            ch[0], ch[1], ch[2], ch[3], ch[4], ch[5], ch[6], ch[7],
                        ]));
                    }
                    Some(FbxProp::F64Arr(v))
                }
                b'i' => {
                    let mut v = Vec::with_capacity(count);
                    for ch in raw[..expected].chunks_exact(4) {
                        v.push(i32::from_le_bytes([ch[0], ch[1], ch[2], ch[3]]));
                    }
                    Some(FbxProp::I32Arr(v))
                }
                b'l' => {
                    let mut v = Vec::with_capacity(count);
                    for ch in raw[..expected].chunks_exact(8) {
                        v.push(i64::from_le_bytes([
                            ch[0], ch[1], ch[2], ch[3], ch[4], ch[5], ch[6], ch[7],
                        ]));
                    }
                    Some(FbxProp::I64Arr(v))
                }
                _ => Some(FbxProp::Bytes(raw[..expected].to_vec())),
            }
        }
        _ => None,
    }
}

fn parse_binary_node(
    bytes: &[u8],
    pos: &mut usize,
    is_64bit: bool,
    depth: usize,
) -> Option<Option<FbxNode>> {
    if depth > MAX_NODE_DEPTH {
        return None;
    }
    let sentinel_len = if is_64bit { 25 } else { 13 };
    if *pos + sentinel_len > bytes.len() {
        return Some(None);
    }
    let (end_offset, num_props, prop_list_len, name_len) = if is_64bit {
        let e = rd_u64(bytes, *pos)? as usize;
        let np = rd_u64(bytes, *pos + 8)? as usize;
        let pl = rd_u64(bytes, *pos + 16)? as usize;
        let nl = *bytes.get(*pos + 24)? as usize;
        *pos += 25;
        (e, np, pl, nl)
    } else {
        let e = rd_u32(bytes, *pos)? as usize;
        let np = rd_u32(bytes, *pos + 4)? as usize;
        let pl = rd_u32(bytes, *pos + 8)? as usize;
        let nl = *bytes.get(*pos + 12)? as usize;
        *pos += 13;
        (e, np, pl, nl)
    };
    if end_offset == 0 && num_props == 0 && prop_list_len == 0 && name_len == 0 {
        return Some(None);
    }
    if end_offset > bytes.len() || *pos + name_len > end_offset {
        return None;
    }
    let name = String::from_utf8_lossy(&bytes[*pos..*pos + name_len]).into_owned();
    *pos += name_len;

    if should_skip_subtree(&name) {
        *pos = end_offset;
        return Some(Some(FbxNode {
            name,
            props: Vec::new(),
            children: Vec::new(),
        }));
    }

    let props_end = (*pos).checked_add(prop_list_len)?;
    if props_end > end_offset {
        return None;
    }
    let mut props = Vec::with_capacity(num_props.min(64));
    for _ in 0..num_props {
        if *pos >= props_end {
            break;
        }
        props.push(parse_binary_prop(bytes, pos)?);
    }
    *pos = props_end;

    let mut children = Vec::new();
    while *pos + sentinel_len <= end_offset {
        match parse_binary_node(bytes, pos, is_64bit, depth + 1)? {
            Some(child) => children.push(child),
            None => break,
        }
    }
    *pos = end_offset;
    Some(Some(FbxNode { name, props, children }))
}

fn parse_binary_fbx(bytes: &[u8]) -> Result<Vec<FbxNode>, GlbError> {
    if bytes.len() < 27 || &bytes[..21] != FBX_BINARY_MAGIC {
        return Err(GlbError::BadMagic);
    }
    let version = rd_u32(bytes, 23).ok_or(GlbError::TooShort)?;
    let is_64bit = version >= 7500;
    let mut pos = 27usize;
    let mut roots = Vec::new();
    while pos < bytes.len() {
        match parse_binary_node(bytes, &mut pos, is_64bit, 0) {
            Some(Some(node)) => roots.push(node),
            Some(None) => break,
            None => break,
        }
    }
    Ok(roots)
}

// =================================================================================================
// ASCII FBX Parser Fallback
// =================================================================================================

struct AsciiLexer<'a> {
    src: &'a [u8],
    pos: usize,
}

impl<'a> AsciiLexer<'a> {
    fn new(src: &'a [u8]) -> Self {
        Self { src, pos: 0 }
    }

    fn skip_ws_and_comments(&mut self) {
        while self.pos < self.src.len() {
            let b = self.src[self.pos];
            if b == b';' {
                while self.pos < self.src.len() && self.src[self.pos] != b'\n' {
                    self.pos += 1;
                }
            } else if b.is_ascii_whitespace() {
                self.pos += 1;
            } else {
                break;
            }
        }
    }

    fn peek(&mut self) -> Option<u8> {
        self.skip_ws_and_comments();
        self.src.get(self.pos).copied()
    }

    fn read_ident(&mut self) -> Option<String> {
        self.skip_ws_and_comments();
        let start = self.pos;
        while self.pos < self.src.len() {
            let b = self.src[self.pos];
            if b.is_ascii_alphanumeric() || b == b'_' || b == b'-' || b == b'.' {
                self.pos += 1;
            } else {
                break;
            }
        }
        if self.pos == start {
            return None;
        }
        Some(String::from_utf8_lossy(&self.src[start..self.pos]).into_owned())
    }

    fn read_quoted_string(&mut self) -> Option<String> {
        self.skip_ws_and_comments();
        if self.src.get(self.pos) != Some(&b'"') {
            return None;
        }
        self.pos += 1;
        let start = self.pos;
        while self.pos < self.src.len() && self.src[self.pos] != b'"' {
            self.pos += 1;
        }
        let s = String::from_utf8_lossy(&self.src[start..self.pos]).into_owned();
        if self.pos < self.src.len() {
            self.pos += 1;
        }
        Some(s)
    }

    fn read_atom_token(&mut self) -> Option<String> {
        self.skip_ws_and_comments();
        let start = self.pos;
        while self.pos < self.src.len() {
            let b = self.src[self.pos];
            if b.is_ascii_whitespace() || matches!(b, b',' | b'{' | b'}' | b':' | b';') {
                break;
            }
            self.pos += 1;
        }
        if self.pos == start {
            return None;
        }
        Some(String::from_utf8_lossy(&self.src[start..self.pos]).into_owned())
    }

    fn skip_braced_block(&mut self) {
        let mut depth = 0usize;
        while self.pos < self.src.len() {
            let b = self.src[self.pos];
            self.pos += 1;
            if b == b'"' {
                while self.pos < self.src.len() && self.src[self.pos] != b'"' {
                    self.pos += 1;
                }
                if self.pos < self.src.len() {
                    self.pos += 1;
                }
            } else if b == b';' {
                while self.pos < self.src.len() && self.src[self.pos] != b'\n' {
                    self.pos += 1;
                }
            } else if b == b'{' {
                depth += 1;
            } else if b == b'}' {
                depth = depth.saturating_sub(1);
                if depth == 0 {
                    break;
                }
            }
        }
    }

    fn parse_node(&mut self, depth: usize) -> Option<FbxNode> {
        if depth > MAX_NODE_DEPTH {
            return None;
        }
        let name = self.read_ident()?;
        self.skip_ws_and_comments();
        if self.src.get(self.pos) != Some(&b':') {
            return None;
        }
        self.pos += 1;

        let mut props = Vec::new();
        let mut is_array_count = false;
        loop {
            // Stop at newline only if we don't have a trailing comma; properties are comma-separated.
            self.skip_ws_and_comments();
            let Some(&b) = self.src.get(self.pos) else { break };
            if b == b'{' || b == b'}' {
                break;
            }
            // Peek if this starts a new child `Ident:` rather than a property.
            if b != b'"' && b != b'*' && b != b'-' && b != b'+' && !b.is_ascii_digit() {
                let save = self.pos;
                if let Some(tok) = self.read_atom_token() {
                    self.skip_ws_and_comments();
                    if self.src.get(self.pos) == Some(&b':') {
                        // Next sibling node!
                        self.pos = save;
                        break;
                    }
                    props.push(FbxProp::Str(tok));
                } else {
                    break;
                }
            } else if b == b'"' {
                if let Some(s) = self.read_quoted_string() {
                    props.push(FbxProp::Str(s));
                }
            } else if b == b'*' {
                self.pos += 1;
                let _ = self.read_atom_token();
                is_array_count = true;
            } else if let Some(tok) = self.read_atom_token() {
                if let Ok(iv) = tok.parse::<i64>() {
                    props.push(FbxProp::Int(iv));
                } else if let Ok(fv) = tok.parse::<f64>() {
                    props.push(FbxProp::Float(fv));
                } else {
                    props.push(FbxProp::Str(tok));
                }
            } else {
                break;
            }

            self.skip_ws_and_comments();
            if self.src.get(self.pos) == Some(&b',') {
                self.pos += 1;
            } else {
                break;
            }
        }

        let mut children = Vec::new();
        self.skip_ws_and_comments();
        if self.src.get(self.pos) == Some(&b'{') {
            if should_skip_subtree(&name) {
                self.skip_braced_block();
            } else if is_array_count {
                // Parse `*N { a: v0,v1,v2,... }` directly into a typed array property!
                self.pos += 1;
                let mut f_vals: Vec<f64> = Vec::new();
                let mut i_vals: Vec<i32> = Vec::new();
                let mut all_ints = true;
                while self.pos < self.src.len() {
                    self.skip_ws_and_comments();
                    if self.src.get(self.pos) == Some(&b'}') {
                        self.pos += 1;
                        break;
                    }
                    // Skip `a:` label
                    if self.src.get(self.pos) == Some(&b'a') && self.src.get(self.pos + 1) == Some(&b':') {
                        self.pos += 2;
                        continue;
                    }
                    if self.src.get(self.pos) == Some(&b',') {
                        self.pos += 1;
                        continue;
                    }
                    if let Some(tok) = self.read_atom_token() {
                        if all_ints {
                            if let Ok(iv) = tok.parse::<i32>() {
                                i_vals.push(iv);
                                f_vals.push(iv as f64);
                            } else if let Ok(fv) = tok.parse::<f64>() {
                                all_ints = false;
                                f_vals.push(fv);
                            }
                        } else if let Ok(fv) = tok.parse::<f64>() {
                            f_vals.push(fv);
                        }
                    } else {
                        self.pos += 1;
                    }
                }
                if all_ints && !i_vals.is_empty() {
                    props.push(FbxProp::I32Arr(i_vals));
                } else {
                    props.push(FbxProp::F64Arr(f_vals));
                }
            } else {
                self.pos += 1;
                while let Some(b) = self.peek() {
                    if b == b'}' {
                        self.pos += 1;
                        break;
                    }
                    if let Some(ch) = self.parse_node(depth + 1) {
                        children.push(ch);
                    } else {
                        // Skip unexpected token to prevent infinite loop.
                        self.pos += 1;
                    }
                }
            }
        }

        Some(FbxNode { name, props, children })
    }
}

fn parse_ascii_fbx(bytes: &[u8]) -> Result<Vec<FbxNode>, GlbError> {
    if core::str::from_utf8(bytes).is_err() {
        return Err(GlbError::BadMagic);
    }
    let mut lex = AsciiLexer::new(bytes);
    let mut roots = Vec::new();
    while lex.peek().is_some() {
        if let Some(node) = lex.parse_node(0) {
            roots.push(node);
        } else {
            break;
        }
    }
    if roots.is_empty() {
        return Err(GlbError::BadMagic);
    }
    Ok(roots)
}

// =================================================================================================
// Math Helpers (4x4 column-major matrices, FBX Euler XYZ, inversion)
// =================================================================================================

fn mat4_identity() -> [f32; 16] {
    [
        1.0, 0.0, 0.0, 0.0,
        0.0, 1.0, 0.0, 0.0,
        0.0, 0.0, 1.0, 0.0,
        0.0, 0.0, 0.0, 1.0,
    ]
}

fn mat4_mul(a: &[f32; 16], b: &[f32; 16]) -> [f32; 16] {
    let mut out = [0.0f32; 16];
    for col in 0..4 {
        for row in 0..4 {
            out[col * 4 + row] = a[0 * 4 + row] * b[col * 4 + 0]
                + a[1 * 4 + row] * b[col * 4 + 1]
                + a[2 * 4 + row] * b[col * 4 + 2]
                + a[3 * 4 + row] * b[col * 4 + 3];
        }
    }
    out
}

fn mat4_mul_point(m: &[f32; 16], p: [f32; 3]) -> [f32; 3] {
    [
        m[0] * p[0] + m[4] * p[1] + m[8] * p[2] + m[12],
        m[1] * p[0] + m[5] * p[1] + m[9] * p[2] + m[13],
        m[2] * p[0] + m[6] * p[1] + m[10] * p[2] + m[14],
    ]
}

fn mat4_mul_vec(m: &[f32; 16], v: [f32; 3]) -> [f32; 3] {
    [
        m[0] * v[0] + m[4] * v[1] + m[8] * v[2],
        m[1] * v[0] + m[5] * v[1] + m[9] * v[2],
        m[2] * v[0] + m[6] * v[1] + m[10] * v[2],
    ]
}

fn euler_xyz_deg_to_mat4(deg: [f32; 3]) -> [f32; 16] {
    let to_rad = core::f32::consts::PI / 180.0;
    let (rx, ry, rz) = (deg[0] * to_rad, deg[1] * to_rad, deg[2] * to_rad);
    let (sx, cx) = (sin_f32(rx), cos_f32(rx));
    let (sy, cy) = (sin_f32(ry), cos_f32(ry));
    let (sz, cz) = (sin_f32(rz), cos_f32(rz));
    // R = Rz * Ry * Rx (FBX default eEulerXYZ)
    let mx = [
        1.0, 0.0, 0.0, 0.0,
        0.0, cx, sx, 0.0,
        0.0, -sx, cx, 0.0,
        0.0, 0.0, 0.0, 1.0,
    ];
    let my = [
        cy, 0.0, -sy, 0.0,
        0.0, 1.0, 0.0, 0.0,
        sy, 0.0, cy, 0.0,
        0.0, 0.0, 0.0, 1.0,
    ];
    let mz = [
        cz, sz, 0.0, 0.0,
        -sz, cz, 0.0, 0.0,
        0.0, 0.0, 1.0, 0.0,
        0.0, 0.0, 0.0, 1.0,
    ];
    mat4_mul(&mz, &mat4_mul(&my, &mx))
}

fn compose_fbx_local_mat(
    t: [f32; 3],
    pre_rot: [f32; 3],
    rot: [f32; 3],
    scale: [f32; 3],
) -> [f32; 16] {
    let mt = [
        1.0, 0.0, 0.0, 0.0,
        0.0, 1.0, 0.0, 0.0,
        0.0, 0.0, 1.0, 0.0,
        t[0], t[1], t[2], 1.0,
    ];
    let mpre = euler_xyz_deg_to_mat4(pre_rot);
    let mrot = euler_xyz_deg_to_mat4(rot);
    let ms = [
        scale[0], 0.0, 0.0, 0.0,
        0.0, scale[1], 0.0, 0.0,
        0.0, 0.0, scale[2], 0.0,
        0.0, 0.0, 0.0, 1.0,
    ];
    mat4_mul(&mt, &mat4_mul(&mpre, &mat4_mul(&mrot, &ms)))
}

/// General 4x4 matrix inversion (Gauss-Jordan on f64 for high numerical precision on IBMs).
fn invert_mat4(m: &[f32; 16]) -> [f32; 16] {
    let mut a = [[0.0f64; 8]; 4];
    for col in 0..4 {
        for row in 0..4 {
            a[row][col] = m[col * 4 + row] as f64;
        }
    }
    for i in 0..4 {
        a[i][4 + i] = 1.0;
    }
    for col in 0..4 {
        let mut pivot = col;
        let mut best = a[col][col].abs();
        for r in (col + 1)..4 {
            let v = a[r][col].abs();
            if v > best {
                best = v;
                pivot = r;
            }
        }
        if best < 1e-12 {
            return mat4_identity();
        }
        if pivot != col {
            a.swap(col, pivot);
        }
        let inv = 1.0 / a[col][col];
        for c in 0..8 {
            a[col][c] *= inv;
        }
        for r in 0..4 {
            if r != col {
                let f = a[r][col];
                if f != 0.0 {
                    for c in 0..8 {
                        a[r][c] -= f * a[col][c];
                    }
                }
            }
        }
    }
    let mut out = [0.0f32; 16];
    for col in 0..4 {
        for row in 0..4 {
            out[col * 4 + row] = a[row][4 + col] as f32;
        }
    }
    out
}

fn normalize3(v: [f32; 3]) -> [f32; 3] {
    let l2 = v[0] * v[0] + v[1] * v[1] + v[2] * v[2];
    if l2 > 1e-12 {
        let inv = 1.0 / sqrt_f32(l2);
        [v[0] * inv, v[1] * inv, v[2] * inv]
    } else {
        [0.0, 1.0, 0.0]
    }
}

fn cross3(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

// =================================================================================================
// Scene Graph Extraction (`Objects` + `Connections` -> `GlbAsset`)
// =================================================================================================

fn clean_fbx_name(raw: &str) -> String {
    let trimmed = if let Some(idx) = raw.find("\0\x01") {
        &raw[..idx]
    } else if let Some(idx) = raw.find("::") {
        &raw[idx + 2..]
    } else {
        raw
    };
    trimmed.trim().to_string()
}

struct FbxModel {
    name: String,
    is_limb: bool,
    local_mat: [f32; 16],
    geom_mat: [f32; 16],
}

struct FbxGeometry {
    vertices: Vec<[f32; 3]>,
    poly_indices: Vec<i32>,
    norm_mapping: String,
    norm_ref: String,
    normals: Vec<[f32; 3]>,
    normal_indices: Vec<i32>,
    uv_mapping: String,
    uv_ref: String,
    uvs: Vec<[f32; 2]>,
    uv_indices: Vec<i32>,
    mat_mapping: String,
    mat_indices: Vec<i32>,
}

struct FbxCluster {
    indexes: Vec<i32>,
    weights: Vec<f64>,
    transform: Option<[f32; 16]>,
    transform_link: Option<[f32; 16]>,
}

struct FbxMaterialInfo {
    name: String,
    diffuse_rgb: [f32; 3],
    opacity: f32,
}

struct FbxTextureInfo {
    file_name: String,
    rel_file_name: String,
}

struct FbxVideoInfo {
    file_name: String,
    rel_file_name: String,
    content: Option<Vec<u8>>,
}

fn extract_prop_vec3(node: &FbxNode, prop_name: &str) -> Option<[f32; 3]> {
    let p70 = node.child("Properties70").or_else(|| node.child("Properties60"))?;
    for p in p70.children_named("P") {
        if p.props.first().and_then(FbxProp::as_str) == Some(prop_name) && p.props.len() >= 7 {
            let x = p.props[4].as_f64()? as f32;
            let y = p.props[5].as_f64()? as f32;
            let z = p.props[6].as_f64()? as f32;
            return Some([x, y, z]);
        }
    }
    None
}

fn extract_prop_f32(node: &FbxNode, prop_name: &str) -> Option<f32> {
    let p70 = node.child("Properties70").or_else(|| node.child("Properties60"))?;
    for p in p70.children_named("P") {
        if p.props.first().and_then(FbxProp::as_str) == Some(prop_name) && p.props.len() >= 5 {
            return Some(p.props[4].as_f64()? as f32);
        }
    }
    None
}

fn extract_prop_i64(node: &FbxNode, prop_name: &str) -> Option<i64> {
    let p70 = node.child("Properties70").or_else(|| node.child("Properties60"))?;
    for p in p70.children_named("P") {
        if p.props.first().and_then(FbxProp::as_str) == Some(prop_name) && p.props.len() >= 5 {
            return p.props[4].as_i64();
        }
    }
    None
}

fn f64_slice_to_mat4(v: &[f64]) -> Option<[f32; 16]> {
    if v.len() < 16 {
        return None;
    }
    let mut m = [0.0f32; 16];
    for i in 0..16 {
        m[i] = v[i] as f32;
    }
    Some(m)
}

fn parse_geometry(node: &FbxNode) -> Option<FbxGeometry> {
    let v_raw = node
        .child("Vertices")
        .and_then(|n| n.props.first())
        .and_then(FbxProp::as_f64_vec)?;
    let mut vertices = Vec::with_capacity(v_raw.len() / 3);
    for ch in v_raw.chunks_exact(3) {
        vertices.push([ch[0] as f32, ch[1] as f32, ch[2] as f32]);
    }
    let poly_indices = node
        .child("PolygonVertexIndex")
        .and_then(|n| n.props.first())
        .and_then(FbxProp::as_i32_vec)?;
    if vertices.is_empty() || poly_indices.len() < 3 {
        return None;
    }

    let (norm_mapping, norm_ref, normals, normal_indices) =
        if let Some(ln) = node.child("LayerElementNormal") {
            let map = ln
                .child("MappingInformationType")
                .and_then(|c| c.props.first())
                .and_then(FbxProp::as_str)
                .unwrap_or("ByPolygonVertex")
                .to_string();
            let rf = ln
                .child("ReferenceInformationType")
                .and_then(|c| c.props.first())
                .and_then(FbxProp::as_str)
                .unwrap_or("Direct")
                .to_string();
            let n_raw = ln
                .child("Normals")
                .and_then(|c| c.props.first())
                .and_then(FbxProp::as_f64_vec)
                .unwrap_or_default();
            let mut ns = Vec::with_capacity(n_raw.len() / 3);
            for ch in n_raw.chunks_exact(3) {
                ns.push([ch[0] as f32, ch[1] as f32, ch[2] as f32]);
            }
            let n_idx = ln
                .child("NormalsIndex")
                .and_then(|c| c.props.first())
                .and_then(FbxProp::as_i32_vec)
                .unwrap_or_default();
            (map, rf, ns, n_idx)
        } else {
            (String::new(), String::new(), Vec::new(), Vec::new())
        };

    let (uv_mapping, uv_ref, uvs, uv_indices) = if let Some(lu) = node.child("LayerElementUV") {
        let map = lu
            .child("MappingInformationType")
            .and_then(|c| c.props.first())
            .and_then(FbxProp::as_str)
            .unwrap_or("ByPolygonVertex")
            .to_string();
        let rf = lu
            .child("ReferenceInformationType")
            .and_then(|c| c.props.first())
            .and_then(FbxProp::as_str)
            .unwrap_or("Direct")
            .to_string();
        let u_raw = lu
            .child("UV")
            .and_then(|c| c.props.first())
            .and_then(FbxProp::as_f64_vec)
            .unwrap_or_default();
        let mut us = Vec::with_capacity(u_raw.len() / 2);
        for ch in u_raw.chunks_exact(2) {
            // FBX uses OpenGL bottom-left UV origin; flip V for glTF / GTA VI / D3D12 top-left!
            us.push([ch[0] as f32, 1.0 - (ch[1] as f32)]);
        }
        let u_idx = lu
            .child("UVIndex")
            .and_then(|c| c.props.first())
            .and_then(FbxProp::as_i32_vec)
            .unwrap_or_default();
        (map, rf, us, u_idx)
    } else {
        (String::new(), String::new(), Vec::new(), Vec::new())
    };

    let (mat_mapping, mat_indices) = if let Some(lm) = node.child("LayerElementMaterial") {
        let map = lm
            .child("MappingInformationType")
            .and_then(|c| c.props.first())
            .and_then(FbxProp::as_str)
            .unwrap_or("AllSame")
            .to_string();
        let mi = lm
            .child("Materials")
            .and_then(|c| c.props.first())
            .and_then(FbxProp::as_i32_vec)
            .unwrap_or_default();
        (map, mi)
    } else {
        (String::from("AllSame"), Vec::new())
    };

    Some(FbxGeometry {
        vertices,
        poly_indices,
        norm_mapping,
        norm_ref,
        normals,
        normal_indices,
        uv_mapping,
        uv_ref,
        uvs,
        uv_indices,
        mat_mapping,
        mat_indices,
    })
}

fn lookup_layer_index(
    mapping: &str,
    ref_type: &str,
    index_arr: &[i32],
    cp_idx: usize,
    pv_idx: usize,
    poly_idx: usize,
) -> usize {
    let raw_idx = if mapping.eq_ignore_ascii_case("ByVertice") || mapping.eq_ignore_ascii_case("ByVertex") {
        cp_idx
    } else if mapping.eq_ignore_ascii_case("ByPolygon") {
        poly_idx
    } else if mapping.eq_ignore_ascii_case("AllSame") {
        0
    } else {
        // Default: ByPolygonVertex
        pv_idx
    };
    if ref_type.eq_ignore_ascii_case("IndexToDirect") && !index_arr.is_empty() {
        index_arr
            .get(raw_idx)
            .copied()
            .filter(|&i| i >= 0)
            .unwrap_or(0) as usize
    } else {
        raw_idx
    }
}

/// External filesystem adapter so `.fbx` texture discovery is 100% unit-testable on macOS/Linux
/// and uses PEB-resolved `FindFirstFileW` + `viper_rt::sys::read_file` on Windows x64.
pub trait FbxExternalFs {
    fn list_files(&self, dir: &str) -> Vec<String>;
    fn read_file(&self, path: &str, max_bytes: usize) -> Option<Vec<u8>>;
}

struct RuntimeFbxFs;

impl FbxExternalFs for RuntimeFbxFs {
    fn list_files(&self, dir: &str) -> Vec<String> {
        crate::body_packs::list_dir_entries(dir)
            .map(|entries| {
                entries
                    .into_iter()
                    .filter(|e| !e.is_dir)
                    .map(|e| e.name)
                    .collect()
            })
            .unwrap_or_default()
    }

    fn read_file(&self, path: &str, max_bytes: usize) -> Option<Vec<u8>> {
        crate::body_packs::read_file_path(path, max_bytes)
    }
}

/// Loads an `.fbx` file from raw bytes, resolving external textures from `<stem>/`, `<stem>.fbm/`,
/// `textures/`, or the `.fbx`'s own folder automatically.
pub fn load_fbx_asset(fbx_path: &str, bytes: &[u8]) -> Result<GlbAsset, GlbError> {
    parse_fbx_with_fs(fbx_path, bytes, &RuntimeFbxFs)
}

/// Loads an `.fbx` file using a caller-supplied [`FbxExternalFs`] (used by unit tests and runtime).
pub fn parse_fbx_with_fs(
    fbx_path: &str,
    bytes: &[u8],
    fs: &dyn FbxExternalFs,
) -> Result<GlbAsset, GlbError> {
    let roots = if bytes.len() >= 27 && &bytes[..21] == FBX_BINARY_MAGIC {
        parse_binary_fbx(bytes)?
    } else {
        parse_ascii_fbx(bytes)?
    };

    // 1. Read GlobalSettings (`UnitScaleFactor`, `UpAxis`).
    let mut unit_scale_factor: Option<f32> = None;
    let mut up_axis: i64 = 1; // 1 = Y-up, 2 = Z-up
    if let Some(gs) = roots.iter().find(|n| n.name == "GlobalSettings") {
        if let Some(usf) = extract_prop_f32(gs, "UnitScaleFactor") {
            if usf.is_finite() && usf > 0.0 {
                unit_scale_factor = Some(usf);
            }
        }
        if let Some(ua) = extract_prop_i64(gs, "UpAxis") {
            up_axis = ua;
        }
    }

    // 2. Collect Objects: Geometry, Model, Deformer (Skin/Cluster), Material, Texture, Video.
    let mut geometries: BTreeMap<i64, FbxGeometry> = BTreeMap::new();
    let mut models: BTreeMap<i64, FbxModel> = BTreeMap::new();
    let mut clusters: BTreeMap<i64, FbxCluster> = BTreeMap::new();
    let mut skins: Vec<i64> = Vec::new();
    let mut materials: BTreeMap<i64, FbxMaterialInfo> = BTreeMap::new();
    let mut material_order: Vec<i64> = Vec::new();
    let mut textures: BTreeMap<i64, FbxTextureInfo> = BTreeMap::new();
    let mut videos: BTreeMap<i64, FbxVideoInfo> = BTreeMap::new();

    for objs in roots.iter().filter(|n| n.name == "Objects") {
        for obj in &objs.children {
            let id = obj.props.first().and_then(FbxProp::as_i64).unwrap_or(0);
            let raw_name = obj.props.get(1).and_then(FbxProp::as_str).unwrap_or("");
            let subclass = obj.props.get(2).and_then(FbxProp::as_str).unwrap_or("");
            match obj.name.as_str() {
                "Geometry" => {
                    if let Some(g) = parse_geometry(obj) {
                        geometries.insert(id, g);
                    }
                }
                "Model" => {
                    let t = extract_prop_vec3(obj, "Lcl Translation").unwrap_or([0.0; 3]);
                    let pre = extract_prop_vec3(obj, "PreRotation").unwrap_or([0.0; 3]);
                    let r = extract_prop_vec3(obj, "Lcl Rotation").unwrap_or([0.0; 3]);
                    let s = extract_prop_vec3(obj, "Lcl Scaling").unwrap_or([1.0; 3]);
                    let gt = extract_prop_vec3(obj, "GeometricTranslation").unwrap_or([0.0; 3]);
                    let gr = extract_prop_vec3(obj, "GeometricRotation").unwrap_or([0.0; 3]);
                    let gs = extract_prop_vec3(obj, "GeometricScaling").unwrap_or([1.0; 3]);
                    let is_limb = subclass.eq_ignore_ascii_case("LimbNode")
                        || subclass.eq_ignore_ascii_case("Limb");
                    models.insert(
                        id,
                        FbxModel {
                            name: clean_fbx_name(raw_name),
                            is_limb,
                            local_mat: compose_fbx_local_mat(t, pre, r, s),
                            geom_mat: compose_fbx_local_mat(gt, [0.0; 3], gr, gs),
                        },
                    );
                }
                "Deformer" => {
                    if subclass.eq_ignore_ascii_case("Skin") {
                        skins.push(id);
                    } else if subclass.eq_ignore_ascii_case("Cluster") {
                        let indexes = obj
                            .child("Indexes")
                            .and_then(|c| c.props.first())
                            .and_then(FbxProp::as_i32_vec)
                            .unwrap_or_default();
                        let weights = obj
                            .child("Weights")
                            .and_then(|c| c.props.first())
                            .and_then(FbxProp::as_f64_vec)
                            .unwrap_or_default();
                        let transform = obj
                            .child("Transform")
                            .and_then(|c| c.props.first())
                            .and_then(FbxProp::as_f64_vec)
                            .and_then(|v| f64_slice_to_mat4(&v));
                        let transform_link = obj
                            .child("TransformLink")
                            .and_then(|c| c.props.first())
                            .and_then(FbxProp::as_f64_vec)
                            .and_then(|v| f64_slice_to_mat4(&v));
                        clusters.insert(
                            id,
                            FbxCluster {
                                indexes,
                                weights,
                                transform,
                                transform_link,
                            },
                        );
                    }
                }
                "Material" => {
                    let rgb = extract_prop_vec3(obj, "DiffuseColor")
                        .or_else(|| extract_prop_vec3(obj, "BaseColor"))
                        .or_else(|| extract_prop_vec3(obj, "Diffuse"))
                        .unwrap_or([1.0, 1.0, 1.0]);
                    let opacity = if let Some(op) = extract_prop_f32(obj, "Opacity") {
                        op.clamp(0.0, 1.0)
                    } else if let Some(tf) = extract_prop_f32(obj, "TransparencyFactor") {
                        // In FBX, TransparencyFactor = 0.0 is opaque, 1.0 is fully transparent.
                        (1.0 - tf).clamp(0.0, 1.0)
                    } else {
                        1.0
                    };
                    materials.insert(
                        id,
                        FbxMaterialInfo {
                            name: clean_fbx_name(raw_name),
                            diffuse_rgb: rgb,
                            opacity,
                        },
                    );
                    material_order.push(id);
                }
                "Texture" => {
                    let file_name = obj
                        .child("FileName")
                        .and_then(|c| c.props.first())
                        .and_then(FbxProp::as_str)
                        .unwrap_or("")
                        .to_string();
                    let rel_file_name = obj
                        .child("RelativeFilename")
                        .and_then(|c| c.props.first())
                        .and_then(FbxProp::as_str)
                        .unwrap_or("")
                        .to_string();
                    textures.insert(id, FbxTextureInfo { file_name, rel_file_name });
                }
                "Video" => {
                    let file_name = obj
                        .child("FileName")
                        .and_then(|c| c.props.first())
                        .and_then(FbxProp::as_str)
                        .unwrap_or("")
                        .to_string();
                    let rel_file_name = obj
                        .child("RelativeFilename")
                        .and_then(|c| c.props.first())
                        .and_then(FbxProp::as_str)
                        .unwrap_or("")
                        .to_string();
                    let content = obj.child("Content").and_then(|c| {
                        c.props.first().and_then(|p| match p {
                            FbxProp::Bytes(b) if !b.is_empty() => Some(b.clone()),
                            _ => None,
                        })
                    });
                    videos.insert(
                        id,
                        FbxVideoInfo {
                            file_name,
                            rel_file_name,
                            content,
                        },
                    );
                }
                _ => {}
            }
        }
    }

    if geometries.is_empty() {
        return Err(GlbError::EmptyMesh);
    }

    // 3. Parse Connections (`OO` and `OP`).
    let mut model_parent: BTreeMap<i64, i64> = BTreeMap::new();
    let mut geom_to_models: BTreeMap<i64, Vec<i64>> = BTreeMap::new();
    let mut model_materials: BTreeMap<i64, Vec<i64>> = BTreeMap::new();
    let mut mat_diffuse_tex: BTreeMap<i64, i64> = BTreeMap::new();
    let mut mat_normal_tex: BTreeMap<i64, i64> = BTreeMap::new();
    let mut tex_video: BTreeMap<i64, i64> = BTreeMap::new();
    let mut skin_to_geom: BTreeMap<i64, i64> = BTreeMap::new();
    let mut cluster_to_skin: BTreeMap<i64, i64> = BTreeMap::new();
    let mut cluster_to_bone: BTreeMap<i64, i64> = BTreeMap::new();

    for conns in roots.iter().filter(|n| n.name == "Connections") {
        for c in conns.children_named("C") {
            let kind = c.props.first().and_then(FbxProp::as_str).unwrap_or("");
            let child = c.props.get(1).and_then(FbxProp::as_i64).unwrap_or(0);
            let parent = c.props.get(2).and_then(FbxProp::as_i64).unwrap_or(0);
            let prop_name = c.props.get(3).and_then(FbxProp::as_str).unwrap_or("");

            if models.contains_key(&child) && models.contains_key(&parent) && child != parent {
                model_parent.insert(child, parent);
            }
            if geometries.contains_key(&child) && models.contains_key(&parent) {
                geom_to_models.entry(child).or_default().push(parent);
            }
            if materials.contains_key(&child) && models.contains_key(&parent) {
                model_materials.entry(parent).or_default().push(child);
            }
            if textures.contains_key(&child) && materials.contains_key(&parent) {
                let p_lo = prop_name.to_ascii_lowercase();
                if kind.eq_ignore_ascii_case("OP")
                    && (p_lo.contains("normal") || p_lo.contains("bump"))
                {
                    mat_normal_tex.entry(parent).or_insert(child);
                } else if kind.eq_ignore_ascii_case("OP")
                    && (p_lo.contains("diffuse")
                        || p_lo.contains("basecolor")
                        || p_lo.contains("base_color")
                        || p_lo.contains("albedo"))
                {
                    mat_diffuse_tex.insert(parent, child);
                } else if p_lo.is_empty() {
                    mat_diffuse_tex.entry(parent).or_insert(child);
                }
            }
            if videos.contains_key(&child) && textures.contains_key(&parent) {
                tex_video.entry(parent).or_insert(child);
            }
            if skins.contains(&child) && geometries.contains_key(&parent) {
                skin_to_geom.insert(child, parent);
            }
            if clusters.contains_key(&child) && skins.contains(&parent) {
                cluster_to_skin.insert(child, parent);
            }
            if models.contains_key(&child) && clusters.contains_key(&parent) {
                cluster_to_bone.insert(parent, child);
            }
        }
    }

    // 4. Compute Model world transforms by walking `model_parent`.
    let mut model_world: BTreeMap<i64, [f32; 16]> = BTreeMap::new();
    for &mid in models.keys() {
        let mut chain = Vec::new();
        let mut cur = mid;
        for _ in 0..64 {
            chain.push(cur);
            if let Some(&p) = model_parent.get(&cur) {
                if chain.contains(&p) {
                    break;
                }
                cur = p;
            } else {
                break;
            }
        }
        let mut w = mat4_identity();
        for &cid in chain.iter().rev() {
            if let Some(m) = models.get(&cid) {
                w = mat4_mul(&w, &m.local_mat);
            }
        }
        model_world.insert(mid, w);
    }

    // 5. Determine effective unit scale + coordinate-system basis transform (`GltfYUp`).
    // First probe raw world-space vertex extent so unit-scale apples (0.1m) aren't shrunk by 0.01x
    // while 170cm Blender/Mixamo avatars (`UnitScaleFactor = 1.0`) scale cleanly to 1.70m!
    let mut max_raw_extent = 0.0f32;
    for (&gid, geom) in &geometries {
        let inst_mat = geom_to_models
            .get(&gid)
            .and_then(|ms| ms.first())
            .and_then(|mid| {
                let w = model_world.get(mid)?;
                let g = &models.get(mid)?.geom_mat;
                Some(mat4_mul(w, g))
            })
            .unwrap_or_else(mat4_identity);
        let mut lo = [f32::INFINITY; 3];
        let mut hi = [f32::NEG_INFINITY; 3];
        for &p in &geom.vertices {
            let wp = mat4_mul_point(&inst_mat, p);
            for k in 0..3 {
                lo[k] = lo[k].min(wp[k]);
                hi[k] = hi[k].max(wp[k]);
            }
        }
        for k in 0..3 {
            if lo[k].is_finite() && hi[k].is_finite() {
                max_raw_extent = max_raw_extent.max(hi[k] - lo[k]);
            }
        }
    }
    let scale_factor = match unit_scale_factor {
        Some(usf) => {
            let cand = usf * 0.01;
            if (cand - 1.0).abs() > 1e-4 && max_raw_extent * cand >= 0.05 {
                cand
            } else {
                1.0
            }
        }
        None => {
            // No GlobalSettings: if mesh is clearly in centimetres (> 15 units tall), convert to m.
            if max_raw_extent > 15.0 { 0.01 } else { 1.0 }
        }
    };
    let axis_mat = if up_axis == 2 {
        // Z-up -> glTF Y-up: (x, y, z) -> (x, z, -y)
        [
            scale_factor, 0.0, 0.0, 0.0,
            0.0, 0.0, -scale_factor, 0.0,
            0.0, scale_factor, 0.0, 0.0,
            0.0, 0.0, 0.0, 1.0,
        ]
    } else {
        [
            scale_factor, 0.0, 0.0, 0.0,
            0.0, scale_factor, 0.0, 0.0,
            0.0, 0.0, scale_factor, 0.0,
            0.0, 0.0, 0.0, 1.0,
        ]
    };
    let axis_rot_only = if up_axis == 2 {
        [
            1.0, 0.0, 0.0, 0.0,
            0.0, 0.0, -1.0, 0.0,
            0.0, 1.0, 0.0, 0.0,
            0.0, 0.0, 0.0, 1.0,
        ]
    } else {
        mat4_identity()
    };

    // 6. Build skeleton joint list (`joint_names`, `joint_parents`, `inverse_bind_matrices`).
    // Include all `LimbNode` models plus any bone model referenced by a `Cluster`.
    let mut bone_ids: Vec<i64> = Vec::new();
    for (&mid, m) in &models {
        if m.is_limb && !bone_ids.contains(&mid) {
            bone_ids.push(mid);
        }
    }
    for &bid in cluster_to_bone.values() {
        if models.contains_key(&bid) && !bone_ids.contains(&bid) {
            bone_ids.push(bid);
        }
    }
    let mut bone_id_to_joint: BTreeMap<i64, u16> = BTreeMap::new();
    for (ji, &bid) in bone_ids.iter().enumerate() {
        bone_id_to_joint.insert(bid, ji as u16);
    }

    // Collect `TransformLink` per bone from clusters (preferred authoritative bind pose).
    let mut bone_bind_world: BTreeMap<i64, [f32; 16]> = BTreeMap::new();
    let mut geom_clusters: BTreeMap<i64, Vec<i64>> = BTreeMap::new();
    for (&cid, cl) in &clusters {
        if let Some(&sid) = cluster_to_skin.get(&cid) {
            if let Some(&gid) = skin_to_geom.get(&sid) {
                geom_clusters.entry(gid).or_default().push(cid);
            }
        }
        if let (Some(&bid), Some(tl)) = (cluster_to_bone.get(&cid), cl.transform_link) {
            bone_bind_world.entry(bid).or_insert(tl);
        }
    }

    let mut joint_names: Vec<String> = Vec::with_capacity(bone_ids.len());
    let mut joint_parents: Vec<Option<u16>> = Vec::with_capacity(bone_ids.len());
    let mut inverse_bind_matrices: Vec<[f32; 16]> = Vec::with_capacity(bone_ids.len());
    for &bid in &bone_ids {
        let name = models.get(&bid).map(|m| m.name.clone()).unwrap_or_default();
        joint_names.push(name);
        let parent_ji = model_parent
            .get(&bid)
            .and_then(|pid| bone_id_to_joint.get(pid).copied());
        joint_parents.push(parent_ji);
        let raw_bind = bone_bind_world
            .get(&bid)
            .copied()
            .or_else(|| model_world.get(&bid).copied())
            .unwrap_or_else(mat4_identity);
        let scaled_bind = mat4_mul(&axis_mat, &raw_bind);
        inverse_bind_matrices.push(invert_mat4(&scaled_bind));
    }

    // 7. Build materials + resolve embedded Video bytes or external `<stem>/` subfolder textures!
    let search_dirs = build_fbx_texture_search_dirs(fbx_path);
    let mut dir_cache: Vec<(String, Vec<String>)> = Vec::with_capacity(search_dirs.len());
    for d in &search_dirs {
        let files = fs.list_files(d);
        if !files.is_empty() {
            dir_cache.push((d.clone(), files));
        }
    }

    let resolve_tex_image = |tex_id: Option<i64>,
                             want_normal: bool,
                             allow_fallback: bool|
     -> Option<EmbeddedImage> {
        let mut ref_candidates: Vec<&str> = Vec::new();
        if let Some(tid) = tex_id {
            if let Some(&vid) = tex_video.get(&tid) {
                if let Some(v) = videos.get(&vid) {
                    if let Some(ref embedded) = v.content {
                        let name = if !v.rel_file_name.is_empty() {
                            &v.rel_file_name
                        } else {
                            &v.file_name
                        };
                        return Some(EmbeddedImage {
                            mime_type: mime_for_filename(name).to_string(),
                            bytes: embedded.clone(),
                        });
                    }
                    if !v.rel_file_name.is_empty() {
                        ref_candidates.push(&v.rel_file_name);
                    }
                    if !v.file_name.is_empty() {
                        ref_candidates.push(&v.file_name);
                    }
                }
            }
            if let Some(t) = textures.get(&tid) {
                if !t.rel_file_name.is_empty() {
                    ref_candidates.push(&t.rel_file_name);
                }
                if !t.file_name.is_empty() {
                    ref_candidates.push(&t.file_name);
                }
            }
        }

        let sep = if fbx_path.contains('\\') || !fbx_path.contains('/') {
            '\\'
        } else {
            '/'
        };

        // Pass 1: try matching any explicit referenced filename across search dirs in priority order.
        for &ref_str in &ref_candidates {
            for (dir, files) in &dir_cache {
                if let Some(fname) = match_fbx_texture_file(Some(ref_str), files, want_normal, false) {
                    let full = alloc::format!("{dir}{sep}{fname}");
                    if let Some(data) = fs.read_file(&full, MAX_EXT_TEX_BYTES) {
                        return Some(EmbeddedImage {
                            mime_type: mime_for_filename(&fname).to_string(),
                            bytes: data,
                        });
                    }
                }
            }
        }

        // Pass 2: fallback scan `<stem>/`, `<stem>.fbm/`, `textures/` (not loose sibling files in
        // `mods/models/` so we never accidentally grab another unrelated model's texture!).
        if allow_fallback {
            let max_fallback_dirs = dir_cache
                .iter()
                .take_while(|(d, _)| {
                    // Only fallback inside dedicated subfolders (`<stem>/`, `<stem>.fbm/`, `textures/`).
                    search_dirs.get(3).is_none_or(|parent_dir| !d.eq_ignore_ascii_case(parent_dir))
                })
                .count();
            for (dir, files) in dir_cache.iter().take(max_fallback_dirs) {
                if let Some(fname) = match_fbx_texture_file(None, files, want_normal, true) {
                    let full = alloc::format!("{dir}{sep}{fname}");
                    if let Some(data) = fs.read_file(&full, MAX_EXT_TEX_BYTES) {
                        return Some(EmbeddedImage {
                            mime_type: mime_for_filename(&fname).to_string(),
                            bytes: data,
                        });
                    }
                }
            }
        }

        None
    };

    let mut mat_id_to_global: BTreeMap<i64, u16> = BTreeMap::new();
    let mut glb_materials: Vec<GlbMaterial> = Vec::new();

    if material_order.is_empty() {
        // Synthetic default material: still look in `<stem>/` for diffuse + normal images!
        let diff = resolve_tex_image(None, false, true);
        let norm = resolve_tex_image(None, true, true);
        glb_materials.push(GlbMaterial {
            name: String::from("default"),
            base_color_factor: [1.0, 1.0, 1.0, 1.0],
            metallic_factor: 0.0,
            roughness_factor: 0.85,
            base_color_image: diff,
            normal_image: norm,
            metallic_roughness_image: None,
        });
    } else {
        let single_mat = material_order.len() == 1;
        for &mid in &material_order {
            let info = &materials[&mid];
            let d_tid = mat_diffuse_tex.get(&mid).copied();
            let n_tid = mat_normal_tex.get(&mid).copied();
            let diff = resolve_tex_image(d_tid, false, single_mat || d_tid.is_some());
            let norm = resolve_tex_image(n_tid, true, single_mat || n_tid.is_some());
            // When a diffuse texture is bound and FBX exported default dark/grey DiffuseColor,
            // avoid dimming the texture unless the author set a tinted color.
            let rgb = if diff.is_some()
                && info.diffuse_rgb[0] < 0.05
                && info.diffuse_rgb[1] < 0.05
                && info.diffuse_rgb[2] < 0.05
            {
                [1.0, 1.0, 1.0]
            } else {
                info.diffuse_rgb
            };
            mat_id_to_global.insert(mid, glb_materials.len() as u16);
            glb_materials.push(GlbMaterial {
                name: info.name.clone(),
                base_color_factor: [rgb[0], rgb[1], rgb[2], info.opacity],
                metallic_factor: 0.0,
                roughness_factor: 0.85,
                base_color_image: diff,
                normal_image: norm,
                metallic_roughness_image: None,
            });
        }
    }

    // 8. Triangulate all Geometries & assemble `GlbAsset` buffers.
    let mut positions: Vec<[f32; 3]> = Vec::new();
    let mut normals: Vec<[f32; 3]> = Vec::new();
    let mut uvs: Vec<[f32; 2]> = Vec::new();
    let mut joints: Vec<[u16; 4]> = Vec::new();
    let mut weights: Vec<[f32; 4]> = Vec::new();
    let mut indices: Vec<u32> = Vec::new();
    let mut triangle_materials: Vec<u16> = Vec::new();

    for (&gid, geom) in &geometries {
        // Build per-control-point skin weights from connected Clusters.
        //
        // CRITICAL FBX SPEC NOTE (Blender `export_fbx_bin.py` vs Autodesk FBX SDK):
        // - Autodesk FBX SDK stores `Cluster.Transform = M_mesh_world` (identical across clusters).
        // - Blender's FBX exporter stores `Cluster.Transform = inv(TransformLink) * M_mesh_world`
        //   (bone-local! Different for every cluster!), while `TransformLink = M_bone_world`.
        // Using `cl.transform` directly as `raw_mesh_mat` on a Blender FBX transforms the entire
        // avatar by `inv(M_cluster0_bone_world)` (e.g. `Right knee`), collapsing it flat on the
        // ground! Always prefer the `Model` node's `model_world * geom_mat` (exact in BOTH Blender
        // and Autodesk FBX), and only fall back to cluster matrices when unconnected (detecting
        // Blender vs Autodesk convention automatically).
        let n_cp = geom.vertices.len();
        let mut cp_influences: Vec<Vec<(u16, f32)>> = vec![Vec::new(); n_cp];
        let mut cluster_mats: Vec<([f32; 16], Option<[f32; 16]>)> = Vec::new();
        if let Some(cids) = geom_clusters.get(&gid) {
            for &cid in cids {
                let Some(cl) = clusters.get(&cid) else { continue };
                if let Some(t) = cl.transform {
                    if cluster_mats.len() < 4 {
                        cluster_mats.push((t, cl.transform_link));
                    }
                }
                let Some(&bid) = cluster_to_bone.get(&cid) else { continue };
                let Some(&ji) = bone_id_to_joint.get(&bid) else { continue };
                for (&vi, &w) in cl.indexes.iter().zip(cl.weights.iter()) {
                    if vi >= 0 && (vi as usize) < n_cp && w.is_finite() && w > 1e-6 {
                        cp_influences[vi as usize].push((ji, w as f32));
                    }
                }
            }
        }
        let fallback_cluster_mesh_mat: Option<[f32; 16]> = if let Some(&(t0, tl0)) = cluster_mats.first() {
            if let Some(&(t1, _)) = cluster_mats.get(1) {
                let same_t = t0.iter().zip(t1.iter()).all(|(a, b)| (a - b).abs() < 1e-3);
                if same_t {
                    Some(t0) // Autodesk convention: `Transform == M_mesh_world`
                } else if let Some(tl) = tl0 {
                    Some(mat4_mul(&tl, &t0)) // Blender convention: `TransformLink * Transform == M_mesh_world`
                } else {
                    Some(t0)
                }
            } else if let Some(tl) = tl0 {
                // Single cluster: if `TransformLink` is non-identity and `Transform` looks like
                // `inv(TransformLink)` (`TL * T` closer to identity than `T`), use `TL * T`.
                let prod = mat4_mul(&tl, &t0);
                let id = mat4_identity();
                let dist = |m: &[f32; 16]| -> f32 {
                    m.iter().zip(id.iter()).map(|(a, b)| (a - b).abs()).sum()
                };
                if dist(&prod) + 1e-2 < dist(&t0) {
                    Some(prod)
                } else {
                    Some(t0)
                }
            } else {
                Some(t0)
            }
        } else {
            None
        };
        let mut cp_joints = vec![[0u16; 4]; n_cp];
        let mut cp_weights = vec![[0.0f32; 4]; n_cp];
        for cp in 0..n_cp {
            let inf = &mut cp_influences[cp];
            if inf.is_empty() {
                continue;
            }
            inf.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(core::cmp::Ordering::Equal));
            let mut sum = 0.0f32;
            for k in 0..inf.len().min(4) {
                cp_joints[cp][k] = inf[k].0;
                cp_weights[cp][k] = inf[k].1;
                sum += inf[k].1;
            }
            if sum > 1e-6 {
                for k in 0..4 {
                    cp_weights[cp][k] /= sum;
                }
            }
        }

        // Emit each Model instance referencing this Geometry (or once at identity if unconnected).
        let model_instances: Vec<Option<i64>> = match geom_to_models.get(&gid) {
            Some(ms) if !ms.is_empty() => ms.iter().copied().map(Some).collect(),
            _ => vec![None],
        };

        for mid_opt in model_instances {
            let raw_mesh_mat = if let Some(mid) = mid_opt {
                let w = model_world.get(&mid).copied().unwrap_or_else(mat4_identity);
                let g = models.get(&mid).map(|m| m.geom_mat).unwrap_or_else(mat4_identity);
                mat4_mul(&w, &g)
            } else if let Some(sm) = fallback_cluster_mesh_mat {
                sm
            } else {
                mat4_identity()
            };
            let full_mat = mat4_mul(&axis_mat, &raw_mesh_mat);
            let norm_mat = mat4_mul(&axis_rot_only, &raw_mesh_mat);

            let local_mats: &[i64] = mid_opt
                .and_then(|mid| model_materials.get(&mid))
                .map(Vec::as_slice)
                .unwrap_or(&[]);

            // Deduplicate corners within this mesh instance by quantized `(cp_idx, uv, normal)`
            // so `ByPolygonVertex` float jitter (`1e-6`) doesn't explode vertex counts.
            let mut corner_map: BTreeMap<(usize, [i32; 2], [i32; 3]), u32> = BTreeMap::new();

            let mut poly_verts: Vec<(usize, usize)> = Vec::with_capacity(8); // (cp_idx, pv_idx)
            let mut poly_idx = 0usize;

            for (pv_idx, &raw_vi) in geom.poly_indices.iter().enumerate() {
                let is_end = raw_vi < 0;
                let cp_idx = if is_end { (!raw_vi) as usize } else { raw_vi as usize };
                if cp_idx < n_cp {
                    poly_verts.push((cp_idx, pv_idx));
                }
                if !is_end {
                    continue;
                }

                if poly_verts.len() >= 3 {
                    // Determine global material index for this polygon.
                    let local_slot = if geom.mat_mapping.eq_ignore_ascii_case("ByPolygon") {
                        geom.mat_indices.get(poly_idx).copied().unwrap_or(0)
                    } else {
                        geom.mat_indices.first().copied().unwrap_or(0)
                    };
                    let global_mat = local_mats
                        .get(local_slot.max(0) as usize)
                        .and_then(|mid| mat_id_to_global.get(mid).copied())
                        .or_else(|| {
                            local_mats
                                .first()
                                .and_then(|mid| mat_id_to_global.get(mid).copied())
                        })
                        .unwrap_or(0);

                    // Fan-triangulate polygon `(0, k, k+1)`.
                    for k in 1..(poly_verts.len() - 1) {
                        let tri_corners = [poly_verts[0], poly_verts[k], poly_verts[k + 1]];
                        let p0 = mat4_mul_point(&full_mat, geom.vertices[tri_corners[0].0]);
                        let p1 = mat4_mul_point(&full_mat, geom.vertices[tri_corners[1].0]);
                        let p2 = mat4_mul_point(&full_mat, geom.vertices[tri_corners[2].0]);
                        let face_n = normalize3(cross3(
                            [p1[0] - p0[0], p1[1] - p0[1], p1[2] - p0[2]],
                            [p2[0] - p0[0], p2[1] - p0[1], p2[2] - p0[2]],
                        ));

                        for &(cp, pv) in &tri_corners {
                            let pos = mat4_mul_point(&full_mat, geom.vertices[cp]);
                            let nrm = if !geom.normals.is_empty() {
                                let ni = lookup_layer_index(
                                    &geom.norm_mapping,
                                    &geom.norm_ref,
                                    &geom.normal_indices,
                                    cp,
                                    pv,
                                    poly_idx,
                                );
                                geom.normals
                                    .get(ni)
                                    .map(|&n| normalize3(mat4_mul_vec(&norm_mat, n)))
                                    .unwrap_or(face_n)
                            } else {
                                face_n
                            };
                            let uv = if !geom.uvs.is_empty() {
                                let ui = lookup_layer_index(
                                    &geom.uv_mapping,
                                    &geom.uv_ref,
                                    &geom.uv_indices,
                                    cp,
                                    pv,
                                    poly_idx,
                                );
                                geom.uvs.get(ui).copied().unwrap_or([0.5, 0.5])
                            } else {
                                [0.5, 0.5]
                            };

                            let key = (
                                cp,
                                [(uv[0] * 65536.0) as i32, (uv[1] * 65536.0) as i32],
                                [
                                    (nrm[0] * 1024.0) as i32,
                                    (nrm[1] * 1024.0) as i32,
                                    (nrm[2] * 1024.0) as i32,
                                ],
                            );
                            let out_vi = if let Some(&existing) = corner_map.get(&key) {
                                existing
                            } else {
                                let idx = positions.len() as u32;
                                positions.push(pos);
                                normals.push(nrm);
                                uvs.push(uv);
                                joints.push(cp_joints[cp]);
                                weights.push(cp_weights[cp]);
                                corner_map.insert(key, idx);
                                idx
                            };
                            indices.push(out_vi);
                        }
                        triangle_materials.push(global_mat);
                    }
                }

                poly_verts.clear();
                poly_idx += 1;
            }
        }
    }

    if positions.is_empty() || indices.len() < 3 {
        return Err(GlbError::EmptyMesh);
    }

    let has_any_skin = weights.iter().any(|w| w[0] + w[1] + w[2] + w[3] > 1e-4);
    let (final_joints, final_weights, final_jnames, final_jparents, final_ibms) = if has_any_skin {
        (joints, weights, joint_names, joint_parents, inverse_bind_matrices)
    } else {
        (Vec::new(), Vec::new(), Vec::new(), Vec::new(), Vec::new())
    };
    let vrm_len = final_jnames.len();

    Ok(GlbAsset {
        positions,
        normals,
        tangents: Vec::new(),
        uvs,
        colors: Vec::new(),
        joints: final_joints,
        weights: final_weights,
        indices,
        triangle_materials,
        joint_names: final_jnames,
        joint_parents: final_jparents,
        vrm_humanoid_bones: vec![None; vrm_len],
        inverse_bind_matrices: final_ibms,
        materials: glb_materials,
        coord_system: CoordSystem::GltfYUp,
    })
}

// =================================================================================================
// Unit Tests (Binary 7400/7500 + zlib, ASCII FBX, Skin Clusters, External `<stem>/` Textures)
// =================================================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tex_decode;

    struct MemFs {
        dirs: BTreeMap<String, Vec<String>>,
        files: BTreeMap<String, Vec<u8>>,
    }

    impl FbxExternalFs for MemFs {
        fn list_files(&self, dir: &str) -> Vec<String> {
            self.dirs.get(dir).cloned().unwrap_or_default()
        }
        fn read_file(&self, path: &str, _max_bytes: usize) -> Option<Vec<u8>> {
            self.files.get(path).cloned()
        }
    }

    fn bin_prop_i64(v: i64) -> Vec<u8> {
        let mut o = vec![b'L'];
        o.extend_from_slice(&v.to_le_bytes());
        o
    }

    fn bin_prop_str(s: &str) -> Vec<u8> {
        let mut o = vec![b'S'];
        o.extend_from_slice(&(s.len() as u32).to_le_bytes());
        o.extend_from_slice(s.as_bytes());
        o
    }

    fn bin_prop_f64_arr_zlib(vals: &[f64]) -> Vec<u8> {
        let mut raw = Vec::with_capacity(vals.len() * 8);
        for &v in vals {
            raw.extend_from_slice(&v.to_le_bytes());
        }
        let comp = miniz_oxide::deflate::compress_to_vec_zlib(&raw, 6);
        let mut o = vec![b'd'];
        o.extend_from_slice(&(vals.len() as u32).to_le_bytes());
        o.extend_from_slice(&1u32.to_le_bytes()); // zlib encoded!
        o.extend_from_slice(&(comp.len() as u32).to_le_bytes());
        o.extend_from_slice(&comp);
        o
    }

    fn bin_prop_i32_arr(vals: &[i32]) -> Vec<u8> {
        let mut o = vec![b'i'];
        o.extend_from_slice(&(vals.len() as u32).to_le_bytes());
        o.extend_from_slice(&0u32.to_le_bytes()); // raw
        o.extend_from_slice(&((vals.len() * 4) as u32).to_le_bytes());
        for &v in vals {
            o.extend_from_slice(&v.to_le_bytes());
        }
        o
    }

    fn bin_node(is_64: bool, base_off: usize, name: &str, props: &[Vec<u8>], children: &[Vec<u8>]) -> Vec<u8> {
        let hdr_len = if is_64 { 25 } else { 13 };
        let prop_bytes: Vec<u8> = props.iter().flat_map(|p| p.iter().copied()).collect();
        let child_bytes: Vec<u8> = children.iter().flat_map(|c| c.iter().copied()).collect();
        let has_children = !children.is_empty();
        let total_len = hdr_len + name.len() + prop_bytes.len() + child_bytes.len() + if has_children { hdr_len } else { 0 };
        let end_off = base_off + total_len;
        let mut out = Vec::with_capacity(total_len);
        if is_64 {
            out.extend_from_slice(&(end_off as u64).to_le_bytes());
            out.extend_from_slice(&(props.len() as u64).to_le_bytes());
            out.extend_from_slice(&(prop_bytes.len() as u64).to_le_bytes());
        } else {
            out.extend_from_slice(&(end_off as u32).to_le_bytes());
            out.extend_from_slice(&(props.len() as u32).to_le_bytes());
            out.extend_from_slice(&(prop_bytes.len() as u32).to_le_bytes());
        }
        out.push(name.len() as u8);
        out.extend_from_slice(name.as_bytes());
        out.extend_from_slice(&prop_bytes);
        out.extend_from_slice(&child_bytes);
        if has_children {
            out.resize(out.len() + hdr_len, 0);
        }
        out
    }

    fn build_binary_fbx_doc(version: u32, build_roots: impl FnOnce(usize, bool) -> Vec<Vec<u8>>) -> Vec<u8> {
        let is_64 = version >= 7500;
        let hdr_len = if is_64 { 25 } else { 13 };
        let mut out = Vec::new();
        out.extend_from_slice(FBX_BINARY_MAGIC);
        out.extend_from_slice(&[0x1A, 0x00]);
        out.extend_from_slice(&version.to_le_bytes());
        let roots = build_roots(out.len(), is_64);
        for r in roots {
            out.extend_from_slice(&r);
        }
        out.resize(out.len() + hdr_len, 0);
        out
    }

    #[test]
    fn external_texture_search_dirs_follow_stem_subfolder_priority() {
        let dirs = build_fbx_texture_search_dirs(r"C:\Games\GTA6\mods\models\apple.fbx");
        assert_eq!(
            dirs,
            vec![
                r"C:\Games\GTA6\mods\models\apple",
                r"C:\Games\GTA6\mods\models\apple.fbm",
                r"C:\Games\GTA6\mods\models\textures",
                r"C:\Games\GTA6\mods\models",
            ]
        );
    }

    #[test]
    fn external_texture_matcher_resolves_basename_stem_and_diffuse_normal_fallbacks() {
        let files = vec![
            String::from("Apple_Color.png"),
            String::from("Apple_Normal.png"),
            String::from("notes.txt"),
        ];
        // Case-insensitive basename from Windows absolute path in FBX
        assert_eq!(
            match_fbx_texture_file(Some(r"D:\Artist\Textures\apple_color.png"), &files, false, false),
            Some(String::from("Apple_Color.png"))
        );
        // Same-stem fallback when FBX references .psd/.tga but folder has .png!
        assert_eq!(
            match_fbx_texture_file(Some("textures/apple_color.psd"), &files, false, false),
            Some(String::from("Apple_Color.png"))
        );
        // Keyword fallback when FBX has no texture path
        assert_eq!(
            match_fbx_texture_file(None, &files, false, true),
            Some(String::from("Apple_Color.png"))
        );
        assert_eq!(
            match_fbx_texture_file(None, &files, true, true),
            Some(String::from("Apple_Normal.png"))
        );
    }

    #[test]
    fn parses_ascii_fbx_quad_with_uv_flip_skin_cluster_and_stem_subfolder_texture() {
        let ascii = br#"
; FBX 7.4.0 project file
Objects: {
    Geometry: 100, "Geometry::AppleMesh", "Mesh" {
        Vertices: *12 {
            a: 0.0,0.0,0.0, 1.0,0.0,0.0, 1.0,1.0,0.0, 0.0,1.0,0.0
        }
        PolygonVertexIndex: *4 {
            a: 0,1,2,-4
        }
        LayerElementNormal: 0 {
            MappingInformationType: "ByPolygonVertex"
            ReferenceInformationType: "Direct"
            Normals: *12 {
                a: 0.0,0.0,1.0, 0.0,0.0,1.0, 0.0,0.0,1.0, 0.0,0.0,1.0
            }
        }
        LayerElementUV: 0 {
            MappingInformationType: "ByPolygonVertex"
            ReferenceInformationType: "IndexToDirect"
            UV: *8 {
                a: 0.0,0.0, 1.0,0.0, 1.0,1.0, 0.0,1.0
            }
            UVIndex: *4 {
                a: 0,1,2,3
            }
        }
        LayerElementMaterial: 0 {
            MappingInformationType: "AllSame"
            Materials: *1 {
                a: 0
            }
        }
    }
    Model: 200, "Model::Apple", "Mesh" {
    }
    Model: 300, "Model::Hips", "LimbNode" {
    }
    Deformer: 400, "Deformer::Skin", "Skin" {
    }
    Deformer: 401, "SubDeformer::HipsCluster", "Cluster" {
        Indexes: *4 {
            a: 0,1,2,3
        }
        Weights: *4 {
            a: 1.0,1.0,1.0,1.0
        }
        TransformLink: *16 {
            a: 1,0,0,0, 0,1,0,0, 0,0,1,0, 0,0.9,0,1
        }
    }
    Material: 500, "Material::AppleSkin", "" {
        Properties70: {
            P: "DiffuseColor", "Color", "", "A",1.0,0.2,0.2
        }
    }
    Texture: 600, "Texture::AppleTex", "" {
        RelativeFilename: "apple/skin_diffuse.png"
    }
}
Connections: {
    C: "OO",100,200
    C: "OO",500,200
    C: "OP",600,500, "DiffuseColor"
    C: "OO",400,100
    C: "OO",401,400
    C: "OO",300,401
}
"#;
        let png = tex_decode::encode_test_png_rgba(2, 2, &[[220, 30, 30, 255]; 4]);
        let mut dirs = BTreeMap::new();
        dirs.insert(
            r"C:\Games\GTA6\mods\models\apple".to_string(),
            vec![String::from("skin_diffuse.png")],
        );
        let mut files = BTreeMap::new();
        files.insert(r"C:\Games\GTA6\mods\models\apple\skin_diffuse.png".to_string(), png);
        let fs = MemFs { dirs, files };

        assert!(looks_like_fbx(ascii));
        let asset = parse_fbx_with_fs(r"C:\Games\GTA6\mods\models\apple.fbx", ascii, &fs)
            .expect("ASCII FBX should parse cleanly");

        // 1 quad fan-triangulated into 2 triangles (6 indices), 4 vertices!
        assert_eq!(asset.positions.len(), 4);
        assert_eq!(asset.indices.len(), 6);
        assert_eq!(asset.triangle_materials, vec![0, 0]);
        // UV V-flip: (0.0, 0.0) in FBX -> (0.0, 1.0) in glTF/GTA VI!
        assert!((asset.uvs[0][1] - 1.0).abs() < 1e-5);
        // Skinned bone + inverseBindMatrix translated by -0.9 in Y!
        assert_eq!(asset.joint_names, vec!["Hips"]);
        assert_eq!(asset.weights.len(), 4);
        assert!((asset.weights[0][0] - 1.0).abs() < 1e-5);
        assert!((asset.inverse_bind_matrices[0][13] - (-0.9)).abs() < 1e-4);
        // External `apple/skin_diffuse.png` texture loaded automatically!
        assert_eq!(asset.materials.len(), 1);
        let img = asset.materials[0]
            .base_color_image
            .as_ref()
            .expect("external <stem>/skin_diffuse.png should load");
        assert_eq!(img.mime_type, "image/png");
        let dec = tex_decode::decode_image_rgba8(&img.bytes).expect("external PNG decodes");
        assert_eq!(dec.pixels[0], [220, 30, 30, 255]);
    }

    #[test]
    fn parses_binary_fbx_v7500_64bit_with_zlib_compressed_vertices() {
        let fbx = build_binary_fbx_doc(7500, |start_off, is_64| {
            // Objects node offset = start_off; header = 25 + len("Objects") = 32
            let obj_hdr = 25 + "Objects".len();
            let geom_off = start_off + obj_hdr;
            let geom_props = vec![
                bin_prop_i64(10),
                bin_prop_str("Tri\0\x01Geometry"),
                bin_prop_str("Mesh"),
            ];
            let geom_prop_len: usize = geom_props.iter().map(Vec::len).sum();
            let v_off = geom_off + 25 + "Geometry".len() + geom_prop_len;
            let v_node = bin_node(
                is_64,
                v_off,
                "Vertices",
                &[bin_prop_f64_arr_zlib(&[0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0])],
                &[],
            );
            let pvi_off = v_off + v_node.len();
            let pvi_node = bin_node(
                is_64,
                pvi_off,
                "PolygonVertexIndex",
                &[bin_prop_i32_arr(&[0, 1, -3])],
                &[],
            );
            let geom_node = bin_node(is_64, geom_off, "Geometry", &geom_props, &[v_node, pvi_node]);
            let objs_node = bin_node(is_64, start_off, "Objects", &[], &[geom_node]);
            vec![objs_node]
        });

        let png = tex_decode::encode_test_png_rgba(1, 1, &[[40, 200, 60, 255]]);
        let mut dirs = BTreeMap::new();
        dirs.insert(
            r"C:\mods\models\apple".to_string(),
            vec![String::from("apple.png")],
        );
        let mut files = BTreeMap::new();
        files.insert(r"C:\mods\models\apple\apple.png".to_string(), png);
        let fs = MemFs { dirs, files };

        assert!(looks_like_fbx(&fbx));
        let asset = parse_fbx_with_fs(r"C:\mods\models\apple.fbx", &fbx, &fs)
            .expect("Binary FBX v7500 with zlib arrays should parse");
        assert_eq!(asset.positions.len(), 3);
        assert_eq!(asset.indices, vec![0, 1, 2]);
        // Even with zero Material nodes in FBX, `apple/apple.png` fallback loads automatically!
        assert!(asset.materials[0].base_color_image.is_some());
    }

    #[test]
    fn blender_cluster_bone_local_transform_does_not_collapse_skinned_mesh() {
        // Blender's `export_fbx_bin.py` writes `Cluster.Transform = inv(TransformLink) * M_mesh_world`
        // (bone-local!), whereas `Model` carries `M_mesh_world`. Verify vertices stay upright at
        // `y = 1.60m` (not transformed by `inv(M_RightKnee)` into the ground!).
        let fbx = br#"
FBXHeaderExtension:  {
    FBXVersion: 7400
}
GlobalSettings:  {
    Properties70:  {
        P: "UnitScaleFactor", "double", "Number", "", 1
        P: "UpAxis", "int", "Integer", "", 1
    }
}
Objects:  {
    Geometry: 100, "Body::Geometry", "Mesh" {
        Vertices: *9 {
            a: 0,160,0, 20,160,0, 0,180,0
        }
        PolygonVertexIndex: *3 {
            a: 0,1,-3
        }
    }
    Model: 200, "Body::Model", "Mesh" {
        Properties70:  {
            P: "Lcl Translation", "Lcl Translation", "", "A", 0,0,0
        }
    }
    Model: 300, "Right knee::Model", "LimbNode" {
        Properties70:  {
            P: "Lcl Translation", "Lcl Translation", "", "A", -10,45,0
        }
    }
    Deformer: 400, "Skin::Deformer", "Skin" {
    }
    Deformer: 500, "ClusterKnee::Deformer", "Cluster" {
        Indexes: *3 {
            a: 0,1,2
        }
        Weights: *3 {
            a: 1.0,1.0,1.0
        }
        ; Blender-style bone-local Transform = inv(R_90deg * T(-10,45,0))!
        Transform: *16 {
            a: 0,-1,0,0, 1,0,0,0, 0,0,1,0, -45,-10,0,1
        }
        TransformLink: *16 {
            a: 0,1,0,0, -1,0,0,0, 0,0,1,0, -10,45,0,1
        }
    }
}
Connections:  {
    C: "OO",100,200
    C: "OO",400,100
    C: "OO",500,400
    C: "OO",300,500
}
"#;
        let fs = MemFs {
            dirs: BTreeMap::new(),
            files: BTreeMap::new(),
        };
        let asset = parse_fbx_with_fs(r"C:\mods\models\nardo.fbx", fbx, &fs)
            .expect("Blender-style skinned FBX should parse cleanly");
        assert_eq!(asset.positions.len(), 3);
        // Vertex 0 was at (0, 160cm, 0) -> must land at (0.0, 1.60m, 0.0), NOT rotated by knee!
        assert!((asset.positions[0][0] - 0.0).abs() < 1e-4, "pos0={:?}", asset.positions[0]);
        assert!((asset.positions[0][1] - 1.60).abs() < 1e-4, "pos0={:?}", asset.positions[0]);
        assert!((asset.positions[2][1] - 1.80).abs() < 1e-4, "pos2={:?}", asset.positions[2]);
        // Bone TransformLink at (-10, 45, 0) cm -> scaled (-0.10, 0.45, 0.0) m -> IBM * (-0.10, 0.45, 0) == (0,0,0)
        let ibm = &asset.inverse_bind_matrices[0];
        let mapped = mat4_mul_point(ibm, [-0.10, 0.45, 0.0]);
        assert!(mapped[0].abs() < 1e-4 && mapped[1].abs() < 1e-4 && mapped[2].abs() < 1e-4);
    }
}
