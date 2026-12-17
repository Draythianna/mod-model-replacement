//! Binary FBX -> GLB converter, so `.fbx` models load through the same path as `.glb` / `.vrm`.
//!
//! The mod reads glTF only (the runtime's rig and scene loaders read the file themselves), so an
//! FBX is converted once to a `.glb` file next to it (`<name>.fbx.glb`) and that file is used.
//!
//! What is converted (what skinned characters from Blender / Unity / Maya contain):
//! * triangle / quad / n-gon meshes (fan-triangulated), with normals and UVs split per corner;
//! * one primitive per material, base-colour texture (embedded or a file next to the FBX);
//! * skinning: up to 4 weights per vertex (the 4 largest, renormalised) and the bone hierarchy;
//! * units (-> metres) and the axis system (-> Y up, +Z forward, as glTF).
//!
//! Everything is baked from the FBX *bind pose* (each cluster's `TransformLink`), so none of FBX's
//! transform machinery (pre-rotation, pivots, rotation orders) has to be evaluated for a skinned
//! mesh: the mesh is stored in world space at bind, the inverse bind matrix of a joint is the
//! inverse of its bind world matrix, and a joint's local matrix is `inverse(parent) * world`.
//!
//! Not converted: animation, blend shapes, cameras / lights, ASCII FBX, more than one texture
//! slot per material (only the diffuse colour map), and a *static* mesh whose node uses pivots
//! or offsets (a plain TRS chain is evaluated for those).
use alloc::collections::BTreeMap;
use alloc::format;
use alloc::string::String;
use alloc::vec;
use alloc::vec::Vec;

use miniz_oxide::inflate::decompress_to_vec_zlib;

#[derive(Debug, PartialEq)]
pub enum FbxError {
    /// Not a binary FBX (ASCII FBX is not supported).
    NotBinaryFbx,
    /// The file ends inside a record, or a record is inconsistent.
    Corrupt(&'static str),
    /// A compressed array can't be inflated.
    Inflate,
    /// No mesh in the file.
    NoMesh,
}

impl core::fmt::Display for FbxError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            FbxError::NotBinaryFbx => f.write_str("not a binary FBX file (ASCII FBX isn't supported; re-export as binary)"),
            FbxError::Corrupt(w) => write!(f, "corrupt FBX ({w})"),
            FbxError::Inflate => f.write_str("corrupt FBX (a compressed array can't be inflated)"),
            FbxError::NoMesh => f.write_str("the FBX has no mesh"),
        }
    }
}

/// Whether `bytes` start like a binary FBX file.
pub fn is_fbx(bytes: &[u8]) -> bool {
    bytes.starts_with(b"Kaydara FBX Binary")
}

// -------------------------------------------------------------------------------------------------
// Binary FBX records
// -------------------------------------------------------------------------------------------------

#[derive(Debug)]
enum Prop {
    Int(i64),
    Float(f64),
    Str(String),
    Raw(Vec<u8>),
    ArrF(Vec<f64>),
    ArrI(Vec<i64>),
}

#[derive(Debug)]
struct Node {
    name: String,
    props: Vec<Prop>,
    kids: Vec<Node>,
}

impl Node {
    fn child(&self, name: &str) -> Option<&Node> {
        self.kids.iter().find(|k| k.name == name)
    }
    fn children<'a>(&'a self, name: &'a str) -> impl Iterator<Item = &'a Node> + 'a {
        self.kids.iter().filter(move |k| k.name == name)
    }
    fn int(&self, i: usize) -> Option<i64> {
        match self.props.get(i)? {
            Prop::Int(v) => Some(*v),
            Prop::Float(f) => Some(*f as i64),
            _ => None,
        }
    }
    fn float(&self, i: usize) -> Option<f64> {
        match self.props.get(i)? {
            Prop::Float(v) => Some(*v),
            Prop::Int(v) => Some(*v as f64),
            _ => None,
        }
    }
    fn string(&self, i: usize) -> Option<&str> {
        match self.props.get(i)? {
            Prop::Str(s) => Some(s),
            _ => None,
        }
    }
    fn floats(&self) -> &[f64] {
        match self.props.first() {
            Some(Prop::ArrF(a)) => a,
            _ => &[],
        }
    }
    fn ints(&self) -> &[i64] {
        match self.props.first() {
            Some(Prop::ArrI(a)) => a,
            _ => &[],
        }
    }
    /// The value of a `Properties70` entry `P: "name", type, label, flags, value...`.
    fn p70(&self, key: &str) -> Option<&Node> {
        self.child("Properties70")?.children("P").find(|p| p.string(0) == Some(key))
    }
}

struct Reader<'a> {
    d: &'a [u8],
    pos: usize,
}

impl<'a> Reader<'a> {
    fn take(&mut self, n: usize) -> Result<&'a [u8], FbxError> {
        let end = self.pos.checked_add(n).ok_or(FbxError::Corrupt("length overflow"))?;
        let s = self.d.get(self.pos..end).ok_or(FbxError::Corrupt("truncated"))?;
        self.pos = end;
        Ok(s)
    }
    fn u8(&mut self) -> Result<u8, FbxError> {
        Ok(self.take(1)?[0])
    }
    fn u32(&mut self) -> Result<u32, FbxError> {
        let b = self.take(4)?;
        Ok(u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    }
    fn u64(&mut self) -> Result<u64, FbxError> {
        let b = self.take(8)?;
        Ok(u64::from_le_bytes([b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7]]))
    }
}

fn read_prop(r: &mut Reader<'_>) -> Result<Prop, FbxError> {
    let t = r.u8()?;
    Ok(match t {
        b'Y' => {
            let b = r.take(2)?;
            Prop::Int(i16::from_le_bytes([b[0], b[1]]) as i64)
        }
        b'C' => Prop::Int(r.u8()? as i64),
        b'I' => Prop::Int(r.u32()? as i32 as i64),
        b'L' => Prop::Int(r.u64()? as i64),
        b'F' => Prop::Float(f32::from_bits(r.u32()?) as f64),
        b'D' => Prop::Float(f64::from_bits(r.u64()?)),
        b'S' => {
            let n = r.u32()? as usize;
            Prop::Str(String::from_utf8_lossy(r.take(n)?).into_owned())
        }
        b'R' => {
            let n = r.u32()? as usize;
            Prop::Raw(r.take(n)?.to_vec())
        }
        b'f' | b'd' | b'i' | b'l' | b'b' => {
            let count = r.u32()? as usize;
            let enc = r.u32()?;
            let clen = r.u32()? as usize;
            let raw = r.take(clen)?;
            let data: Vec<u8>;
            let bytes: &[u8] = if enc == 1 {
                data = decompress_to_vec_zlib(raw).map_err(|_| FbxError::Inflate)?;
                &data
            } else {
                raw
            };
            let size = match t {
                b'f' | b'i' => 4,
                b'd' | b'l' => 8,
                _ => 1,
            };
            if bytes.len() < count.checked_mul(size).ok_or(FbxError::Corrupt("array size"))? {
                return Err(FbxError::Corrupt("array shorter than its count"));
            }
            match t {
                b'f' => Prop::ArrF(
                    (0..count)
                        .map(|i| f32::from_bits(u32::from_le_bytes([bytes[i * 4], bytes[i * 4 + 1], bytes[i * 4 + 2], bytes[i * 4 + 3]])) as f64)
                        .collect(),
                ),
                b'd' => Prop::ArrF(
                    (0..count)
                        .map(|i| {
                            let mut b = [0u8; 8];
                            b.copy_from_slice(&bytes[i * 8..i * 8 + 8]);
                            f64::from_bits(u64::from_le_bytes(b))
                        })
                        .collect(),
                ),
                b'i' => Prop::ArrI(
                    (0..count)
                        .map(|i| i32::from_le_bytes([bytes[i * 4], bytes[i * 4 + 1], bytes[i * 4 + 2], bytes[i * 4 + 3]]) as i64)
                        .collect(),
                ),
                b'l' => Prop::ArrI(
                    (0..count)
                        .map(|i| {
                            let mut b = [0u8; 8];
                            b.copy_from_slice(&bytes[i * 8..i * 8 + 8]);
                            i64::from_le_bytes(b)
                        })
                        .collect(),
                ),
                _ => Prop::ArrI((0..count).map(|i| bytes[i] as i64).collect()),
            }
        }
        _ => return Err(FbxError::Corrupt("unknown property type")),
    })
}

/// One record, or `None` for the all-zero terminator.
fn read_node(r: &mut Reader<'_>, wide: bool, depth: u32) -> Result<Option<Node>, FbxError> {
    if depth > 64 {
        return Err(FbxError::Corrupt("records nested too deeply"));
    }
    let (end, nprops, _plen, nlen) = if wide {
        (r.u64()? as usize, r.u64()? as usize, r.u64()?, r.u8()? as usize)
    } else {
        (r.u32()? as usize, r.u32()? as usize, r.u32()? as u64, r.u8()? as usize)
    };
    if end == 0 {
        return Ok(None);
    }
    let name = String::from_utf8_lossy(r.take(nlen)?).into_owned();
    let mut props = Vec::with_capacity(nprops.min(64));
    for _ in 0..nprops {
        props.push(read_prop(r)?);
    }
    let mut kids = Vec::new();
    while r.pos < end {
        match read_node(r, wide, depth + 1)? {
            Some(k) => kids.push(k),
            None => break,
        }
    }
    if r.pos > end {
        return Err(FbxError::Corrupt("record overruns its end offset"));
    }
    r.pos = end;
    Ok(Some(Node { name, props, kids }))
}

fn parse(bytes: &[u8]) -> Result<Vec<Node>, FbxError> {
    if !is_fbx(bytes) || bytes.len() < 27 {
        return Err(FbxError::NotBinaryFbx);
    }
    let version = u32::from_le_bytes([bytes[23], bytes[24], bytes[25], bytes[26]]);
    let mut r = Reader { d: bytes, pos: 27 };
    let mut top = Vec::new();
    while r.pos + 13 < bytes.len() {
        match read_node(&mut r, version >= 7500, 0)? {
            Some(n) => top.push(n),
            None => break,
        }
    }
    Ok(top)
}

// -------------------------------------------------------------------------------------------------
// Small matrix maths (column-major 4x4, column vectors; FBX stores its matrices this way)
// -------------------------------------------------------------------------------------------------

type M4 = [f64; 16];

const IDENT: M4 = [1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0];

fn mul(a: &M4, b: &M4) -> M4 {
    let mut o = [0.0; 16];
    for c in 0..4 {
        for r in 0..4 {
            let mut s = 0.0;
            for k in 0..4 {
                s += a[k * 4 + r] * b[c * 4 + k];
            }
            o[c * 4 + r] = s;
        }
    }
    o
}

fn transform_point(m: &M4, p: [f64; 3]) -> [f64; 3] {
    [
        m[0] * p[0] + m[4] * p[1] + m[8] * p[2] + m[12],
        m[1] * p[0] + m[5] * p[1] + m[9] * p[2] + m[13],
        m[2] * p[0] + m[6] * p[1] + m[10] * p[2] + m[14],
    ]
}

fn sqrt64(x: f64) -> f64 {
    if x <= 0.0 || !x.is_finite() {
        return 0.0;
    }
    let mut g = viper::glb::sqrt_f32(x as f32) as f64;
    if g <= 0.0 {
        g = x;
    }
    for _ in 0..4 {
        g = 0.5 * (g + x / g);
    }
    g
}

fn normalize3(v: [f64; 3]) -> [f64; 3] {
    let l = sqrt64(v[0] * v[0] + v[1] * v[1] + v[2] * v[2]);
    if l < 1e-20 {
        [0.0, 1.0, 0.0]
    } else {
        [v[0] / l, v[1] / l, v[2] / l]
    }
}

/// Direction transform by the matrix's 3x3 (normals; exact for rotations and uniform scales).
fn transform_dir(m: &M4, v: [f64; 3]) -> [f64; 3] {
    normalize3([
        m[0] * v[0] + m[4] * v[1] + m[8] * v[2],
        m[1] * v[0] + m[5] * v[1] + m[9] * v[2],
        m[2] * v[0] + m[6] * v[1] + m[10] * v[2],
    ])
}

fn det3(m: &M4) -> f64 {
    m[0] * (m[5] * m[10] - m[9] * m[6]) - m[4] * (m[1] * m[10] - m[9] * m[2]) + m[8] * (m[1] * m[6] - m[5] * m[2])
}

/// General 4x4 inverse (Gauss-Jordan); identity if singular.
fn invert(m: &M4) -> M4 {
    let mut a = [[0.0f64; 8]; 4];
    for r in 0..4 {
        for c in 0..4 {
            a[r][c] = m[c * 4 + r];
        }
        a[r][4 + r] = 1.0;
    }
    for col in 0..4 {
        let mut piv = col;
        for r in col + 1..4 {
            if a[r][col].abs() > a[piv][col].abs() {
                piv = r;
            }
        }
        if a[piv][col].abs() < 1e-18 {
            return IDENT;
        }
        a.swap(col, piv);
        let d = a[col][col];
        for c in 0..8 {
            a[col][c] /= d;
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
    let mut o = [0.0; 16];
    for r in 0..4 {
        for c in 0..4 {
            o[c * 4 + r] = a[r][4 + c];
        }
    }
    o
}

fn mat_from(arr: &[f64]) -> Option<M4> {
    if arr.len() == 16 && arr.iter().all(|v| v.is_finite()) {
        let mut m = [0.0; 16];
        m.copy_from_slice(arr);
        Some(m)
    } else {
        None
    }
}

fn sin_cos(deg: f64) -> (f64, f64) {
    let r = (deg as f32) * (core::f32::consts::PI / 180.0);
    (crate::fallback_raster::sin_f32(r) as f64, crate::fallback_raster::cos_f32(r) as f64)
}

/// Rotation matrix for FBX's default order: X, then Y, then Z (`Rz * Ry * Rx`), degrees.
fn euler_xyz(r: [f64; 3]) -> M4 {
    let (sx, cx) = sin_cos(r[0]);
    let (sy, cy) = sin_cos(r[1]);
    let (sz, cz) = sin_cos(r[2]);
    let rx: M4 = [1.0, 0.0, 0.0, 0.0, 0.0, cx, sx, 0.0, 0.0, -sx, cx, 0.0, 0.0, 0.0, 0.0, 1.0];
    let ry: M4 = [cy, 0.0, -sy, 0.0, 0.0, 1.0, 0.0, 0.0, sy, 0.0, cy, 0.0, 0.0, 0.0, 0.0, 1.0];
    let rz: M4 = [cz, sz, 0.0, 0.0, -sz, cz, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0];
    mul(&rz, &mul(&ry, &rx))
}

// -------------------------------------------------------------------------------------------------
// Scene
// -------------------------------------------------------------------------------------------------

struct Conn {
    child: i64,
    parent: i64,
    prop: Option<String>,
}

struct Scene<'a> {
    objects: BTreeMap<i64, &'a Node>,
    conns: Vec<Conn>,
}

impl<'a> Scene<'a> {
    fn children(&self, parent: i64) -> impl Iterator<Item = &Conn> + '_ {
        self.conns.iter().filter(move |c| c.parent == parent)
    }
    fn parents(&self, child: i64) -> impl Iterator<Item = &Conn> + '_ {
        self.conns.iter().filter(move |c| c.child == child)
    }
    fn parent_model(&self, id: i64) -> Option<i64> {
        self.parents(id)
            .find(|c| self.objects.get(&c.parent).is_some_and(|n| n.name == "Model"))
            .map(|c| c.parent)
    }
    /// A node's local matrix from its translation / pre-rotation / rotation / scale properties.
    fn local_matrix(&self, id: i64) -> M4 {
        let Some(n) = self.objects.get(&id) else { return IDENT };
        let vec3 = |key: &str, def: [f64; 3]| -> [f64; 3] {
            match n.p70(key) {
                Some(p) => [p.float(4).unwrap_or(def[0]), p.float(5).unwrap_or(def[1]), p.float(6).unwrap_or(def[2])],
                None => def,
            }
        };
        let t = vec3("Lcl Translation", [0.0; 3]);
        let r = vec3("Lcl Rotation", [0.0; 3]);
        let pre = vec3("PreRotation", [0.0; 3]);
        let s = vec3("Lcl Scaling", [1.0; 3]);
        let mut sm = IDENT;
        sm[0] = s[0];
        sm[5] = s[1];
        sm[10] = s[2];
        let mut tm = IDENT;
        tm[12] = t[0];
        tm[13] = t[1];
        tm[14] = t[2];
        mul(&tm, &mul(&euler_xyz(pre), &mul(&euler_xyz(r), &sm)))
    }
    /// A node's global matrix by walking its parents' local matrices (static meshes and bones
    /// without a bind matrix only).
    fn global_matrix(&self, id: i64) -> M4 {
        let mut m = self.local_matrix(id);
        let mut cur = id;
        for _ in 0..256 {
            match self.parent_model(cur) {
                Some(p) => {
                    m = mul(&self.local_matrix(p), &m);
                    cur = p;
                }
                None => break,
            }
        }
        m
    }
}

/// Maps the FBX axis system and unit to a matrix into glTF space (metres, Y up, +Z forward).
fn scene_fix(top: &[Node], extra: f64) -> M4 {
    let gs = top.iter().find(|n| n.name == "GlobalSettings");
    let get = |key: &str, def: i64| -> i64 {
        gs.and_then(|g| g.p70(key)).and_then(|p| p.int(4)).unwrap_or(def)
    };
    let getf = |key: &str, def: f64| -> f64 { gs.and_then(|g| g.p70(key)).and_then(|p| p.float(4)).unwrap_or(def) };
    let axis = |idx: i64, sign: i64| -> [f64; 3] {
        let mut v = [0.0; 3];
        v[(idx.clamp(0, 2)) as usize] = if sign < 0 { -1.0 } else { 1.0 };
        v
    };
    let up = axis(get("UpAxis", 1), get("UpAxisSign", 1));
    let front = axis(get("FrontAxis", 2), get("FrontAxisSign", 1));
    let coord = axis(get("CoordAxis", 0), get("CoordAxisSign", 1));
    let unit = getf("UnitScaleFactor", 1.0);
    let k = (if unit > 0.0 { unit / 100.0 } else { 0.01 }) * extra;
    // Rows of the rotation are the source axes that land on glTF X (coord), Y (up), Z (front).
    let mut m = IDENT;
    for c in 0..3 {
        m[c * 4] = coord[c] * k;
        m[c * 4 + 1] = up[c] * k;
        m[c * 4 + 2] = front[c] * k;
    }
    m
}

// -------------------------------------------------------------------------------------------------
// GLB output
// -------------------------------------------------------------------------------------------------

#[derive(Default)]
struct Glb {
    bin: Vec<u8>,
    views: Vec<String>,
    accessors: Vec<String>,
}

impl Glb {
    fn pad(&mut self) {
        while self.bin.len() % 4 != 0 {
            self.bin.push(0);
        }
    }
    fn view(&mut self, data: &[u8], target: Option<u32>) -> usize {
        self.pad();
        let off = self.bin.len();
        self.bin.extend_from_slice(data);
        let t = target.map(|t| format!(",\"target\":{t}")).unwrap_or_default();
        self.views.push(format!("{{\"buffer\":0,\"byteOffset\":{off},\"byteLength\":{}{t}}}", data.len()));
        self.views.len() - 1
    }
    fn accessor(&mut self, view: usize, ctype: u32, count: usize, kind: &str, minmax: Option<([f32; 3], [f32; 3])>) -> usize {
        let mm = match minmax {
            Some((lo, hi)) => format!(
                ",\"min\":[{},{},{}],\"max\":[{},{},{}]",
                num(lo[0]),
                num(lo[1]),
                num(lo[2]),
                num(hi[0]),
                num(hi[1]),
                num(hi[2])
            ),
            None => String::new(),
        };
        self.accessors
            .push(format!("{{\"bufferView\":{view},\"componentType\":{ctype},\"count\":{count},\"type\":\"{kind}\"{mm}}}"));
        self.accessors.len() - 1
    }
}

fn num(v: f32) -> String {
    if v.is_finite() {
        format!("{v}")
    } else {
        String::from("0")
    }
}

fn f32_bytes(v: &[f32]) -> Vec<u8> {
    let mut o = Vec::with_capacity(v.len() * 4);
    for x in v {
        o.extend_from_slice(&x.to_le_bytes());
    }
    o
}

fn json_str(s: &str) -> String {
    let mut o = String::from("\"");
    for ch in s.chars() {
        match ch {
            '"' => o.push_str("\\\""),
            '\\' => o.push_str("\\\\"),
            c if (c as u32) < 0x20 => o.push(' '),
            c => o.push(c),
        }
    }
    o.push('"');
    o
}

fn model_name(n: &Node) -> String {
    // "Name\0\x01Model" -> "Name"
    let raw = n.string(1).unwrap_or("");
    String::from(raw.split('\0').next().unwrap_or(raw))
}

fn file_name(path: &str) -> &str {
    path.rsplit(['\\', '/']).next().unwrap_or(path)
}

// -------------------------------------------------------------------------------------------------
// Conversion
// -------------------------------------------------------------------------------------------------

struct MeshOut {
    name: String,
    pos: Vec<f32>,
    nrm: Vec<f32>,
    uv: Vec<f32>,
    joints: Vec<u16>,
    weights: Vec<f32>,
    /// (material slot, indices)
    prims: Vec<(usize, Vec<u32>)>,
    skinned: bool,
    /// Model-connected material ids, in slot order.
    materials: Vec<i64>,
}

/// How a layer element picks its direct-array entry for a polygon corner.
fn layer_pick(layer: &Node, direct: &str, index: &str, pv: usize, cp: usize, poly: usize) -> Option<usize> {
    let mapping = layer.child("MappingInformationType").and_then(|n| n.string(0)).unwrap_or("ByPolygonVertex");
    let reference = layer.child("ReferenceInformationType").and_then(|n| n.string(0)).unwrap_or("Direct");
    let slot = match mapping {
        "ByPolygonVertex" => pv,
        "ByVertice" | "ByVertex" | "ByControlPoint" => cp,
        "ByPolygon" => poly,
        "AllSame" => 0,
        _ => return None,
    };
    let _ = direct;
    if reference == "IndexToDirect" || reference == "Index" {
        let idx = layer.child(index)?.ints();
        let v = *idx.get(slot)?;
        if v < 0 {
            None
        } else {
            Some(v as usize)
        }
    } else {
        Some(slot)
    }
}

/// Converts a binary FBX file to GLB bytes. `load_file(name)` reads a texture that is not
/// embedded, by file name (next to the FBX).
pub fn fbx_to_glb(bytes: &[u8], load_file: &dyn Fn(&str) -> Option<Vec<u8>>) -> Result<Vec<u8>, FbxError> {
    let top = parse(bytes)?;
    // Blender writes a 100x scale on every node when its scene unit is centimetres, which makes
    // the file describe a 150 m creature. Nobody wants that, so an absurd size is rescaled by
    // powers of 100 (the size is only the largest dimension of everything).
    let mut extra = 1.0;
    let mut out = convert(&top, extra, load_file)?;
    for _ in 0..3 {
        if out.1 > 30.0 {
            extra *= 0.01;
        } else if out.1 < 0.02 {
            extra *= 100.0;
        } else {
            break;
        }
        out = convert(&top, extra, load_file)?;
    }
    Ok(out.0)
}

/// Converts with an extra uniform scale; also returns the largest dimension of the result (m).
fn convert(top: &[Node], extra: f64, load_file: &dyn Fn(&str) -> Option<Vec<u8>>) -> Result<(Vec<u8>, f64), FbxError> {
    let fix = scene_fix(top, extra);
    let mirrored = det3(&fix) < 0.0;

    let objects_node = top.iter().find(|n| n.name == "Objects").ok_or(FbxError::Corrupt("no Objects"))?;
    let mut scene = Scene { objects: BTreeMap::new(), conns: Vec::new() };
    for o in &objects_node.kids {
        if let Some(id) = o.int(0) {
            scene.objects.insert(id, o);
        }
    }
    if let Some(c) = top.iter().find(|n| n.name == "Connections") {
        for k in c.children("C") {
            let kind = k.string(0).unwrap_or("");
            if kind != "OO" && kind != "OP" {
                continue;
            }
            if let (Some(child), Some(parent)) = (k.int(1), k.int(2)) {
                scene.conns.push(Conn {
                    child,
                    parent,
                    prop: if kind == "OP" { k.string(3).map(String::from) } else { None },
                });
            }
        }
    }

    // Bind poses (a bone without any skin cluster still has its matrix here).
    let mut bind_pose: BTreeMap<i64, M4> = BTreeMap::new();
    for o in scene.objects.values().filter(|n| n.name == "Pose") {
        for pn in o.children("PoseNode") {
            if let (Some(node), Some(m)) = (pn.child("Node").and_then(|n| n.int(0)), pn.child("Matrix").and_then(|m| mat_from(m.floats()))) {
                bind_pose.entry(node).or_insert(m);
            }
        }
    }

    // ---- joints: every bone used by a skin cluster ----
    let mut joint_ids: Vec<i64> = Vec::new();
    let mut bind_world: BTreeMap<i64, M4> = BTreeMap::new(); // FBX world matrix at bind
    let mut geo_clusters: BTreeMap<i64, Vec<(i64, &Node)>> = BTreeMap::new(); // geometry -> (bone, cluster)
    for (&gid, g) in scene.objects.iter().filter(|(_, n)| n.name == "Geometry") {
        let _ = g;
        for sk in scene.children(gid).filter_map(|c| scene.objects.get(&c.child).map(|n| (c.child, *n))) {
            if !(sk.1.name == "Deformer" && sk.1.string(2) == Some("Skin")) {
                continue;
            }
            for cl in scene.children(sk.0).filter_map(|c| scene.objects.get(&c.child).map(|n| (c.child, *n))) {
                if !(cl.1.name == "Deformer" && cl.1.string(2) == Some("Cluster")) {
                    continue;
                }
                let Some(bone) = scene
                    .children(cl.0)
                    .find(|c| scene.objects.get(&c.child).is_some_and(|n| n.name == "Model"))
                    .map(|c| c.child)
                else {
                    continue;
                };
                if !joint_ids.contains(&bone) {
                    joint_ids.push(bone);
                }
                if let Some(tl) = cl.1.child("TransformLink").and_then(|n| mat_from(n.floats())) {
                    bind_world.entry(bone).or_insert(tl);
                }
                geo_clusters.entry(gid).or_default().push((bone, cl.1));
            }
        }
    }
    // Keep the joints' own hierarchy: a bone's parent is its nearest ancestor that is a joint.
    // Ancestors with no cluster (an "Armature" node, a weightless root) are joints too when a
    // joint hangs below them: they keep the chain intact and carry a world matrix of their own.
    let mut extra: Vec<i64> = Vec::new();
    for &j in &joint_ids {
        let mut cur = j;
        for _ in 0..256 {
            let Some(p) = scene.parent_model(cur) else { break };
            let is_bone = scene.objects.get(&p).is_some_and(|n| matches!(n.string(2), Some("LimbNode") | Some("Root")));
            if is_bone && !joint_ids.contains(&p) && !extra.contains(&p) {
                extra.push(p);
            }
            cur = p;
        }
    }
    joint_ids.extend(extra);
    for &j in &joint_ids {
        if !bind_world.contains_key(&j) {
            let m = bind_pose.get(&j).copied().unwrap_or_else(|| scene.global_matrix(j));
            bind_world.insert(j, m);
        }
    }
    let joint_index: BTreeMap<i64, usize> = joint_ids.iter().enumerate().map(|(i, &j)| (j, i)).collect();
    // A joint's world matrix in glTF space, as a plain rotation + position: the scale an FBX
    // bone matrix carries (Blender's 100x) is dropped, so every joint frame is rigid, the inverse
    // bind matrices are rigid too, and the vertices (baked in metres) stay consistent with them.
    let world_of = |j: i64| -> M4 {
        let mut m = mul(&fix, bind_world.get(&j).unwrap_or(&IDENT));
        for c in 0..3 {
            let l = sqrt64(m[c * 4] * m[c * 4] + m[c * 4 + 1] * m[c * 4 + 1] + m[c * 4 + 2] * m[c * 4 + 2]);
            if l > 1e-12 {
                for r in 0..3 {
                    m[c * 4 + r] /= l;
                }
            }
        }
        m
    };

    // ---- meshes ----
    let mut meshes: Vec<MeshOut> = Vec::new();
    for (&mid, model) in scene.objects.iter().filter(|(_, n)| n.name == "Model") {
        let Some(gid) = scene
            .children(mid)
            .find(|c| scene.objects.get(&c.child).is_some_and(|n| n.name == "Geometry"))
            .map(|c| c.child)
        else {
            continue;
        };
        let geo = scene.objects[&gid];
        let Some(verts) = geo.child("Vertices").map(|n| n.floats()) else { continue };
        let Some(pvi) = geo.child("PolygonVertexIndex").map(|n| n.ints()) else { continue };
        let ncp = verts.len() / 3;
        let clusters = geo_clusters.get(&gid);

        // Mesh space -> glTF world, baked into the vertices. Exporters disagree on what a
        // cluster's `Transform` is (the mesh's world matrix, or - Blender - the mesh relative to
        // the bone), so three candidates are tried and the one that puts the mesh around the
        // skeleton wins: the node chain, `TransformLink * Transform`, and `Transform` alone.
        let chain = scene.global_matrix(mid);
        let model_world = match clusters.and_then(|c| c.first()) {
            Some((bone0, cl0)) => {
                let transform = cl0.child("Transform").and_then(|t| mat_from(t.floats()));
                let link = bind_world.get(bone0).copied().unwrap_or(IDENT);
                let mut cands: Vec<M4> = vec![chain];
                if let Some(t) = transform {
                    cands.push(mul(&link, &t));
                    cands.push(t);
                }
                // geometry bounding box corners
                let mut lo = [f64::MAX; 3];
                let mut hi = [f64::MIN; 3];
                for v in verts.chunks_exact(3) {
                    for a in 0..3 {
                        lo[a] = lo[a].min(v[a]);
                        hi[a] = hi[a].max(v[a]);
                    }
                }
                // skeleton bounding box (glTF space)
                let mut jlo = [f64::MAX; 3];
                let mut jhi = [f64::MIN; 3];
                for &j in &joint_ids {
                    let w = world_of(j);
                    for a in 0..3 {
                        jlo[a] = jlo[a].min(w[12 + a]);
                        jhi[a] = jhi[a].max(w[12 + a]);
                    }
                }
                let jc = [(jlo[0] + jhi[0]) * 0.5, (jlo[1] + jhi[1]) * 0.5, (jlo[2] + jhi[2]) * 0.5];
                let jext = (jhi[0] - jlo[0]).max(jhi[1] - jlo[1]).max(jhi[2] - jlo[2]).max(1e-9);
                let mut best = (f64::MAX, chain);
                for c in cands {
                    let w = mul(&fix, &c);
                    let mut clo = [f64::MAX; 3];
                    let mut chi = [f64::MIN; 3];
                    for corner in 0..8 {
                        let p = [
                            if corner & 1 == 0 { lo[0] } else { hi[0] },
                            if corner & 2 == 0 { lo[1] } else { hi[1] },
                            if corner & 4 == 0 { lo[2] } else { hi[2] },
                        ];
                        let q = transform_point(&w, p);
                        for a in 0..3 {
                            clo[a] = clo[a].min(q[a]);
                            chi[a] = chi[a].max(q[a]);
                        }
                    }
                    let mc = [(clo[0] + chi[0]) * 0.5, (clo[1] + chi[1]) * 0.5, (clo[2] + chi[2]) * 0.5];
                    let dx = mc[0] - jc[0];
                    let dy = mc[1] - jc[1];
                    let dz = mc[2] - jc[2];
                    let mext = (chi[0] - clo[0]).max(chi[1] - clo[1]).max(chi[2] - clo[2]).max(1e-9);
                    // centre offset, plus how far the sizes differ (a factor of 100 is a big number)
                    let ratio = if mext > jext { mext / jext } else { jext / mext };
                    let score = sqrt64(dx * dx + dy * dy + dz * dz) / jext + ratio;
                    if score < best.0 {
                        best = (score, c);
                    }
                }
                mul(&fix, &best.1)
            }
            None => mul(&fix, &chain),
        };

        // Per control point: up to 4 strongest influences.
        let mut infl: Vec<Vec<(u16, f32)>> = vec![Vec::new(); ncp];
        if let Some(cls) = clusters {
            for (bone, cl) in cls {
                let (Some(ix), Some(w)) = (cl.child("Indexes"), cl.child("Weights")) else { continue };
                let ji = joint_index[bone] as u16;
                for (&i, &wt) in ix.ints().iter().zip(w.floats()) {
                    if let Some(slot) = infl.get_mut(i as usize) {
                        if wt > 0.0 {
                            slot.push((ji, wt as f32));
                        }
                    }
                }
            }
        }
        let skinned = clusters.is_some();

        let normals = geo.child("LayerElementNormal");
        let uvs = geo.child("LayerElementUV");
        let mats = geo.child("LayerElementMaterial");
        let mat_by_poly = mats
            .and_then(|m| m.child("MappingInformationType"))
            .and_then(|n| n.string(0))
            .is_some_and(|s| s == "ByPolygon");
        let mat_ids: &[i64] = mats.and_then(|m| m.child("Materials")).map(|n| n.ints()).unwrap_or(&[]);

        let mut out = MeshOut {
            name: model_name(model),
            pos: Vec::new(),
            nrm: Vec::new(),
            uv: Vec::new(),
            joints: Vec::new(),
            weights: Vec::new(),
            prims: Vec::new(),
            skinned,
            materials: scene
                .children(mid)
                .filter(|c| scene.objects.get(&c.child).is_some_and(|n| n.name == "Material"))
                .map(|c| c.child)
                .collect(),
        };
        let mut dedup: BTreeMap<(usize, [u32; 3], [u32; 2]), u32> = BTreeMap::new();
        let mut by_mat: BTreeMap<usize, Vec<u32>> = BTreeMap::new();

        let n_normals = normals.and_then(|n| n.child("Normals")).map(|n| n.floats().len() / 3).unwrap_or(0);
        let n_uvs = uvs.and_then(|n| n.child("UV")).map(|n| n.floats().len() / 2).unwrap_or(0);

        let mut poly_start = 0usize;
        let mut poly = 0usize;
        for pv in 0..pvi.len() {
            if pvi[pv] >= 0 && pv + 1 != pvi.len() {
                continue;
            }
            // polygon = pvi[poly_start..=pv]
            let corners = pv + 1 - poly_start;
            if corners >= 3 {
                let mut corner_vertex: Vec<u32> = Vec::with_capacity(corners);
                for k in poly_start..=pv {
                    let raw = pvi[k];
                    let cp = if raw < 0 { (-raw - 1) as usize } else { raw as usize };
                    if cp >= ncp {
                        return Err(FbxError::Corrupt("vertex index out of range"));
                    }
                    let ni = normals
                        .and_then(|l| layer_pick(l, "Normals", "NormalsIndex", k, cp, poly))
                        .filter(|&i| i < n_normals)
                        .unwrap_or(usize::MAX);
                    let ui = uvs
                        .and_then(|l| layer_pick(l, "UV", "UVIndex", k, cp, poly))
                        .filter(|&i| i < n_uvs)
                        .unwrap_or(usize::MAX);
                    let p = transform_point(&model_world, [verts[cp * 3], verts[cp * 3 + 1], verts[cp * 3 + 2]]);
                    let n = if ni != usize::MAX {
                        let nm = normals.and_then(|l| l.child("Normals")).map(|n| n.floats()).unwrap_or(&[]);
                        transform_dir(&model_world, [nm[ni * 3], nm[ni * 3 + 1], nm[ni * 3 + 2]])
                    } else {
                        [0.0, 1.0, 0.0]
                    };
                    let uv = if ui != usize::MAX {
                        let um = uvs.and_then(|l| l.child("UV")).map(|n| n.floats()).unwrap_or(&[]);
                        // FBX's V axis points up, glTF's down.
                        [um[ui * 2] as f32, (1.0 - um[ui * 2 + 1]) as f32]
                    } else {
                        [0.0, 0.0]
                    };
                    let n32 = [n[0] as f32, n[1] as f32, n[2] as f32];
                    // Corners with the same point, normal and UV share one vertex (Blender writes a
                    // normal per corner, so comparing indices would never merge anything).
                    let key = (cp, [n32[0].to_bits(), n32[1].to_bits(), n32[2].to_bits()], [uv[0].to_bits(), uv[1].to_bits()]);
                    let id = match dedup.get(&key) {
                        Some(&v) => v,
                        None => {
                            let v = (out.pos.len() / 3) as u32;
                            out.pos.extend_from_slice(&[p[0] as f32, p[1] as f32, p[2] as f32]);
                            out.nrm.extend_from_slice(&n32);
                            out.uv.extend_from_slice(&uv);
                            // joints / weights
                            let mut w = infl[cp].clone();
                            w.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(core::cmp::Ordering::Equal));
                            w.truncate(4);
                            let sum: f32 = w.iter().map(|x| x.1).sum();
                            let mut j = [0u16; 4];
                            let mut wt = [0f32; 4];
                            if sum > 0.0 {
                                for (s, (ji, x)) in w.iter().enumerate() {
                                    j[s] = *ji;
                                    wt[s] = x / sum;
                                }
                            } else if skinned {
                                wt[0] = 1.0; // no weight at all: ride the first joint
                            }
                            out.joints.extend_from_slice(&j);
                            out.weights.extend_from_slice(&wt);
                            dedup.insert(key, v);
                            v
                        }
                    };
                    corner_vertex.push(id);
                }
                let slot = if mat_by_poly {
                    mat_ids.get(poly).copied().unwrap_or(0).max(0) as usize
                } else {
                    mat_ids.first().copied().unwrap_or(0).max(0) as usize
                };
                let list = by_mat.entry(slot).or_default();
                for t in 1..corners - 1 {
                    if mirrored {
                        list.extend_from_slice(&[corner_vertex[0], corner_vertex[t + 1], corner_vertex[t]]);
                    } else {
                        list.extend_from_slice(&[corner_vertex[0], corner_vertex[t], corner_vertex[t + 1]]);
                    }
                }
            }
            poly += 1;
            poly_start = pv + 1;
        }
        if out.pos.is_empty() {
            continue;
        }
        out.prims = by_mat.into_iter().collect();
        meshes.push(out);
    }
    if meshes.is_empty() {
        return Err(FbxError::NoMesh);
    }

    // ---- materials / textures ----
    let mut material_slots: BTreeMap<i64, usize> = BTreeMap::new();
    let mut materials_json: Vec<String> = Vec::new();
    let mut textures_json: Vec<String> = Vec::new();
    let mut images_json: Vec<String> = Vec::new();
    let mut image_by_name: BTreeMap<String, usize> = BTreeMap::new();
    let mut glb = Glb::default();

    let mut material_for = |mid: i64, glb: &mut Glb| -> usize {
        if let Some(&i) = material_slots.get(&mid) {
            return i;
        }
        let name = scene.objects.get(&mid).map(|n| model_name(n)).unwrap_or_default();
        let mut tex_index: Option<usize> = None;
        // Material <- Texture (DiffuseColor) <- Video
        let tex = scene
            .children(mid)
            .find(|c| {
                c.prop.as_deref().is_some_and(|p| p == "DiffuseColor" || p == "Maya|baseColor" || p == "base_color")
                    && scene.objects.get(&c.child).is_some_and(|n| n.name == "Texture")
            })
            .map(|c| c.child);
        if let Some(tid) = tex {
            let tnode = scene.objects[&tid];
            let video = scene
                .children(tid)
                .find(|c| scene.objects.get(&c.child).is_some_and(|n| n.name == "Video"))
                .map(|c| c.child);
            let fname = tnode
                .child("RelativeFilename")
                .and_then(|n| n.string(0))
                .filter(|s| !s.is_empty())
                .or_else(|| tnode.child("FileName").and_then(|n| n.string(0)))
                .map(|s| String::from(file_name(s)))
                .unwrap_or_default();
            let mut data: Option<Vec<u8>> = None;
            if let Some(v) = video.and_then(|v| scene.objects.get(&v)) {
                if let Some(Prop::Raw(raw)) = v.child("Content").and_then(|c| c.props.first()) {
                    if !raw.is_empty() {
                        data = Some(raw.clone());
                    }
                }
            }
            if data.is_none() && !fname.is_empty() {
                data = load_file(&fname);
            }
            if let Some(d) = data {
                let key = if fname.is_empty() { format!("tex{tid}") } else { fname.clone() };
                let img = match image_by_name.get(&key) {
                    Some(&i) => i,
                    None => {
                        let mime = if d.starts_with(&[0xFF, 0xD8]) { "image/jpeg" } else { "image/png" };
                        let view = glb.view(&d, None);
                        images_json.push(format!("{{\"name\":{},\"mimeType\":\"{mime}\",\"bufferView\":{view}}}", json_str(&key)));
                        image_by_name.insert(key, images_json.len() - 1);
                        images_json.len() - 1
                    }
                };
                textures_json.push(format!("{{\"source\":{img}}}"));
                tex_index = Some(textures_json.len() - 1);
            }
        }
        let base = match tex_index {
            Some(t) => format!("\"baseColorTexture\":{{\"index\":{t}}},"),
            None => String::from("\"baseColorFactor\":[0.8,0.8,0.8,1],"),
        };
        materials_json.push(format!(
            "{{\"name\":{},\"pbrMetallicRoughness\":{{{base}\"metallicFactor\":0,\"roughnessFactor\":1}},\"doubleSided\":true}}",
            json_str(&name)
        ));
        let i = materials_json.len() - 1;
        material_slots.insert(mid, i);
        i
    };

    // ---- nodes: joints first ----
    let njoints = joint_ids.len();
    let mut node_json: Vec<String> = Vec::new();
    let mut root_nodes: Vec<usize> = Vec::new();
    let mut children_of: Vec<Vec<usize>> = vec![Vec::new(); njoints];
    let mut local: Vec<M4> = Vec::with_capacity(njoints);
    for (i, &j) in joint_ids.iter().enumerate() {
        // nearest ancestor that is a joint
        let mut parent: Option<usize> = None;
        let mut cur = j;
        for _ in 0..256 {
            match scene.parent_model(cur) {
                Some(p) => {
                    if let Some(&pi) = joint_index.get(&p) {
                        parent = Some(pi);
                        break;
                    }
                    cur = p;
                }
                None => break,
            }
        }
        let w = world_of(j);
        let l = match parent {
            Some(p) => {
                children_of[p].push(i);
                mul(&invert(&world_of(joint_ids[p])), &w)
            }
            None => {
                root_nodes.push(i);
                w
            }
        };
        local.push(l);
    }
    for (i, &j) in joint_ids.iter().enumerate() {
        let name = scene.objects.get(&j).map(|n| model_name(n)).unwrap_or_default();
        let m: Vec<String> = local[i].iter().map(|v| num(*v as f32)).collect();
        let kids = if children_of[i].is_empty() {
            String::new()
        } else {
            let k: Vec<String> = children_of[i].iter().map(|c| format!("{c}")).collect();
            format!(",\"children\":[{}]", k.join(","))
        };
        node_json.push(format!("{{\"name\":{},\"matrix\":[{}]{kids}}}", json_str(&name), m.join(",")));
    }

    // inverse bind matrices (shared by every skin: all skins list the same joints)
    let mut ibm_bytes: Vec<f32> = Vec::with_capacity(njoints * 16);
    for &j in &joint_ids {
        ibm_bytes.extend(invert(&world_of(j)).iter().map(|v| *v as f32));
    }
    let mut skins_json: Vec<String> = Vec::new();
    let mut meshes_json: Vec<String> = Vec::new();
    let joint_list = (0..njoints).map(|i| format!("{i}")).collect::<Vec<_>>().join(",");
    let ibm_acc = if njoints > 0 {
        let v = glb.view(&f32_bytes(&ibm_bytes), None);
        Some(glb.accessor(v, 5126, njoints, "MAT4", None))
    } else {
        None
    };

    for m in &meshes {
        let count = m.pos.len() / 3;
        let mut lo = [f32::MAX; 3];
        let mut hi = [f32::MIN; 3];
        for p in m.pos.chunks_exact(3) {
            for a in 0..3 {
                lo[a] = lo[a].min(p[a]);
                hi[a] = hi[a].max(p[a]);
            }
        }
        let v = glb.view(&f32_bytes(&m.pos), Some(34962));
        let pos_acc = glb.accessor(v, 5126, count, "VEC3", Some((lo, hi)));
        let v = glb.view(&f32_bytes(&m.nrm), Some(34962));
        let nrm_acc = glb.accessor(v, 5126, count, "VEC3", None);
        let v = glb.view(&f32_bytes(&m.uv), Some(34962));
        let uv_acc = glb.accessor(v, 5126, count, "VEC2", None);
        let mut attrs = format!("\"POSITION\":{pos_acc},\"NORMAL\":{nrm_acc},\"TEXCOORD_0\":{uv_acc}");
        if m.skinned && njoints > 0 {
            let mut jb = Vec::with_capacity(m.joints.len() * 2);
            for j in &m.joints {
                jb.extend_from_slice(&j.to_le_bytes());
            }
            let v = glb.view(&jb, Some(34962));
            let ja = glb.accessor(v, 5123, count, "VEC4", None);
            let v = glb.view(&f32_bytes(&m.weights), Some(34962));
            let wa = glb.accessor(v, 5126, count, "VEC4", None);
            attrs.push_str(&format!(",\"JOINTS_0\":{ja},\"WEIGHTS_0\":{wa}"));
        }
        let mut prims: Vec<String> = Vec::new();
        for (slot, idx) in &m.prims {
            let mut ib = Vec::with_capacity(idx.len() * 4);
            for i in idx {
                ib.extend_from_slice(&i.to_le_bytes());
            }
            let v = glb.view(&ib, Some(34963));
            let ia = glb.accessor(v, 5125, idx.len(), "SCALAR", None);
            let mat = match m.materials.get(*slot) {
                Some(&mid) => material_for(mid, &mut glb),
                None => material_for(-1 - *slot as i64, &mut glb),
            };
            prims.push(format!("{{\"attributes\":{{{attrs}}},\"indices\":{ia},\"material\":{mat}}}"));
        }
        meshes_json.push(format!("{{\"name\":{},\"primitives\":[{}]}}", json_str(&m.name), prims.join(",")));
        let skin_part = if m.skinned && njoints > 0 {
            let ibm = ibm_acc.map(|a| format!(",\"inverseBindMatrices\":{a}")).unwrap_or_default();
            skins_json.push(format!("{{\"joints\":[{joint_list}]{ibm},\"skeleton\":{}}}", root_nodes.first().copied().unwrap_or(0)));
            format!(",\"skin\":{}", skins_json.len() - 1)
        } else {
            String::new()
        };
        let mesh_node = node_json.len();
        node_json.push(format!("{{\"name\":{},\"mesh\":{}{skin_part}}}", json_str(&m.name), meshes_json.len() - 1));
        root_nodes.push(mesh_node);
    }

    let mut doc = String::from("{\"asset\":{\"version\":\"2.0\",\"generator\":\"viper-model-replacement fbx\"},\"scene\":0");
    doc.push_str(&format!(",\"scenes\":[{{\"nodes\":[{}]}}]", root_nodes.iter().map(|r| format!("{r}")).collect::<Vec<_>>().join(",")));
    doc.push_str(&format!(",\"nodes\":[{}]", node_json.join(",")));
    doc.push_str(&format!(",\"meshes\":[{}]", meshes_json.join(",")));
    if !skins_json.is_empty() {
        doc.push_str(&format!(",\"skins\":[{}]", skins_json.join(",")));
    }
    if !materials_json.is_empty() {
        doc.push_str(&format!(",\"materials\":[{}]", materials_json.join(",")));
    }
    if !textures_json.is_empty() {
        doc.push_str(&format!(",\"textures\":[{}],\"images\":[{}]", textures_json.join(","), images_json.join(",")));
    }
    doc.push_str(&format!(",\"buffers\":[{{\"byteLength\":{}}}]", {
        glb.pad();
        glb.bin.len()
    }));
    doc.push_str(&format!(",\"bufferViews\":[{}]", glb.views.join(",")));
    doc.push_str(&format!(",\"accessors\":[{}]}}", glb.accessors.join(",")));

    let mut json = doc.into_bytes();
    while json.len() % 4 != 0 {
        json.push(b' ');
    }
    let total = 12 + 8 + json.len() + 8 + glb.bin.len();
    let mut out = Vec::with_capacity(total);
    out.extend_from_slice(b"glTF");
    out.extend_from_slice(&2u32.to_le_bytes());
    out.extend_from_slice(&(total as u32).to_le_bytes());
    out.extend_from_slice(&(json.len() as u32).to_le_bytes());
    out.extend_from_slice(b"JSON");
    out.extend_from_slice(&json);
    out.extend_from_slice(&(glb.bin.len() as u32).to_le_bytes());
    out.extend_from_slice(b"BIN\0");
    out.extend_from_slice(&glb.bin);
    // largest dimension over all meshes
    let mut lo = [f32::MAX; 3];
    let mut hi = [f32::MIN; 3];
    for m in &meshes {
        for p in m.pos.chunks_exact(3) {
            for a in 0..3 {
                lo[a] = lo[a].min(p[a]);
                hi[a] = hi[a].max(p[a]);
            }
        }
    }
    let size = (0..3).map(|a| (hi[a] - lo[a]) as f64).fold(0.0, f64::max);
    Ok((out, size))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rejects_non_fbx() {
        assert!(!is_fbx(b"glTF...."));
        assert_eq!(fbx_to_glb(b"not an fbx", &|_| None), Err(FbxError::NotBinaryFbx));
    }

    #[test]
    fn matrix_inverse_roundtrip() {
        let mut m = euler_xyz([30.0, -20.0, 75.0]);
        m[12] = 3.0;
        m[13] = -2.0;
        m[14] = 0.5;
        let p = mul(&m, &invert(&m));
        for i in 0..16 {
            assert!((p[i] - IDENT[i]).abs() < 1e-3, "{i}: {}", p[i]);
        }
    }

    #[test]
    fn axis_fix_maya_y_up_is_identity_up_to_units() {
        // No GlobalSettings: Y up, +Z front, +X coord, centimetres -> metres.
        let m = scene_fix(&[], 1.0);
        assert!((m[0] - 0.01).abs() < 1e-12 && (m[5] - 0.01).abs() < 1e-12 && (m[10] - 0.01).abs() < 1e-12);
    }

    /// Host check on a real file: `FBX_TEST_FILE=x.fbx FBX_TEST_OUT=x.glb cargo test fbx -- --ignored --nocapture`.
    #[test]
    #[ignore]
    fn converts_a_real_file() {
        extern crate std;
        let path = std::env::var("FBX_TEST_FILE").expect("FBX_TEST_FILE");
        let dir = std::path::Path::new(&path).parent().unwrap().to_path_buf();
        let bytes = std::fs::read(&path).unwrap();
        let glb = fbx_to_glb(&bytes, &|name| std::fs::read(dir.join(name)).ok()).unwrap();
        if let Ok(out) = std::env::var("FBX_TEST_OUT") {
            std::fs::write(out, &glb).unwrap();
        }
        let asset = viper::glb::GlbAsset::from_bytes_with_coords(&glb, viper::glb::CoordSystem::GltfYUp).expect("our own parser reads it");
        std::println!(
            "verts={} tris={} joints={} materials={} skin_weights={}",
            asset.positions.len(),
            asset.indices.len() / 3,
            asset.joint_names.len(),
            asset.materials.len(),
            asset.has_skin_weights()
        );
        assert!(asset.has_skin_weights());
    }
}
