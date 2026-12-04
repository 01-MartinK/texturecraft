//! Meshes that keep part of their data in other files: a `.gltf`'s buffers and images, a loose
//! USD layer's textures, an FBX's texture files. [`self_contained_mesh`] folds those files in, so a project stores the
//! mesh as one file and imports it again from its bytes alone.

use base64::Engine as _;
use serde_json::Value;

use crate::{FormatError, Result, malformed};

/// A mesh file ready to import from its bytes.
#[derive(Clone, Debug, PartialEq)]
pub struct MeshFile {
    /// The name to import it by: the original, or `.usdz` for a loose USD layer packaged with its
    /// textures.
    pub name: String,
    pub bytes: Vec<u8>,
    /// Referenced files that could not be read, as messages for the log.
    pub warnings: Vec<String>,
}

/// What reading one file a mesh references gave.
#[derive(Clone, Debug, PartialEq)]
pub enum MeshReference {
    Read(Vec<u8>),
    /// Missing, or not a file it can read.
    Missing,
    /// It exists but reading it failed (it changed while it was read, not enough memory, an I/O
    /// error): the cause, for the warning.
    Failed(String),
    /// It leads outside the mesh's folder (through a link), so it was not read.
    Outside,
    /// It is larger than the bytes the caller could still take (its size), so it was not read.
    TooLarge(u64),
}

impl MeshReference {
    pub fn into_bytes(self) -> Option<Vec<u8>> {
        match self {
            MeshReference::Read(bytes) => Some(bytes),
            MeshReference::Missing | MeshReference::Failed(_) | MeshReference::Outside | MeshReference::TooLarge(_) => None,
        }
    }
}

/// `bytes` of mesh `name` with the files it references folded in: a `.gltf`'s external buffers
/// and images become data URIs, a `.usd`/`.usda`/`.usdc` layer whose materials use texture files
/// becomes a `.usdz` package holding them, and an FBX whose base color textures are files becomes
/// a package of it and them (still named `.fbx`). `read` gets a referenced file by its path below
/// the mesh's folder (`/`-separated); files outside that folder (absolute paths, URLs, `..` above
/// it) are not read. Other formats, and meshes that reference nothing, come back unchanged.
pub fn self_contained_mesh(name: &str, bytes: Vec<u8>, read: &mut dyn FnMut(&str) -> Option<Vec<u8>>) -> Result<MeshFile> {
    self_contained_mesh_confined(name, bytes, &mut |path, _| read(path).map_or(MeshReference::Missing, MeshReference::Read))
}

/// [`self_contained_mesh`] with a reader that also says when a reference leads outside the
/// mesh's folder (a link out of it): such a file, like an absolute path or one above the folder,
/// is not read, and its warning says it is outside the folder. The reader also gets the most bytes
/// the import can still take for that file, and a larger file is TooLarge without being read.
pub fn self_contained_mesh_confined(name: &str, bytes: Vec<u8>, read: &mut dyn FnMut(&str, u64) -> MeshReference) -> Result<MeshFile> {
    let outside = std::cell::RefCell::new(Vec::<String>::new());
    // The paths that could not be read and why
    let failed = std::cell::RefCell::new(Vec::<(String, String)>::new());
    // A reference larger than what the import could still take: the import fails
    let too_large = std::cell::RefCell::new(None::<(String, u64)>);
    let mut read = |path: &str, max_bytes: u64| {
        // Once one reference is too large the import fails, so the rest are not read
        if too_large.borrow().is_some() {
            return None;
        }

        match read(path, max_bytes) {
            MeshReference::Read(bytes) => Some(bytes),
            MeshReference::Missing => None,
            MeshReference::TooLarge(size) => {
                too_large.borrow_mut().get_or_insert((path.to_string(), size));
                None
            }
            MeshReference::Failed(cause) => {
                failed.borrow_mut().push((path.to_string(), cause));
                None
            }
            MeshReference::Outside => {
                outside.borrow_mut().push(path.to_string());
                None
            }
        }
    };

    let message = |asset: &str| {
        let Some(path) = below(asset) else { return format!("{name}: {asset} is outside the mesh's folder and was not read") };
        if let Some((_, cause)) = failed.borrow().iter().find(|(failed_path, _)| *failed_path == path) {
            return format!("{name}: {asset} could not be read: {cause}");
        }
        if outside.borrow().contains(&path) {
            format!("{name}: {asset} is outside the mesh's folder and was not read")
        } else {
            format!("{name}: {asset} was not found next to the mesh")
        }
    };
    let mut warnings = Vec::new();
    let mut found = |asset: &str, max_bytes: u64| {
        let data = below(asset).and_then(|p| read(&p, max_bytes));
        let msg = message(asset);
        if data.is_none() && !warnings.contains(&msg) {
            warnings.push(msg);
        }
        data
    };
    let (name, bytes) = match super::extension(name).as_str() {
        "gltf" => (name.to_string(), inline_gltf(bytes, &mut found)?),
        "fbx" => {
            let (package, missing) = super::fbx::package(name, &bytes, &mut |asset| below(asset).and_then(|p| read(&p, u64::MAX)))?;
            warnings.extend(missing.iter().map(|asset| message(asset)));
            (name.to_string(), package.unwrap_or(bytes))
        }
        "usd" | "usda" | "usdc" => match super::usd::package(name, &bytes, &mut |asset| found(asset, u64::MAX))? {
            Some(usdz) => (std::path::Path::new(name).with_extension("usdz").to_string_lossy().into_owned(), usdz),
            None => (name.to_string(), bytes),
        },
        _ => (name.to_string(), bytes),
    };

    if let Some((path, size)) = too_large.borrow_mut().take() {
        return Err(FormatError::TooLarge(format!("{path} is {size} bytes, more than the import can still embed (Max RAM for file work in the settings)")));
    }
    Ok(MeshFile { name, bytes, warnings })
}

/// Read mesh file `path` with the files it references from its folder (see
/// [`self_contained_mesh`]). A referenced file is used only
/// when, after symbolic links and junctions are followed, it is still inside the mesh's folder;
/// one that leads outside is not read (a warning says so), while links that stay inside the
/// folder work. Hard links cannot be told apart by path (see `MeshFolder::read`).
#[cfg(not(target_arch = "wasm32"))]
pub fn read_mesh_file(path: &std::path::Path) -> Result<MeshFile> {
    let bytes = crate::read_capped(path, u64::MAX)?;
    let dir = path.parent().unwrap_or_else(|| std::path::Path::new(""));
    let folder = MeshFolder::open(dir);
    self_contained_mesh_confined(&path.to_string_lossy(), bytes, &mut |rel, max_bytes| {
        folder.as_ref().map_or(MeshReference::Missing, |folder| folder.read(rel, max_bytes))
    })
}

/// `rel` (a path below the mesh folder `dir`, as [`self_contained_mesh`] asks for it) read only
/// when it stays inside that folder (see [`read_mesh_file`]) and holds at most `max_bytes`.
#[cfg(not(target_arch = "wasm32"))]
pub fn read_mesh_reference(dir: &std::path::Path, rel: &str, max_bytes: u64) -> MeshReference {
    MeshFolder::open(dir).map_or(MeshReference::Missing, |folder| folder.read(rel, max_bytes))
}

/// A mesh's folder, held open: references are opened beneath this handle, so a link swapped in
/// while the import runs cannot lead the read outside it.
#[cfg(not(target_arch = "wasm32"))]
struct MeshFolder {
    handle: cap_std::fs::Dir,
    /// The folder with links resolved, to tell whether a reference stays inside it
    canonical: std::path::PathBuf,
}

#[cfg(not(target_arch = "wasm32"))]
impl MeshFolder {
    fn open(dir: &std::path::Path) -> Option<MeshFolder> {
        let dir = if dir.as_os_str().is_empty() { std::path::Path::new(".") } else { dir };
        let handle = cap_std::fs::Dir::open_ambient_dir(dir, cap_std::ambient_authority()).ok()?;
        Some(MeshFolder { handle, canonical: std::fs::canonicalize(dir).ok()? })
    }

    /// `rel` (already checked by [`below`]), or Outside when, once symbolic links and junctions
    /// are followed, it is not inside the folder: `below` only looks at the text of the path, so a
    /// link in the folder could otherwise lead to any file.
    ///
    /// Limit: a HARD link is an ordinary directory entry, so a hard link in the folder to a file
    /// outside it looks like a file inside it and is read. Telling them apart needs the link count,
    /// which std offers only on Unix (and a count above one is also what legitimate files can have);
    /// we don't use `unsafe`, so it is not checked. Making a hard link needs write access to the
    /// folder and read access to the target.
    fn read(&self, rel: &str, max_bytes: u64) -> MeshReference {
        let Ok(file) = std::fs::canonicalize(self.canonical.join(rel)) else { return MeshReference::Missing };
        let Ok(inside) = file.strip_prefix(&self.canonical) else { return MeshReference::Outside };
        if !std::fs::metadata(&file).is_ok_and(|meta| meta.is_file()) {
            return MeshReference::Missing;
        }

        // Opened beneath the held folder: a link swapped in since the check cannot lead out of it
        let opened = match self.handle.open(inside) {
            Ok(opened) => opened.into_std(),
            Err(error) if error.kind() == std::io::ErrorKind::PermissionDenied => return MeshReference::Outside,
            Err(_) => return MeshReference::Missing,
        };
        let Ok(meta) = opened.metadata() else { return MeshReference::Missing };
        if !meta.is_file() {
            return MeshReference::Missing;
        }
        if meta.len() > max_bytes {
            return MeshReference::TooLarge(meta.len());
        }

        crate::read_whole(opened, meta.len(), &file).map_or_else(|error| MeshReference::Failed(error.to_string()), MeshReference::Read)
    }
}

/// [`MeshFolder::read`] on `dir`, for tests
#[cfg(all(test, not(target_arch = "wasm32")))]
fn read_inside(dir: &std::path::Path, rel: &str) -> MeshReference {
    read_mesh_reference(dir, rel, u64::MAX)
}

/// `asset` as a path below the mesh's folder (`/`-separated, `.` and `..` resolved), or None when
/// it is absolute, has a URL scheme or drive letter, or leaves the folder.
pub(crate) fn below(asset: &str) -> Option<String> {
    let s = asset.replace('\\', "/");
    if s.starts_with('/') || s.contains(':') {
        return None;
    }
    let mut parts = Vec::new();
    for c in s.split('/') {
        match c {
            "" | "." => {}
            ".." => {
                parts.pop()?;
            }
            c => parts.push(c),
        }
    }
    (!parts.is_empty()).then(|| parts.join("/"))
}

/// The "Max RAM for file work" share of available memory; the browser has no memory reading, so
/// only a failed allocation stops the inlining there
fn inline_budget_bytes() -> u64 {
    #[cfg(not(target_arch = "wasm32"))]
    {
        crate::configured_ram_budget()
    }
    #[cfg(target_arch = "wasm32")]
    {
        u64::MAX
    }
}

/// A `.gltf` with its external buffers and images as base64 data URIs (unchanged when it has none).
fn inline_gltf(bytes: Vec<u8>, found: &mut dyn FnMut(&str, u64) -> Option<Vec<u8>>) -> Result<Vec<u8>> {
    inline_gltf_within(bytes, found, inline_budget_bytes())
}

/// [`inline_gltf`] with the data URIs together limited to `budget_bytes`: a file listed again is
/// embedded again, so the entries, not the files, set the size. `found` gets the most file bytes
/// whose base64 still fits, so a larger file is refused before it is read
fn inline_gltf_within(bytes: Vec<u8>, found: &mut dyn FnMut(&str, u64) -> Option<Vec<u8>>, budget_bytes: u64) -> Result<Vec<u8>> {
    let mut doc: Value = serde_json::from_slice(&bytes).map_err(|e| malformed("glTF", e))?;
    let mut changed = false;
    let mut inlined_bytes: u64 = 0;
    for key in ["buffers", "images"] {
        let Some(items) = doc.get_mut(key).and_then(Value::as_array_mut) else { continue };
        for item in items {
            let Some(uri) = item.get("uri").and_then(Value::as_str) else { continue };
            if uri.starts_with("data:") {
                continue;
            }
            let path = super::gltf::percent_decode(uri).ok_or_else(|| malformed("glTF", format!("URI \"{uri}\" is not valid UTF-8")))?;
            // Base64 makes 4 bytes of every 3
            let room_bytes = budget_bytes.saturating_sub(inlined_bytes) / 4 * 3;
            let Some(data) = found(&path, room_bytes) else { continue };

            // Count the base64 text before it is built
            let encoded_bytes = (data.len() as u64).div_ceil(3).saturating_mul(4);
            inlined_bytes = inlined_bytes.saturating_add(encoded_bytes);
            if inlined_bytes > budget_bytes {
                return Err(FormatError::TooLarge(format!(
                    "the files this glTF references need more than {budget_bytes} bytes once embedded (Max RAM for file work in the settings)"
                )));
            }

            let mime = match item.get("mimeType").and_then(Value::as_str) {
                Some(m) => m.to_string(),
                None if key == "buffers" => "application/octet-stream".into(),
                None => image_mime(&path).into(),
            };
            item["uri"] = Value::String(format!("data:{mime};base64,{}", base64::engine::general_purpose::STANDARD.encode(&data)));
            changed = true;
        }
    }
    if !changed {
        return Ok(bytes);
    }
    serde_json::to_vec(&doc).map_err(|e| FormatError::Invalid(e.to_string()))
}

fn image_mime(path: &str) -> &'static str {
    match super::extension(path).as_str() {
        "jpg" | "jpeg" => "image/jpeg",
        "webp" => "image/webp",
        _ => "image/png",
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A link `link` inside `dir` leading to `target` (a folder): a symbolic link on Unix, a junction
    /// on Windows. False when the system refuses to make one.
    #[cfg(not(target_arch = "wasm32"))]
    fn link_dir(link: &std::path::Path, target: &std::path::Path) -> bool {
        #[cfg(unix)]
        return std::os::unix::fs::symlink(target, link).is_ok();
        #[cfg(windows)]
        return std::process::Command::new("cmd.exe").args(["/D", "/C", "mklink", "/J"]).arg(link).arg(target).output().is_ok_and(|o| o.status.success());
        #[cfg(not(any(unix, windows)))]
        return false;
    }

    /// Files are read through ordinary paths and links that stay inside the folder, but not through a link
    /// (folder or file) that leads outside it. Fails when the system refuses to make the links (Unix
    /// symbolic links and Windows junctions need no privilege), so it cannot pass without testing them.
    #[cfg(not(target_arch = "wasm32"))]
    #[test]
    fn a_link_in_the_mesh_folder_cannot_lead_outside_it() {
        let base = std::env::temp_dir().join(format!("tc-mesh-link-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&base);
        let (dir, outside) = (base.join("model"), base.join("secret"));
        let result = std::panic::catch_unwind(|| {
            std::fs::create_dir_all(dir.join("tex")).unwrap();
            std::fs::create_dir_all(&outside).unwrap();
            std::fs::write(outside.join("key.txt"), b"private").unwrap();
            std::fs::write(dir.join("tex/a.png"), b"inside").unwrap();
            assert_eq!(read_inside(&dir, "tex/a.png").into_bytes().as_deref(), Some(&b"inside"[..]), "ordinary files below the folder are read");
            assert_eq!(read_inside(&dir, "tex/missing.png"), MeshReference::Missing);
            assert!(link_dir(&dir.join("out"), &outside), "this system would not make a link");
            assert_eq!(read_inside(&dir, "out/key.txt"), MeshReference::Outside, "through a link to another folder");

            assert!(link_dir(&dir.join("shortcut"), &dir.join("tex")), "this system would not make a link");
            assert_eq!(read_inside(&dir, "shortcut/a.png").into_bytes().as_deref(), Some(&b"inside"[..]), "through a link to a folder inside");

            // Windows file links can require privileges
            #[cfg(unix)]
            {
                std::os::unix::fs::symlink(outside.join("key.txt"), dir.join("tex/key.png")).unwrap();
                assert_eq!(read_inside(&dir, "tex/key.png"), MeshReference::Outside, "through a link to an outside file");
            }

            // Resolve the mesh folder and the linked target before comparing them
            assert!(link_dir(&base.join("alias"), &dir), "this system would not make a link");
            assert_eq!(read_inside(&base.join("alias"), "tex/a.png").into_bytes().as_deref(), Some(&b"inside"[..]), "folder given through a link");

            // Check the bytes embedded in the exported mesh
            std::fs::write(
                dir.join("m.gltf"),
                br#"{"asset": {"version": "2.0"}, "buffers": [{"uri": "out/key.txt", "byteLength": 7}, {"uri": "tex/a.png", "byteLength": 6}]}"#,
            )
            .unwrap();
            let mesh = read_mesh_file(&dir.join("m.gltf")).unwrap();
            let text = String::from_utf8(mesh.bytes).unwrap();
            let b64 = |b: &[u8]| base64::engine::general_purpose::STANDARD.encode(b);
            assert!(!text.contains(&b64(b"private")), "outside bytes were inlined");
            assert!(text.contains(&b64(b"inside")), "the inside file is inlined");
            assert_eq!(mesh.warnings.len(), 1, "{:?}", mesh.warnings);
            assert!(mesh.warnings[0].contains("out/key.txt is outside the mesh's folder"), "{:?}", mesh.warnings);
        });
        let _ = std::fs::remove_dir_all(&base);
        if let Err(e) = result {
            std::panic::resume_unwind(e);
        }
    }

    #[test]
    fn below_keeps_paths_inside_the_folder() {
        assert_eq!(below("tex/a.png").as_deref(), Some("tex/a.png"));
        assert_eq!(below("./tex\\b.png").as_deref(), Some("tex/b.png"));
        assert_eq!(below("tex/../c.png").as_deref(), Some("c.png"));
        for outside in ["../a.png", "/etc/passwd", "C:/x.png", "C:x.png", "http://host/a.png", "file:///a.png", "", ".", "tex/../.."] {
            assert_eq!(below(outside), None, "{outside}");
        }
    }

    #[test]
    fn a_failed_read_names_its_cause_and_a_missing_file_does_not() {
        let gltf = br#"{"asset": {"version": "2.0"}, "buffers": [{"uri": "a.bin", "byteLength": 3}, {"uri": "b.bin", "byteLength": 3}]}"#.to_vec();
        let mut read = |path: &str, _| match path {
            "a.bin" => MeshReference::Failed("a.bin changed while it was read".into()),
            _ => MeshReference::Missing,
        };

        let mesh = self_contained_mesh_confined("m.gltf", gltf, &mut read).unwrap();

        assert_eq!(mesh.warnings.len(), 2, "{:?}", mesh.warnings);
        assert!(mesh.warnings[0].contains("a.bin changed while it was read") && !mesh.warnings[0].contains("not found"), "{:?}", mesh.warnings);
        assert!(mesh.warnings[1].contains("b.bin was not found next to the mesh"), "{:?}", mesh.warnings);
    }

    #[test]
    fn inlined_gltf_references_stop_at_the_budget_however_often_a_file_is_listed() {
        let entry = r#"{"uri": "big.bin", "byteLength": 300}"#;
        let gltf = format!(r#"{{"asset": {{"version": "2.0"}}, "buffers": [{entry}, {entry}, {entry}]}}"#).into_bytes();
        let file = vec![7u8; 300];
        let embedded_bytes = 300u64.div_ceil(3) * 4;
        let mut found = |_: &str, _| Some(file.clone());

        let fits = inline_gltf_within(gltf.clone(), &mut found, 3 * embedded_bytes).unwrap();
        let over = inline_gltf_within(gltf, &mut found, 3 * embedded_bytes - 1);

        assert_eq!(String::from_utf8(fits).unwrap().matches("base64,").count(), 3);
        assert!(matches!(over, Err(FormatError::TooLarge(message)) if message.contains("Max RAM for file work")));
    }

    /// A reference larger than the budget leaves is refused before it is read, and the import fails
    #[cfg(not(target_arch = "wasm32"))]
    #[test]
    fn a_reference_over_the_budget_is_refused_before_it_is_read() {
        let dir = std::env::temp_dir().join(format!("tc-mesh-budget-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("big.bin"), [7u8; 300]).unwrap();
        let gltf = br#"{"asset": {"version": "2.0"}, "buffers": [{"uri": "big.bin", "byteLength": 300}]}"#.to_vec();

        let refused = read_mesh_reference(&dir, "big.bin", 299);
        let read = read_mesh_reference(&dir, "big.bin", 300);
        let mut too_large = |_: &str, _| MeshReference::TooLarge(300);
        let import = self_contained_mesh_confined("m.gltf", gltf, &mut too_large);

        let _ = std::fs::remove_dir_all(&dir);
        assert_eq!(refused, MeshReference::TooLarge(300));
        assert!(matches!(read, MeshReference::Read(bytes) if bytes.len() == 300));
        assert!(matches!(import, Err(FormatError::TooLarge(message)) if message.contains("Max RAM for file work")));
    }

    #[test]
    fn inlining_offers_each_reference_only_the_file_bytes_whose_base64_still_fits() {
        let gltf = br#"{"asset": {"version": "2.0"}, "buffers": [{"uri": "a.bin", "byteLength": 3}, {"uri": "b.bin", "byteLength": 3}]}"#.to_vec();
        let mut offered = Vec::new();
        let mut found = |_: &str, max_bytes: u64| {
            offered.push(max_bytes);
            Some(vec![1u8; 3])
        };

        // 12 bytes of base64: the first file's 4 leave 8, room for 6 more file bytes
        inline_gltf_within(gltf, &mut found, 12).unwrap();

        assert_eq!(offered, [9, 6]);
    }

    #[test]
    fn other_formats_and_self_contained_files_are_unchanged() {
        let mut read = |_: &str| -> Option<Vec<u8>> { panic!("nothing to read") };
        let obj = b"v 0 0 0\n".to_vec();
        assert_eq!(self_contained_mesh("a.obj", obj.clone(), &mut read).unwrap(), MeshFile { name: "a.obj".into(), bytes: obj, warnings: vec![] });
        let gltf = br#"{"asset": {"version": "2.0"}, "buffers": [{"uri": "data:application/octet-stream;base64,AAAA", "byteLength": 3}]}"#.to_vec();
        assert_eq!(self_contained_mesh("a.gltf", gltf.clone(), &mut read).unwrap().bytes, gltf);
    }
}
