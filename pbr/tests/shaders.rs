use std::{fs, path::Path};

fn wgsl_files(dir: &Path, out: &mut Vec<std::path::PathBuf>) {
    for entry in fs::read_dir(dir).expect("shader dir") {
        let path = entry.expect("dir entry").path();
        if path.is_dir() {
            wgsl_files(&path, out);
        } else if path.extension().is_some_and(|e| e == "wgsl") {
            out.push(path);
        }
    }
}

/// Every shader in `pbr` and `rendering`, and each shared module on its own, parses and validates
/// once its `#import`s are expanded.
#[test]
fn shaders_validate() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR"));
    let mut files = Vec::new();
    wgsl_files(&root.join("shaders"), &mut files);
    wgsl_files(&root.join("../rendering/src"), &mut files);
    assert!(files.len() > 20, "found only {} shaders", files.len());

    // They use what their importers bind or import, so they are checked with them.
    files.retain(|f| !f.ends_with("sun_shadow.wgsl") && !f.ends_with("surf.wgsl"));

    let mut failures = Vec::new();
    for path in &files {
        let source = fs::read_to_string(path).expect("read shader");
        let result = rendering::shader::expand(&source).map_err(|e| e.to_string()).and_then(|source| {
            let module = naga::front::wgsl::parse_str(&source).map_err(|e| e.emit_to_string(&source))?;
            naga::valid::Validator::new(naga::valid::ValidationFlags::all(), naga::valid::Capabilities::all())
                .validate(&module)
                .map(drop)
                .map_err(|e| e.emit_to_string(&source))
        });
        if let Err(error) = result {
            failures.push(format!("{}:\n{error}", path.display()));
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}
