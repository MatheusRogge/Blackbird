use std::{borrow::Cow, io};

use assets::{Asset, AssetError, AssetResolver, LoadContext};
use wgpu::{Device, ShaderModule, ShaderModuleDescriptor, ShaderSource};

pub use wgpu::{BindGroupLayoutEntry, BindingType, BufferBindingType, ShaderStages};

#[derive(Debug, Clone)]
pub struct ShaderAsset {
    pub content: String,
    pub bindings: Vec<BindGroupLayoutEntry>,
}

impl Asset for ShaderAsset {}

impl ShaderAsset {
    pub fn from_raw(content: impl Into<String>) -> Self {
        Self {
            bindings: Vec::new(),
            content: content.into(),
        }
    }

    pub fn compile(&self, device: &Device) -> Result<ShaderModule, io::Error> {
        let shader_module = device.create_shader_module(ShaderModuleDescriptor {
            label: None,
            source: ShaderSource::Wgsl(Cow::Owned(expand(&self.content)?)),
        });

        Ok(shader_module)
    }

    pub fn bind(&mut self, entry: BindGroupLayoutEntry) {
        self.bindings.push(entry);
    }
}

/// WGSL shared between shaders, mirroring the Rust structs and constants in this crate.
const MODULES: [(&str, &str); 16] = [
    ("bvh", include_str!("wgsl/bvh.wgsl")),
    ("camera", include_str!("wgsl/camera.wgsl")),
    ("debug_flags", include_str!("wgsl/debug_flags.wgsl")),
        ("gbuffer", include_str!("wgsl/gbuffer.wgsl")),
    ("lights", include_str!("wgsl/lights.wgsl")),
    ("local_shadows", include_str!("wgsl/local_shadows.wgsl")),
    ("math", include_str!("wgsl/math.wgsl")),
    ("model", include_str!("wgsl/model.wgsl")),
    ("ocean", include_str!("wgsl/ocean.wgsl")),
    ("particles", include_str!("wgsl/particles.wgsl")),
    ("probes", include_str!("wgsl/probes.wgsl")),
    ("rain", include_str!("wgsl/rain.wgsl")),
    ("sky", include_str!("wgsl/sky.wgsl")),
    ("ssr", include_str!("wgsl/ssr.wgsl")),
    ("sun_shadow", include_str!("wgsl/sun_shadow.wgsl")),
    ("surf", include_str!("wgsl/surf.wgsl")),
];

/// Resolves `#import <module>` lines against `MODULES`: each becomes a blank line and the module is
/// appended after the source, so line numbers in compile errors still match the file. WGSL resolves
/// module-scope names regardless of order.
pub fn expand(source: &str) -> Result<String, io::Error> {
    let mut out = String::with_capacity(source.len());
    let mut imports: Vec<&str> = Vec::new();
    for line in source.lines() {
        if let Some(name) = line.trim().strip_prefix("#import ") {
            let name = name.trim();
            let (_, module) = MODULES.iter().find(|(n, _)| *n == name).ok_or_else(|| {
                io::Error::new(io::ErrorKind::InvalidData, format!("unknown WGSL module `{name}`"))
            })?;
            if !imports.contains(module) {
                imports.push(module);
            }
        } else {
            out.push_str(line);
        }
        out.push('\n');
    }
    for module in imports {
        out.push_str(module);
    }
    Ok(out)
}

pub struct ShaderAssetResolver;

impl AssetResolver for ShaderAssetResolver {
    type Asset = ShaderAsset;
    type Error = AssetError;

    fn resolve(&self, ctx: &mut LoadContext<'_>) -> Result<Self::Asset, Self::Error> {
        let content = String::from_utf8(ctx.take_bytes())
            .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;
        Ok(ShaderAsset::from_raw(content))
    }
}
