//! Embeds the icon and version details into the Windows application.
//!
//! `assets/windows/ml-academy.res` is a compiled resource file (built from
//! `ml-academy.rc` with `zig rc`). Linkers that understand `.res` files —
//! Microsoft's `link.exe` and LLVM's `lld`, which is what `cargo zigbuild`
//! uses — can take it directly. GNU `ld` cannot, so with a plain MinGW
//! toolchain the file is first converted to a COFF object with `windres`
//! (from `$WINDRES`, `x86_64-w64-mingw32-windres` or `windres` on PATH). If no
//! `windres` is found the resources are skipped with a warning and the
//! program is otherwise identical.

use std::env;
use std::path::{Path, PathBuf};
use std::process::Command;

fn main() {
    println!("cargo:rerun-if-changed=build.rs");
    println!("cargo:rerun-if-changed=assets/windows/ml-academy.res");
    println!("cargo:rerun-if-env-changed=ML_ACADEMY_EMBED_RESOURCES");
    println!("cargo:rerun-if-env-changed=WINDRES");

    let windows = env::var("CARGO_CFG_TARGET_OS").is_ok_and(|os| os == "windows");
    let gui = env::var_os("CARGO_FEATURE_GUI").is_some();
    if !windows || !gui {
        return;
    }
    let dir = PathBuf::from(env::var("CARGO_MANIFEST_DIR").expect("cargo sets CARGO_MANIFEST_DIR"));
    let res = dir.join("assets").join("windows").join("ml-academy.res");
    let msvc = env::var("CARGO_CFG_TARGET_ENV").is_ok_and(|e| e == "msvc");
    // cargo-zigbuild points the target's linker at a zig wrapper
    let zig = env::vars().any(|(k, v)| (k.ends_with("_LINKER") || k == "RUSTC_LINKER") && v.contains("zig"));
    let link = |file: &Path| println!("cargo:rustc-link-arg-bin=ml-academy-gui={}", file.display());

    match env::var("ML_ACADEMY_EMBED_RESOURCES").ok().as_deref() {
        Some("0") => return,
        Some("1") => return link(&res),
        _ => {}
    }
    if msvc || zig {
        return link(&res);
    }
    // GNU ld: convert the .res into an object file it can link
    let out = PathBuf::from(env::var("OUT_DIR").expect("cargo sets OUT_DIR")).join("ml-academy-res.o");
    match windres_to_coff(&res, &out) {
        Ok(()) => link(&out),
        Err(why) => println!(
            "cargo:warning=building without the embedded icon: {why} (install MinGW's windres, or set ML_ACADEMY_EMBED_RESOURCES=1 if your linker reads .res files)"
        ),
    }
}

/// Convert a compiled resource file into a COFF object with the first
/// `windres` that works.
fn windres_to_coff(res: &Path, out: &Path) -> Result<(), String> {
    let candidates: Vec<String> = env::var("WINDRES")
        .ok()
        .into_iter()
        .chain(["x86_64-w64-mingw32-windres".to_string(), "windres".to_string()])
        .collect();
    for tool in &candidates {
        let status = Command::new(tool)
            .args(["--input-format=res", "--output-format=coff", "-i"])
            .arg(res)
            .arg("-o")
            .arg(out)
            .status();
        match status {
            Ok(s) if s.success() => return Ok(()),
            Ok(s) => return Err(format!("{tool} failed ({s})")),
            Err(_) => continue, // not installed; try the next name
        }
    }
    Err(format!("no windres found (tried {})", candidates.join(", ")))
}
