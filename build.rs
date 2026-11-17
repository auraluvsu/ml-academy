//! Embeds the icon and version details into the Windows application.
//!
//! `assets/windows/ml-academy.res` is a compiled resource file (built from
//! `ml-academy.rc` with `zig rc`). Linkers that understand `.res` files —
//! Microsoft's `link.exe` and LLVM's `lld`, which is what `cargo zigbuild`
//! uses — can take it directly. GNU `ld` cannot, so for a plain MinGW
//! toolchain the resources are skipped and the program is otherwise identical.

use std::env;

fn main() {
    println!("cargo:rerun-if-changed=build.rs");
    println!("cargo:rerun-if-changed=assets/windows/ml-academy.res");
    println!("cargo:rerun-if-env-changed=ML_ACADEMY_EMBED_RESOURCES");

    let windows = env::var("CARGO_CFG_TARGET_OS").is_ok_and(|os| os == "windows");
    let gui = env::var_os("CARGO_FEATURE_GUI").is_some();
    if !windows || !gui {
        return;
    }
    let embed = match env::var("ML_ACADEMY_EMBED_RESOURCES").ok().as_deref() {
        Some("1") => true,
        Some("0") => false,
        _ => {
            let msvc = env::var("CARGO_CFG_TARGET_ENV").is_ok_and(|e| e == "msvc");
            // cargo-zigbuild points the target's linker at a zig wrapper
            let zig = env::vars().any(|(k, v)| (k.ends_with("_LINKER") || k == "RUSTC_LINKER") && v.contains("zig"));
            msvc || zig
        }
    };
    if embed {
        let dir = env::var("CARGO_MANIFEST_DIR").expect("cargo sets CARGO_MANIFEST_DIR");
        println!("cargo:rustc-link-arg-bin=ml-academy-gui={dir}/assets/windows/ml-academy.res");
    } else {
        println!("cargo:warning=building without the embedded icon (set ML_ACADEMY_EMBED_RESOURCES=1 to force it)");
    }
}
