use std::{env, path::PathBuf, process::Command};

fn main() {
    let mlx = PathBuf::from(
        env::var_os("NEMO_MLX_ROOT").expect("NEMO_MLX_ROOT must point to the pinned MLX package"),
    );
    let object = PathBuf::from(env::var_os("OUT_DIR").expect("OUT_DIR")).join("cached_ssd.o");
    println!("cargo:rerun-if-env-changed=NEMO_MLX_ROOT");
    println!("cargo:rerun-if-env-changed=NEMO_MAMBA_FAULT_TEST_BUILD");
    println!("cargo:rerun-if-changed=src/continuation/cached_ssd.cc");
    println!("cargo:rerun-if-changed=src/continuation/mamba_dt_registry.h");
    let mut compiler = Command::new("xcrun");
    if env::var("NEMO_MAMBA_FAULT_TEST_BUILD").as_deref() == Ok("1") {
        compiler.arg("clang++").arg("-DNEMO_MAMBA_FAULT_INJECTION");
    } else {
        compiler.arg("clang++");
    }
    let status = compiler
        .args([
            "-std=c++20",
            "-O2",
            "-c",
            "src/continuation/cached_ssd.cc",
            "-o",
        ])
        .arg(&object)
        .arg("-I")
        .arg(mlx.join("include"))
        .arg("-I")
        .arg(mlx.join("include/metal_cpp"))
        .arg("-fblocks")
        .status()
        .expect("start xcrun clang++");
    assert!(status.success(), "compile the cached SSD bridge");
    let lib = mlx.join("lib");
    println!("cargo:rustc-link-arg={}", object.display());
    println!("cargo:rustc-link-search=native={}", lib.display());
    println!("cargo:rustc-link-lib=dylib=mlx");
    println!("cargo:rustc-link-lib=dylib=c++");
    println!("cargo:rustc-link-lib=framework=Metal");
    println!("cargo:rustc-link-arg=-Wl,-rpath,{}", lib.display());
}
