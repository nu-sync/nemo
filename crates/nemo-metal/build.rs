fn main() {
    println!("cargo:rerun-if-changed=src/metal_bridge.h");
    println!("cargo:rerun-if-changed=src/metal_bridge.m");

    cc::Build::new()
        .file("src/metal_bridge.m")
        .flag("-fobjc-arc")
        .flag("-O3")
        .compile("nemo_metal_bridge");

    println!("cargo:rustc-link-lib=framework=Metal");
    println!("cargo:rustc-link-lib=framework=Foundation");
    println!("cargo:rustc-link-lib=framework=Accelerate");
}
