fn main() {
    println!("cargo:rerun-if-changed=resource.rc");
    println!("cargo:rerun-if-changed=mimir.ico");
    println!("cargo:rerun-if-changed=mimir_muted.ico");
    let out_dir = std::env::var("OUT_DIR").expect("OUT_DIR missing");
    let res_obj = format!("{}/resource.o", out_dir);
    let status = std::process::Command::new("windres")
        .args(["resource.rc", "-O", "coff", "-o", &res_obj])
        .status()
        .expect("Failed invoking windres for mimir.ico");
    assert!(status.success(), "windres exited with failure");
    println!("cargo:rustc-link-arg-bin=mimir={}", res_obj);
}
