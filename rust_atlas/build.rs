fn main() {
    println!("cargo:rerun-if-changed=resource.rc");
    println!("cargo:rerun-if-changed=jarvis.ico");
    let out_dir = std::env::var("OUT_DIR").expect("OUT_DIR missing");
    let res_obj = format!("{}/resource.o", out_dir);
    let status = std::process::Command::new("windres")
        .args(["resource.rc", "-O", "coff", "-o", &res_obj])
        .status()
        .expect("Failed invoking windres for jarvis.ico");
    assert!(status.success(), "windres exited with failure");
    println!("cargo:rustc-link-arg-bin=jarvis={}", res_obj);
}
