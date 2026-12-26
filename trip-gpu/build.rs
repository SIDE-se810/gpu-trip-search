use std::env;
use std::path::PathBuf;

fn main() {
    // Windows ships OpenCL.dll (the Khronos loader) but no import
    // library. ../opencl-lib/OpenCL.lib was generated on ykdesk from
    // the DLL's export table (dumpbin /exports -> .def -> lib.exe),
    // so add that directory to the link search path.
    //
    // Linux (Phase 5 port) links the system ICD loader directly
    // (libOpenCL.so from ocl-icd-opencl-dev), so the search path is
    // only added when the TARGET is Windows. CARGO_CFG_TARGET_OS
    // reflects the target (not the build host), which keeps the
    // aarch64 cross-build from Mint working too.
    if env::var("CARGO_CFG_TARGET_OS").as_deref() == Ok("windows") {
        let manifest =
            PathBuf::from(env::var("CARGO_MANIFEST_DIR").expect("CARGO_MANIFEST_DIR"));
        let lib_dir = manifest.join("..").join("opencl-lib");
        println!("cargo:rustc-link-search=native={}", lib_dir.display());
    }
}
