use std::env;
use std::path::{Path, PathBuf};
use std::process::Command;

fn main() {
    println!("cargo:rerun-if-changed=kernels/kernel.cu");
    for v in ["CUDA_PATH", "CUDA_HOME", "CUDA_ROOT", "EXIQ_CUDA_ARCH", "NVCC_CCBIN"] {
        println!("cargo:rerun-if-env-changed={v}");
    }

    let windows = env::var("CARGO_CFG_TARGET_OS").map(|s| s == "windows").unwrap_or(false);
    let cuda_root = find_cuda_root(windows);
    let nvcc_name = if windows { "nvcc.exe" } else { "nvcc" };
    let nvcc = cuda_root
        .as_ref()
        .map(|r| r.join("bin").join(nvcc_name))
        .filter(|p| p.exists())
        .unwrap_or_else(|| PathBuf::from(nvcc_name));

    let out_dir = PathBuf::from(env::var("OUT_DIR").unwrap());
    let lib_file = out_dir.join(if windows { "exiq_kernels.lib" } else { "libexiq_kernels.a" });

    let mut cmd = Command::new(&nvcc);
    cmd.args(["-lib", "kernels/kernel.cu", "-o"]).arg(&lib_file);
    cmd.args(["-O3", "--use_fast_math"]);

    let arch_list = env::var("EXIQ_CUDA_ARCH").unwrap_or_else(|_| "75".to_string());
    let archs: Vec<&str> = arch_list.split(',').map(str::trim).filter(|s| !s.is_empty()).collect();
    for a in &archs {
        cmd.arg(format!("-gencode=arch=compute_{a},code=sm_{a}"));
    }
    if let Some(top) = archs.last() {
        cmd.arg(format!("-gencode=arch=compute_{top},code=compute_{top}"));
    }

    if windows {

        cmd.args(["-Xcompiler", "/MT"]);
        if let Some(cl) = env::var_os("NVCC_CCBIN").map(PathBuf::from).or_else(find_cl_exe) {
            println!("cargo:warning=host compiler: {}", cl.display());
            cmd.arg("-ccbin").arg(&cl);
            if let (Some(dir), Ok(path)) = (cl.parent(), env::var("PATH")) {
                cmd.env("PATH", format!("{};{}", dir.display(), path));
            }
        } else {
            println!("cargo:warning=cl.exe not found automatically; set NVCC_CCBIN if nvcc fails");
        }
    } else if let Some(cc) = env::var_os("NVCC_CCBIN") {
        cmd.arg("-ccbin").arg(cc);
    }

    let status = cmd
        .status()
        .unwrap_or_else(|e| panic!("failed to run nvcc ({}): {e}", nvcc.display()));
    if !status.success() {
        panic!("nvcc failed to build kernels/kernel.cu");
    }

    println!("cargo:rustc-link-search=native={}", out_dir.display());
    println!("cargo:rustc-link-lib=static=exiq_kernels");
    if let Some(root) = &cuda_root {
        for sub in ["lib/x64", "lib64", "lib"] {
            let p = root.join(sub);
            if p.exists() {
                println!("cargo:rustc-link-search=native={}", p.display());
            }
        }
    }
    println!("cargo:rustc-link-lib=static=cudart_static");
    if !windows {
        for l in ["dl", "rt", "pthread", "stdc++"] {
            println!("cargo:rustc-link-lib={l}");
        }
    }
}

fn find_cuda_root(windows: bool) -> Option<PathBuf> {
    for var in ["CUDA_PATH", "CUDA_HOME", "CUDA_ROOT"] {
        if let Some(p) = env::var_os(var).map(PathBuf::from) {
            if p.exists() {
                return Some(p);
            }
        }
    }
    if windows {
        let base = Path::new(r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA");
        let mut vers: Vec<PathBuf> = std::fs::read_dir(base).ok()?.flatten().map(|e| e.path()).collect();
        vers.sort();
        vers.pop()
    } else {
        let p = PathBuf::from("/usr/local/cuda");
        p.exists().then_some(p)
    }
}

fn find_cl_exe() -> Option<PathBuf> {
    let roots = [
        r"C:\Program Files\Microsoft Visual Studio",
        r"C:\Program Files (x86)\Microsoft Visual Studio",
    ];
    let mut found: Vec<PathBuf> = Vec::new();
    for base in roots {
        let Ok(years) = std::fs::read_dir(base) else { continue };
        for year in years.flatten() {
            for edition in ["", "BuildTools", "Community", "Professional", "Enterprise"] {
                let msvc = year.path().join(edition).join("VC").join("Tools").join("MSVC");
                let Ok(vers) = std::fs::read_dir(&msvc) else { continue };
                for ver in vers.flatten() {
                    for host in ["HostX64", "Hostx64"] {
                        let cl = ver.path().join("bin").join(host).join("x64").join("cl.exe");
                        if cl.exists() {
                            found.push(cl);
                        }
                    }
                }
            }
        }
    }
    found.sort();
    found.pop()
}
