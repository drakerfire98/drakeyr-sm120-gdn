use std::env;
use std::os::windows::process::CommandExt;
use std::path::{Path, PathBuf};
use std::process::Command;

fn find_msvc_env() -> Vec<(String, String)> {
    let vswhere = PathBuf::from(r"C:\Program Files (x86)\Microsoft Visual Studio\Installer\vswhere.exe");
    if !vswhere.is_file() {
        return Vec::new();
    }
    let out = Command::new(&vswhere)
        .args([
            "-latest", "-products", "*",
            "-requires", "Microsoft.VisualStudio.Component.VC.Tools.x86.x64",
            "-property", "installationPath",
        ])
        .output()
        .expect("failed to invoke vswhere.exe");
    let vs_path = String::from_utf8_lossy(&out.stdout).trim().to_string();
    let vcvars = Path::new(&vs_path).join(r"VC\Auxiliary\Build\vcvars64.bat");
    if !vcvars.is_file() {
        return Vec::new();
    }
    let env_out = Command::new("cmd.exe")
        .raw_arg(format!("/C \"\"{}\" >nul 2>&1 && set\"", vcvars.display()))
        .output()
        .expect("failed to run vcvars64.bat");
    String::from_utf8_lossy(&env_out.stdout)
        .lines()
        .filter_map(|l| l.split_once('='))
        .map(|(k, v)| (k.to_string(), v.to_string()))
        .collect()
}

fn resolve_tool(env_vars: &[(String, String)], exe: &str) -> PathBuf {
    for (k, v) in env_vars {
        if k.eq_ignore_ascii_case("PATH") {
            for dir in env::split_paths(v) {
                let cand = dir.join(exe);
                if cand.is_file() {
                    return cand;
                }
            }
        }
    }
    PathBuf::from(exe)
}

fn main() {
    println!("cargo:rerun-if-changed=csrc/nvcodec_abi.c");
    let manifest = PathBuf::from(env::var("CARGO_MANIFEST_DIR").unwrap());
    let out_dir = PathBuf::from(env::var("OUT_DIR").unwrap());
    let inc_dir = manifest.join("..").join("third_party").join("ffnvcodec");
    let src = manifest.join("csrc").join("nvcodec_abi.c");
    let obj = out_dir.join("nvcodec_abi.obj");
    let lib = out_dir.join("nvcodec_abi.lib");

    let msvc_env = find_msvc_env();
    let cl_exe = resolve_tool(&msvc_env, "cl.exe");
    let lib_exe = resolve_tool(&msvc_env, "lib.exe");
    let mut cl = Command::new(&cl_exe);
    if !msvc_env.is_empty() {
        cl.env_clear().envs(msvc_env.iter().map(|(k, v)| (k.as_str(), v.as_str())));
    }
    let st = cl
        .args(["/nologo", "/O2", "/MD", "/c", "/W3"])
        .arg(format!("/I{}", inc_dir.display()))
        .arg(&src)
        .arg(format!("/Fo{}", obj.display()))
        .status()
        .expect("failed to launch cl.exe");
    assert!(st.success(), "cl.exe failed compiling nvcodec_abi.c");

    let mut lib_cmd = Command::new(&lib_exe);
    if !msvc_env.is_empty() {
        lib_cmd.env_clear().envs(msvc_env.iter().map(|(k, v)| (k.as_str(), v.as_str())));
    }
    let st2 = lib_cmd
        .args(["/nologo"])
        .arg(format!("/OUT:{}", lib.display()))
        .arg(&obj)
        .status()
        .expect("failed to launch lib.exe");
    assert!(st2.success(), "lib.exe failed archiving nvcodec_abi.lib");

    println!("cargo:rustc-link-search=native={}", out_dir.display());
    println!("cargo:rustc-link-lib=static=nvcodec_abi");
}
