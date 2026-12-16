//! drakeyr_mindgraph — Zero-dependency pure-Rust Polyglot Dynamic Mind-State DB,
//! Pegged Changed/Unchanged Tracker, Mental Pre-Sim (`presim`) Blast-Radius Engine,
//! Missing-File Grounder, 2D Blueprint Visual Renderer & NVENC-Ready 3-Plane YUV Tile Packer.

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet, VecDeque};
use std::env;
use std::ffi::{c_int, c_void, CString};
use std::fs;
use std::io::{Read, Write};
use std::net::{TcpListener, TcpStream};
use std::path::{Path, PathBuf};
use std::ptr;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

#[cfg(windows)]
#[link(name = "kernel32")]
extern "system" {
    fn LoadLibraryA(lp_lib_file_name: *const i8) -> *mut c_void;
    fn GetProcAddress(h_module: *mut c_void, lp_proc_name: *const i8) -> *mut c_void;
}

type FnNvEncHost = unsafe extern "C" fn(*const u8, u32, u32, u32, c_int, c_int, *mut *mut u8, *mut usize) -> c_int;
type FnNvFree    = unsafe extern "C" fn(*mut u8, usize);

fn try_nvenc_encode_256(yuv444: &[u8], lossless: bool, qp: i32) -> Option<Vec<u8>> {
    #[cfg(windows)]
    {
        if yuv444.len() != 256 * 256 * 3 { return None; }
        let mut cands: Vec<PathBuf> = Vec::new();
        if let Ok(exe) = env::current_exe() {
            if let Some(d) = exe.parent() {
                cands.push(d.join("drakeyr_nvcodec.dll"));
                cands.push(d.join("..").join("..").join("build").join("drakeyr_nvcodec.dll"));
            }
        }
        cands.push(PathBuf::from(r"C:\Users\neoga\.gemini\antigravity\scratch\drakeyr-sm120-gdn\build\drakeyr_nvcodec.dll"));
        cands.push(PathBuf::from("drakeyr_nvcodec.dll"));
        for p in cands {
            if let Some(s) = p.to_str() {
                if let Ok(cs) = CString::new(s) {
                    let h = unsafe { LoadLibraryA(cs.as_ptr()) };
                    if !h.is_null() {
                        let p_enc = unsafe { GetProcAddress(h, b"drakeyr_nvcodec_encode_host_yuv444\0".as_ptr() as *const i8) };
                        let p_fre = unsafe { GetProcAddress(h, b"drakeyr_nvcodec_free\0".as_ptr() as *const i8) };
                        if !p_enc.is_null() && !p_fre.is_null() {
                            let enc_fn: FnNvEncHost = unsafe { std::mem::transmute(p_enc) };
                            let free_fn: FnNvFree = unsafe { std::mem::transmute(p_fre) };
                            let mut ptr_out: *mut u8 = ptr::null_mut();
                            let mut len_out: usize = 0;
                            let rc = unsafe { enc_fn(yuv444.as_ptr(), 256, 256, 1, if lossless { 1 } else { 0 }, qp, &mut ptr_out, &mut len_out) };
                            if rc == 0 && !ptr_out.is_null() && len_out > 0 {
                                let out = unsafe { std::slice::from_raw_parts(ptr_out, len_out) }.to_vec();
                                unsafe { free_fn(ptr_out, len_out) };
                                return Some(out);
                            }
                        }
                    }
                }
            }
        }
        None
    }
    #[cfg(not(windows))]
    { let _ = (yuv444, lossless, qp); None }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum CodeLang {
    Rust,
    Cuda,
    CAbi,
    Python,
    Sql,
    Config,
    Markdown,
}

impl CodeLang {
    fn tag(self) -> &'static str {
        match self {
            CodeLang::Rust => "[LANG:RUST]",
            CodeLang::Cuda => "[LANG:CUDA]",
            CodeLang::CAbi => "[LANG:C_ABI]",
            CodeLang::Python => "[LANG:PYTHON]",
            CodeLang::Sql => "[LANG:SQL]",
            CodeLang::Config => "[LANG:CONFIG]",
            CodeLang::Markdown => "[LANG:DOC]",
        }
    }
    fn code_u8(self) -> u8 {
        match self {
            CodeLang::Rust => 1,
            CodeLang::Cuda => 2,
            CodeLang::CAbi => 3,
            CodeLang::Python => 4,
            CodeLang::Sql => 5,
            CodeLang::Config => 6,
            CodeLang::Markdown => 7,
        }
    }
    fn color_hex(self) -> &'static str {
        match self {
            CodeLang::Rust => "#f97316",
            CodeLang::Cuda => "#22c55e",
            CodeLang::CAbi => "#10b981",
            CodeLang::Python => "#a855f7",
            CodeLang::Sql => "#3b82f6",
            CodeLang::Config => "#06b6d4",
            CodeLang::Markdown => "#64748b",
        }
    }
    fn from_ext(ext: &str) -> Option<Self> {
        match ext {
            "rs" => Some(CodeLang::Rust),
            "cu" | "cuh" => Some(CodeLang::Cuda),
            "c" | "h" | "cpp" | "hpp" => Some(CodeLang::CAbi),
            "py" => Some(CodeLang::Python),
            "sql" => Some(CodeLang::Sql),
            "toml" | "json" => Some(CodeLang::Config),
            "md" => Some(CodeLang::Markdown),
            _ => None,
        }
    }
    fn from_tag(s: &str) -> Self {
        match s {
            "[LANG:RUST]" => CodeLang::Rust,
            "[LANG:CUDA]" => CodeLang::Cuda,
            "[LANG:C_ABI]" => CodeLang::CAbi,
            "[LANG:PYTHON]" => CodeLang::Python,
            "[LANG:SQL]" => CodeLang::Sql,
            "[LANG:CONFIG]" => CodeLang::Config,
            _ => CodeLang::Markdown,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum PegState {
    PeggedClean,
    PeggedChanged,
    ImpactedByDep,
    NewUnpegged,
    Deleted,
}

impl PegState {
    fn as_str(self) -> &'static str {
        match self {
            PegState::PeggedClean => "PEGGED_CLEAN",
            PegState::PeggedChanged => "PEGGED_CHANGED",
            PegState::ImpactedByDep => "IMPACTED_BY_DEP",
            PegState::NewUnpegged => "NEW_UNPEGGED",
            PegState::Deleted => "DELETED_MISSING",
        }
    }
    fn from_str(s: &str) -> Self {
        match s {
            "PEGGED_CLEAN" => PegState::PeggedClean,
            "PEGGED_CHANGED" => PegState::PeggedChanged,
            "IMPACTED_BY_DEP" => PegState::ImpactedByDep,
            "NEW_UNPEGGED" => PegState::NewUnpegged,
            _ => PegState::Deleted,
        }
    }
    fn heat_u8(self) -> u8 {
        match self {
            PegState::PeggedClean => 32,
            PegState::NewUnpegged => 120,
            PegState::ImpactedByDep => 190,
            PegState::PeggedChanged => 230,
            PegState::Deleted => 255,
        }
    }
}

#[derive(Debug, Clone)]
struct SymbolInfo {
    name: String,
    line: usize,
    sig: String,
    is_ffi: bool,
}

#[derive(Debug, Clone)]
struct MindNode {
    id: u32,
    rel_path: String,
    module_group: String,
    lang: CodeLang,
    crossplay_tags: Vec<String>,
    symbols: Vec<SymbolInfo>,
    db_tables: Vec<String>,
    raw_refs: Vec<(String, String)>, // (kind, target_hint)
    content_hash: u64,
    pegged_hash: u64,
    peg_state: PegState,
    rules: Vec<String>,
}

#[derive(Debug, Clone)]
struct DepPointer {
    from_node: u32,
    to_node: u32,
    kind: String,
    symbol: String,
    dirty: bool,
}

#[derive(Debug, Clone)]
struct MindGraphDb {
    root: String,
    updated_unix: u64,
    nodes: Vec<MindNode>,
    edges: Vec<DepPointer>,
    missing_refs: Vec<(String, String)>, // (from_file, unresolved_target)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum BreakSeverity {
    Safe,
    CautionImpact,
    WillBreak,
}

impl BreakSeverity {
    fn as_str(self) -> &'static str {
        match self {
            BreakSeverity::Safe => "SAFE",
            BreakSeverity::CautionImpact => "CAUTION_IMPACT",
            BreakSeverity::WillBreak => "WILL_BREAK",
        }
    }
}

#[derive(Debug, Clone)]
struct PreSimHit {
    target_node: String,
    hop_depth: usize,
    wire_kind: String,
    reason: String,
    severity: BreakSeverity,
}

#[derive(Debug, Clone)]
struct PreSimReport {
    planned_file: String,
    added_symbols: Vec<String>,
    removed_symbols: Vec<String>,
    changed_signatures: Vec<(String, String, String)>,
    rule_violations: Vec<String>,
    impacts: Vec<PreSimHit>,
    verdict: BreakSeverity,
}

// ---------------------------------------------------------------------------
// Hashing & Helpers
// ---------------------------------------------------------------------------
fn fnv1a_64(bytes: &[u8]) -> u64 {
    let mut h: u64 = 0xcbf29ce484222325;
    for &b in bytes {
        h ^= b as u64;
        h = h.wrapping_mul(0x100000001b3);
    }
    h
}

fn now_unix() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

fn norm_rel(root: &Path, full: &Path) -> String {
    full.strip_prefix(root)
        .unwrap_or(full)
        .to_string_lossy()
        .replace('\\', "/")
}

fn should_skip_dir(name: &str) -> bool {
    matches!(
        name,
        "target" | ".git" | "__pycache__" | "node_modules" | "build" | "dist" | ".venv" | "venv" | ".idea"
    )
}

fn collect_files(root: &Path, cur: &Path, out: &mut Vec<PathBuf>) {
    let Ok(rd) = fs::read_dir(cur) else { return };
    let mut entries: Vec<PathBuf> = rd.filter_map(|e| e.ok().map(|e| e.path())).collect();
    entries.sort();
    for p in entries {
        if p.is_dir() {
            let name = p.file_name().and_then(|s| s.to_str()).unwrap_or("");
            if !should_skip_dir(name) {
                collect_files(root, &p, out);
            }
        } else if p.is_file() {
            let ext = p.extension().and_then(|s| s.to_str()).unwrap_or("").to_ascii_lowercase();
            if CodeLang::from_ext(&ext).is_some() {
                if let Ok(meta) = fs::metadata(&p) {
                    if meta.len() <= 2_500_000 {
                        out.push(p);
                    }
                }
            }
        }
    }
}

fn ident_prefix(s: &str) -> String {
    s.chars()
        .take_while(|c| c.is_ascii_alphanumeric() || *c == '_')
        .collect()
}

// ---------------------------------------------------------------------------
// Polyglot Code Analyzer (Rust, CUDA, C ABI, Python, SQL, Config)
// ---------------------------------------------------------------------------
fn analyze_source(
    rel_path: &str,
    lang: CodeLang,
    text: &str,
) -> (Vec<SymbolInfo>, Vec<String>, Vec<String>, Vec<(String, String)>, Vec<String>) {
    let mut syms = Vec::new();
    let mut crossplay = BTreeSet::new();
    let mut db_tables = BTreeSet::new();
    let mut refs = Vec::new();
    let mut rules = Vec::new();

    let mut next_is_no_mangle = false;
    let mut has_repr_c = false;

    for (idx, raw_line) in text.lines().enumerate() {
        let lno = idx + 1;
        let line = raw_line.trim();
        if line.is_empty() || line.starts_with("//") || line.starts_with('#') && lang == CodeLang::Python {
            continue;
        }
        if line.contains("#[no_mangle]") {
            next_is_no_mangle = true;
        }
        if line.contains("#[repr(C)]") {
            has_repr_c = true;
        }

        match lang {
            CodeLang::Rust => {
                let is_ffi = next_is_no_mangle || line.contains("extern \"C\"");
                if line.contains("extern \"C\"") {
                    crossplay.insert("[CROSSPLAY:RUST<->C_ABI]".to_string());
                }
                if let Some(rest) = line
                    .strip_prefix("pub extern \"C\" fn ")
                    .or_else(|| line.strip_prefix("pub unsafe extern \"C\" fn "))
                    .or_else(|| line.strip_prefix("pub fn "))
                    .or_else(|| line.strip_prefix("fn "))
                {
                    let name = ident_prefix(rest);
                    if !name.is_empty() {
                        syms.push(SymbolInfo {
                            name,
                            line: lno,
                            sig: line.chars().take(120).collect(),
                            is_ffi,
                        });
                    }
                    next_is_no_mangle = false;
                } else if let Some(rest) = line
                    .strip_prefix("pub struct ")
                    .or_else(|| line.strip_prefix("pub enum "))
                {
                    let name = ident_prefix(rest);
                    if !name.is_empty() {
                        syms.push(SymbolInfo {
                            name,
                            line: lno,
                            sig: line.chars().take(120).collect(),
                            is_ffi: has_repr_c,
                        });
                    }
                }
                if let Some(rest) = line.strip_prefix("mod ").or_else(|| line.strip_prefix("pub mod ")) {
                    let m = ident_prefix(rest);
                    if !m.is_empty() {
                        refs.push(("mod_dep".into(), m));
                    }
                }
                if line.contains("SELECT ") || line.contains("CREATE TABLE ") || line.contains("INSERT INTO ") {
                    crossplay.insert("[CROSSPLAY:RUST<->SQL]".to_string());
                }
            }
            CodeLang::Cuda | CodeLang::CAbi => {
                if line.contains("extern \"C\"") || line.contains("__declspec(dllexport)") {
                    crossplay.insert("[CROSSPLAY:CUDA/C<->FFI_EXPORT]".to_string());
                }
                if line.contains("__global__") || line.contains("__declspec(dllexport)") || (lang == CodeLang::CAbi && line.contains('(') && !line.starts_with("if") && !line.starts_with("for") && !line.starts_with("while") && (line.ends_with('{') || line.ends_with(')'))) {
                    if let Some(pidx) = line.find('(') {
                        let before = line[..pidx].trim();
                        if let Some(tok) = before.split_whitespace().last() {
                            let name = tok.trim_start_matches('*').to_string();
                            if !name.is_empty() && name.chars().all(|c| c.is_ascii_alphanumeric() || c == '_') {
                                syms.push(SymbolInfo {
                                    name,
                                    line: lno,
                                    sig: line.chars().take(120).collect(),
                                    is_ffi: line.contains("extern \"C\"") || line.contains("dllexport") || line.contains("__global__"),
                                });
                            }
                        }
                    }
                }
                if let Some(rest) = line.strip_prefix("#include \"") {
                    if let Some(end) = rest.find('"') {
                        refs.push(("c_include".into(), rest[..end].to_string()));
                    }
                }
            }
            CodeLang::Python => {
                if let Some(rest) = line.strip_prefix("def ").or_else(|| line.strip_prefix("class ")) {
                    let name = ident_prefix(rest);
                    if !name.is_empty() {
                        syms.push(SymbolInfo {
                            name,
                            line: lno,
                            sig: line.chars().take(120).collect(),
                            is_ffi: false,
                        });
                    }
                }
                if let Some(rest) = line.strip_prefix("from ") {
                    let m = ident_prefix(rest);
                    if !m.is_empty() {
                        refs.push(("py_import".into(), m));
                    }
                } else if let Some(rest) = line.strip_prefix("import ") {
                    let m = ident_prefix(rest);
                    if !m.is_empty() {
                        refs.push(("py_import".into(), m));
                    }
                }
                if line.contains("ctypes") || line.contains("CDLL(") || line.contains(".dll") {
                    crossplay.insert("[CROSSPLAY:PYTHON<->NATIVE_DLL]".to_string());
                    for dll_tok in line.split(|c: char| !(c.is_ascii_alphanumeric() || c == '_' || c == '.')) {
                        if dll_tok.ends_with(".dll") {
                            refs.push(("ffi_cdll".into(), dll_tok.to_string()));
                        }
                    }
                }
                if line.contains("sqlite3") || line.contains("CREATE TABLE") {
                    crossplay.insert("[CROSSPLAY:PYTHON<->SQL]".to_string());
                }
            }
            CodeLang::Sql => {
                let up = line.to_ascii_uppercase();
                if let Some(pos) = up.find("CREATE TABLE ") {
                    let rest = &line[pos + 13..].trim();
                    let rest = rest.strip_prefix("IF NOT EXISTS ").unwrap_or(rest).trim();
                    let tbl = ident_prefix(rest);
                    if !tbl.is_empty() {
                        db_tables.insert(tbl.clone());
                        syms.push(SymbolInfo {
                            name: tbl,
                            line: lno,
                            sig: line.chars().take(120).collect(),
                            is_ffi: true,
                        });
                    }
                }
            }
            CodeLang::Config => {
                if rel_path.ends_with("Cargo.toml") {
                    if let Some(rest) = line.strip_prefix("name = \"") {
                        if let Some(end) = rest.find('"') {
                            syms.push(SymbolInfo {
                                name: rest[..end].to_string(),
                                line: lno,
                                sig: line.to_string(),
                                is_ffi: false,
                            });
                        }
                    }
                }
            }
            CodeLang::Markdown => {}
        }
    }

    // Attach automatic typed safety rules based on detected cross-play traits!
    if syms.iter().any(|s| s.is_ffi) && lang == CodeLang::Rust {
        rules.push("RULE[RUST_FFI]: Preserve #[no_mangle] extern \"C\" signatures & #[repr(C)] structs; breaking ABI breaks Python/C callers!".into());
    }
    if crossplay.contains("[CROSSPLAY:PYTHON<->NATIVE_DLL]") {
        rules.push("RULE[PY_CDLL]: Verify ctypes argtypes/restype match native Rust/CUDA DLL exports before editing!".into());
    }
    if lang == CodeLang::Cuda {
        rules.push("RULE[CUDA_SM120]: Keep kernel extern \"C\" entry points ABI-synced with Python/Rust callers.".into());
    }

    (
        syms,
        crossplay.into_iter().collect(),
        db_tables.into_iter().collect(),
        refs,
        rules,
    )
}

fn build_graph(root: &Path, prev_db: Option<&MindGraphDb>, set_peg: bool) -> MindGraphDb {
    let mut files = Vec::new();
    collect_files(root, root, &mut files);

    let mut prev_by_path: HashMap<String, &MindNode> = HashMap::new();
    if let Some(old) = prev_db {
        for n in &old.nodes {
            prev_by_path.insert(n.rel_path.clone(), n);
        }
    }

    let mut nodes = Vec::new();
    let mut seen_paths = HashSet::new();

    for (i, full) in files.iter().enumerate() {
        let rel = norm_rel(root, full);
        let ext = full.extension().and_then(|s| s.to_str()).unwrap_or("").to_ascii_lowercase();
        let Some(lang) = CodeLang::from_ext(&ext) else { continue };
        let Ok(bytes) = fs::read(full) else { continue };
        let hash = fnv1a_64(&bytes);
        let text = String::from_utf8_lossy(&bytes);
        let (symbols, crossplay_tags, db_tables, raw_refs, mut rules) = analyze_source(&rel, lang, &text);
        let module_group = rel.split('/').next().unwrap_or("root").to_string();

        let (pegged_hash, peg_state) = if set_peg {
            (hash, PegState::PeggedClean)
        } else if let Some(old) = prev_by_path.get(&rel) {
            for r in &old.rules {
                if !rules.contains(r) {
                    rules.push(r.clone());
                }
            }
            if old.pegged_hash == hash {
                (old.pegged_hash, PegState::PeggedClean)
            } else {
                (old.pegged_hash, PegState::PeggedChanged)
            }
        } else {
            (0, PegState::NewUnpegged)
        };

        seen_paths.insert(rel.clone());
        nodes.push(MindNode {
            id: i as u32,
            rel_path: rel,
            module_group,
            lang,
            crossplay_tags,
            symbols,
            db_tables,
            raw_refs,
            content_hash: hash,
            pegged_hash,
            peg_state,
            rules,
        });
    }

    // Track deleted/missing pegged files (so Yuri knows honestly when a file vanished!)
    if let Some(old) = prev_db {
        for on in &old.nodes {
            if !seen_paths.contains(&on.rel_path) && on.peg_state != PegState::Deleted {
                let mut ghost = on.clone();
                ghost.id = nodes.len() as u32;
                ghost.peg_state = PegState::Deleted;
                nodes.push(ghost);
            }
        }
    }

    // Index stems, crates, DLL names, and exported symbols for real cross-language pointer resolution
    let mut stem_to_ids: HashMap<String, Vec<u32>> = HashMap::new();
    let mut group_lib_id: HashMap<String, u32> = HashMap::new();
    let mut ffi_sym_to_id: HashMap<String, u32> = HashMap::new();

    for n in &nodes {
        let stem = Path::new(&n.rel_path)
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("")
            .to_string();
        stem_to_ids.entry(stem).or_default().push(n.id);
        if n.rel_path.ends_with("src/lib.rs") || n.rel_path.ends_with("src/main.rs") {
            group_lib_id.insert(n.module_group.clone(), n.id);
            if let Some(short) = n.module_group.strip_prefix("rust_") {
                group_lib_id.insert(format!("drakeyr_{}.dll", short), n.id);
            }
        }
        if n.lang == CodeLang::Cuda {
            let dll_stem = format!("{}.dll", Path::new(&n.rel_path).file_stem().and_then(|s| s.to_str()).unwrap_or(""));
            group_lib_id.insert(dll_stem, n.id);
        }
        for s in &n.symbols {
            if s.is_ffi {
                ffi_sym_to_id.insert(s.name.clone(), n.id);
            }
        }
    }

    let mut edges = Vec::new();
    let mut edge_dedup = HashSet::new();
    let mut missing_refs = Vec::new();

    for n in &nodes {
        for (kind, target) in &n.raw_refs {
            let mut resolved = None;
            if kind == "ffi_cdll" {
                if let Some(&tid) = group_lib_id.get(target) {
                    resolved = Some(tid);
                }
            } else if kind == "py_import" || kind == "mod_dep" {
                if let Some(ids) = stem_to_ids.get(target) {
                    if let Some(&tid) = ids.iter().find(|&&id| id != n.id) {
                        resolved = Some(tid);
                    }
                }
            } else if kind == "c_include" {
                let inc_stem = Path::new(target).file_stem().and_then(|s| s.to_str()).unwrap_or("");
                if let Some(ids) = stem_to_ids.get(inc_stem) {
                    if let Some(&tid) = ids.iter().find(|&&id| id != n.id) {
                        resolved = Some(tid);
                    }
                }
            }
            if let Some(tid) = resolved {
                if tid != n.id && edge_dedup.insert((n.id, tid, kind.clone(), target.clone())) {
                    edges.push(DepPointer {
                        from_node: n.id,
                        to_node: tid,
                        kind: kind.clone(),
                        symbol: target.clone(),
                        dirty: false,
                    });
                }
            } else if kind == "ffi_cdll" || kind == "c_include" {
                missing_refs.push((n.rel_path.clone(), format!("{}:{}", kind, target)));
            }
        }

        // Cross-file FFI symbol call matching (Python/C calling Rust/CUDA FFI exports!)
        if n.lang == CodeLang::Python || n.lang == CodeLang::CAbi {
            let full = root.join(&n.rel_path);
            if let Ok(txt) = fs::read_to_string(&full) {
                for (sym, &tid) in &ffi_sym_to_id {
                    if tid != n.id && sym.len() >= 6 && txt.contains(sym.as_str()) {
                        if edge_dedup.insert((n.id, tid, "ffi_symbol".into(), sym.clone())) {
                            edges.push(DepPointer {
                                from_node: n.id,
                                to_node: tid,
                                kind: "ffi_symbol".into(),
                                symbol: sym.clone(),
                                dirty: false,
                            });
                        }
                    }
                }
            }
        }
    }

    // Propagate dirty/impacted dependency pointers downstream from any PeggedChanged or Deleted node!
    let mut rev_adj: HashMap<u32, Vec<usize>> = HashMap::new();
    for (eidx, e) in edges.iter().enumerate() {
        rev_adj.entry(e.to_node).or_default().push(eidx);
    }
    let mut q = VecDeque::new();
    let mut visited = HashSet::new();
    for n in &nodes {
        if matches!(n.peg_state, PegState::PeggedChanged | PegState::Deleted) {
            q.push_back(n.id);
            visited.insert(n.id);
        }
    }
    while let Some(u) = q.pop_front() {
        if let Some(eidxs) = rev_adj.get(&u) {
            for &ei in eidxs {
                edges[ei].dirty = true;
                let caller = edges[ei].from_node;
                if nodes[caller as usize].peg_state == PegState::PeggedClean {
                    nodes[caller as usize].peg_state = PegState::ImpactedByDep;
                }
                if visited.insert(caller) {
                    q.push_back(caller);
                }
            }
        }
    }

    MindGraphDb {
        root: root.to_string_lossy().to_string(),
        updated_unix: now_unix(),
        nodes,
        edges,
        missing_refs,
    }
}

// ---------------------------------------------------------------------------
// Mental Pre-Sim (`presim`) — Dry-Run Blast-Radius & Break Simulator
// ---------------------------------------------------------------------------
fn run_presim(
    db: &MindGraphDb,
    target_rel: &str,
    proposed_text: Option<&str>,
    remove_sym: Option<&str>,
    change_sig: Option<(&str, &str)>,
) -> Result<PreSimReport, String> {
    let norm_t = target_rel.replace('\\', "/");
    let node = db
        .nodes
        .iter()
        .find(|n| n.rel_path == norm_t || n.rel_path.ends_with(&norm_t))
        .ok_or_else(|| format!("Target '{}' not found in MindGraph DB (file missing or unscanned!)", target_rel))?;

    let old_map: HashMap<&str, &SymbolInfo> = node.symbols.iter().map(|s| (s.name.as_str(), s)).collect();
    let mut added = Vec::new();
    let mut removed = Vec::new();
    let mut changed = Vec::new();
    let mut rule_violations = Vec::new();

    if let Some(txt) = proposed_text {
        let (new_syms, _, _, _, _) = analyze_source(&node.rel_path, node.lang, txt);
        let new_map: HashMap<&str, &SymbolInfo> = new_syms.iter().map(|s| (s.name.as_str(), s)).collect();
        for (name, old_s) in &old_map {
            match new_map.get(name) {
                None => {
                    removed.push((*name).to_string());
                    if old_s.is_ffi {
                        rule_violations.push(format!("VIOLATES FFI RULE: Planned diff deletes exported FFI symbol `{}`!", name));
                    }
                }
                Some(new_s) if new_s.sig != old_s.sig => {
                    changed.push(((*name).to_string(), old_s.sig.clone(), new_s.sig.clone()));
                    if old_s.is_ffi {
                        rule_violations.push(format!("VIOLATES FFI RULE: Planned diff alters FFI signature of `{}`!", name));
                    }
                }
                _ => {}
            }
        }
        for name in new_map.keys() {
            if !old_map.contains_key(name) {
                added.push((*name).to_string());
            }
        }
    }
    if let Some(rsym) = remove_sym {
        removed.push(rsym.to_string());
        if old_map.get(rsym).map(|s| s.is_ffi).unwrap_or(false) {
            rule_violations.push(format!("VIOLATES FFI RULE: Removing `extern \"C\"` export `{}` breaks native callers!", rsym));
        }
    }
    if let Some((csym, nsig)) = change_sig {
        let osig = old_map.get(csym).map(|s| s.sig.clone()).unwrap_or_else(|| "<unknown>".into());
        changed.push((csym.to_string(), osig, nsig.to_string()));
        if old_map.get(csym).map(|s| s.is_ffi).unwrap_or(false) {
            rule_violations.push(format!("VIOLATES FFI RULE: Changing ABI signature of `{}` requires updating bindings!", csym));
        }
    }

    let broken_syms: HashSet<&str> = removed
        .iter()
        .map(|s| s.as_str())
        .chain(changed.iter().map(|(s, _, _)| s.as_str()))
        .collect();

    // Cross-language BFS downstream from `node.id`
    let mut rev_adj: HashMap<u32, Vec<&DepPointer>> = HashMap::new();
    for e in &db.edges {
        rev_adj.entry(e.to_node).or_default().push(e);
    }

    let mut impacts = Vec::new();
    let mut visited = HashSet::new();
    let mut q = VecDeque::new();
    visited.insert(node.id);
    q.push_back((node.id, 0usize));

    while let Some((cur, depth)) = q.pop_front() {
        if let Some(incoming) = rev_adj.get(&cur) {
            for e in incoming {
                let caller = &db.nodes[e.from_node as usize];
                let exact_sym_hit = broken_syms.contains(e.symbol.as_str());
                let is_ffi_wire = e.kind == "ffi_symbol" || e.kind == "ffi_cdll";
                let sev = if exact_sym_hit || (depth == 0 && is_ffi_wire && !broken_syms.is_empty()) {
                    BreakSeverity::WillBreak
                } else {
                    BreakSeverity::CautionImpact
                };
                let reason = if exact_sym_hit {
                    format!("Direct `{}` wire binds broken/changed symbol `{}`!", e.kind, e.symbol)
                } else if is_ffi_wire && !broken_syms.is_empty() {
                    format!("Native FFI wire `{}` ({}) depends on modified binary `{}`", e.kind, e.symbol, node.rel_path)
                } else {
                    format!("Transitive hop-{} dependency via `{}` ({})", depth + 1, e.kind, e.symbol)
                };
                impacts.push(PreSimHit {
                    target_node: caller.rel_path.clone(),
                    hop_depth: depth + 1,
                    wire_kind: e.kind.clone(),
                    reason,
                    severity: sev,
                });
                if visited.insert(e.from_node) {
                    q.push_back((e.from_node, depth + 1));
                }
            }
        }
    }

    let verdict = if !rule_violations.is_empty() || impacts.iter().any(|h| h.severity == BreakSeverity::WillBreak) {
        BreakSeverity::WillBreak
    } else if !impacts.is_empty() {
        BreakSeverity::CautionImpact
    } else {
        BreakSeverity::Safe
    };

    Ok(PreSimReport {
        planned_file: node.rel_path.clone(),
        added_symbols: added,
        removed_symbols: removed,
        changed_signatures: changed,
        rule_violations,
        impacts,
        verdict,
    })
}

// ---------------------------------------------------------------------------
// Simple Line-Oriented Self-Contained DB Persistence (Zero External Crates!)
// ---------------------------------------------------------------------------
fn esc(s: &str) -> String {
    s.replace('\\', "\\\\").replace('\t', "\\t").replace('\n', "\\n").replace('|', "\\p")
}
fn unesc(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    let mut chars = s.chars();
    while let Some(c) = chars.next() {
        if c == '\\' {
            match chars.next() {
                Some('t') => out.push('\t'),
                Some('n') => out.push('\n'),
                Some('p') => out.push('|'),
                Some('\\') => out.push('\\'),
                Some(o) => out.push(o),
                None => {}
            }
        } else {
            out.push(c);
        }
    }
    out
}

fn save_db(path: &Path, db: &MindGraphDb) -> std::io::Result<()> {
    if let Some(p) = path.parent() {
        let _ = fs::create_dir_all(p);
    }
    let mut out = String::new();
    out.push_str(&format!("HDR\t{}\t{}\n", esc(&db.root), db.updated_unix));
    for n in &db.nodes {
        let syms: Vec<String> = n
            .symbols
            .iter()
            .map(|s| format!("{}:{}:{}:{}", esc(&s.name), s.line, if s.is_ffi { 1 } else { 0 }, esc(&s.sig)))
            .collect();
        let xp: Vec<String> = n.crossplay_tags.iter().map(|s| esc(s)).collect();
        let dt: Vec<String> = n.db_tables.iter().map(|s| esc(s)).collect();
        let rl: Vec<String> = n.rules.iter().map(|s| esc(s)).collect();
        out.push_str(&format!(
            "NODE\t{}\t{}\t{}\t{}\t{:016x}\t{:016x}\t{}\t{}\t{}\t{}\t{}\n",
            n.id,
            esc(&n.rel_path),
            esc(&n.module_group),
            n.lang.tag(),
            n.content_hash,
            n.pegged_hash,
            n.peg_state.as_str(),
            xp.join("|"),
            dt.join("|"),
            rl.join("|"),
            syms.join("|"),
        ));
    }
    for e in &db.edges {
        out.push_str(&format!(
            "EDGE\t{}\t{}\t{}\t{}\t{}\n",
            e.from_node,
            e.to_node,
            esc(&e.kind),
            esc(&e.symbol),
            if e.dirty { 1 } else { 0 }
        ));
    }
    for (f, t) in &db.missing_refs {
        out.push_str(&format!("MISS\t{}\t{}\n", esc(f), esc(t)));
    }
    fs::write(path, out)
}

fn load_db(path: &Path) -> Result<MindGraphDb, String> {
    let txt = fs::read_to_string(path).map_err(|e| format!("read {}: {}", path.display(), e))?;
    let mut db = MindGraphDb {
        root: String::new(),
        updated_unix: 0,
        nodes: Vec::new(),
        edges: Vec::new(),
        missing_refs: Vec::new(),
    };
    for line in txt.lines() {
        let cols: Vec<&str> = line.split('\t').collect();
        match cols.first().copied() {
            Some("HDR") if cols.len() >= 3 => {
                db.root = unesc(cols[1]);
                db.updated_unix = cols[2].parse().unwrap_or(0);
            }
            Some("NODE") if cols.len() >= 12 => {
                let split_pipe = |s: &str| -> Vec<String> {
                    if s.is_empty() { Vec::new() } else { s.split('|').map(unesc).collect() }
                };
                let mut symbols = Vec::new();
                if !cols[11].is_empty() {
                    for chunk in cols[11].split('|') {
                        let p: Vec<&str> = chunk.splitn(4, ':').collect();
                        if p.len() == 4 {
                            symbols.push(SymbolInfo {
                                name: unesc(p[0]),
                                line: p[1].parse().unwrap_or(1),
                                is_ffi: p[2] == "1",
                                sig: unesc(p[3]),
                            });
                        }
                    }
                }
                db.nodes.push(MindNode {
                    id: cols[1].parse().unwrap_or(0),
                    rel_path: unesc(cols[2]),
                    module_group: unesc(cols[3]),
                    lang: CodeLang::from_tag(cols[4]),
                    content_hash: u64::from_str_radix(cols[5], 16).unwrap_or(0),
                    pegged_hash: u64::from_str_radix(cols[6], 16).unwrap_or(0),
                    peg_state: PegState::from_str(cols[7]),
                    crossplay_tags: split_pipe(cols[8]),
                    db_tables: split_pipe(cols[9]),
                    raw_refs: Vec::new(),
                    rules: split_pipe(cols[10]),
                    symbols,
                });
            }
            Some("EDGE") if cols.len() >= 6 => {
                db.edges.push(DepPointer {
                    from_node: cols[1].parse().unwrap_or(0),
                    to_node: cols[2].parse().unwrap_or(0),
                    kind: unesc(cols[3]),
                    symbol: unesc(cols[4]),
                    dirty: cols[5] == "1",
                });
            }
            Some("MISS") if cols.len() >= 3 => {
                db.missing_refs.push((unesc(cols[1]), unesc(cols[2])));
            }
            _ => {}
        }
    }
    Ok(db)
}

// ---------------------------------------------------------------------------
// 2D Visual Blueprint HTML + NVENC-Ready 3-Plane 2D YUV444 Tile Exporter (0% 3D!)
// ---------------------------------------------------------------------------
fn build_2d_yuv_tile_bytes(db: &MindGraphDb, presim: Option<&PreSimReport>) -> Vec<u8> {
    // 256x256 3-plane 2D visual tile (196,608 B -> fits directly into Blackwell NVENC hardware!)
    // Y-plane: Node existence + adjacency density | U-plane: Language/Cross-Play pin ID | V-plane: Peg/PreSim heat!
    const W: usize = 256;
    const H: usize = 256;
    let mut y = vec![16u8; W * H];
    let mut u = vec![128u8; W * H];
    let mut v = vec![128u8; W * H];

    let presim_hits: HashMap<&str, BreakSeverity> = presim
        .map(|p| p.impacts.iter().map(|h| (h.target_node.as_str(), h.severity)).collect())
        .unwrap_or_default();

    for (i, n) in db.nodes.iter().enumerate().take(W) {
        let row = (i * 6) % 192;
        let col = ((i * 19) % (W - 8)) + 4;
        let y_val = (64 + (n.symbols.len().min(30) * 6)) as u8;
        let u_val = n.lang.code_u8().saturating_mul(28).saturating_add(if n.crossplay_tags.is_empty() { 0 } else { 40 });
        let mut v_val = n.peg_state.heat_u8();
        if let Some(ps) = presim {
            if n.rel_path == ps.planned_file {
                v_val = 250;
            } else if let Some(&sev) = presim_hits.get(n.rel_path.as_str()) {
                v_val = if sev == BreakSeverity::WillBreak { 255 } else { 210 };
            }
        }
        for dy in 0..5 {
            for dx in 0..5 {
                let idx = ((row + dy) % 192) * W + ((col + dx) % W);
                y[idx] = y_val;
                u[idx] = u_val;
                v[idx] = v_val;
            }
        }
    }
    // Encode dependency adjacency directly onto Y-plane lower strip (rows 192..256)
    for e in &db.edges {
        let r = 192 + ((e.from_node as usize) % 64);
        let c = (e.to_node as usize) % W;
        y[r * W + c] = 240;
        if e.dirty {
            v[r * W + c] = 255;
        }
    }

    let mut buf = Vec::with_capacity(W * H * 3);
    buf.extend_from_slice(&y);
    buf.extend_from_slice(&u);
    buf.extend_from_slice(&v);
    buf
}

fn render_2d_yuv_tile(db: &MindGraphDb, out_yuv: &Path, presim: Option<&PreSimReport>) -> std::io::Result<()> {
    fs::write(out_yuv, build_2d_yuv_tile_bytes(db, presim))
}

fn render_2d_nvenc_tile(db: &MindGraphDb, out_h265: &Path, presim: Option<&PreSimReport>) -> std::io::Result<(usize, bool)> {
    let raw = build_2d_yuv_tile_bytes(db, presim);
    if let Some(bs) = try_nvenc_encode_256(&raw, false, 18) {
        fs::write(out_h265, &bs)?;
        Ok((bs.len(), true))
    } else {
        fs::write(out_h265, &raw)?;
        Ok((raw.len(), false))
    }
}

fn html_esc(s: &str) -> String {
    s.replace('&', "&amp;").replace('<', "&lt;").replace('>', "&gt;").replace('"', "&quot;")
}

fn render_2d_blueprint_html(db: &MindGraphDb, out_html: &Path, presim: Option<&PreSimReport>) -> std::io::Result<()> {
    let mut by_group: BTreeMap<&str, Vec<&MindNode>> = BTreeMap::new();
    for n in &db.nodes {
        by_group.entry(n.module_group.as_str()).or_default().push(n);
    }

    let mut coords: HashMap<u32, (i32, i32)> = HashMap::new();
    let mut gx = 40i32;
    let mut max_y = 600i32;
    for nodes in by_group.values() {
        let mut gy = 70i32;
        for n in nodes {
            coords.insert(n.id, (gx, gy));
            gy += 108;
            if gy + 120 > max_y { max_y = gy + 120; }
        }
        gx += 280;
    }
    let svg_w = (gx + 100).max(1200);

    let presim_hits: HashMap<&str, BreakSeverity> = presim
        .map(|p| p.impacts.iter().map(|h| (h.target_node.as_str(), h.severity)).collect())
        .unwrap_or_default();

    let mut edges_svg = String::new();
    for e in &db.edges {
        if let (Some(&(x1, y1)), Some(&(x2, y2))) = (coords.get(&e.from_node), coords.get(&e.to_node)) {
            let mx = (x1 + x2) / 2;
            let color = if e.dirty { "#ef4444" } else if e.kind.starts_with("ffi") { "#f59e0b" } else { "#38bdf8" };
            let dash = if e.kind.starts_with("ffi") { " stroke-dasharray=\"6,3\"" } else { "" };
            edges_svg.push_str(&format!(
                "<path d=\"M {} {} C {} {}, {} {}, {} {}\" fill=\"none\" stroke=\"{}\" stroke-width=\"{}\"{} opacity=\"0.85\"><title>{} -> {} ({}: {})</title></path>\n",
                x1 + 230, y1 + 38, mx, y1 + 38, mx, y2 + 38, x2, y2 + 38, color, if e.dirty { 3 } else { 2 }, dash,
                html_esc(&db.nodes[e.from_node as usize].rel_path),
                html_esc(&db.nodes[e.to_node as usize].rel_path),
                html_esc(&e.kind), html_esc(&e.symbol)
            ));
        }
    }

    let mut nodes_svg = String::new();
    for n in &db.nodes {
        let &(x, y) = coords.get(&n.id).unwrap_or(&(40, 40));
        let mut border = match n.peg_state {
            PegState::PeggedClean => "#22c55e",
            PegState::PeggedChanged => "#eab308",
            PegState::ImpactedByDep => "#f97316",
            PegState::NewUnpegged => "#38bdf8",
            PegState::Deleted => "#ef4444",
        };
        let mut badge = n.peg_state.as_str().to_string();
        if let Some(ps) = presim {
            if n.rel_path == ps.planned_file {
                border = "#ec4899";
                badge = "PLANNED_DIFF".into();
            } else if let Some(&sev) = presim_hits.get(n.rel_path.as_str()) {
                border = if sev == BreakSeverity::WillBreak { "#ef4444" } else { "#f59e0b" };
                badge = format!("PRESIM:{}", sev.as_str());
            }
        }
        let short_name = Path::new(&n.rel_path).file_name().and_then(|s| s.to_str()).unwrap_or(&n.rel_path);
        let title_tip = format!(
            "{} | {} | {} | syms={} | crossplay={}",
            n.rel_path, n.lang.tag(), badge, n.symbols.len(), n.crossplay_tags.join(",")
        );
        nodes_svg.push_str(&format!(
            "<g transform=\"translate({},{})\"><title>{}</title>\
            <rect width=\"230\" height=\"82\" rx=\"8\" fill=\"#111827\" stroke=\"{}\" stroke-width=\"2.5\"/>\
            <rect width=\"230\" height=\"22\" rx=\"8\" fill=\"{}\" opacity=\"0.88\"/>\
            <text x=\"10\" y=\"15\" fill=\"#fff\" font-size=\"11\" font-weight=\"700\">{}</text>\
            <text x=\"10\" y=\"42\" fill=\"#f8fafc\" font-size=\"12\" font-weight=\"600\">{}</text>\
            <text x=\"10\" y=\"59\" fill=\"#94a3b8\" font-size=\"10\">{} | {} syms</text>\
            <text x=\"10\" y=\"74\" fill=\"{}\" font-size=\"10\" font-weight=\"700\">{}</text></g>\n",
            x, y, html_esc(&title_tip), border, n.lang.color_hex(),
            html_esc(n.lang.tag()), html_esc(short_name),
            html_esc(&n.module_group), n.symbols.len(), border, html_esc(&badge)
        ));
    }

    let presim_banner = if let Some(ps) = presim {
        format!(
            "<div style=\"padding:10px 16px;background:#1e293b;border-left:4px solid {};margin:8px 16px;border-radius:6px\"><b>MENTAL PRE-SIM ({})</b> on <code>{}</code> | removed={:?} | impacts={} | rules_hit={}</div>",
            if ps.verdict == BreakSeverity::WillBreak { "#ef4444" } else { "#22c55e" },
            ps.verdict.as_str(), html_esc(&ps.planned_file), ps.removed_symbols, ps.impacts.len(), ps.rule_violations.len()
        )
    } else {
        String::new()
    };

    let html = format!(
        "<!doctype html><html><head><meta charset=\"utf-8\"><title>Drakeyr 2D Visual MindGraph (Zero-3D Blueprint)</title>\
        <style>body{{margin:0;background:#0b1120;color:#e2e8f0;font-family:ui-monospace,Consolas,monospace;}}\
        header{{padding:12px 18px;background:#0f172a;border-bottom:1px solid #1e293b;display:flex;gap:18px;align-items:center;}}\
        svg{{display:block;background:radial-gradient(#1e293b 1px, transparent 1px);background-size:20px 20px;}}</style></head>\
        <body><header><b>DRAKEYR 2D MINDGRAPH BLUEPRINT (0% 3D / NVENC-READY)</b>\
        <span>Root: <code>{}</code></span><span>Nodes: {} | Dep Pointers: {} | Missing Refs: {}</span></header>{}\
        <div style=\"overflow:auto\"><svg width=\"{}\" height=\"{}\">{}{}</svg></div></body></html>",
        html_esc(&db.root), db.nodes.len(), db.edges.len(), db.missing_refs.len(), presim_banner, svg_w, max_y, edges_svg, nodes_svg
    );
    fs::write(out_html, html)
}

// ---------------------------------------------------------------------------
// Compact <MIND_STATE> Grounding Packet for Yuri-3B
// ---------------------------------------------------------------------------
fn format_grounding_packet(db: &MindGraphDb, query: &str, presim: Option<&PreSimReport>) -> String {
    let q_lower = query.to_ascii_lowercase();
    let q_terms: Vec<&str> = q_lower
        .split(|c: char| !c.is_ascii_alphanumeric() && c != '_')
        .filter(|s| s.len() >= 3)
        .collect();

    let mut scored: Vec<(usize, &MindNode)> = db
        .nodes
        .iter()
        .map(|n| {
            let mut s = 0usize;
            let hay = format!(
                "{} {} {} {}",
                n.rel_path,
                n.module_group,
                n.crossplay_tags.join(" "),
                n.symbols.iter().map(|x| x.name.as_str()).collect::<Vec<_>>().join(" ")
            )
            .to_ascii_lowercase();
            for t in &q_terms {
                if hay.contains(t) { s += 3; }
            }
            if n.peg_state != PegState::PeggedClean { s += 5; }
            (s, n)
        })
        .collect();
    scored.sort_by(|a, b| b.0.cmp(&a.0).then(a.1.id.cmp(&b.1.id)));

    let top_nodes: Vec<&MindNode> = scored.into_iter().take(10).map(|(_, n)| n).collect();
    let top_ids: HashSet<u32> = top_nodes.iter().map(|n| n.id).collect();

    let mut out = String::new();
    out.push_str("<MIND_STATE>\n");
    out.push_str(&format!(
        "REPO: {} | TOTAL_NODES={} | DEP_POINTERS={} | MISSING_REFS={}\n",
        db.root, db.nodes.len(), db.edges.len(), db.missing_refs.len()
    ));
    out.push_str("NODES:\n");
    for n in &top_nodes {
        let syms: Vec<String> = n
            .symbols
            .iter()
            .take(5)
            .map(|s| format!("{}:L{}{}", s.name, s.line, if s.is_ffi { "[FFI]" } else { "" }))
            .collect();
        out.push_str(&format!(
            "  - {} {} [{}] hash={:08x} xp=[{}] syms=[{}]\n",
            n.rel_path,
            n.lang.tag(),
            n.peg_state.as_str(),
            (n.content_hash >> 32) as u32,
            n.crossplay_tags.join(","),
            syms.join(", ")
        ));
        for r in &n.rules {
            out.push_str(&format!("      {}\n", r));
        }
    }
    out.push_str("DEPENDENCY_POINTERS:\n");
    for e in &db.edges {
        if top_ids.contains(&e.from_node) || top_ids.contains(&e.to_node) || e.dirty {
            out.push_str(&format!(
                "  - {} --[{}::{}]--> {}{}\n",
                db.nodes[e.from_node as usize].rel_path,
                e.kind,
                e.symbol,
                db.nodes[e.to_node as usize].rel_path,
                if e.dirty { " [DIRTY_WIRE]" } else { "" }
            ));
        }
    }
    if !db.missing_refs.is_empty() {
        out.push_str("MISSING_POINTERS:\n");
        for (f, t) in db.missing_refs.iter().take(6) {
            out.push_str(&format!("  - {} references MISSING target {}\n", f, t));
        }
    }
    if let Some(ps) = presim {
        out.push_str(&format!(
            "PRESIM_VERDICT: {} on {} | removed={:?} | changed_sigs={}\n",
            ps.verdict.as_str(), ps.planned_file, ps.removed_symbols, ps.changed_signatures.len()
        ));
        for rv in &ps.rule_violations {
            out.push_str(&format!("  ! {}\n", rv));
        }
        for hit in &ps.impacts {
            out.push_str(&format!(
                "  -> [{}] hop={} {} ({}): {}\n",
                hit.severity.as_str(), hit.hop_depth, hit.target_node, hit.wire_kind, hit.reason
            ));
        }
    }
    out.push_str("</MIND_STATE>\n");
    out
}

// ---------------------------------------------------------------------------
// Live Interactive 2D Blueprint Co-Op HTTP Server (`serve` subcommand, 0% 3D!)
// ---------------------------------------------------------------------------
fn json_esc(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 2);
    out.push('"');
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => out.push_str(&format!("\\u{:04x}", c as u32)),
            c => out.push(c),
        }
    }
    out.push('"');
    out
}

fn db_to_json(db: &MindGraphDb) -> String {
    let mut j = String::from("{\"root\":");
    j.push_str(&json_esc(&db.root));
    j.push_str(&format!(",\"updated\":{},\"nodes\":[", db.updated_unix));
    for (i, n) in db.nodes.iter().enumerate() {
        if i > 0 { j.push(','); }
        let syms: Vec<String> = n.symbols.iter().map(|s| {
            format!("{{\"name\":{},\"line\":{},\"ffi\":{},\"sig\":{}}}", json_esc(&s.name), s.line, s.is_ffi, json_esc(&s.sig))
        }).collect();
        let xp: Vec<String> = n.crossplay_tags.iter().map(|s| json_esc(s)).collect();
        let rl: Vec<String> = n.rules.iter().map(|s| json_esc(s)).collect();
        let dt: Vec<String> = n.db_tables.iter().map(|s| json_esc(s)).collect();
        j.push_str(&format!(
            "{{\"id\":{},\"path\":{},\"group\":{},\"lang\":{},\"color\":{},\"peg\":{},\"hash\":\"{:016x}\",\"xp\":[{}],\"tables\":[{}],\"rules\":[{}],\"syms\":[{}]}}",
            n.id, json_esc(&n.rel_path), json_esc(&n.module_group), json_esc(n.lang.tag()),
            json_esc(n.lang.color_hex()), json_esc(n.peg_state.as_str()), n.content_hash,
            xp.join(","), dt.join(","), rl.join(","), syms.join(",")
        ));
    }
    j.push_str("],\"edges\":[");
    for (i, e) in db.edges.iter().enumerate() {
        if i > 0 { j.push(','); }
        j.push_str(&format!(
            "{{\"from\":{},\"to\":{},\"kind\":{},\"sym\":{},\"dirty\":{}}}",
            e.from_node, e.to_node, json_esc(&e.kind), json_esc(&e.symbol), e.dirty
        ));
    }
    j.push_str("],\"missing\":[");
    for (i, (f, t)) in db.missing_refs.iter().enumerate() {
        if i > 0 { j.push(','); }
        j.push_str(&format!("{{\"from\":{},\"target\":{}}}", json_esc(f), json_esc(t)));
    }
    j.push_str("]}");
    j
}

fn presim_to_json(rep: &PreSimReport) -> String {
    let rvs: Vec<String> = rep.rule_violations.iter().map(|s| json_esc(s)).collect();
    let hits: Vec<String> = rep.impacts.iter().map(|h| {
        format!(
            "{{\"target\":{},\"hop\":{},\"wire\":{},\"severity\":{},\"reason\":{}}}",
            json_esc(&h.target_node), h.hop_depth, json_esc(&h.wire_kind),
            json_esc(h.severity.as_str()), json_esc(&h.reason)
        )
    }).collect();
    format!(
        "{{\"verdict\":{},\"file\":{},\"rules\":[{}],\"impacts\":[{}]}}",
        json_esc(rep.verdict.as_str()), json_esc(&rep.planned_file), rvs.join(","), hits.join(",")
    )
}

fn url_decode(s: &str) -> String {
    let bytes = s.as_bytes();
    let mut out = Vec::with_capacity(bytes.len());
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == b'+' {
            out.push(b' ');
            i += 1;
        } else if bytes[i] == b'%' && i + 2 < bytes.len() {
            if let Ok(hex) = std::str::from_utf8(&bytes[i + 1..i + 3]) {
                if let Ok(v) = u8::from_str_radix(hex, 16) {
                    out.push(v);
                    i += 3;
                    continue;
                }
            }
            out.push(bytes[i]);
            i += 1;
        } else {
            out.push(bytes[i]);
            i += 1;
        }
    }
    String::from_utf8_lossy(&out).to_string()
}

fn parse_form(body: &str) -> HashMap<String, String> {
    let mut m = HashMap::new();
    for pair in body.split('&') {
        if let Some((k, v)) = pair.split_once('=') {
            m.insert(url_decode(k), url_decode(v));
        }
    }
    m
}

fn proxy_active_think(
    yuri_port: u16,
    db_p: &Path,
    packet: &str,
    question: &str,
    presim_target: &str,
    presim_sym: &str,
) -> String {
    let Ok(mut st) = TcpStream::connect(("127.0.0.1", yuri_port)) else {
        return format!(
            "{{\"ok\":false,\"final_output\":\"Yuri Unified Cortex is not running on 127.0.0.1:{}. Start yuri_unified_cortex.py --serve --port {}!\",\"plan_graph\":{{\"nodes\":[],\"edges\":[]}},\"active_steps\":[],\"verifications\":[],\"rewinds\":[]}}",
            yuri_port, yuri_port
        );
    };
    let _ = st.set_read_timeout(Some(Duration::from_secs(120)));
    let body = format!(
        "{{\"query\":{},\"mind_state\":{},\"db_path\":{},\"presim_target\":{},\"presim_remove_sym\":{},\"max_rewinds\":2,\"max_tokens\":384}}",
        json_esc(question),
        json_esc(packet),
        json_esc(&db_p.to_string_lossy()),
        json_esc(presim_target),
        json_esc(presim_sym)
    );
    let req = format!(
        "POST /v1/active-think HTTP/1.1\r\nHost: 127.0.0.1:{}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
        yuri_port,
        body.len(),
        body
    );
    if st.write_all(req.as_bytes()).is_err() {
        return "{\"ok\":false,\"final_output\":\"Failed sending request to Yuri Cortex.\",\"plan_graph\":{\"nodes\":[],\"edges\":[]},\"active_steps\":[],\"verifications\":[],\"rewinds\":[]}".into();
    }
    let mut raw = Vec::new();
    let _ = st.read_to_end(&mut raw);
    let text = String::from_utf8_lossy(&raw).to_string();
    let payload = text.split("\r\n\r\n").nth(1).unwrap_or(&text).trim().to_string();
    if payload.starts_with('{') && payload.contains("\"plan_graph\"") {
        return payload;
    }
    format!(
        "{{\"ok\":true,\"final_output\":{},\"plan_graph\":{{\"nodes\":[],\"edges\":[]}},\"active_steps\":[],\"verifications\":[],\"rewinds\":[]}}",
        json_esc(&payload)
    )
}

fn proxy_cortex_simple(yuri_port: u16, method: &str, path: &str, json_body: Option<&str>) -> String {
    let Ok(mut st) = TcpStream::connect(("127.0.0.1", yuri_port)) else {
        return "{\"error\":\"Yuri Cortex not running\"}".into();
    };
    let _ = st.set_read_timeout(Some(Duration::from_secs(90)));
    let req = if let Some(b) = json_body {
        format!(
            "{} {} HTTP/1.1\r\nHost: 127.0.0.1:{}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
            method, path, yuri_port, b.len(), b
        )
    } else {
        format!(
            "{} {} HTTP/1.1\r\nHost: 127.0.0.1:{}\r\nConnection: close\r\n\r\n",
            method, path, yuri_port
        )
    };
    if st.write_all(req.as_bytes()).is_err() {
        return "{\"error\":\"write failed\"}".into();
    }
    let mut raw = Vec::new();
    let _ = st.read_to_end(&mut raw);
    let text = String::from_utf8_lossy(&raw).to_string();
    text.split("\r\n\r\n").nth(1).unwrap_or(&text).trim().to_string()
}

fn query_droom_status(droom_dir: &Path) -> String {
    let mut exe = env::current_exe()
        .ok()
        .and_then(|p| p.parent().map(|d| d.join("drakeyr_droom.exe")))
        .unwrap_or_else(|| PathBuf::from("drakeyr_droom.exe"));
    if !exe.exists() {
        exe = PathBuf::from(r"C:\Users\neoga\Desktop\Qwen4-35B-DIY\distill-2b\drakeyr_droom.exe");
    }
    std::process::Command::new(&exe)
        .args(["status", "--dir", &droom_dir.to_string_lossy()])
        .output()
        .ok()
        .and_then(|o| String::from_utf8(o.stdout).ok())
        .filter(|s| s.trim_start().starts_with('{'))
        .unwrap_or_else(|| "{\"total_rooms\":0,\"keyframes\":0,\"rooms\":[],\"recent_tracks\":[]}".into())
}

const COOP_UI_HTML: &str = r##"<!doctype html><html><head><meta charset="utf-8"><title>Drakeyr Live 2D Blueprint + Active Action Graph Co-Op</title>
<style>
*{box-sizing:border-box}body{margin:0;background:#0b1120;color:#e2e8f0;font-family:ui-monospace,Consolas,monospace;display:flex;flex-direction:column;height:100vh}
header{padding:10px 14px;background:#0f172a;border-bottom:1px solid #1e293b;display:flex;gap:10px;align-items:center;flex-wrap:wrap}
button{background:#1e293b;color:#f8fafc;border:1px solid #334155;padding:6px 11px;border-radius:6px;cursor:pointer;font-family:inherit;font-size:12px}
button:hover{background:#334155}button.accent{background:#2563eb;border-color:#3b82f6}button.warn{background:#991b1b;border-color:#ef4444}
main{flex:1;display:flex;overflow:hidden}
#leftCol{flex:1;display:flex;flex-direction:column;overflow:hidden}
#planBar{height:155px;background:#080d1a;border-bottom:1px solid #1e293b;padding:6px 12px;overflow-x:auto;overflow-y:hidden}
#canvasWrap{flex:1;overflow:auto;position:relative;background:radial-gradient(#1e293b 1px,transparent 1px);background-size:20px 20px}
#side{width:440px;background:#0f172a;border-left:1px solid #1e293b;padding:12px;overflow:auto;display:flex;flex-direction:column;gap:10px}
input,textarea{width:100%;background:#1e293b;color:#f8fafc;border:1px solid #334155;border-radius:5px;padding:6px;font-family:inherit;font-size:12px}
.box{background:#111827;border:1px solid #1e293b;border-radius:8px;padding:10px}
.tag{display:inline-block;padding:2px 6px;border-radius:4px;font-size:10px;margin:2px;background:#1e293b}
.tabs{display:flex;gap:4px;margin-top:8px;flex-wrap:wrap}
.tab{padding:4px 8px;font-size:11px;border-radius:5px;background:#1e293b;border:1px solid #334155;cursor:pointer}
.tab.on{background:#2563eb;border-color:#60a5fa;color:#fff}
pre{white-space:pre-wrap;font-size:11px;background:#020617;padding:8px;border-radius:6px;max-height:220px;overflow:auto;margin:6px 0 0 0}
.stepCard{background:#020617;border-left:3px solid #38bdf8;padding:6px 8px;margin-top:6px;border-radius:4px;font-size:11px}
.stepCard.ok{border-color:#22c55e}.stepCard.rw{border-color:#ef4444}
</style></head><body>
<header>
  <b>DRAKEYR 2D BLUEPRINT + ACTIVE ACTION GRAPH (0% 3D / NVENC)</b>
  <button class="accent" onclick="doSync(false)">Sync Live</button>
  <button onclick="doSync(true)">Re-Peg Baseline</button>
  <button onclick="loadDroom()">Refresh .droom</button>
  <span id="stats" style="font-size:12px;color:#94a3b8">Loading...</span>
</header>
<main>
  <div id="leftCol">
    <div id="planBar">
      <div style="font-size:11px;color:#94a3b8;margin-bottom:4px"><b>PLANNED ACTION GRAPH (Live Active-Think + Early-Trajectory NVENC/NVDEC Rewind DAG)</b> <span id="planMeta"></span></div>
      <svg id="planSvg" width="1200" height="115"></svg>
    </div>
    <div id="canvasWrap"><svg id="svg" width="1600" height="900"></svg></div>
  </div>
  <div id="side">
    <div class="box"><b>Ask Yuri Unified Cortex (Active Think + Plan Graph + Early Rewind)</b>
      <textarea id="yuriQ" rows="2" placeholder="Ask Yuri to analyze, code, or dry-run a change on the selected module..."></textarea>
      <div style="display:flex;gap:6px;margin-top:6px">
        <button class="accent" style="flex:1" onclick="doAskYuri()">Run Active Think</button>
        <button onclick="doAskYuri(true)">+ Pre-Sim Selected</button>
      </div>
      <div class="tabs">
        <span class="tab on" id="t_final" onclick="setTab('final')">1. Final Output</span>
        <span class="tab" id="t_steps" onclick="setTab('steps')">2. Active Steps</span>
        <span class="tab" id="t_rewind" onclick="setTab('rewind')">3. Verify &amp; Rewind</span>
        <span class="tab" id="t_telem" onclick="setTab('telem')">4. NVENC / .droom</span>
      </div>
      <div id="yuriPanel"><pre>Ready. Ask Yuri to see her live Planned Action Graph, NVENC 4vcache checkpoints, Early Rewinds, and clean Final Output.</pre></div>
    </div>
    <div class="box"><b>Selected Repo Node</b><div id="nodeInfo" style="margin-top:6px;font-size:12px;color:#94a3b8">Click any node on the 2D Blueprint graph.</div></div>
    <div class="box"><b>Mental Pre-Sim (Dry-Run Break Check)</b>
      <input id="simSym" placeholder="Symbol to test removing (e.g. afp_analyze_frame)" style="margin-top:6px"/>
      <button class="warn" style="margin-top:6px;width:100%" onclick="doPreSim()">Run Mental Pre-Sim</button>
      <pre id="simOut">No simulation run yet.</pre>
    </div>
    <div class="box"><b>Live MindScape Instant-Learn (NVENC + Brain 2 RLS, 0 Drift!)</b>
      <input id="msConcept" placeholder="Concept ID (e.g. port_rule_9443)" style="margin-top:6px"/>
      <input id="msTrig" placeholder="Trigger question (e.g. What port is telemetry on?)" style="margin-top:4px"/>
      <input id="msKnow" placeholder="Verified fact/skill (e.g. Telemetry listens on port 9443.)" style="margin-top:4px"/>
      <button class="accent" style="margin-top:6px;width:100%" onclick="doInstantLearn()">Instant-Learn Into Live MindScape</button>
      <pre id="msOut">MindScape ready.</pre>
    </div>
    <div class="box"><b>Attach Feedback Rule to Node</b>
      <input id="ruleTxt" placeholder="RULE[RUST_FFI]: keep #[repr(C)] aligned" style="margin-top:6px"/>
      <button style="margin-top:6px;width:100%" onclick="doAddRule()">Save Rule to MindGraph DB</button>
    </div>
  </div>
</main>
<script>
let G=null, SEL=null, PRESIM=null, LAST=null, DROOM=null, CURTAB='final';
function esc(s){return String(s||'').replace(/&/g,'&amp;').replace(/</g,'&lt;').replace(/>/g,'&gt;');}
async function loadGraph(){const r=await fetch('/api/graph');G=await r.json();render();}
async function loadDroom(){try{const r=await fetch('/api/droom');DROOM=await r.json();if(CURTAB==='telem')renderYuriPanel();}catch(e){}}
async function doInstantLearn(){
  const c=document.getElementById('msConcept').value.trim(), t=document.getElementById('msTrig').value.trim(), k=document.getElementById('msKnow').value.trim();
  if(!c||!t||!k){alert('Fill Concept, Trigger, and Knowledge!');return;}
  document.getElementById('msOut').textContent='Encoding onto NVENC + Brain 2 RLS + WPLE + .droom...';
  const r=await fetch('/api/mindscape/learn',{method:'POST',body:'concept='+encodeURIComponent(c)+'&trigger='+encodeURIComponent(t)+'&knowledge='+encodeURIComponent(k)});
  const j=await r.json();
  document.getElementById('msOut').textContent=JSON.stringify(j,null,2);
  loadDroom();
}
async function doSync(repeg){await fetch('/api/sync'+(repeg?'?repeg=1':''),{method:'POST'});PRESIM=null;await loadGraph();}
async function doPreSim(){
  if(!SEL){alert('Click a node first!');return;}
  const sym=document.getElementById('simSym').value.trim();
  const r=await fetch('/api/presim',{method:'POST',body:'target='+encodeURIComponent(SEL.path)+'&remove_sym='+encodeURIComponent(sym)});
  PRESIM=await r.json();
  document.getElementById('simOut').textContent=JSON.stringify(PRESIM,null,2);
  render();
}
async function doAddRule(){
  if(!SEL){alert('Click a node first!');return;}
  const rule=document.getElementById('ruleTxt').value.trim();if(!rule)return;
  await fetch('/api/add-rule',{method:'POST',body:'target='+encodeURIComponent(SEL.path)+'&rule='+encodeURIComponent(rule)});
  document.getElementById('ruleTxt').value='';await loadGraph();
}
function setTab(t){
  CURTAB=t;
  ['final','steps','rewind','telem'].forEach(k=>document.getElementById('t_'+k).className='tab'+(k===t?' on':''));
  renderYuriPanel();
}
async function doAskYuri(withPresim){
  const q=document.getElementById('yuriQ').value.trim()||(SEL?('Explain '+SEL.path+' and its wires'):'Summarize repo');
  const tgt=(withPresim&&SEL)?SEL.path:'';
  const sym=(withPresim&&SEL)?document.getElementById('simSym').value.trim():'';
  document.getElementById('yuriPanel').innerHTML='<pre>Running Yuri Unified Active Cortex (NVENC 4vcache + Plan Graph + Verify)...</pre>';
  const r=await fetch('/api/ask-yuri',{method:'POST',body:'query='+encodeURIComponent(q)+'&target='+encodeURIComponent(tgt)+'&remove_sym='+encodeURIComponent(sym)});
  LAST=await r.json();
  renderPlanGraph();
  renderYuriPanel();
  loadDroom();
}
function renderPlanGraph(){
  const svg=document.getElementById('planSvg');
  if(!LAST||!LAST.plan_graph||!LAST.plan_graph.nodes.length){svg.innerHTML='<text x="10" y="30" fill="#64748b" font-size="12">No active plan graph yet — run Active Think on the right.</text>';return;}
  const nodes=LAST.plan_graph.nodes, edges=LAST.plan_graph.edges||[];
  const pos={};let x=14;
  nodes.forEach(n=>{pos[n.id]=[x,18];x+=195;});
  svg.setAttribute('width',Math.max(1000,x+30));
  document.getElementById('planMeta').textContent=` | ok=${LAST.ok} | wall=${LAST.wall_ms||0}ms | rewinds=${(LAST.rewinds||[]).length}`;
  let h='';
  edges.forEach(e=>{
    const a=pos[e.from],b=pos[e.to];if(!a||!b)return;
    if(e.kind==='REWIND_TO'){
      const mid=(a[0]+b[0])/2;
      h+=`<path d="M ${a[0]+85} ${a[1]+68} Q ${mid} 112 ${b[0]+85} ${b[1]+68}" fill="none" stroke="#ef4444" stroke-width="2" stroke-dasharray="5,3"/><text x="${mid-24}" y="106" fill="#f87171" font-size="9">REWIND</text>`;
    } else {
      const col=e.kind==='REWIND_BRANCH'?'#f59e0b':'#38bdf8';
      h+=`<line x1="${a[0]+172}" y1="${a[1]+34}" x2="${b[0]}" y2="${b[1]+34}" stroke="${col}" stroke-width="2"/>`;
    }
  });
  nodes.forEach(n=>{
    const [nx,ny]=pos[n.id];
    const col=n.status==='VERIFIED'?'#22c55e':(n.status==='REWOUND'?'#ef4444':(n.status==='ACTIVE'?'#38bdf8':'#94a3b8'));
    h+=`<g transform="translate(${nx},${ny})"><rect width="172" height="68" rx="7" fill="#111827" stroke="${col}" stroke-width="2"/><text x="8" y="16" fill="${col}" font-size="10" font-weight="700">${esc(n.id)} · ${esc(n.kind)}</text><text x="8" y="34" fill="#f8fafc" font-size="11">${esc(n.label).slice(0,22)}</text><text x="8" y="52" fill="#94a3b8" font-size="9">${esc(n.detail||'').slice(0,26)}</text><text x="115" y="16" fill="${col}" font-size="9">${esc(n.status)}</text></g>`;
  });
  svg.innerHTML=h;
}
function renderYuriPanel(){
  const p=document.getElementById('yuriPanel');
  if(CURTAB==='telem'){
    const nv=LAST?LAST.nvenc_4vcache:null, b2=LAST?LAST.brain2_rls:null, wp=LAST?LAST.wple:null;
    p.innerHTML=`<pre>${esc(JSON.stringify({nvenc_4vcache:nv,brain2_rls:b2,wple:wp,droom_persisted:LAST?LAST.droom_persisted:null,droom_store:DROOM},null,2))}</pre>`;
    return;
  }
  if(!LAST){return;}
  if(CURTAB==='final'){
    p.innerHTML=`<div style="margin-top:6px;font-size:11px;color:${LAST.ok?'#4ade80':'#f87171'}"><b>${LAST.ok?'VERIFIED CLEAN FINAL OUTPUT':'UNVERIFIED / FAILED'}</b> (${LAST.wall_ms||0}ms · rewinds=${(LAST.rewinds||[]).length})</div><pre>${esc(LAST.final_output||'(empty)')}</pre>`;
  } else if(CURTAB==='steps'){
    const cards=(LAST.active_steps||[]).map(s=>`<div class="stepCard ${s.verify_ok?'ok':'rw'}"><b>${esc(s.node_id)} (v${s.attempt})</b> · mode=${esc(s.cortex_mode)} · drift=${s.think_drift} · wple=${s.wple_hits}<br/><i>Think:</i> ${esc(s.active_think||'(direct active action)')}<br/><i>Verify:</i> ${esc(s.verify_msg)}</div>`).join('');
    p.innerHTML=cards||'<pre>No active steps logged.</pre>';
  } else if(CURTAB==='rewind'){
    p.innerHTML=`<pre>${esc(JSON.stringify({verifications:LAST.verifications||[],rewinds:LAST.rewinds||[],presim:LAST.presim||null,brain2_rls:LAST.brain2_rls||null},null,2))}</pre>`;
  }
}
function selectNode(id){
  SEL=G.nodes.find(n=>n.id===id);if(!SEL)return;
  const syms=SEL.syms.slice(0,12).map(s=>`${s.name}:L${s.line}${s.ffi?'[FFI]':''}`).join(', ');
  const rules=SEL.rules.map(r=>`<div class="tag">${esc(r)}</div>`).join('');
  document.getElementById('nodeInfo').innerHTML=`<div><b>${esc(SEL.path)}</b></div><div>${esc(SEL.lang)} · <b>${esc(SEL.peg)}</b></div><div style="margin-top:4px">CrossPlay: ${esc(SEL.xp.join(', ')||'none')}</div><div style="margin-top:4px">Syms: ${esc(syms||'none')}</div><div style="margin-top:4px">${rules}</div>`;
  if(SEL.syms.length>0)document.getElementById('simSym').value=SEL.syms[0].name;
}
function render(){
  if(!G)return;
  document.getElementById('stats').textContent=`Nodes: ${G.nodes.length} | Wires: ${G.edges.length} | Missing: ${G.missing.length}`;
  const groups={};G.nodes.forEach(n=>{(groups[n.group]=groups[n.group]||[]).push(n);});
  const coords={};let gx=30,maxY=600;
  Object.keys(groups).sort().forEach(k=>{let gy=40;groups[k].forEach(n=>{coords[n.id]=[gx,gy];gy+=104;if(gy+100>maxY)maxY=gy+100;});gx+=270;});
  const svg=document.getElementById('svg');svg.setAttribute('width',Math.max(1200,gx+60));svg.setAttribute('height',maxY);
  const hitMap={};if(PRESIM)(PRESIM.impacts||[]).forEach(h=>hitMap[h.target]=h.severity);
  let html='';
  G.edges.forEach(e=>{
    const a=coords[e.from],b=coords[e.to];if(!a||!b)return;
    const mx=(a[0]+b[0])/2;const col=e.dirty?'#ef4444':(e.kind.startsWith('ffi')?'#f59e0b':'#38bdf8');
    html+=`<path d="M ${a[0]+225} ${a[1]+38} C ${mx} ${a[1]+38}, ${mx} ${b[1]+38}, ${b[0]} ${b[1]+38}" fill="none" stroke="${col}" stroke-width="${e.dirty?3:2}" opacity="0.8"><title>${esc(e.kind)}: ${esc(e.sym)}</title></path>`;
  });
  G.nodes.forEach(n=>{
    const [x,y]=coords[n.id];
    let border=n.peg==='PEGGED_CLEAN'?'#22c55e':(n.peg==='PEGGED_CHANGED'?'#eab308':(n.peg==='IMPACTED_BY_DEP'?'#f97316':'#ef4444'));
    let badge=n.peg;
    if(PRESIM && PRESIM.file===n.path){border='#ec4899';badge='PLANNED_DIFF';}
    else if(hitMap[n.path]){border=hitMap[n.path]==='WILL_BREAK'?'#ef4444':'#f59e0b';badge='PRESIM:'+hitMap[n.path];}
    const short=n.path.split('/').pop();
    html+=`<g transform="translate(${x},${y})" style="cursor:pointer" onclick="selectNode(${n.id})"><rect width="225" height="80" rx="8" fill="#111827" stroke="${border}" stroke-width="2.5"/><rect width="225" height="20" rx="8" fill="${n.color}" opacity="0.9"/><text x="8" y="14" fill="#fff" font-size="10" font-weight="700">${esc(n.lang)}</text><text x="8" y="39" fill="#f8fafc" font-size="12" font-weight="600">${esc(short)}</text><text x="8" y="56" fill="#94a3b8" font-size="10">${esc(n.group)} · ${n.syms.length} syms</text><text x="8" y="72" fill="${border}" font-size="10" font-weight="700">${esc(badge)}</text></g>`;
  });
  svg.innerHTML=html;
}
loadGraph();loadDroom();renderPlanGraph();
</script></body></html>"##;

fn send_http(mut stream: TcpStream, status: &str, ctype: &str, body: &[u8]) {
    let hdr = format!(
        "HTTP/1.1 {}\r\nContent-Type: {}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
        status, ctype, body.len()
    );
    let _ = stream.write_all(hdr.as_bytes());
    let _ = stream.write_all(body);
}

fn read_full_http_req(stream: &mut TcpStream) -> String {
    let mut data = Vec::with_capacity(4096);
    let mut tmp = [0u8; 8192];
    let mut expected_total: Option<usize> = None;
    loop {
        match stream.read(&mut tmp) {
            Ok(0) => break,
            Ok(n) => {
                data.extend_from_slice(&tmp[..n]);
                if expected_total.is_none() {
                    if let Some(pos) = data.windows(4).position(|w| w == b"\r\n\r\n") {
                        let hdr = String::from_utf8_lossy(&data[..pos]);
                        let cl = hdr
                            .lines()
                            .find_map(|l| {
                                let (k, v) = l.split_once(':')?;
                                if k.trim().eq_ignore_ascii_case("content-length") {
                                    v.trim().parse::<usize>().ok()
                                } else {
                                    None
                                }
                            })
                            .unwrap_or(0);
                        expected_total = Some(pos + 4 + cl);
                    }
                }
                if let Some(tot) = expected_total {
                    if data.len() >= tot {
                        break;
                    }
                }
                if data.len() >= 131_072 {
                    break;
                }
            }
            Err(_) => break,
        }
    }
    String::from_utf8_lossy(&data).to_string()
}

fn run_coop_server(root: &Path, db_p: &Path, port: u16, yuri_port: u16) {
    if !db_p.exists() {
        let db = build_graph(root, None, true);
        save_db(db_p, &db).expect("initial scan save");
    }
    let listener = TcpListener::bind(("127.0.0.1", port)).expect("bind Blueprint Co-Op port");
    println!(
        "DRAKEYR 2D BLUEPRINT CO-OP SERVER LIVE -> http://127.0.0.1:{} (root={}, yuri=:{})",
        port, root.display(), yuri_port
    );
    for conn in listener.incoming().flatten() {
        let mut stream = conn;
        let _ = stream.set_read_timeout(Some(Duration::from_secs(5)));
        let req = read_full_http_req(&mut stream);
        if req.is_empty() { continue; }
        let mut lines = req.lines();
        let first = lines.next().unwrap_or("");
        let mut parts = first.split_whitespace();
        let method = parts.next().unwrap_or("GET");
        let full_path = parts.next().unwrap_or("/");
        let body = req.split("\r\n\r\n").nth(1).unwrap_or("");

        match (method, full_path) {
            ("GET", "/") => send_http(stream, "200 OK", "text/html; charset=utf-8", COOP_UI_HTML.as_bytes()),
            ("GET", "/health") => send_http(stream, "200 OK", "application/json", b"{\"status\":\"ok\"}"),
            ("GET", "/api/graph") => {
                let db = load_db(db_p).unwrap_or_else(|_| build_graph(root, None, true));
                send_http(stream, "200 OK", "application/json", db_to_json(&db).as_bytes());
            }
            ("POST", p) if p.starts_with("/api/sync") => {
                let repeg = p.contains("repeg=1");
                let prev = load_db(db_p).ok();
                let db = build_graph(root, prev.as_ref(), repeg);
                let _ = save_db(db_p, &db);
                send_http(stream, "200 OK", "application/json", db_to_json(&db).as_bytes());
            }
            ("POST", "/api/presim") => {
                let f = parse_form(body);
                let target = f.get("target").cloned().unwrap_or_default();
                let rsym = f.get("remove_sym").filter(|s| !s.is_empty()).cloned();
                let db = load_db(db_p).unwrap_or_else(|_| build_graph(root, None, true));
                match run_presim(&db, &target, None, rsym.as_deref(), None) {
                    Ok(rep) => send_http(stream, "200 OK", "application/json", presim_to_json(&rep).as_bytes()),
                    Err(e) => send_http(stream, "400 Bad Request", "application/json", format!("{{\"error\":{}}}", json_esc(&e)).as_bytes()),
                }
            }
            ("POST", "/api/add-rule") => {
                let f = parse_form(body);
                let target = f.get("target").cloned().unwrap_or_default();
                let rule = f.get("rule").cloned().unwrap_or_default();
                let mut db = load_db(db_p).unwrap_or_else(|_| build_graph(root, None, true));
                if let Some(node) = db.nodes.iter_mut().find(|n| n.rel_path == target) {
                    if !rule.is_empty() && !node.rules.contains(&rule) {
                        node.rules.push(rule);
                        let _ = save_db(db_p, &db);
                    }
                }
                send_http(stream, "200 OK", "application/json", db_to_json(&db).as_bytes());
            }
            ("GET", "/api/nvenc-tile") => {
                let db = load_db(db_p).unwrap_or_else(|_| build_graph(root, None, true));
                let raw = build_2d_yuv_tile_bytes(&db, None);
                if let Some(bs) = try_nvenc_encode_256(&raw, false, 18) {
                    send_http(stream, "200 OK", "application/octet-stream", &bs);
                } else {
                    send_http(stream, "200 OK", "application/octet-stream", &raw);
                }
            }
            ("GET", "/api/droom") => {
                let droom_dir = PathBuf::from(r"C:\Users\neoga\Desktop\Qwen4-35B-DIY\distill-2b\caches\droom_live");
                let st_json = query_droom_status(&droom_dir);
                send_http(stream, "200 OK", "application/json", st_json.as_bytes());
            }
            ("GET", "/api/mindscape") => {
                let j = proxy_cortex_simple(yuri_port, "GET", "/v1/mindscape/state", None);
                send_http(stream, "200 OK", "application/json", j.as_bytes());
            }
            ("POST", "/api/mindscape/learn") => {
                let f = parse_form(body);
                let c = f.get("concept").cloned().unwrap_or_default();
                let t = f.get("trigger").cloned().unwrap_or_default();
                let k = f.get("knowledge").cloned().unwrap_or_default();
                let jb = format!("{{\"concept\":{},\"trigger\":{},\"knowledge\":{},\"kind\":\"skill\"}}", json_esc(&c), json_esc(&t), json_esc(&k));
                let j = proxy_cortex_simple(yuri_port, "POST", "/v1/mindscape/learn", Some(&jb));
                send_http(stream, "200 OK", "application/json", j.as_bytes());
            }
            ("POST", "/api/ask-yuri") => {
                let f = parse_form(body);
                let q = f.get("query").cloned().unwrap_or_default();
                let target = f.get("target").cloned().unwrap_or_default();
                let rsym = f.get("remove_sym").cloned().unwrap_or_default();
                let db = load_db(db_p).unwrap_or_else(|_| build_graph(root, None, true));
                let pkt = format_grounding_packet(&db, &q, None);
                let ans = proxy_active_think(yuri_port, db_p, &pkt, &q, &target, &rsym);
                send_http(stream, "200 OK", "application/json; charset=utf-8", ans.as_bytes());
            }
            _ => send_http(stream, "404 Not Found", "text/plain", b"not found"),
        }
    }
}

fn main() {
    let args: Vec<String> = env::args().collect();
    if args.len() < 2 {
        eprintln!(
            "Usage:\n  drakeyr_mindgraph scan   --root <dir> --db <file> [--peg]\n  drakeyr_mindgraph sync   --root <dir> --db <file> [--watch <ms>] [--auto-peg]\n  drakeyr_mindgraph presim --db <file> --target <rel> [--proposed <file>] [--remove-sym <sym>] [--change-sig <sym:sig>] [--html <out.html>] [--yuv <out.yuv>]\n  drakeyr_mindgraph render --db <file> --html <out.html> [--yuv <out.yuv>]\n  drakeyr_mindgraph ground --db <file> --query <text>\n  drakeyr_mindgraph serve  --root <dir> --db <file> [--port 8099] [--yuri-port 8093]"
        );
        std::process::exit(1);
    }

    let get_arg = |flag: &str| -> Option<String> {
        args.windows(2).find(|w| w[0] == flag).map(|w| w[1].clone())
    };
    let has_flag = |flag: &str| args.iter().any(|a| a == flag);

    match args[1].as_str() {
        "scan" => {
            let root = PathBuf::from(get_arg("--root").expect("--root required"));
            let db_p = PathBuf::from(get_arg("--db").expect("--db required"));
            let t0 = Instant::now();
            let db = build_graph(&root, None, has_flag("--peg"));
            save_db(&db_p, &db).expect("save db");
            let clean = db.nodes.iter().filter(|n| n.peg_state == PegState::PeggedClean).count();
            println!(
                "SCAN OK ({:.1} ms): nodes={} (pegged_clean={}) | dep_pointers={} | missing_refs={} -> {}",
                t0.elapsed().as_secs_f64() * 1000.0,
                db.nodes.len(), clean, db.edges.len(), db.missing_refs.len(), db_p.display()
            );
        }
        "sync" => {
            let root = PathBuf::from(get_arg("--root").expect("--root required"));
            let db_p = PathBuf::from(get_arg("--db").expect("--db required"));
            let auto_peg = has_flag("--auto-peg");
            let watch_ms: Option<u64> = get_arg("--watch").and_then(|s| s.parse().ok());
            loop {
                let prev = load_db(&db_p).ok();
                let t0 = Instant::now();
                let db = build_graph(&root, prev.as_ref(), auto_peg);
                save_db(&db_p, &db).expect("save db");
                let changed = db.nodes.iter().filter(|n| n.peg_state == PegState::PeggedChanged).count();
                let impacted = db.nodes.iter().filter(|n| n.peg_state == PegState::ImpactedByDep).count();
                let deleted = db.nodes.iter().filter(|n| n.peg_state == PegState::Deleted).count();
                let clean = db.nodes.iter().filter(|n| n.peg_state == PegState::PeggedClean).count();
                println!(
                    "SYNC OK ({:.1} ms): clean={} | changed={} | impacted_dep={} | missing_deleted={} | dirty_wires={}",
                    t0.elapsed().as_secs_f64() * 1000.0,
                    clean, changed, impacted, deleted, db.edges.iter().filter(|e| e.dirty).count()
                );
                if let Some(ms) = watch_ms {
                    std::thread::sleep(Duration::from_millis(ms));
                } else {
                    break;
                }
            }
        }
        "presim" => {
            let db_p = PathBuf::from(get_arg("--db").expect("--db required"));
            let target = get_arg("--target").expect("--target required");
            let db = load_db(&db_p).expect("load db");
            let prop_txt = get_arg("--proposed").map(|p| fs::read_to_string(p).expect("read --proposed"));
            let rem_sym = get_arg("--remove-sym");
            let chg_raw = get_arg("--change-sig");
            let chg_pair = chg_raw.as_deref().and_then(|s| s.split_once(':'));
            let t0 = Instant::now();
            let rep = run_presim(&db, &target, prop_txt.as_deref(), rem_sym.as_deref(), chg_pair)
                .unwrap_or_else(|e| { eprintln!("PRESIM ERR: {}", e); std::process::exit(1); });
            println!(
                "PRESIM ({:.2} ms): VERDICT={} | target={} | added={:?} | removed={:?} | changed_sigs={} | rule_hits={} | impacts={}",
                t0.elapsed().as_secs_f64() * 1000.0,
                rep.verdict.as_str(), rep.planned_file, rep.added_symbols, rep.removed_symbols, rep.changed_signatures.len(),
                rep.rule_violations.len(), rep.impacts.len()
            );
            for rv in &rep.rule_violations {
                println!("  [RULE] {}", rv);
            }
            for h in &rep.impacts {
                println!("  [{}] hop={} {} ({}): {}", h.severity.as_str(), h.hop_depth, h.target_node, h.wire_kind, h.reason);
            }
            if let Some(hp) = get_arg("--html") {
                render_2d_blueprint_html(&db, Path::new(&hp), Some(&rep)).expect("render html");
            }
            if let Some(yp) = get_arg("--yuv") {
                render_2d_yuv_tile(&db, Path::new(&yp), Some(&rep)).expect("render yuv");
            }
            if let Some(np) = get_arg("--nvenc") {
                let (nb, hw) = render_2d_nvenc_tile(&db, Path::new(&np), Some(&rep)).expect("render nvenc");
                println!("RENDER NVENC TILE OK (hw_nvenc={}, {} B vs 196,608 B raw, {:.1}x!) -> {}", hw, nb, 196608.0 / nb.max(1) as f64, np);
            }
        }
        "render" => {
            let db_p = PathBuf::from(get_arg("--db").expect("--db required"));
            let db = load_db(&db_p).expect("load db");
            if let Some(hp) = get_arg("--html") {
                render_2d_blueprint_html(&db, Path::new(&hp), None).expect("render html");
                println!("RENDER HTML OK -> {}", hp);
            }
            if let Some(yp) = get_arg("--yuv") {
                render_2d_yuv_tile(&db, Path::new(&yp), None).expect("render yuv");
                println!("RENDER 2D NVENC-READY YUV TILE OK (128x128x3 = 49,152 B, 0% 3D) -> {}", yp);
            }
            if let Some(np) = get_arg("--nvenc") {
                let (nb, hw) = render_2d_nvenc_tile(&db, Path::new(&np), None).expect("render nvenc");
                println!("RENDER NVENC TILE OK (hw_nvenc={}, {} B vs 196,608 B raw, {:.1}x!) -> {}", hw, nb, 196608.0 / nb.max(1) as f64, np);
            }
        }
        "ground" => {
            let db_p = PathBuf::from(get_arg("--db").expect("--db required"));
            let q = get_arg("--query").unwrap_or_default();
            let db = load_db(&db_p).expect("load db");
            print!("{}", format_grounding_packet(&db, &q, None));
        }
        "serve" => {
            let root = PathBuf::from(get_arg("--root").expect("--root required"));
            let db_p = PathBuf::from(get_arg("--db").expect("--db required"));
            let port: u16 = get_arg("--port").and_then(|s| s.parse().ok()).unwrap_or(8099);
            let yuri_port: u16 = get_arg("--yuri-port").and_then(|s| s.parse().ok()).unwrap_or(8093);
            run_coop_server(&root, &db_p, port, yuri_port);
        }
        other => {
            eprintln!("Unknown subcommand: {}", other);
            std::process::exit(1);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_peg_change_propagation_and_presim() {
        let tmp = env::temp_dir().join("drakeyr_mindgraph_ut");
        let _ = fs::remove_dir_all(&tmp);
        fs::create_dir_all(tmp.join("rust_afp/src")).unwrap();
        fs::create_dir_all(tmp.join("python")).unwrap();

        fs::write(
            tmp.join("rust_afp/src/lib.rs"),
            "#[no_mangle]\npub extern \"C\" fn afp_analyze_frame(x: f32) -> f32 { x }\n",
        ).unwrap();
        fs::write(
            tmp.join("python/bridge.py"),
            "import ctypes\ndll = ctypes.CDLL('drakeyr_afp.dll')\ndef run(): return dll.afp_analyze_frame(1.0)\n",
        ).unwrap();

        // 1) Initial scan + peg -> all PEGGED_CLEAN + cross-play FFI wire discovered!
        let db0 = build_graph(&tmp, None, true);
        assert_eq!(db0.nodes.len(), 2);
        assert!(db0.nodes.iter().all(|n| n.peg_state == PegState::PeggedClean));
        assert!(db0.edges.iter().any(|e| e.kind == "ffi_symbol" && e.symbol == "afp_analyze_frame"));

        // 2) Mental Pre-Sim BEFORE editing: removing FFI symbol must predict WILL_BREAK on python/bridge.py!
        let rep = run_presim(&db0, "rust_afp/src/lib.rs", None, Some("afp_analyze_frame"), None).unwrap();
        assert_eq!(rep.verdict, BreakSeverity::WillBreak);
        assert!(rep.impacts.iter().any(|h| h.target_node == "python/bridge.py" && h.severity == BreakSeverity::WillBreak));

        // 3) Live edit -> sync detects PEGGED_CHANGED + downstream IMPACTED_BY_DEP!
        fs::write(
            tmp.join("rust_afp/src/lib.rs"),
            "#[no_mangle]\npub extern \"C\" fn afp_analyze_frame(x: f32) -> f32 { x * 2.0 }\n",
        ).unwrap();
        let db1 = build_graph(&tmp, Some(&db0), false);
        assert_eq!(db1.nodes.iter().find(|n| n.rel_path == "rust_afp/src/lib.rs").unwrap().peg_state, PegState::PeggedChanged);
        assert_eq!(db1.nodes.iter().find(|n| n.rel_path == "python/bridge.py").unwrap().peg_state, PegState::ImpactedByDep);

        // 4) Delete file -> sync flags DELETED_MISSING honestly!
        fs::remove_file(tmp.join("rust_afp/src/lib.rs")).unwrap();
        let db2 = build_graph(&tmp, Some(&db1), false);
        assert_eq!(db2.nodes.iter().find(|n| n.rel_path == "rust_afp/src/lib.rs").unwrap().peg_state, PegState::Deleted);

        let _ = fs::remove_dir_all(&tmp);
    }
}
