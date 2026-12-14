//! CUDA-C (subset) → Metal Shading Language source translator.
//!
//! This is deliberately a **practical subset**, not a full CUDA compiler. It is enough to
//! author real AI/compute kernels (elementwise, SAXPY, GEMM, ReLU, reductions with shared
//! memory) and run them on the Apple GPU. What it handles:
//!
//! * `__global__` entry points, with `<<<grid, block>>>` launch semantics preserved.
//! * `threadIdx` / `blockIdx` / `blockDim` / `gridDim` (as `uint3`), mapped to Metal's
//!   `thread_position_in_threadgroup`, `threadgroup_position_in_grid`,
//!   `threads_per_threadgroup`, `threadgroups_per_grid`.
//! * Pointer kernel params → `device T* [[buffer(i)]]`; scalar params → `constant T& [[buffer(i)]]`.
//! * `__device__` helper functions (value/scalar args), `__shared__` → `threadgroup`,
//!   `__syncthreads()` → `threadgroup_barrier`.
//! * The `f`-suffixed math builtins (`expf`, `sqrtf`, `fmaxf`, …) → their MSL names.
//!
//! What is out of scope (documented, not silently mistranslated): texture/surface objects,
//! warp-shuffle intrinsics, device `atomicAdd` (Metal's atomics have a different API),
//! `__device__` helpers that take pointers (MSL requires an explicit address space), and
//! dynamic parallelism. Kernels using those should be hand-written in MSL and loaded with
//! [`crate::CudaRuntime::load_msl`].

use crate::{KernelSig, Param};
use anyhow::{bail, Result};

/// The result of translating a CUDA-C source string.
pub struct Translated {
    /// The generated Metal Shading Language source.
    pub msl: String,
    /// One signature per `__global__` kernel found.
    pub functions: Vec<KernelSig>,
}

/// Translate a CUDA-C subset source string to MSL.
pub fn cuda_to_msl(src: &str) -> Result<Translated> {
    // 1. Strip preprocessor lines MSL supplies itself or cannot use.
    let pre: String = src
        .lines()
        .filter(|l| {
            let t = l.trim_start();
            !(t.starts_with("#include") || t.starts_with("#pragma"))
        })
        .collect::<Vec<_>>()
        .join("\n");

    // 2. Whole-source identifier rewrites (qualifiers + f-suffixed math builtins). These
    //    run before kernel extraction so helper functions and kernel bodies are both fixed.
    //    `__global__` is intentionally preserved for the extraction pass below.
    let mut s = pre;
    for (from, to) in [
        ("__restrict__", ""),
        ("__restrict", ""),
        ("__forceinline__", ""),
        ("__inline__", ""),
        ("__host__", ""),
        ("__device__", "inline"),
        ("__launch_bounds__", ""),
        ("__shared__", "threadgroup"),
    ] {
        s = replace_ident(&s, from, to);
    }
    s = s.replace("__syncthreads()", "threadgroup_barrier(mem_flags::mem_threadgroup)");
    s = s.replace("__syncwarp()", "simdgroup_barrier(mem_flags::mem_none)");
    for (from, to) in [
        ("expf", "exp"), ("__expf", "exp"), ("logf", "log"), ("__logf", "log"),
        ("log2f", "log2"), ("log10f", "log10"), ("sqrtf", "sqrt"), ("rsqrtf", "rsqrt"),
        ("sinf", "sin"), ("cosf", "cos"), ("tanf", "tan"), ("tanhf", "tanh"),
        ("asinf", "asin"), ("acosf", "acos"), ("atanf", "atan"), ("atan2f", "atan2"),
        ("powf", "pow"), ("fabsf", "fabs"), ("fminf", "fmin"), ("fmaxf", "fmax"),
        ("fmaf", "fma"), ("floorf", "floor"), ("ceilf", "ceil"), ("roundf", "round"),
        ("expf2", "exp2"), ("exp2f", "exp2"),
    ] {
        s = replace_ident(&s, from, to);
    }

    // 3. Extract and transform each __global__ kernel.
    let mut out = String::from(PRELUDE);
    let mut functions = Vec::new();
    let mut rest = s.as_str();
    loop {
        let Some(gidx) = find_ident(rest, "__global__") else {
            out.push_str(rest);
            break;
        };
        out.push_str(&rest[..gidx]);
        let after = &rest[gidx + "__global__".len()..];

        // Find the parameter list's opening paren; the kernel name is the identifier
        // immediately before it.
        let Some(lparen) = after.find('(') else {
            bail!("`__global__` with no parameter list");
        };
        let header = after[..lparen].trim_end();
        let name = last_ident(header)
            .ok_or_else(|| anyhow::anyhow!("could not find a kernel name before `(`"))?;

        let params_end = matched(after, lparen, b'(', b')')?;
        let params_str = &after[lparen + 1..params_end];

        // Body: the next `{ ... }`.
        let body_region = &after[params_end + 1..];
        let Some(lbrace_rel) = body_region.find('{') else {
            bail!("kernel `{name}` has no body (prototype-only kernels aren't supported)");
        };
        let lbrace = params_end + 1 + lbrace_rel;
        let body_end = matched(after, lbrace, b'{', b'}')?;
        let body = &after[lbrace + 1..body_end];

        let (new_params, sig_params) = transform_params(params_str)?;
        functions.push(KernelSig { name: name.clone(), params: sig_params });

        let joined = if new_params.is_empty() {
            BUILTIN_PARAMS.trim_start_matches(", ").to_string()
        } else {
            format!("{new_params}{BUILTIN_PARAMS}")
        };
        out.push_str(&format!(
            "kernel void {name}(\n    {joined}\n) {{\n{BODY_PRELUDE}{body}}}\n"
        ));

        rest = &after[body_end + 1..];
    }

    Ok(Translated { msl: out, functions })
}

/// MSL preamble + CUDA-isms that have no keyword equivalent.
const PRELUDE: &str = "#include <metal_stdlib>\nusing namespace metal;\n\n";

/// Builtin parameters appended to every kernel signature.
const BUILTIN_PARAMS: &str = ",\n    uint3 _cu_tid [[thread_position_in_threadgroup]],\
\n    uint3 _cu_ctaid [[threadgroup_position_in_grid]],\
\n    uint3 _cu_ntid [[threads_per_threadgroup]],\
\n    uint3 _cu_nctaid [[threadgroups_per_grid]]";

/// Aliases injected at the top of every kernel body so CUDA code compiles unchanged.
const BODY_PRELUDE: &str = "    uint3 threadIdx = _cu_tid; uint3 blockIdx = _cu_ctaid; \
uint3 blockDim = _cu_ntid; uint3 gridDim = _cu_nctaid;\n    (void)threadIdx; (void)blockIdx; \
(void)blockDim; (void)gridDim;\n";

/// Transform a CUDA parameter list into MSL params and record the signature.
fn transform_params(params: &str) -> Result<(String, Vec<Param>)> {
    let mut out_parts = Vec::new();
    let mut sig = Vec::new();
    let mut idx = 0usize;
    for raw in split_top_level(params) {
        let p = raw.trim();
        if p.is_empty() || p == "void" {
            continue;
        }
        let is_ptr = p.contains('*');
        let name = last_ident(p)
            .ok_or_else(|| anyhow::anyhow!("parameter `{p}` has no name"))?;
        let name_pos = p.rfind(&name).unwrap();
        let typ = p[..name_pos].trim();
        if typ.is_empty() {
            bail!("parameter `{p}` has no type");
        }
        let byte_size = if is_ptr { 8 } else { scalar_size(typ) };
        if is_ptr {
            out_parts.push(format!("device {typ} {name} [[buffer({idx})]]"));
        } else {
            out_parts.push(format!("constant {typ}& {name} [[buffer({idx})]]"));
        }
        sig.push(Param { name, is_pointer: is_ptr, byte_size });
        idx += 1;
    }
    Ok((out_parts.join(",\n    "), sig))
}

/// Best-effort byte size of a scalar C type string (for the C ABI launch path). The
/// macOS/Apple-Silicon LP64 model: `long`, `size_t`, pointers are 8 bytes.
fn scalar_size(typ: &str) -> usize {
    let t = typ.replace("const", "");
    let t = t.trim();
    if t.contains("double") {
        8
    } else if t.contains("long long") || t.contains("size_t") || t.contains("ptrdiff_t")
        || t.contains("int64") || t.contains("uint64") || t.contains("long")
    {
        8
    } else if t.contains("short") || t.contains("half") || t.contains("int16") || t.contains("uint16") {
        2
    } else if t.contains("char") || t.contains("bool") || t.contains("int8") || t.contains("uint8") {
        1
    } else {
        // int, unsigned, uint, float, int32, uint32, …
        4
    }
}

/// Split on top-level commas, respecting (), [], <> nesting.
fn split_top_level(s: &str) -> Vec<String> {
    let mut parts = Vec::new();
    let mut depth = 0i32;
    let mut cur = String::new();
    for c in s.chars() {
        match c {
            '(' | '[' | '<' | '{' => depth += 1,
            ')' | ']' | '>' | '}' => depth -= 1,
            ',' if depth == 0 => {
                parts.push(std::mem::take(&mut cur));
                continue;
            }
            _ => {}
        }
        cur.push(c);
    }
    if !cur.trim().is_empty() {
        parts.push(cur);
    }
    parts
}

/// Given a string ending just before `(`, return the trailing identifier (the name).
fn last_ident(s: &str) -> Option<String> {
    let bytes = s.as_bytes();
    let mut end = bytes.len();
    while end > 0 && (bytes[end - 1] as char).is_whitespace() {
        end -= 1;
    }
    let mut start = end;
    while start > 0 && is_ident_byte(bytes[start - 1]) {
        start -= 1;
    }
    if start == end {
        None
    } else {
        Some(s[start..end].to_string())
    }
}

/// Find `ident` as a whole word (not a substring of a larger identifier).
fn find_ident(s: &str, ident: &str) -> Option<usize> {
    let bytes = s.as_bytes();
    let n = ident.len();
    let mut i = 0;
    while i + n <= bytes.len() {
        if &s[i..i + n] == ident {
            let before_ok = i == 0 || !is_ident_byte(bytes[i - 1]);
            let after_ok = i + n == bytes.len() || !is_ident_byte(bytes[i + n]);
            if before_ok && after_ok {
                return Some(i);
            }
        }
        i += 1;
    }
    None
}

/// Replace every whole-word occurrence of `from` with `to`.
fn replace_ident(s: &str, from: &str, to: &str) -> String {
    let mut out = String::with_capacity(s.len());
    let mut rest = s;
    while let Some(i) = find_ident(rest, from) {
        out.push_str(&rest[..i]);
        out.push_str(to);
        rest = &rest[i + from.len()..];
    }
    out.push_str(rest);
    out
}

/// From `open` at index `start` in `s`, return the index of the matching `close`.
fn matched(s: &str, start: usize, open: u8, close: u8) -> Result<usize> {
    let bytes = s.as_bytes();
    debug_assert_eq!(bytes[start], open);
    let mut depth = 0i32;
    let mut i = start;
    while i < bytes.len() {
        if bytes[i] == open {
            depth += 1;
        } else if bytes[i] == close {
            depth -= 1;
            if depth == 0 {
                return Ok(i);
            }
        }
        i += 1;
    }
    bail!("unbalanced `{}`/`{}`", open as char, close as char)
}

fn is_ident_byte(b: u8) -> bool {
    b.is_ascii_alphanumeric() || b == b'_'
}

// ================================================================================================
// CUDA-C (subset) → GLSL 450 (Vulkan, Linux)
// ================================================================================================
//
// Each `__global__` kernel becomes its own GLSL compute module (the entry point is `main`):
//
// * pointer params → `layout(set = 0, binding = i) buffer { T name[]; }` — the CUDA name
//   indexes the buffer directly, so `c[i] = a[i] + b[i]` is unchanged (`const T*` → `readonly`);
// * scalar params → one push-constant block (≤ 32 bytes) copied into locals of the same
//   name at the top of `main`;
// * `threadIdx` / `blockIdx` / `gridDim` → `ivec3` views of `gl_LocalInvocationID` /
//   `gl_WorkGroupID` / `gl_NumWorkGroups`; `blockDim` is the launch's block size, baked as a
//   constant together with `local_size_*` (one pipeline per block shape, cached);
// * `__shared__` declarations are hoisted to module scope as `shared`, `__syncthreads()` →
//   `barrier()`; C casts `(float)x` → `float(x)`; `unsigned int` → `uint`; f-suffixed math
//   builtins → GLSL builtins.
//
// Out of scope (a clear compile error, never a silent mistranslation): pointer arithmetic
// on kernel params, pointer-taking `__device__` helpers, 8/16/64-bit scalars and doubles,
// atomics, warp intrinsics, textures.

/// One translated kernel. [`GlslKernel::source`] instantiates it for a block shape.
#[derive(Clone, Debug)]
pub struct GlslKernel {
    pub sig: KernelSig,
    /// Push-constant bytes used by the scalar params.
    pub push_bytes: usize,
    template: String,
}

impl GlslKernel {
    /// GLSL source with `local_size` / `blockDim` set to `block`.
    pub fn source(&self, block: [u32; 3]) -> String {
        self.template
            .replace("@BX@", &block[0].max(1).to_string())
            .replace("@BY@", &block[1].max(1).to_string())
            .replace("@BZ@", &block[2].max(1).to_string())
    }
}

/// GLSL keywords / reserved words that are ordinary identifiers in CUDA-C.
const GLSL_RESERVED: &[&str] = &[
    "in", "out", "inout", "input", "output", "sample", "active", "filter", "buffer", "shared",
    "uniform", "texture", "image", "smooth", "flat", "common", "partition", "attribute",
    "varying", "centroid", "patch", "subroutine", "precision", "highp", "mediump", "lowp",
    "invariant", "precise", "coherent", "restrict", "readonly", "writeonly", "resource",
    "superp", "noperspective", "layout", "fixed", "external", "interface", "namespace",
    "using", "cast", "sizeof", "packed", "row_major", "half", "hvec2", "dvec2", "fvec2",
    "sampler1D", "sampler2D", "sampler3D", "discard", "lerp", "union", "enum", "goto",
    "template", "typedef", "public", "asm", "class", "this",
];

/// Strip `//` and `/* */` comments (string literals do not occur in kernel code).
fn strip_comments(s: &str) -> String {
    let b = s.as_bytes();
    let mut out = String::with_capacity(s.len());
    let mut i = 0;
    while i < b.len() {
        if b[i] == b'/' && i + 1 < b.len() && b[i + 1] == b'/' {
            while i < b.len() && b[i] != b'\n' {
                i += 1;
            }
        } else if b[i] == b'/' && i + 1 < b.len() && b[i + 1] == b'*' {
            i += 2;
            while i + 1 < b.len() && !(b[i] == b'*' && b[i + 1] == b'/') {
                if b[i] == b'\n' {
                    out.push('\n');
                }
                i += 1;
            }
            i += 2;
        } else {
            let ch = s[i..].chars().next().unwrap();
            out.push(ch);
            i += ch.len_utf8();
        }
    }
    out
}

/// Map a C scalar/element type to GLSL. 4-byte scalars and float vectors only.
fn glsl_type(c: &str) -> Result<&'static str> {
    let t = c.replace("const", " ").replace("volatile", " ").replace("__restrict__", " ").replace("__restrict", " ");
    let t: Vec<&str> = t.split_whitespace().collect();
    let t = t.join(" ");
    Ok(match t.as_str() {
        "float" => "float",
        "int" | "signed" | "signed int" | "int32_t" | "long" | "long int" => "int",
        "unsigned" | "unsigned int" | "uint" | "uint32_t" | "size_t" | "unsigned long" => "uint",
        "float2" => "vec2",
        "float4" => "vec4",
        "int2" => "ivec2",
        "int4" => "ivec4",
        "uint2" => "uvec2",
        "uint4" => "uvec4",
        other => bail!("type `{other}` is not supported by the CUDA→GLSL translator (use 32-bit int/uint/float or float2/float4)"),
    })
}

fn glsl_size(t: &str) -> usize {
    match t {
        "vec2" | "ivec2" | "uvec2" => 8,
        "vec4" | "ivec4" | "uvec4" => 16,
        _ => 4,
    }
}

/// Rewrite C-style casts `(T)expr` into GLSL constructors `T(expr)` for scalar types.
fn rewrite_casts(s: &str) -> String {
    const TYPES: [&str; 6] = ["float", "int", "uint", "bool", "vec2", "vec4"];
    let b = s.as_bytes();
    let mut out = String::with_capacity(s.len());
    let mut i = 0;
    'outer: while i < b.len() {
        if b[i] == b'(' {
            // `(` ws* T ws* `)` not preceded by an identifier (that would be a call)
            let prev = out.trim_end().chars().last();
            let is_call = prev.is_some_and(|c| c.is_ascii_alphanumeric() || c == '_' || c == ']' || c == ')');
            if !is_call {
                let mut j = i + 1;
                while j < b.len() && b[j].is_ascii_whitespace() {
                    j += 1;
                }
                for t in TYPES {
                    let k = j + t.len();
                    if s[j..].starts_with(t) && (k >= b.len() || !is_ident_byte(b[k])) {
                        let mut m = k;
                        while m < b.len() && b[m].is_ascii_whitespace() {
                            m += 1;
                        }
                        if m < b.len() && b[m] == b')' {
                            // operand: a unary-prefixed primary with postfix chain
                            let (start, end) = operand(s, m + 1);
                            if end > start {
                                let inner = rewrite_casts(&s[start..end]);
                                out.push_str(t);
                                out.push('(');
                                out.push_str(&inner);
                                out.push(')');
                                i = end;
                                continue 'outer;
                            }
                        }
                    }
                }
            }
        }
        let ch = s[i..].chars().next().unwrap();
        out.push(ch);
        i += ch.len_utf8();
    }
    out
}

/// The extent of a cast operand starting at `from`: `-`/`!`/`~` prefixes, then an
/// identifier / number / parenthesized group, then `[..]`, `(..)`, `.member` postfixes.
fn operand(s: &str, from: usize) -> (usize, usize) {
    let b = s.as_bytes();
    let mut i = from;
    while i < b.len() && b[i].is_ascii_whitespace() {
        i += 1;
    }
    let start = i;
    while i < b.len() && matches!(b[i], b'-' | b'!' | b'~' | b'+') {
        i += 1;
    }
    if i < b.len() && b[i] == b'(' {
        match matched(s, i, b'(', b')') {
            Ok(e) => i = e + 1,
            Err(_) => return (start, start),
        }
    } else {
        let p = i;
        while i < b.len() && (is_ident_byte(b[i]) || b[i] == b'.') {
            i += 1;
        }
        if i == p {
            return (start, start);
        }
    }
    loop {
        if i < b.len() && b[i] == b'[' {
            match matched(s, i, b'[', b']') {
                Ok(e) => i = e + 1,
                Err(_) => break,
            }
        } else if i < b.len() && b[i] == b'(' {
            match matched(s, i, b'(', b')') {
                Ok(e) => i = e + 1,
                Err(_) => break,
            }
        } else if i + 1 < b.len() && b[i] == b'.' && is_ident_byte(b[i + 1]) {
            i += 1;
            while i < b.len() && is_ident_byte(b[i]) {
                i += 1;
            }
        } else {
            break;
        }
    }
    (start, i)
}

/// Translate a CUDA-C subset source string to one GLSL module per `__global__` kernel.
pub fn cuda_to_glsl(src: &str) -> Result<Vec<GlslKernel>> {
    let pre: String = strip_comments(src)
        .lines()
        .filter(|l| {
            let t = l.trim_start();
            !(t.starts_with("#include") || t.starts_with("#pragma"))
        })
        .collect::<Vec<_>>()
        .join("\n");
    let mut s = pre.replace("extern \"C\"", "");
    for (from, to) in [
        ("__restrict__", ""),
        ("__restrict", ""),
        ("__forceinline__", ""),
        ("__inline__", ""),
        ("inline", ""),
        ("__host__", ""),
        ("__device__", ""),
        ("__launch_bounds__", ""),
        ("static", ""),
    ] {
        s = replace_ident(&s, from, to);
    }
    if find_ident(&s, "__syncwarp").is_some() || find_ident(&s, "atomicAdd").is_some() || s.contains("__shfl") {
        bail!("warp intrinsics and atomics are not supported by the CUDA→GLSL translator");
    }
    // Identifiers that are keywords in GLSL but legal in C (`out`, `in`, `sample`, …).
    for kw in GLSL_RESERVED {
        s = replace_ident(&s, kw, &format!("_cu_{kw}"));
    }
    s = s.replace("__syncthreads()", "barrier()");
    s = s.replace("unsigned int", "uint");
    for (from, to) in [
        ("unsigned", "uint"),
        ("size_t", "uint"),
        ("float2", "vec2"),
        ("float4", "vec4"),
        ("int2", "ivec2"),
        ("int4", "ivec4"),
        ("make_float2", "vec2"),
        ("make_float4", "vec4"),
        ("make_int2", "ivec2"),
        ("expf", "exp"),
        ("__expf", "exp"),
        ("logf", "log"),
        ("__logf", "log"),
        ("log2f", "log2"),
        ("log10f", "_cu_log10"),
        ("log10", "_cu_log10"),
        ("sqrtf", "sqrt"),
        ("rsqrtf", "inversesqrt"),
        ("rsqrt", "inversesqrt"),
        ("sinf", "sin"),
        ("__sinf", "sin"),
        ("cosf", "cos"),
        ("__cosf", "cos"),
        ("tanf", "tan"),
        ("tanhf", "tanh"),
        ("asinf", "asin"),
        ("acosf", "acos"),
        ("atanf", "atan"),
        ("atan2f", "atan"),
        ("atan2", "atan"),
        ("powf", "pow"),
        ("__powf", "pow"),
        ("fabsf", "abs"),
        ("fabs", "abs"),
        ("fminf", "min"),
        ("fmin", "min"),
        ("fmaxf", "max"),
        ("fmax", "max"),
        ("fmaf", "fma"),
        ("floorf", "floor"),
        ("ceilf", "ceil"),
        ("roundf", "round"),
        ("truncf", "trunc"),
        ("exp2f", "exp2"),
        ("expf2", "exp2"),
        ("__fdividef", "_cu_div"),
    ] {
        s = replace_ident(&s, from, to);
    }
    s = rewrite_casts(&s);

    // Split into module-scope code (helpers, constants) and kernels.
    let mut globals = String::new();
    let mut kernels: Vec<(String, String, String)> = Vec::new(); // (name, params, body)
    let mut rest = s.as_str();
    loop {
        let Some(gidx) = find_ident(rest, "__global__") else {
            globals.push_str(rest);
            break;
        };
        globals.push_str(&rest[..gidx]);
        let after = &rest[gidx + "__global__".len()..];
        let Some(lparen) = after.find('(') else {
            bail!("`__global__` with no parameter list");
        };
        let name = last_ident(after[..lparen].trim_end()).ok_or_else(|| anyhow::anyhow!("could not find a kernel name before `(`"))?;
        let params_end = matched(after, lparen, b'(', b')')?;
        let params = after[lparen + 1..params_end].to_string();
        let body_region = &after[params_end + 1..];
        let Some(lb) = body_region.find('{') else {
            bail!("kernel `{name}` has no body");
        };
        let lbrace = params_end + 1 + lb;
        let body_end = matched(after, lbrace, b'{', b'}')?;
        kernels.push((name, params, after[lbrace + 1..body_end].to_string()));
        rest = &after[body_end + 1..];
    }
    if find_ident(&globals, "__shared__").is_some() {
        bail!("`__shared__` is only supported inside `__global__` kernels");
    }

    let mut out = Vec::new();
    for (name, params, body) in kernels {
        let mut buffers = String::new();
        let mut push_fields = String::new();
        let mut locals = String::new();
        let mut sig = Vec::new();
        let (mut nbuf, mut push) = (0u32, 0usize);
        for raw in split_top_level(&params) {
            let p = raw.trim();
            if p.is_empty() || p == "void" {
                continue;
            }
            let is_ptr = p.contains('*');
            let pname = last_ident(p).ok_or_else(|| anyhow::anyhow!("parameter `{p}` has no name"))?;
            let typ = p[..p.rfind(&pname).unwrap()].replace('*', " ");
            if typ.trim().is_empty() {
                bail!("parameter `{p}` has no type");
            }
            if is_ptr {
                let ro = typ.split_whitespace().any(|w| w == "const");
                let et = glsl_type(&typ)?;
                if nbuf as usize >= crate::MAX_PTR_PARAMS {
                    bail!("kernel `{name}`: at most {} pointer parameters", crate::MAX_PTR_PARAMS);
                }
                buffers.push_str(&format!(
                    "layout(std430, set = 0, binding = {nbuf}) {}buffer _CuB{nbuf} {{ {et} {pname}[]; }};\n",
                    if ro { "readonly " } else { "" }
                ));
                nbuf += 1;
                sig.push(Param { name: pname, is_pointer: true, byte_size: 8 });
            } else {
                let gt = glsl_type(&typ)?;
                let sz = glsl_size(gt);
                if push % sz != 0 {
                    bail!("kernel `{name}`: scalar `{pname}` would be misaligned in the push-constant block; reorder params");
                }
                push += sz;
                push_fields.push_str(&format!("{gt} {pname}; "));
                locals.push_str(&format!("    {gt} {pname} = _cu_p.{pname};\n"));
                sig.push(Param { name: pname, is_pointer: false, byte_size: sz });
            }
        }
        if push > crate::MAX_PUSH_BYTES {
            bail!("kernel `{name}`: scalar params use {push} bytes; at most {} fit in push constants", crate::MAX_PUSH_BYTES);
        }
        // Hoist __shared__ declarations to module scope.
        let mut shared = String::new();
        let mut b = body;
        while let Some(i) = find_ident(&b, "__shared__") {
            let end = b[i..].find(';').map(|e| i + e + 1).ok_or_else(|| anyhow::anyhow!("unterminated __shared__ declaration"))?;
            let decl = b[i + "__shared__".len()..end].trim().to_string();
            if decl.starts_with("extern") {
                bail!("dynamic `extern __shared__` memory is not supported");
            }
            shared.push_str(&format!("shared {}\n", naga_array_dims(&decl)));
            b.replace_range(i..end, "");
        }
        let pc = if push_fields.is_empty() {
            String::new()
        } else {
            format!("layout(push_constant) uniform _CuP {{ {push_fields}}} _cu_p;\n")
        };
        let template = format!(
            "#version 450\n\
             layout(local_size_x = @BX@, local_size_y = @BY@, local_size_z = @BZ@) in;\n\
             {buffers}{pc}\
             const ivec3 blockDim = ivec3(@BX@, @BY@, @BZ@);\n\
             float _cu_log10(float x) {{ return log(x) * 0.43429448190325176; }}\n\
             float _cu_div(float a, float b) {{ return a / b; }}\n\
             {shared}{globals}\n\
             void main() {{\n\
             \x20   ivec3 threadIdx = ivec3(gl_LocalInvocationID);\n\
             \x20   ivec3 blockIdx = ivec3(gl_WorkGroupID);\n\
             \x20   ivec3 gridDim = ivec3(gl_NumWorkGroups);\n\
             {locals}{b}\n}}\n"
        );
        out.push(GlslKernel { sig: KernelSig { name, params: sig }, push_bytes: push, template });
    }
    Ok(out)
}

/// naga's GLSL frontend builds `T x[A][B]` as an array of A-element arrays with B
/// outer elements (it wraps the type once per `[]` in source order), the reverse of C
/// and GLSL. Indexing `x[i][j]` then bounds-checks `i < B` and `j < A`, so any
/// non-square shared tile silently reads zeros and drops writes. Reverse the
/// dimensions in the declaration so the C meaning survives (a no-op for 1-D arrays).
fn naga_array_dims(decl: &str) -> String {
    let Some(open) = decl.find('[') else { return decl.to_string() };
    let Some(close) = decl.rfind(']') else { return decl.to_string() };
    let dims: Vec<&str> = decl[open..=close].split('[').filter(|d| !d.is_empty()).map(|d| d.trim_end_matches(']')).collect();
    if dims.len() < 2 {
        return decl.to_string();
    }
    let rev: String = dims.iter().rev().map(|d| format!("[{d}]")).collect();
    format!("{}{}{}", &decl[..open], rev, &decl[close + 1..])
}

#[cfg(test)]
mod glsl_tests {
    use super::*;

    #[test]
    fn multi_dim_shared_is_reversed_for_naga() {
        assert_eq!(naga_array_dims("float t[16][17];"), "float t[17][16];");
        assert_eq!(naga_array_dims("float t[64];"), "float t[64];");
        assert_eq!(naga_array_dims("int x[2][3][4];"), "int x[4][3][2];");
    }

    #[test]
    fn casts_and_types() {
        assert_eq!(rewrite_casts("float y = (float)i * 2;"), "float y = float(i) * 2;");
        assert_eq!(rewrite_casts("(int)(a + b)"), "int((a + b))");
        assert_eq!(rewrite_casts("f((float)x[i].y)"), "f(float(x[i].y))");
        assert_eq!(rewrite_casts("foo(x)"), "foo(x)");
    }

    #[test]
    fn translates_shared_and_params() {
        let k = cuda_to_glsl(
            "extern \"C\" __global__ void s(const float* x, float* out, unsigned int n, float a) {\n\
               __shared__ float t[64];\n t[threadIdx.x] = x[0] * a; __syncthreads(); out[0] = fmaxf(t[0], (float)n); }",
        )
        .unwrap();
        assert_eq!(k.len(), 1);
        let src = k[0].source([64, 1, 1]);
        assert!(src.contains("readonly buffer _CuB0 { float x[]; }"), "{src}");
        assert!(src.contains("shared float t[64];"), "{src}");
        assert!(src.contains("barrier()") && src.contains("max(t[0], float(n))"), "{src}");
        assert_eq!(k[0].push_bytes, 8);
        assert!(cuda_to_glsl("__global__ void k(double* d) {}").is_err());
    }
}
