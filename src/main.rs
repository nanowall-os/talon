// SPDX-License-Identifier: Apache-2.0
//! nanoWall Talon CLI.
//!
//!   talon --version                                            version and commit
//!   talon run   -m MODEL_DIR [-n 128] [--system TEXT] PROMPT   greedy chat completion, prints timings
//!   talon logits -m MODEL_DIR IDS...                           top-10 next-token logits for raw token ids
//!   talon step  -m MODEL_DIR [-n 128] PROMPT                   decode-step cost for 1..=4 rows
//!   (run/logits/step/serve take --npu: quantized linears on the RK3588 NPU)
//!   talon serve -m MODEL_DIR [--port 18099] [--name kestrel-zero]  OpenAI-style /v1/chat/completions on 127.0.0.1
//!   talon npu-info                                             RK3588 NPU driver probe (Linux only)
//!   talon npu-membench                                         NPU buffer read/write/sync bandwidth
//!   talon npu-linear [m=16 k=2048 n=6144 bits=8 cores=3 iters=5]  one NPU linear layer vs CPU reference
//!   talon npu-matmul m=16 k=32 n=32 w=4 [r=0.015625] [core=1] [iters=1] [oprec=0] [pprec=0] [omode=2] [fp16=0]
//!                    [scale=S shift=S] [elem=1] [flags=0] [acc=fp32 elem=4]  one int8 matmul on the NPU vs CPU reference

mod config;
mod deltachunk;
mod engine;
mod model;
#[cfg(target_os = "linux")]
mod npu;
mod ops;
mod selector;
mod server;
mod tools;
mod weights;

use anyhow::{bail, Context, Result};
use engine::{Engine, Message};
use std::path::PathBuf;

/// "talon 0.1.0 (abc1234, aarch64)": TALON_GIT_SHA is set by the release build.
fn version() -> String {
    let sha = option_env!("TALON_GIT_SHA").unwrap_or("dev");
    let sha = &sha[..sha.len().min(7)];
    format!(
        "talon {} ({sha}, {})",
        env!("CARGO_PKG_VERSION"),
        std::env::consts::ARCH
    )
}

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let Some(cmd) = args.first().cloned() else {
        bail!("usage: talon run|logits|serve -m MODEL_DIR ...");
    };
    if cmd == "--version" || cmd == "-V" || cmd == "version" {
        println!("{}", version());
        return Ok(());
    }
    #[cfg(target_os = "linux")]
    if cmd.starts_with("npu-") {
        return npu_cmd(&cmd, &args[1..]);
    }
    let mut model = None;
    let mut n = 128usize;
    let mut port = 18099u16;
    let mut name = String::from("kestrel-zero");
    let mut system = None;
    let mut npu_on = false;
    let mut rest = Vec::new();
    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "-m" | "--model" => {
                model = args.get(i + 1).map(PathBuf::from);
                i += 1;
            }
            "-n" => {
                n = args.get(i + 1).context("-n value")?.parse()?;
                i += 1;
            }
            "--port" => {
                port = args.get(i + 1).context("--port value")?.parse()?;
                i += 1;
            }
            "--name" => {
                name = args.get(i + 1).context("--name value")?.clone();
                i += 1;
            }
            "--npu" => npu_on = true,
            "--system" => {
                system = args.get(i + 1).cloned();
                i += 1;
            }
            other => rest.push(other.to_string()),
        }
        i += 1;
    }
    let dir = model.context("-m MODEL_DIR is required")?;
    let t0 = std::time::Instant::now();
    let engine = if npu_on {
        #[cfg(target_os = "linux")]
        {
            let cores = std::env::var("TALON_NPU_CORES")
                .ok()
                .and_then(|v| v.parse().ok())
                .unwrap_or(3);
            let ctx = npu::linear::Ctx::open(cores)?;
            let counts = std::rc::Rc::new(std::cell::Cell::new((0, 0)));
            let mut place = model::Model::npu_placer(ctx.clone(), counts.clone());
            let mut e = Engine::load_with(&dir, &mut place)?;
            e.model.set_gemm(ctx);
            let (moved, kept) = counts.get();
            eprintln!("talon: {moved} linears on NPU ({cores} cores), {kept} on CPU");
            e
        }
        #[cfg(not(target_os = "linux"))]
        bail!("--npu needs the RK3588 (Linux)")
    } else {
        Engine::load(&dir)?
    };
    eprintln!(
        "talon: loaded {} in {:.1}s",
        dir.display(),
        t0.elapsed().as_secs_f64()
    );
    match cmd.as_str() {
        "run" => {
            let mut msgs = Vec::new();
            if let Some(s) = system {
                msgs.push(Message {
                    role: "system".into(),
                    content: s,
                });
            }
            msgs.push(Message {
                role: "user".into(),
                content: rest.join(" "),
            });
            let ids = engine.encode(&Engine::render(&msgs))?;
            let (text, tm) = engine.generate(&ids, n)?;
            println!("{text}");
            eprintln!(
                "prompt {} tok {:.1} tok/s | gen {} tok {:.2} tok/s",
                tm.prompt_n,
                tm.prompt_n as f64 / (tm.prompt_ms / 1e3),
                tm.predicted_n,
                tm.predicted_n as f64 / (tm.predicted_ms / 1e3).max(1e-9)
            );
            if tm.drafted > 0 {
                eprintln!(
                    "mtp: {} of {} drafts accepted ({:.0} %)",
                    tm.accepted,
                    tm.drafted,
                    100.0 * tm.accepted as f64 / tm.drafted as f64
                );
            }
        }
        "step" => {
            // Decode-step cost after a prompt: `n` timed forwards of 1..=4 rows each (rolled back after).
            let ids = engine.encode(&Engine::render(&[Message {
                role: "user".into(),
                content: rest.join(" "),
            }]))?;
            let m = &engine.model;
            let mut st = m.new_state();
            m.forward(&ids, &mut st)?;
            let kv = m.kv_width();
            for rows in 1..=4usize {
                let toks = vec![279u32; rows];
                for v in &ops::PROF {
                    v.store(0, std::sync::atomic::Ordering::Relaxed);
                }
                let p0 = st.pos;
                let t0 = std::time::Instant::now();
                for _ in 0..n {
                    st.ckpt_row = Some(0);
                    m.forward_ex(&toks, &mut st, true)?;
                    st.ckpt_row = None;
                    // pos and KV back to p0 (DeltaNet state keeps row 0: timing only).
                    st.rollback(p0 - 1, 0, kv);
                }
                let ms = t0.elapsed().as_secs_f64() * 1e3 / n as f64;
                let parts: Vec<String> = ops::PROF_NAMES
                    .iter()
                    .zip(&ops::PROF)
                    .map(|(nm, v)| {
                        format!(
                            "{nm} {:.1}",
                            v.load(std::sync::atomic::Ordering::Relaxed) as f64 / 1e6 / n as f64
                        )
                    })
                    .collect();
                eprintln!("rows {rows}: {ms:.1} ms | {}", parts.join(", "));
            }
        }
        "logits" => {
            let ids: Vec<u32> = rest.iter().map(|s| s.parse()).collect::<Result<_, _>>()?;
            let mut st = engine.model.new_state();
            let logits = engine.model.forward(&ids, &mut st)?;
            let mut idx: Vec<usize> = (0..logits.len()).collect();
            idx.sort_by(|a, b| logits[*b].total_cmp(&logits[*a]));
            for &j in idx.iter().take(10) {
                println!("{j}\t{:.4}", logits[j]);
            }
        }
        "serve" => server::serve(engine, port, &name)?,
        other => bail!("unknown command {other}"),
    }
    Ok(())
}

#[cfg(target_os = "linux")]
fn npu_cmd(cmd: &str, args: &[String]) -> Result<()> {
    let kv: std::collections::HashMap<&str, &str> =
        args.iter().filter_map(|a| a.split_once('=')).collect();
    let num = |k: &str, d: u32| -> Result<u32> {
        match kv.get(k) {
            Some(v) if v.starts_with("0x") => Ok(u32::from_str_radix(&v[2..], 16)?),
            Some(v) => Ok(v.parse()?),
            None => Ok(d),
        }
    };
    match cmd {
        "npu-info" => npu::info(),
        "npu-membench" => npu::membench(),
        "npu-matmul" => {
            let i4 = num("i4", 0)? != 0;
            let (m, k, n, w) = (
                num("m", 16)?,
                num("k", 32)?,
                num("n", if i4 { 64 } else { 32 })?,
                num("w", 4)?,
            );
            let s = if i4 {
                npu::Shape::new4(m, k, n, w)?
            } else {
                npu::Shape::new(m, k, n, w)?
            };
            let r: f32 = kv
                .get("r")
                .map(|v| v.parse())
                .transpose()?
                .unwrap_or(1.0 / 64.0);
            let mut o = if i4 {
                npu::OutCfg::acc_i4(&s)
            } else if kv.get("acc") == Some(&"fp32") {
                npu::OutCfg::acc_fp32(&s)
            } else {
                npu::OutCfg::int8(r)
            };
            if kv.contains_key("scale") {
                o.cvt_scale = num("scale", 0)?;
                o.cvt_shift = num("shift", 0)?;
            }
            o.out_precision = num("oprec", o.out_precision)?;
            o.proc_precision = num("pprec", o.proc_precision)?;
            o.output_mode = num("omode", 2)?;
            o.fp32tofp16 = num("fp16", 0)? != 0;
            o.cvt_offset = num("offset", 0)?;
            o.wdma_ch = kv.get("wch").map(|v| v.parse()).transpose()?;
            o.size_c = num("sizec", 0)?;
            if let Some(v) = kv.get("sadd") {
                o.surf_add = Some(v.parse()?);
            }
            o.surf_len = num("surflen", 0)?;
            o.cube_ch = kv.get("cch").map(|v| v.parse()).transpose()?;
            o.dpu_proc = num("dpp", o.dpu_proc)?;
            o.dpu_in = num("dip", o.dpu_in)?;
            o.size_e = num("sizee", o.size_e)?;
            o.rdma_ch = kv.get("rch").map(|v| v.parse()).transpose()?;
            let ok = npu::matmul_test(
                s,
                o,
                num("elem", if i4 { 2 } else { 1 })?,
                num("core", 1)?,
                num("flags", 0)?,
                num("iters", 1)?,
            )?;
            println!("{}", if ok { "MATCH" } else { "MISMATCH" });
            Ok(())
        }
        "npu-linear" => {
            let (m, k, n) = (
                num("m", 16)? as usize,
                num("k", 2048)? as usize,
                num("n", 6144)? as usize,
            );
            let cores = num("cores", 3)?;
            let iters = num("iters", 5)?;
            let mut rng = npu::Rng::new(7);
            let bits = num("bits", 8)?;
            let wr = num("wr", 8)? as i32;
            // wpos=1 + xpos=1: all-positive weights and inputs, so int16 partials overflow (tests the safe rerun).
            let wpos = num("wpos", 0)? == 1;
            let xpos = num("xpos", 0)? == 1;
            let w: Vec<i8> = (0..n * k)
                .map(|_| {
                    if bits == 4 && wpos {
                        rng.i8_in(0, wr - 1)
                    } else if bits == 4 {
                        rng.i8_in(-wr, wr - 1)
                    } else {
                        rng.i8_in(-127, 127)
                    }
                })
                .collect();
            let scale: Vec<f32> = (0..n).map(|i| 1e-3 * (1.0 + (i % 7) as f32)).collect();
            let x: Vec<f32> = (0..m * k)
                .map(|_| {
                    if xpos {
                        0.9 + (rng.next() % 101) as f32 / 1000.0
                    } else {
                        (rng.next() % 2001) as f32 / 1000.0 - 1.0
                    }
                })
                .collect();
            let cpu = weights::Linear::Q8 {
                w: w.clone(),
                scale: scale.clone(),
                n,
                k,
                bits: 8,
            };
            let t0 = std::time::Instant::now();
            let want = ops::linear(&cpu, &x, m);
            let cpu_ms = t0.elapsed().as_secs_f64() * 1e3;
            let ctx = npu::linear::Ctx::open(cores)?;
            let lin = if bits == 4 {
                let l = npu::linear4::NpuLinear4::new(ctx, &w, &scale, n, k)?;
                println!("int4 plan: {}", l.debug_tasks(m)?);
                npu::linear4::AnyLinear::I4(l)
            } else {
                npu::linear4::AnyLinear::I8(npu::linear::NpuLinear::new(ctx, &w, &scale, n, k)?)
            };
            let got = lin.forward(&x, m)?;
            let mut maxrel = 0f32;
            for (a, b) in want.iter().zip(&got) {
                maxrel = maxrel.max((a - b).abs() / a.abs().max(1e-3));
            }
            let t1 = std::time::Instant::now();
            for _ in 0..iters {
                lin.forward(&x, m)?;
            }
            let ms = t1.elapsed().as_secs_f64() * 1e3 / iters as f64;
            println!(
                "M={m} K={k} N={n} cores={cores} tasks={}: NPU {ms:.2} ms ({:.0} GOPS), CPU {cpu_ms:.1} ms, max rel err {maxrel:.2e}",
                lin.debug_tasks(m)?,
                2.0 * (m * k * n) as f64 / (ms * 1e-3) / 1e9
            );
            println!("{}", if maxrel < 1e-4 { "MATCH" } else { "MISMATCH" });
            Ok(())
        }
        other => bail!("unknown command {other}"),
    }
}
