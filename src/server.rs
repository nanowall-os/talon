// SPDX-License-Identifier: Apache-2.0
//! Minimal OpenAI-compatible HTTP server (one request at a time, loopback only).
//! Endpoints: GET /health, GET /v1/models, POST /v1/chat/completions (non-streaming, greedy).
//! Responses carry llama.cpp-style `timings` so existing tooling reports prompt/generation speed.

use crate::engine::Engine;
use crate::tools::Tools;
use anyhow::{anyhow, Result};
use serde_json::{json, Value};
use std::io::Read;
use tiny_http::{Header, Method, Response, Server};

const MAX_BODY: usize = 1 << 20;

fn reply(req: tiny_http::Request, code: u16, body: Value) {
    let data = body.to_string();
    let mut resp = Response::from_string(data).with_status_code(code);
    if let Ok(h) = Header::from_bytes(&b"Content-Type"[..], &b"application/json"[..]) {
        resp.add_header(h);
    }
    let _ = req.respond(resp);
}

fn chat(
    selector: &mut crate::selector::Selector,
    engine: &Engine,
    name: &str,
    body: &Value,
) -> Result<Value> {
    let tools = Tools::parse(body)?;
    let list = tools.messages(body)?;
    let max = body
        .get("max_tokens")
        .and_then(Value::as_u64)
        .unwrap_or(512)
        .min(4096) as usize;
    let ids = engine.encode(&Engine::render(&list))?;
    anyhow::ensure!(
        !ids.is_empty() && ids.len() <= 8192,
        "prompt outside context limit"
    );
    anyhow::ensure!(max > 0, "max_tokens must be positive");
    let (choice, tm, cached) = if tools.declines_change(body) {
        anyhow::ensure!(!tools.required, "read-only request cannot require a change");
        let choice = json!({"index":0,"message":{"role":"assistant","content":"Read-only tools cannot make changes."},"finish_reason":"stop"});
        (
            choice,
            crate::engine::Timings {
                prompt_n: ids.len(),
                ..Default::default()
            },
            0,
        )
    } else if let Some(v) = selector.select(engine, &tools, body)? {
        v
    } else {
        let (text, tm) = engine.generate(&ids, max)?;
        (tools.choice(&text)?, tm, 0)
    };
    Ok(json!({
        "object": "chat.completion",
        "model": name,
        "choices": [choice],
        "usage": {"prompt_tokens": tm.prompt_n, "completion_tokens": tm.predicted_n,
                  "total_tokens": tm.prompt_n + tm.predicted_n},
        "timings": {
            "cache_n":cached, "prompt_n": tm.prompt_n, "prompt_ms": tm.prompt_ms,
            "prompt_per_second": if tm.prompt_ms>0.0 {(tm.prompt_n-cached) as f64 * 1000.0 / tm.prompt_ms} else {0.0},
            "predicted_n": tm.predicted_n, "predicted_ms": tm.predicted_ms,
            "draft_n": tm.drafted, "draft_n_accepted": tm.accepted,
            "predicted_per_second": if tm.predicted_ms>0.0 {tm.predicted_n as f64 * 1000.0 / tm.predicted_ms} else {0.0},
        }
    }))
}

pub fn serve(engine: Engine, port: u16, name: &str) -> Result<()> {
    let server =
        Server::http(("127.0.0.1", port)).map_err(|e| anyhow!("bind 127.0.0.1:{port}: {e}"))?;
    eprintln!("talon: serving {name} on 127.0.0.1:{port}");
    let mut selector = crate::selector::Selector::default();
    for mut req in server.incoming_requests() {
        let url = req.url().to_string();
        match (req.method(), url.as_str()) {
            (Method::Get, "/health") => reply(req, 200, json!({"status": "ok"})),
            (Method::Get, "/v1/models") => reply(
                req,
                200,
                json!({"object": "list", "data": [{"id": name, "object": "model", "owned_by": "nanowall"}]}),
            ),
            (Method::Post, "/v1/chat/completions") => {
                let mut buf = Vec::new();
                let read = req
                    .as_reader()
                    .take(MAX_BODY as u64 + 1)
                    .read_to_end(&mut buf);
                if read.is_err() || buf.len() > MAX_BODY {
                    reply(req, 413, json!({"error": {"message": "body too large"}}));
                    continue;
                }
                match serde_json::from_slice::<Value>(&buf)
                    .map_err(anyhow::Error::from)
                    .and_then(|b| chat(&mut selector, &engine, name, &b))
                {
                    Ok(v) => reply(req, 200, v),
                    Err(e) => reply(req, 400, json!({"error": {"message": e.to_string()}})),
                }
            }
            _ => reply(req, 404, json!({"error": {"message": "not found"}})),
        }
    }
    Ok(())
}
