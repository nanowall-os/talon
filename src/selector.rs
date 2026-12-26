// SPDX-License-Identifier: Apache-2.0
//! Constrained single-token inference for small tool menus. The model picks a
//! function name by its unique first token. Only literal, unambiguous arguments can be copied locally.
use crate::engine::{Engine, Timings};
use crate::model::State;
use crate::tools::Tools;
use anyhow::{ensure, Result};
use serde_json::{json, Map, Value};
use std::net::IpAddr;
use std::time::Instant;

#[derive(Default)]
pub struct Selector {
    prefix: Option<(Vec<u32>, State)>,
}

fn literal(schema: &Value, query: &str) -> Option<Map<String, Value>> {
    let props = schema["properties"].as_object()?;
    let mut args = Map::new();
    if props.is_empty() {
        return Some(args);
    }
    if props.len() != 1 || schema["required"].as_array()?.len() != 1 {
        return None;
    }
    let (key, spec) = props.iter().next()?;
    let mut candidates = query.split_whitespace().filter_map(|word| {
        let word = word
            .trim_matches(|c| "#,?!()[];".contains(c))
            .trim_end_matches('.');
        match spec["type"].as_str()? {
            "integer" if word.bytes().all(|c| c.is_ascii_digit()) => {
                word.parse::<i64>().ok().map(Value::from)
            }
            "string" if matches!(key.as_str(), "ip" | "address" | "ip_address") => {
                word.parse::<IpAddr>().ok().map(|_| Value::from(word))
            }
            _ => None,
        }
    });
    let arg = candidates.next()?;
    if candidates.next().is_some() {
        return None;
    }
    args.insert(key.clone(), arg);
    Some(args)
}

impl Selector {
    pub fn select(
        &mut self,
        engine: &Engine,
        tools: &Tools,
        body: &Value,
    ) -> Result<Option<(Value, Timings, usize)>> {
        if !tools.active()
            || tools.functions.len() > 9
            || std::env::var_os("TALON_DISABLE_SELECTOR").is_some()
        {
            return Ok(None);
        }
        let msgs = body["messages"].as_array().unwrap();
        let (system, q) = match msgs.as_slice() {
            [s, q] if s["role"] == "system" && q["role"] == "user" => {
                (s["content"].as_str().unwrap_or(""), q)
            }
            [q] if q["role"] == "user" => ("", q),
            _ => return Ok(None),
        };
        let Some(query) = q["content"].as_str() else {
            return Ok(None);
        };
        // A named choice with fully specified inputs requires no inference.
        if let Some(name) = &tools.forced {
            let schema = &tools.functions[name]["function"]["parameters"];
            if let Some(args) = literal(schema, query) {
                return Ok(Some((tools.call(name, args)?, Timings::default(), 0)));
            }
            return Ok(None);
        }
        let mut menu = String::from("Route each question to one function by name.\n");
        let mut choices = Vec::new();
        if !tools.required {
            choices.push(("NONE", Some(Map::new())));
            menu.push_str("NONE: unrelated, greetings or changes.\n");
        }
        for (name, f) in &tools.functions {
            if name == "NONE" {
                return Ok(None);
            }
            let def = &f["function"];
            let args = literal(&def["parameters"], query);
            choices.push((name.as_str(), args));
            menu.push_str(&format!(
                "{name}: {}\n",
                def["description"].as_str().unwrap_or("")
            ));
        }
        let mut ids = Vec::new();
        for (name, _) in &choices {
            let tokens = engine.encode(&format!(" {name}"))?;
            if tokens.is_empty() || ids.contains(&tokens[0]) {
                return Ok(None);
            }
            ids.push(tokens[0]);
        }
        let start = Instant::now();
        let pre = engine.encode(&format!("{system}\n{menu}Question:"))?;
        let suffix = engine.encode(&format!(" {query}\nFunction:"))?;
        ensure!(pre.len() + suffix.len() <= 4096, "selector prompt too long");
        let hit = self.prefix.as_ref().is_some_and(|(key, _)| key == &pre);
        if !hit {
            self.prefix = None;
            let mut state = engine.model.new_state();
            engine.model.hidden(&pre, &mut state)?;
            self.prefix = Some((pre.clone(), state));
        }
        let mut st = self.prefix.as_ref().unwrap().1.clone();
        let logits = engine.model.choice_logits(&suffix, &mut st, &ids)?;
        let mut best = None;
        for (i, &score) in logits.iter().enumerate() {
            if best.is_none_or(|(_, s)| score > s) {
                best = Some((i, score));
            }
        }
        let Some((index, _)) = best else {
            return Ok(None);
        };
        let (name, args) = choices.swap_remove(index);
        let choice = if name == "NONE" {
            if !system.split_whitespace().any(|w| w == "NONE") {
                return Ok(None);
            }
            json!({"index":0,"message":{"role":"assistant","content":"NONE"},"finish_reason":"stop"})
        } else {
            let Some(args) = args else { return Ok(None) };
            tools.call(name, args)?
        };
        let tm = Timings {
            prompt_n: pre.len() + suffix.len(),
            prompt_ms: start.elapsed().as_secs_f64() * 1000.,
            predicted_n: 1,
            ..Default::default()
        };
        Ok(Some((choice, tm, if hit { pre.len() } else { 0 })))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn only_grounded_arguments() {
        let id = json!({"properties":{"id":{"type":"integer"}},"required":["id"]});
        assert_eq!(literal(&id, "Read #8?").unwrap()["id"], 8);
        assert!(literal(&id, "Read 1 and 2").is_none());
        assert!(literal(&id, "Read 1.5").is_none());
        let ip = json!({"properties":{"ip":{"type":"string"}},"required":["ip"]});
        assert_eq!(literal(&ip, "Read 192.0.2.9?").unwrap()["ip"], "192.0.2.9");
        assert_eq!(literal(&ip, "Read ::1?").unwrap()["ip"], "::1");
        assert!(literal(&ip, "Read 192.0.2.500?").is_none());
    }
}
