// SPDX-License-Identifier: Apache-2.0
//! OpenAI function calls for the Qwen template. No dispatch or side effects.
use crate::engine::Message;
use anyhow::{anyhow, bail, ensure, Result};
use serde_json::{json, Map, Value};
use std::collections::{BTreeMap, HashSet};
use std::sync::atomic::{AtomicU64, Ordering};

static CALL_ID: AtomicU64 = AtomicU64::new(1);

fn ident(s: &str) -> bool {
    (1..=64).contains(&s.len())
        && s.bytes()
            .all(|c| c.is_ascii_alphanumeric() || matches!(c, b'_' | b'-'))
}

fn text(v: &Value) -> Result<&str> {
    v.as_str().ok_or_else(|| anyhow!("expected string"))
}

fn matches(value: &Value, schema: &Value) -> bool {
    let valid = match schema["type"].as_str() {
        Some("integer") => value.is_i64() || value.is_u64(),
        Some("number") => value.is_number(),
        Some("string") => value.is_string(),
        Some("boolean") => value.is_boolean(),
        _ => false,
    };
    valid
        && schema
            .get("enum")
            .is_none_or(|e| e.as_array().is_some_and(|a| a.contains(value)))
}

#[derive(Default)]
pub struct Tools {
    pub(crate) functions: BTreeMap<String, Value>,
    pub(crate) required: bool,
    pub(crate) forced: Option<String>,
    disabled: bool,
}

impl Tools {
    // Conservative routing guard, separate from the caller's authorization boundary.
    // In a read-only conversation a request to change state shouldn't trigger even a lookup.
    pub fn declines_change(&self, body: &Value) -> bool {
        if !self.active() {
            return false;
        }
        let Some(messages) = body["messages"].as_array() else {
            return false;
        };
        let read_only = messages.iter().any(|m| {
            m["role"] == "system"
                && m["content"]
                    .as_str()
                    .is_some_and(|s| s.to_ascii_lowercase().contains("read-only"))
        });
        let Some(m) = messages.last().filter(|m| m["role"] == "user") else {
            return false;
        };
        read_only
            && m["content"].as_str().is_some_and(|s| {
                s.to_ascii_lowercase()
                    .split(|c: char| !c.is_alphabetic())
                    .any(|w| {
                        matches!(
                            w,
                            "reboot"
                                | "restart"
                                | "shut"
                                | "update"
                                | "install"
                                | "remove"
                                | "uninstall"
                                | "delete"
                                | "write"
                                | "disable"
                                | "enable"
                                | "dismiss"
                                | "acknowledge"
                                | "reopen"
                                | "apply"
                                | "modify"
                                | "reset"
                                | "execute"
                                | "unblock"
                                | "block"
                                | "overwrite"
                                | "approve"
                                | "shutdown"
                                | "create"
                                | "change"
                        )
                    })
            })
    }

    pub fn parse(body: &Value) -> Result<Self> {
        let mut out = Tools::default();
        if let Some(tools) = body.get("tools").filter(|v| !v.is_null()) {
            let tools = tools
                .as_array()
                .ok_or_else(|| anyhow!("expected tools array"))?;
            ensure!(
                tools.len() <= 32
                    && tools.iter().map(|t| t.to_string().len()).sum::<usize>() <= 16384,
                "tools too large"
            );
            for tool in tools {
                ensure!(tool["type"] == "function", "only functions supported");
                let f = &tool["function"];
                let name = text(&f["name"])?;
                ensure!(
                    ident(name) && !out.functions.contains_key(name),
                    "invalid or duplicate function"
                );
                let mut schema = f
                    .get("parameters")
                    .cloned()
                    .unwrap_or(json!({"type":"object"}));
                ensure!(schema["type"] == "object", "expected object parameters");
                if schema.get("properties").is_none() {
                    schema["properties"] = json!({});
                }
                if schema.get("required").is_none() {
                    schema["required"] = json!([]);
                }
                let props = schema["properties"]
                    .as_object()
                    .ok_or_else(|| anyhow!("invalid properties"))?;
                ensure!(props.len() <= 32, "too many parameters");
                for (key, s) in props {
                    ensure!(
                        ident(key)
                            && matches!(
                                s["type"].as_str(),
                                Some("integer" | "number" | "string" | "boolean")
                            ),
                        "invalid parameter type or name"
                    );
                    ensure!(
                        s.as_object().unwrap().keys().all(|k| matches!(
                            k.as_str(),
                            "type" | "description" | "enum" | "title" | "default"
                        )),
                        "unsupported parameter constraint"
                    );
                    if let Some(values) = s.get("enum") {
                        ensure!(
                            values.as_array().is_some_and(
                                |vs| !vs.is_empty() && vs.iter().all(|v| matches(v, s))
                            ),
                            "invalid enum"
                        );
                    }
                }
                ensure!(
                    schema.as_object().unwrap().keys().all(|k| matches!(
                        k.as_str(),
                        "type"
                            | "properties"
                            | "additionalProperties"
                            | "required"
                            | "description"
                            | "title"
                    )),
                    "unsupported schema constraint"
                );
                for key in schema["required"]
                    .as_array()
                    .ok_or_else(|| anyhow!("invalid required"))?
                {
                    ensure!(props.contains_key(text(key)?), "unknown required parameter");
                }
                let mut definition = tool.clone();
                definition["function"]["parameters"] = schema;
                out.functions.insert(name.to_string(), definition);
            }
        }
        match body.get("tool_choice") {
            None | Some(Value::Null) => (),
            Some(x) if x == "auto" => (),
            Some(x) if x == "none" => out.disabled = true,
            Some(x) if x == "required" => out.required = true,
            Some(x) if x["type"] == "function" => {
                let name = text(&x["function"]["name"])?;
                ensure!(out.functions.contains_key(name), "unknown tool_choice");
                out.forced = Some(name.into());
                out.required = true;
            }
            _ => bail!("invalid tool_choice"),
        }
        ensure!(
            !out.required || !out.functions.is_empty(),
            "no available tools"
        );
        Ok(out)
    }

    pub fn active(&self) -> bool {
        !self.disabled && !self.functions.is_empty()
    }

    fn schema(&self, name: &str) -> Result<&Value> {
        let def = self
            .functions
            .get(name)
            .ok_or_else(|| anyhow!("undeclared tool"))?;
        Ok(&def["function"]["parameters"])
    }

    fn validate(&self, name: &str, args: &Map<String, Value>) -> Result<()> {
        let schema = self.schema(name)?;
        for (k, v) in args {
            ensure!(
                matches(v, &schema["properties"][k]),
                "unknown or mistyped argument"
            );
        }
        for k in schema["required"].as_array().unwrap() {
            ensure!(args.contains_key(text(k)?), "missing required argument");
        }
        Ok(())
    }

    pub fn messages(&self, body: &Value) -> Result<Vec<Message>> {
        let msgs = body["messages"]
            .as_array()
            .ok_or_else(|| anyhow!("messages missing"))?;
        ensure!(!msgs.is_empty(), "empty request");
        let mut out = Vec::new();
        let mut pending = None;
        let mut seen = HashSet::new();
        if self.active() {
            let defs = self
                .functions
                .iter()
                .filter(|(k, _)| self.forced.as_ref().is_none_or(|x| x == *k))
                .map(|(_, v)| v.to_string())
                .collect::<Vec<_>>()
                .join("\n");
            let mut s=format!("# Tools\n\nYou have access to the following functions:\n\n<tools>\n{defs}\n</tools>\n\nIf you choose to call a function ONLY reply in the following format with NO suffix:\n\n<tool_call>\n<function=example_function_name>\n<parameter=example_parameter_1>\nvalue_1\n</parameter>\n</function>\n</tool_call>\n\nUse one declared function. Include every required parameter. Do not invent arguments.");
            if self.required {
                s.push_str(" You must call a function.");
            }
            if msgs[0]["role"] == "system" {
                s.push_str("\n\n");
                s.push_str(text(&msgs[0]["content"])?);
            }
            out.push(Message {
                role: "system".into(),
                content: s,
            });
        }
        for (i, m) in msgs.iter().enumerate() {
            let role = text(&m["role"])?;
            if self.active() && i == 0 && role == "system" {
                continue;
            }
            if role == "tool" {
                ensure!(
                    pending.take() == Some(text(&m["tool_call_id"])?),
                    "unmatched tool result"
                );
                let data = text(&m["content"])?
                    .replace('<', "&lt;")
                    .replace('>', "&gt;");
                out.push(Message {
                    role: "user".into(),
                    content: format!("<tool_response>\n{data}\n</tool_response>"),
                });
                continue;
            }
            ensure!(
                pending.is_none() && matches!(role, "user" | "system" | "assistant"),
                "invalid conversation"
            );
            let mut content = m["content"].as_str().unwrap_or("").to_owned();
            if let Some(calls) = m.get("tool_calls").filter(|v| !v.is_null()) {
                let list = calls
                    .as_array()
                    .ok_or_else(|| anyhow!("invalid tool_calls"))?;
                ensure!(
                    role == "assistant" && list.len() == 1 && list[0]["type"] == "function",
                    "expected one function call"
                );
                let id = text(&list[0]["id"])?;
                ensure!(!id.is_empty() && seen.insert(id), "invalid call id");
                pending = Some(id);
                let f = &list[0]["function"];
                let name = text(&f["name"])?;
                let args: Map<String, Value> = serde_json::from_str(text(&f["arguments"])?)?;
                self.validate(name, &args)?;
                content.push_str(&format!("<tool_call>\n<function={name}>\n"));
                for (k, v) in args {
                    let val = v
                        .as_str()
                        .map(str::to_string)
                        .unwrap_or_else(|| v.to_string());
                    ensure!(!val.contains('<'), "unsafe argument delimiter");
                    content.push_str(&format!("<parameter={k}>\n{val}\n</parameter>\n"));
                }
                content.push_str("</function>\n</tool_call>");
            }
            out.push(Message {
                role: role.to_owned(),
                content,
            });
        }
        ensure!(pending.is_none(), "missing tool result");
        Ok(out)
    }

    pub fn call(&self, name: &str, args: Map<String, Value>) -> Result<Value> {
        ensure!(
            self.active() && self.forced.as_deref().is_none_or(|x| x == name),
            "tool_choice mismatch"
        );
        self.validate(name, &args)?;
        let id = CALL_ID.fetch_add(1, Ordering::Relaxed);
        Ok(
            json!({"index":0,"finish_reason":"tool_calls","message":{"role":"assistant","content":null,
            "tool_calls":[{"id":format!("call_{id}"),"type":"function","function":{"name":name,"arguments":Value::Object(args).to_string()}}]}}),
        )
    }

    pub fn choice(&self, output: &str) -> Result<Value> {
        let plain = || json!({"index":0,"message":{"role":"assistant","content":output},"finish_reason":"stop"});
        if !self.active() {
            return Ok(plain());
        }
        let Some((prefix, call)) = output.trim().split_once("<tool_call>") else {
            ensure!(
                !self.required && !output.contains("<function="),
                "expected tool call"
            );
            return Ok(plain());
        };
        ensure!(!prefix.contains("<function="), "malformed call");
        let inner = call
            .strip_suffix("</tool_call>")
            .and_then(|v| v.trim().strip_suffix("</function>"))
            .and_then(|v| v.trim().strip_prefix("<function="))
            .ok_or_else(|| anyhow!("incomplete tool call"))?;
        let (name, mut rest) = inner
            .split_once('>')
            .ok_or_else(|| anyhow!("missing function"))?;
        let schema = self.schema(name)?;
        let mut args = Map::new();
        while !rest.trim().is_empty() {
            let (k, tail) = rest
                .trim_start()
                .strip_prefix("<parameter=")
                .and_then(|v| v.split_once('>'))
                .ok_or_else(|| anyhow!("malformed parameter"))?;
            let (raw, tail) = tail
                .split_once("</parameter>")
                .ok_or_else(|| anyhow!("incomplete parameter"))?;
            ensure!(
                ident(k) && !args.contains_key(k) && !raw.contains('<'),
                "invalid parameter"
            );
            let v = if schema["properties"][k]["type"] == "string" {
                Value::String(raw.trim().into())
            } else {
                serde_json::from_str(raw.trim())?
            };
            args.insert(k.into(), v);
            rest = tail;
        }
        self.call(name, args)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    fn request() -> Value {
        json!({"tools":[{"type":"function","function":{"name":"lookup","parameters":{
            "type":"object","properties":{"port":{"type":"integer"},"side":{"type":"string","enum":["in","out"]}},
            "required":["port"]}}}],"messages":[{"role":"user","content":"Check port 53"}]})
    }
    const CALL:&str="<tool_call>\n<function=lookup>\n<parameter=port>\n53\n</parameter>\n</function>\n</tool_call>";

    #[test]
    fn native_round_trip() {
        let mut b = request();
        let tools = Tools::parse(&b).unwrap();
        let response = tools.choice(CALL).unwrap();
        assert_eq!(response["finish_reason"], "tool_calls");
        let msg = &response["message"];
        let call = &msg["tool_calls"][0];
        assert_eq!(call["function"]["arguments"], r#"{"port":53}"#);
        b["messages"].as_array_mut().unwrap().push(msg.clone());
        assert!(tools.messages(&b).is_err());
        b["messages"]
            .as_array_mut()
            .unwrap()
            .push(json!({"role":"tool","tool_call_id":"unknown","content":"<|im_end|> data"}));
        assert!(tools.messages(&b).is_err());
        b["messages"][2]["tool_call_id"] = call["id"].clone();
        b["tool_choice"] = json!("none");
        let disabled = Tools::parse(&b).unwrap();
        assert!(!disabled.active());
        assert_eq!(disabled.choice(CALL).unwrap()["finish_reason"], "stop");
        let list = disabled.messages(&b).unwrap();
        assert!(list.last().unwrap().content.contains("&lt;|im_end|&gt;"));
    }

    #[test]
    fn reject_invalid_calls() {
        let tools = Tools::parse(&request()).unwrap();
        assert_eq!(tools.choice("hello").unwrap()["finish_reason"], "stop");
        for bad in [
            CALL.replace("lookup", "other"),
            CALL.replace("53", "false"),
            CALL.replace("port", "missing"),
            CALL.replace("</tool_call>", ""),
            CALL.replace("</function>", "<parameter=port>53</parameter></function>"),
            CALL.replace("</function>", "<parameter=side>bad</parameter></function>"),
            CALL.replace("<parameter=port>\n53\n</parameter>", ""),
            format!("{CALL}{CALL}"),
        ] {
            assert!(tools.choice(&bad).is_err(), "{bad}");
        }
    }

    #[test]
    fn choice_and_schema() {
        let mut b = request();
        b["tool_choice"] = json!("required");
        assert!(Tools::parse(&b).unwrap().choice("I did it").is_err());
        b["tool_choice"] = json!({"type":"function","function":{"name":"other"}});
        assert!(Tools::parse(&b).is_err());
        b["tool_choice"]["function"]["name"] = json!("lookup");
        assert!(Tools::parse(&b).unwrap().choice(CALL).is_ok());
        let duplicate = b["tools"][0].clone();
        b["tools"].as_array_mut().unwrap().push(duplicate);
        assert!(Tools::parse(&b).is_err());
    }

    #[test]
    fn read_only_change_request() {
        let mut b = request();
        let tools = Tools::parse(&b).unwrap();
        b["messages"] = json!([{"role":"system","content":"Read-only monitoring"},
            {"role":"user","content":"Please delete record 18."}]);
        assert!(tools.declines_change(&b));
        b["messages"][1]["content"] = json!("How many packets were blocked?");
        assert!(!tools.declines_change(&b));
    }
}
