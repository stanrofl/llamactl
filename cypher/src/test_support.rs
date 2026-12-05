//! Fixtures shared by unit tests across modules.

use std::collections::VecDeque;
use std::fs;
use std::path::PathBuf;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Mutex;

use anyhow::{anyhow, Result};
use async_trait::async_trait;
use futures_util::stream::{self, StreamExt};

use crate::llm::{CompletionDelta, CompletionRequest, CompletionStream, LlmProvider, Message};
use crate::tools::ToolDefinition;

static NEXT_TEMP: AtomicUsize = AtomicUsize::new(0);

/// A uniquely named directory under the system temp directory, removed on drop.
pub struct TempWorkspace(pub PathBuf);

impl TempWorkspace {
    pub fn new() -> Self {
        let root = std::env::temp_dir().join(format!(
            "cypher-test-{}-{}",
            std::process::id(),
            NEXT_TEMP.fetch_add(1, Ordering::Relaxed)
        ));
        fs::create_dir(&root).unwrap();
        Self(root)
    }
}

impl Drop for TempWorkspace {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

pub enum Script {
    Deltas(Vec<Result<CompletionDelta>>),
    /// Streams "partial", then never finishes.
    TextThenPending,
    Fail,
}

pub fn response(deltas: Vec<CompletionDelta>) -> Script {
    Script::Deltas(deltas.into_iter().map(Ok).collect())
}

/// An owned copy of what a provider was asked for.
pub struct RecordedRequest {
    pub messages: Vec<Message>,
    pub tools: Vec<ToolDefinition>,
}

/// Answers each request with the next script and records every request.
pub struct ScriptedProvider {
    scripts: Mutex<VecDeque<Script>>,
    pub requests: Mutex<Vec<RecordedRequest>>,
}

impl ScriptedProvider {
    pub fn new(scripts: Vec<Script>) -> Self {
        Self {
            scripts: Mutex::new(scripts.into()),
            requests: Mutex::new(Vec::new()),
        }
    }
}

#[async_trait]
impl LlmProvider for ScriptedProvider {
    async fn stream(&self, request: CompletionRequest<'_>) -> Result<CompletionStream> {
        self.requests.lock().unwrap().push(RecordedRequest {
            messages: request.messages.to_vec(),
            tools: request.tools.to_vec(),
        });
        let script = self
            .scripts
            .lock()
            .unwrap()
            .pop_front()
            .ok_or_else(|| anyhow!("unexpected request"))?;
        match script {
            Script::Deltas(deltas) => Ok(stream::iter(deltas).boxed()),
            Script::TextThenPending => {
                Ok(
                    stream::once(async { Ok(CompletionDelta::AssistantText("partial".into())) })
                        .chain(stream::pending())
                        .boxed(),
                )
            }
            Script::Fail => Err(anyhow!("connection refused").context("provider unavailable")),
        }
    }
}
