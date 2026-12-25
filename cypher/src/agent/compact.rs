use std::fmt::Write as _;

use anyhow::{anyhow, bail, Result};
use futures_util::StreamExt;
use tokio_util::sync::CancellationToken;

use super::session::{estimate_tokens, Session};
use crate::config::AgentMode;
use crate::llm::{CompletionDelta, CompletionRequest, FinishReason, LlmProvider, Message};

const AGENT_COMPACT_SYSTEM_PROMPT: &str = "\
You are summarizing an earlier portion of an engineering conversation so work can continue seamlessly.
Produce a concise, accurate handoff summary using exactly these five numbered sections:
1. Primary Goal
2. Technical Constraints
3. Completed Changes & Files Modified
4. Current State / Failing Tests
5. Immediate Next Step

Preserve exact file paths, symbol names, command outputs, and error messages that remain relevant. Omit stale chatter.";

const CHAT_COMPACT_SYSTEM_PROMPT: &str = "\
You are summarizing an earlier portion of a conversation or writing session so it can continue seamlessly.
Produce a concise, accurate continuity summary covering:
1. Core Topic / Premise
2. Tone, Voice & Style Constraints
3. Key Facts, Characters, Entities & Decisions
4. Current Draft / Progress So Far
5. Open Threads & Immediate Next Focus

Preserve important names, wording choices, constraints, and plot/argument details. Omit filler.";

const COMPACT_USER_PREFIX: &str = "\
Summarize the following conversation history into the requested structured summary:\n\n";

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CompactionStats {
    pub before_tokens: usize,
    pub after_tokens: usize,
    pub compacted_messages: usize,
}

pub fn should_compact(current_tokens: usize, context_window: usize) -> bool {
    if context_window == 0 {
        return false;
    }
    current_tokens.saturating_mul(100) >= context_window.saturating_mul(85)
}

/// Compacts older turns of `session.history` in memory via `provider`, keeping recent turns
/// verbatim and leaving any on-disk JSONL log untouched. Returns `Ok(None)` when there are
/// no older turns to compact.
pub async fn compact_session(
    provider: &dyn LlmProvider,
    model: &str,
    session: &mut Session,
    context_window: usize,
    cancellation: &CancellationToken,
) -> Result<Option<CompactionStats>> {
    let before_tokens = session.current_tokens();
    let preserve_budget = ((before_tokens.min(context_window)) / 5).max(1);
    let Some((system_end, split_idx)) = partition_history(&session.history, preserve_budget) else {
        return Ok(None);
    };

    let older = &session.history[system_end..split_idx];
    let transcript = format_messages_for_compaction(older);
    let summary =
        request_summary(provider, model, session.mode(), &transcript, cancellation).await?;
    let summary = summary.trim();
    if summary.is_empty() {
        return Err(anyhow!("compaction returned an empty summary"));
    }

    let compacted_messages = split_idx - system_end;
    let preserved_starts_with_user =
        matches!(session.history.get(split_idx), Some(Message::User(_)));

    let mut replacement = vec![Message::User(
        format!("<compacted_history>\n{summary}\n</compacted_history>").into(),
    )];
    if preserved_starts_with_user {
        replacement.push(Message::Assistant {
            content: Some("Understood. Continuing from compacted context.".to_owned()),
            reasoning_content: None,
            tool_calls: Vec::new(),
        });
    }

    session.apply_compaction(system_end, split_idx, replacement);
    let after_tokens = session.current_tokens();

    Ok(Some(CompactionStats {
        before_tokens,
        after_tokens,
        compacted_messages,
    }))
}

fn is_compacted_summary_prefix(slice: &[Message]) -> bool {
    matches!(
        slice,
        [
            Message::User(prompt),
            Message::Assistant { tool_calls, .. }
        ] if prompt.content.starts_with("<compacted_history>\n") && tool_calls.is_empty()
    )
}

/// Finds `(system_end, split_idx)` partitioning `history` into `[system]`, `[older]`, and
/// `[preserved_recent_turns]` without ever splitting tool-call / tool-result pairs.
pub(crate) fn partition_history(
    history: &[Message],
    preserve_budget: usize,
) -> Option<(usize, usize)> {
    let system_end = usize::from(matches!(history.first(), Some(Message::System { .. })));
    if history.len() <= system_end + 1 {
        return None;
    }

    // Prefer splitting at a User turn boundary so complete turns stay intact.
    // Skip the boundary immediately after a previously compacted summary pair so an oversized
    // current turn falls through to assistant step boundaries instead of re-compacting the summary.
    let user_boundaries: Vec<usize> = ((system_end + 1)..history.len())
        .filter(|&i| {
            matches!(history[i], Message::User(_))
                && !is_compacted_summary_prefix(&history[system_end..i])
        })
        .collect();

    if let Some(&split) = user_boundaries
        .iter()
        .find(|&&i| estimate_tokens(&history[i..]) <= preserve_budget)
    {
        return Some((system_end, split));
    }

    // If the most recent turn alone exceeds `preserve_budget`, keep all of it if there are
    // earlier User turns to compact.
    if let Some(&last_user) = user_boundaries.last() {
        return Some((system_end, last_user));
    }

    // Single-turn fallback: split only right before an Assistant step (which is always after all
    // prior Tool results, never between an Assistant tool_call and its Tool responses).
    let assistant_boundaries: Vec<usize> = ((system_end + 2)..history.len())
        .filter(|&i| matches!(history[i], Message::Assistant { .. }))
        .collect();

    if let Some(&split) = assistant_boundaries
        .iter()
        .find(|&&i| estimate_tokens(&history[i..]) <= preserve_budget)
        .or_else(|| assistant_boundaries.last())
    {
        return Some((system_end, split));
    }

    None
}

fn format_messages_for_compaction(messages: &[Message]) -> String {
    let mut out = String::from(COMPACT_USER_PREFIX);
    for message in messages {
        match message {
            Message::System { content } => {
                let _ = writeln!(out, "[system]\n{content}\n");
            }
            Message::User(prompt) => {
                let _ = writeln!(out, "[user]\n{}\n", prompt.model_content());
            }
            Message::Assistant {
                content,
                tool_calls,
                ..
            } => {
                let _ = writeln!(out, "[assistant]");
                if let Some(text) = content.as_deref().filter(|s| !s.is_empty()) {
                    let _ = writeln!(out, "{text}");
                }
                for call in tool_calls {
                    let _ = writeln!(
                        out,
                        "-> tool_call {}({}): {}",
                        call.function.name, call.id, call.function.arguments
                    );
                }
                out.push('\n');
            }
            Message::Tool {
                tool_call_id,
                content,
            } => {
                let _ = writeln!(out, "[tool {tool_call_id}]\n{content}\n");
            }
        }
    }
    out
}

async fn request_summary(
    provider: &dyn LlmProvider,
    model: &str,
    mode: AgentMode,
    transcript: &str,
    cancellation: &CancellationToken,
) -> Result<String> {
    let system_prompt = match mode {
        AgentMode::Agent => AGENT_COMPACT_SYSTEM_PROMPT,
        AgentMode::Chat => CHAT_COMPACT_SYSTEM_PROMPT,
    };
    let messages = [
        Message::System {
            content: system_prompt.to_owned(),
        },
        Message::User(transcript.into()),
    ];
    let request = CompletionRequest {
        model,
        messages: &messages,
        tools: &[],
        stream: true,
    };
    let mut stream = tokio::select! {
        biased;
        _ = cancellation.cancelled() => return Err(anyhow!("compaction cancelled")),
        response = provider.stream(request) => response?,
    };
    let mut summary = String::new();
    loop {
        let delta = tokio::select! {
            biased;
            _ = cancellation.cancelled() => return Err(anyhow!("compaction cancelled")),
            next = stream.next() => next,
        };
        let Some(delta) = delta else {
            bail!("compaction stream ended without a finish event");
        };
        match delta? {
            CompletionDelta::AssistantText(text) => summary.push_str(&text),
            CompletionDelta::Finished(FinishReason::Stop) => return Ok(summary),
            CompletionDelta::Finished(FinishReason::Length) => {
                bail!("compaction summary truncated at the model output limit")
            }
            CompletionDelta::Finished(FinishReason::ToolCalls)
            | CompletionDelta::ToolCall { .. } => {
                bail!("unexpected tool call during compaction")
            }
            CompletionDelta::Reasoning(_) | CompletionDelta::Usage { .. } => {}
        }
    }
}

#[cfg(test)]
mod tests {
    use std::fs;
    use std::sync::Arc;

    use tokio_util::sync::CancellationToken;

    use super::{compact_session, partition_history, should_compact};
    use crate::agent::session::Session;
    use crate::llm::{CompletionDelta, FinishReason, Message, ToolCall};
    use crate::test_support::{response, ScriptedProvider, TempWorkspace};
    use crate::tools::ToolRegistry;

    fn turn_with_tool(user: &str, id: &str, result: &str, reply: &str) -> [Message; 4] {
        [
            Message::User(user.into()),
            Message::Assistant {
                content: None,
                reasoning_content: None,
                tool_calls: vec![ToolCall::new(id.into(), "bash".into(), "{}".into())],
            },
            Message::Tool {
                tool_call_id: id.into(),
                content: result.into(),
            },
            Message::Assistant {
                content: Some(reply.into()),
                reasoning_content: None,
                tool_calls: vec![],
            },
        ]
    }

    #[test]
    fn threshold_triggers_at_85_percent() {
        assert!(!should_compact(849, 1000));
        assert!(should_compact(850, 1000));
        assert!(should_compact(13_600, 16_000));
    }

    #[test]
    fn partition_never_splits_tool_call_and_result_pairs() {
        let mut history = vec![Message::System {
            content: "sys".into(),
        }];
        history.extend(turn_with_tool("t1", "c1", &"x".repeat(400), "r1"));
        history.extend(turn_with_tool("t2", "c2", &"y".repeat(400), "r2"));
        history.extend(turn_with_tool("t3", "c3", &"z".repeat(400), "r3"));

        let (sys_end, split) = partition_history(&history, 200).unwrap();
        assert_eq!(sys_end, 1);
        assert!(matches!(history[split], Message::User(_)));
        // Verify no orphan Message::Tool at start of preserved slice.
        assert!(!matches!(history[split], Message::Tool { .. }));
    }

    #[tokio::test]
    async fn incomplete_summaries_leave_history_and_usage_untouched() {
        for (ending, expected) in [
            (
                vec![CompletionDelta::Finished(FinishReason::Length)],
                "truncated",
            ),
            (
                vec![CompletionDelta::Finished(FinishReason::ToolCalls)],
                "tool call",
            ),
            (vec![], "without a finish"),
            (
                vec![
                    CompletionDelta::ToolCall {
                        index: 0,
                        id: None,
                        name: None,
                        arguments: None,
                    },
                    CompletionDelta::Finished(FinishReason::Stop),
                ],
                "tool call",
            ),
        ] {
            let mut session = Session::new("sys", ToolRegistry::default());
            session
                .history
                .extend(turn_with_tool("original", "1", "details", "done"));
            session.history.push(Message::User("continue".into()));
            session.record_usage(900, Some(8));
            let before = session.history.clone();
            let mut deltas = vec![CompletionDelta::AssistantText("cut off after".into())];
            deltas.extend(ending);
            let provider = ScriptedProvider::new(vec![response(deltas)]);
            let err = compact_session(
                &provider,
                "local",
                &mut session,
                1000,
                &CancellationToken::new(),
            )
            .await
            .unwrap_err();
            assert!(err.to_string().contains(expected), "{err}");
            assert_eq!(session.history, before);
            assert_eq!(session.current_tokens(), 908);
        }
    }

    #[tokio::test]
    async fn compaction_replaces_older_history_while_preserving_jsonl_log() {
        let temp = TempWorkspace::new();
        let sessions_dir = temp.0.join("sessions");
        let mut session = Session::new("sys", ToolRegistry::default()).with_persistence(
            sessions_dir,
            Some(temp.0.clone()),
            Some("local".into()),
        );
        for (i, msg) in turn_with_tool("goal", "c1", &"a".repeat(2000), "done1")
            .into_iter()
            .enumerate()
        {
            let _ = i;
            session.push_message(msg);
        }
        for msg in turn_with_tool("second", "c2", &"b".repeat(2000), "done2") {
            session.push_message(msg);
        }
        for msg in turn_with_tool("latest", "c3", "ok", "done3") {
            session.push_message(msg);
        }

        let log_path = session.log_path().unwrap().to_path_buf();
        let raw_log_before = fs::read_to_string(&log_path).unwrap();

        let summary = "1. Primary Goal\nFix bug\n2. Technical Constraints\nRust\n3. Completed Changes & Files Modified\nNone\n4. Current State / Failing Tests\nPassing\n5. Immediate Next Step\nFinish";
        let provider = Arc::new(ScriptedProvider::new(vec![response(vec![
            CompletionDelta::AssistantText(summary.into()),
            CompletionDelta::Finished(FinishReason::Stop),
        ])]));

        let stats = compact_session(
            provider.as_ref(),
            "local",
            &mut session,
            1000,
            &CancellationToken::new(),
        )
        .await
        .unwrap()
        .expect("compaction should run");

        assert!(stats.after_tokens < stats.before_tokens);
        assert!(matches!(
            &session.history[1],
            Message::User(prompt) if prompt.content.contains("<compacted_history>") && prompt.content.contains("1. Primary Goal")
        ));
        assert!(session
            .history
            .iter()
            .any(|m| matches!(m, Message::User(prompt) if prompt.content == "latest")));

        // Verify disk JSONL log was untouched and remains full/uncompacted.
        let raw_log_after = fs::read_to_string(&log_path).unwrap();
        assert_eq!(raw_log_before, raw_log_after);

        // Verify new turns after compaction still append to the same JSONL log.
        session.push_message(Message::User("after compact".into()));
        let raw_log_grown = fs::read_to_string(&log_path).unwrap();
        assert!(raw_log_grown.contains("after compact"));
    }

    #[tokio::test]
    async fn rewind_after_compaction_preserves_earlier_turns_on_disk() {
        let temp = TempWorkspace::new();
        let sessions_dir = temp.0.join("sessions");
        let mut session = Session::new("sys", ToolRegistry::default()).with_persistence(
            sessions_dir,
            Some(temp.0.clone()),
            Some("local".into()),
        );
        for msg in turn_with_tool("goal", "c1", &"a".repeat(2000), "done1") {
            session.push_message(msg);
        }
        for msg in turn_with_tool("second", "c2", &"b".repeat(2000), "done2") {
            session.push_message(msg);
        }
        for msg in turn_with_tool("latest", "c3", "ok", "done3") {
            session.push_message(msg);
        }
        let log_path = session.log_path().unwrap().to_path_buf();

        let summary = "1. Primary Goal\nFix bug";
        let provider = Arc::new(ScriptedProvider::new(vec![response(vec![
            CompletionDelta::AssistantText(summary.into()),
            CompletionDelta::Finished(FinishReason::Stop),
        ])]));
        compact_session(
            provider.as_ref(),
            "local",
            &mut session,
            1000,
            &CancellationToken::new(),
        )
        .await
        .unwrap()
        .expect("compaction should run");

        // Add a 4th turn, then rewind it (and verify rewinding stops before <compacted_history>).
        session.push_message(Message::User("fourth".into()));
        session.push_message(Message::Assistant {
            content: Some("done4".into()),
            reasoning_content: None,
            tool_calls: vec![],
        });

        assert_eq!(session.prepare_retry().as_deref(), Some("fourth"));
        assert_eq!(session.rewind_last_user_turn().unwrap().content, "fourth");
        assert_eq!(session.rewind_last_user_turn().unwrap().content, "latest");
        assert_eq!(session.rewind_last_user_turn(), None);

        let reloaded = Session::load(&log_path, ToolRegistry::default(), None).unwrap();
        let user_prompts: Vec<&str> = reloaded
            .history
            .iter()
            .filter_map(|m| match m {
                Message::User(prompt) => Some(prompt.content.as_str()),
                _ => None,
            })
            .collect();
        assert_eq!(user_prompts, vec!["goal", "second"]);
        assert!(matches!(
            reloaded.history.last(),
            Some(Message::Assistant { content: Some(reply), .. }) if reply == "done2"
        ));
    }

    #[test]
    fn partition_skips_compacted_summary_boundary_on_oversized_current_turn() {
        let mut history = vec![
            Message::System {
                content: "sys".into(),
            },
            Message::User("<compacted_history>\nsummary\n</compacted_history>".into()),
            Message::Assistant {
                content: Some("Understood. Continuing from compacted context.".into()),
                reasoning_content: None,
                tool_calls: vec![],
            },
            Message::User("huge current turn".into()),
            Message::Assistant {
                content: None,
                reasoning_content: None,
                tool_calls: vec![ToolCall::new("c1".into(), "bash".into(), "{}".into())],
            },
            Message::Tool {
                tool_call_id: "c1".into(),
                content: "x".repeat(4000),
            },
            Message::Assistant {
                content: None,
                reasoning_content: None,
                tool_calls: vec![ToolCall::new("c2".into(), "bash".into(), "{}".into())],
            },
            Message::Tool {
                tool_call_id: "c2".into(),
                content: "y".repeat(4000),
            },
        ];

        assert_eq!(partition_history(&history, 200), Some((1, 6)));

        // After compacting through step c1, only one assistant/tool pair remains so stop.
        history.splice(
            1..6,
            [Message::User(
                "<compacted_history>\nupdated\n</compacted_history>".into(),
            )],
        );
        assert_eq!(partition_history(&history, 200), None);
    }

    #[test]
    fn partition_returns_none_for_compacted_prefix_with_single_user_message() {
        let history = vec![
            Message::System {
                content: "sys".into(),
            },
            Message::User("<compacted_history>\nsummary\n</compacted_history>".into()),
            Message::Assistant {
                content: Some("Understood. Continuing from compacted context.".into()),
                reasoning_content: None,
                tool_calls: vec![],
            },
            Message::User("single question".into()),
        ];

        assert_eq!(partition_history(&history, 200), None);
    }

    #[tokio::test]
    async fn compact_session_does_not_loop_on_oversized_compacted_turn() {
        let mut session = Session::new("sys", ToolRegistry::default());
        session.history.extend([
            Message::User("<compacted_history>\nsummary\n</compacted_history>".into()),
            Message::Assistant {
                content: Some("Understood. Continuing from compacted context.".into()),
                reasoning_content: None,
                tool_calls: vec![],
            },
            Message::User("huge current turn".into()),
            Message::Assistant {
                content: None,
                reasoning_content: None,
                tool_calls: vec![ToolCall::new("c1".into(), "bash".into(), "{}".into())],
            },
            Message::Tool {
                tool_call_id: "c1".into(),
                content: "x".repeat(4000),
            },
            Message::Assistant {
                content: None,
                reasoning_content: None,
                tool_calls: vec![ToolCall::new("c2".into(), "bash".into(), "{}".into())],
            },
            Message::Tool {
                tool_call_id: "c2".into(),
                content: "y".repeat(4000),
            },
        ]);

        // Provide only one summary response so a second call would fail the test.
        let provider = ScriptedProvider::new(vec![response(vec![
            CompletionDelta::AssistantText("compact step 1".into()),
            CompletionDelta::Finished(FinishReason::Stop),
        ])]);

        let first = compact_session(
            &provider,
            "local",
            &mut session,
            1000,
            &CancellationToken::new(),
        )
        .await
        .unwrap()
        .expect("first compaction should fold earlier step of oversized turn");
        assert!(first.after_tokens < first.before_tokens);
        assert_eq!(first.compacted_messages, 5);

        let second = compact_session(
            &provider,
            "local",
            &mut session,
            1000,
            &CancellationToken::new(),
        )
        .await
        .unwrap();
        assert!(second.is_none());
    }
}
