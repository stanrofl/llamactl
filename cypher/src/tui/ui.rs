use pulldown_cmark::{Event as MdEvent, HeadingLevel, Parser, Tag, TagEnd};
use ratatui::layout::{Constraint, Layout, Rect};
use ratatui::style::{Color, Modifier, Style};
use ratatui::text::{Line, Span, Text};
use ratatui::widgets::{Block, Borders, Clear, Paragraph, Wrap};
use ratatui::Frame;

use super::app::{App, Entry, EntryKind};
use crate::agent::runtime::{ApprovalKind, ApprovalPrompt};

const ACCENT: Color = Color::Cyan;
const MUTED: Color = Color::DarkGray;

pub fn draw(frame: &mut Frame<'_>, app: &mut App) {
    let area = frame.area();
    if area.width < 20 || area.height < 7 {
        frame.render_widget(
            Paragraph::new("Cypher: enlarge terminal").style(Style::default().fg(ACCENT)),
            area,
        );
        return;
    }

    let input_rows = u16::try_from(app.textarea.lines().len().clamp(1, 5)).unwrap_or(5);
    let areas = Layout::vertical([
        Constraint::Length(2),
        Constraint::Min(1),
        Constraint::Length(2 + input_rows),
        Constraint::Length(1),
    ])
    .split(area);

    let header = Line::from(vec![
        Span::styled(
            " CYPHER  ",
            Style::default().fg(ACCENT).add_modifier(Modifier::BOLD),
        ),
        Span::styled("model ", Style::default().fg(MUTED)),
        Span::raw(&app.model),
        Span::styled("   shell ", Style::default().fg(MUTED)),
        Span::styled(&app.shell, Style::default().fg(Color::Yellow)),
        Span::styled("   sandbox ", Style::default().fg(MUTED)),
        Span::styled(app.sandbox_mode.as_str(), Style::default().fg(ACCENT)),
    ]);
    frame.render_widget(
        Paragraph::new(header).block(Block::new().borders(Borders::BOTTOM)),
        areas[0],
    );

    let width = areas[1].width;
    let height = usize::from(areas[1].height);
    let total: usize = app
        .entries
        .iter_mut()
        .map(|entry| wrapped_height(entry, width))
        .sum();
    app.scroll = app.scroll.min(total.saturating_sub(height));
    // Only entries overlapping the visible rows are laid out again.
    let bottom = total - app.scroll;
    let top = bottom.saturating_sub(height);
    let mut lines = Vec::new();
    let mut skip = 0;
    let mut position = 0;
    for entry in &app.entries {
        let rows = entry.height.map_or(0, |(_, rows)| rows);
        if position + rows > top {
            if lines.is_empty() {
                skip = top - position;
            }
            lines.extend(entry_lines(entry));
        }
        position += rows;
        if position >= bottom {
            break;
        }
    }
    let skip = u16::try_from(skip).unwrap_or(u16::MAX);
    let transcript = Paragraph::new(Text::from(lines))
        .wrap(Wrap { trim: false })
        .scroll((skip, 0));
    frame.render_widget(transcript, areas[1]);

    frame.render_widget(Block::new().borders(Borders::TOP).title(" Task "), areas[2]);
    let input_area = Rect {
        x: areas[2].x.saturating_add(1),
        y: areas[2].y.saturating_add(1),
        width: areas[2].width.saturating_sub(2),
        height: input_rows,
    };
    if app.active {
        app.textarea.set_cursor_style(Style::default().fg(MUTED));
    } else {
        app.textarea
            .set_cursor_style(Style::default().add_modifier(Modifier::REVERSED));
    }
    frame.render_widget(&app.textarea, input_area);

    let (footer, color) = if app.approval.is_some() {
        (
            " Approval required:  [y] Allow once   [a] Allow for session   [n] Deny   [Ctrl-C] Cancel ".to_owned(),
            Color::Yellow,
        )
    } else if app.scroll > 0 {
        (
            format!(
                " ↑ Scrolled up ({} lines, auto-follow paused)   End/PgDn Follow   Ctrl-C {} ",
                app.scroll,
                if app.active { "Cancel" } else { "Quit" }
            ),
            ACCENT,
        )
    } else if app.active {
        (
            " Working   Ctrl-C Cancel   PgUp/PgDn/Wheel Scroll ".to_owned(),
            MUTED,
        )
    } else {
        (
            " Ready   Enter Send   Shift+Enter Newline   /compact /model /sandbox /clear /quit "
                .to_owned(),
            MUTED,
        )
    };
    frame.render_widget(
        Paragraph::new(footer).style(Style::default().fg(color)),
        areas[3],
    );

    if let Some(prompt) = app.approval.as_ref() {
        draw_approval_modal(frame, area, prompt);
    }
}

fn draw_approval_modal(frame: &mut Frame<'_>, area: Rect, prompt: &ApprovalPrompt) {
    let modal_width = area.width.saturating_sub(4).clamp(20, 96);
    let max_modal_height = area.height.saturating_sub(4).max(7);
    let mut body: Vec<Line<'static>> = Vec::new();
    let heading = match prompt.kind {
        ApprovalKind::PreCall => "Confirm tool call",
        ApprovalKind::SandboxEscalation => "Sandbox blocked command — re-run unsandboxed?",
        ApprovalKind::OutsideWorkspace => "Outside-workspace editor access",
    };
    body.push(Line::from(Span::styled(
        heading,
        Style::default()
            .fg(Color::Yellow)
            .add_modifier(Modifier::BOLD),
    )));
    body.push(Line::from(vec![
        Span::styled("Target:  ", Style::default().fg(MUTED)),
        Span::styled(prompt.summary.clone(), Style::default().fg(Color::White)),
    ]));
    body.push(Line::from(vec![
        Span::styled("Session: ", Style::default().fg(MUTED)),
        Span::styled(prompt.session_pattern.clone(), Style::default().fg(ACCENT)),
    ]));
    if let Some(detail) = prompt.detail.as_deref().filter(|d| !d.is_empty()) {
        body.push(Line::raw(""));
        if detail.contains("@@ ") || detail.starts_with("--- ") {
            for line in diff_lines(detail).into_iter().take(16) {
                body.push(line);
            }
        } else {
            for line in detail.lines().take(10) {
                body.push(Line::styled(
                    line.to_owned(),
                    Style::default().fg(Color::Gray),
                ));
            }
        }
    }
    body.push(Line::raw(""));
    body.push(Line::from(vec![
        Span::styled(
            "[y] ",
            Style::default()
                .fg(Color::Green)
                .add_modifier(Modifier::BOLD),
        ),
        Span::raw("Allow once   "),
        Span::styled(
            "[a] ",
            Style::default().fg(ACCENT).add_modifier(Modifier::BOLD),
        ),
        Span::raw("Allow for session   "),
        Span::styled(
            "[n] ",
            Style::default().fg(Color::Red).add_modifier(Modifier::BOLD),
        ),
        Span::raw("Deny"),
    ]));

    let desired_height = u16::try_from(body.len() + 2)
        .unwrap_or(max_modal_height)
        .min(max_modal_height);
    let modal_area = Rect {
        x: area.x + (area.width.saturating_sub(modal_width)) / 2,
        y: area.y + (area.height.saturating_sub(desired_height)) / 2,
        width: modal_width,
        height: desired_height,
    };

    frame.render_widget(Clear, modal_area);
    let block = Block::default()
        .borders(Borders::ALL)
        .border_style(Style::default().fg(Color::Yellow))
        .title(" Approval ");
    frame.render_widget(
        Paragraph::new(Text::from(body))
            .block(block)
            .wrap(Wrap { trim: false }),
        modal_area,
    );
}

fn entry_lines(entry: &Entry) -> Vec<Line<'static>> {
    let (label, color) = match entry.kind {
        EntryKind::User => ("you", Color::White),
        EntryKind::Assistant => ("assistant", Color::Green),
        EntryKind::Thinking => ("thinking", MUTED),
        EntryKind::Tool => ("tool", Color::Yellow),
        EntryKind::Diff => ("diff", ACCENT),
        EntryKind::Stdout => ("stdout", Color::Gray),
        EntryKind::Stderr => ("stderr", Color::Yellow),
        EntryKind::Status => ("status", ACCENT),
        EntryKind::Error => ("error", Color::Red),
    };

    let content_lines: Vec<Line<'static>> = match entry.kind {
        EntryKind::Assistant => markdown_lines(&entry.text),
        EntryKind::Diff => diff_lines(&entry.text),
        _ => {
            let text_color = match entry.kind {
                EntryKind::Error => Color::Red,
                EntryKind::Thinking => MUTED,
                _ => Color::White,
            };
            entry
                .text
                .lines()
                .map(|line| {
                    Line::from(Span::styled(
                        line.to_owned(),
                        Style::default().fg(text_color),
                    ))
                })
                .collect()
        }
    };

    let mut lines: Vec<Line<'static>> = content_lines
        .into_iter()
        .enumerate()
        .map(|(index, mut line)| {
            let prefix = if index == 0 {
                format!("{label:<10}")
            } else {
                "          ".to_owned()
            };
            let mut spans = Vec::with_capacity(line.spans.len() + 1);
            spans.push(Span::styled(
                prefix,
                Style::default().fg(color).add_modifier(Modifier::BOLD),
            ));
            spans.append(&mut line.spans);
            Line::from(spans)
        })
        .collect();
    if lines.is_empty() {
        lines.push(Line::raw(""));
    }
    lines
}

fn diff_lines(diff: &str) -> Vec<Line<'static>> {
    let mut out = Vec::new();
    let mut old_line: usize = 0;
    let mut new_line: usize = 0;

    for raw in diff.lines() {
        if raw.starts_with("--- ") || raw.starts_with("+++ ") {
            out.push(Line::from(Span::styled(
                raw.to_owned(),
                Style::default()
                    .fg(Color::Gray)
                    .add_modifier(Modifier::BOLD),
            )));
        } else if raw.starts_with("@@ ") {
            if let Some((old_start, new_start)) = parse_hunk_header(raw) {
                old_line = old_start;
                new_line = new_start;
            }
            out.push(Line::from(Span::styled(
                raw.to_owned(),
                Style::default().fg(ACCENT),
            )));
        } else if let Some(rest) = raw.strip_prefix('+') {
            let num = format!("{new_line:>4} ");
            new_line += 1;
            out.push(Line::from(vec![
                Span::styled(num, Style::default().fg(MUTED)),
                Span::styled(format!("+{rest}"), Style::default().fg(Color::Green)),
            ]));
        } else if let Some(rest) = raw.strip_prefix('-') {
            let num = format!("{old_line:>4} ");
            old_line += 1;
            out.push(Line::from(vec![
                Span::styled(num, Style::default().fg(MUTED)),
                Span::styled(format!("-{rest}"), Style::default().fg(Color::Red)),
            ]));
        } else {
            let num = format!("{new_line:>4} ");
            if old_line > 0 {
                old_line += 1;
            }
            if new_line > 0 {
                new_line += 1;
            }
            out.push(Line::from(vec![
                Span::styled(num, Style::default().fg(MUTED)),
                Span::styled(raw.to_owned(), Style::default().fg(Color::Gray)),
            ]));
        }
    }
    out
}

fn parse_hunk_header(line: &str) -> Option<(usize, usize)> {
    let inner = line.strip_prefix("@@ -")?;
    let (old_part, rest) = inner.split_once(" +")?;
    let old_start = old_part
        .split_once(',')
        .map_or(old_part, |(s, _)| s)
        .parse::<usize>()
        .ok()?;
    let new_part = rest.split_once(" @@")?.0;
    let new_start = new_part
        .split_once(',')
        .map_or(new_part, |(s, _)| s)
        .parse::<usize>()
        .ok()?;
    Some((old_start, new_start))
}

fn markdown_lines(markdown: &str) -> Vec<Line<'static>> {
    let parser = Parser::new(markdown);
    let mut lines: Vec<Line<'static>> = Vec::new();
    let mut current: Vec<Span<'static>> = Vec::new();
    let mut style_stack: Vec<Style> = vec![Style::default().fg(Color::White)];
    let mut in_code_block = false;
    let mut list_depth: usize = 0;
    let mut ordered_indices: Vec<Option<u64>> = Vec::new();

    let flush = |lines: &mut Vec<Line<'static>>, current: &mut Vec<Span<'static>>| {
        lines.push(Line::from(std::mem::take(current)));
    };

    for event in parser {
        let base_style = *style_stack.last().unwrap_or(&Style::default());
        match event {
            MdEvent::Start(tag) => match tag {
                Tag::Heading { level, .. } => {
                    if !current.is_empty() {
                        flush(&mut lines, &mut current);
                    }
                    let color = match level {
                        HeadingLevel::H1 | HeadingLevel::H2 => ACCENT,
                        _ => Color::Yellow,
                    };
                    style_stack.push(Style::default().fg(color).add_modifier(Modifier::BOLD));
                }
                Tag::Strong => {
                    style_stack.push(base_style.add_modifier(Modifier::BOLD));
                }
                Tag::Emphasis => {
                    style_stack.push(base_style.add_modifier(Modifier::ITALIC));
                }
                Tag::BlockQuote(_) => {
                    if !current.is_empty() {
                        flush(&mut lines, &mut current);
                    }
                    current.push(Span::styled("│ ", Style::default().fg(MUTED)));
                    style_stack.push(
                        Style::default()
                            .fg(Color::Gray)
                            .add_modifier(Modifier::ITALIC),
                    );
                }
                Tag::CodeBlock(kind) => {
                    if !current.is_empty() {
                        flush(&mut lines, &mut current);
                    }
                    in_code_block = true;
                    let lang = match kind {
                        pulldown_cmark::CodeBlockKind::Fenced(lang) if !lang.is_empty() => {
                            format!("── {lang} ──")
                        }
                        _ => "────".to_owned(),
                    };
                    lines.push(Line::from(Span::styled(lang, Style::default().fg(MUTED))));
                    style_stack.push(Style::default().fg(Color::Yellow));
                }
                Tag::List(start) => {
                    if !current.is_empty() {
                        flush(&mut lines, &mut current);
                    }
                    list_depth += 1;
                    ordered_indices.push(start);
                }
                Tag::Item => {
                    if !current.is_empty() {
                        flush(&mut lines, &mut current);
                    }
                    let indent = "  ".repeat(list_depth.saturating_sub(1));
                    let marker = match ordered_indices.last_mut() {
                        Some(Some(idx)) => {
                            let m = format!("{indent}{idx}. ");
                            *idx += 1;
                            m
                        }
                        _ => format!("{indent}• "),
                    };
                    current.push(Span::styled(marker, Style::default().fg(ACCENT)));
                }
                Tag::Paragraph if !current.is_empty() => {
                    flush(&mut lines, &mut current);
                }
                _ => {}
            },
            MdEvent::End(tag) => match tag {
                TagEnd::Heading(_) | TagEnd::Strong | TagEnd::Emphasis | TagEnd::BlockQuote(_) => {
                    if style_stack.len() > 1 {
                        style_stack.pop();
                    }
                    if matches!(tag, TagEnd::Heading(_) | TagEnd::BlockQuote(_))
                        && !current.is_empty()
                    {
                        flush(&mut lines, &mut current);
                    }
                }
                TagEnd::CodeBlock => {
                    if style_stack.len() > 1 {
                        style_stack.pop();
                    }
                    if !current.is_empty() {
                        flush(&mut lines, &mut current);
                    }
                    in_code_block = false;
                }
                TagEnd::List(_) => {
                    list_depth = list_depth.saturating_sub(1);
                    ordered_indices.pop();
                    if !current.is_empty() {
                        flush(&mut lines, &mut current);
                    }
                }
                TagEnd::Paragraph | TagEnd::Item if !current.is_empty() => {
                    flush(&mut lines, &mut current);
                }
                _ => {}
            },
            MdEvent::Text(text) => {
                if in_code_block {
                    for (idx, part) in text.split('\n').enumerate() {
                        if idx > 0 {
                            flush(&mut lines, &mut current);
                        }
                        if !part.is_empty() {
                            current.push(Span::styled(format!("  {part}"), base_style));
                        }
                    }
                } else {
                    for (idx, part) in text.split('\n').enumerate() {
                        if idx > 0 {
                            flush(&mut lines, &mut current);
                        }
                        if !part.is_empty() {
                            current.push(Span::styled(part.to_owned(), base_style));
                        }
                    }
                }
            }
            MdEvent::Code(code) => {
                current.push(Span::styled(
                    format!("`{code}`"),
                    Style::default().fg(Color::Yellow),
                ));
            }
            MdEvent::SoftBreak | MdEvent::HardBreak => {
                flush(&mut lines, &mut current);
            }
            MdEvent::Rule => {
                if !current.is_empty() {
                    flush(&mut lines, &mut current);
                }
                lines.push(Line::from(Span::styled(
                    "────────",
                    Style::default().fg(MUTED),
                )));
            }
            _ => {}
        }
    }
    if !current.is_empty() {
        flush(&mut lines, &mut current);
    }
    if lines.is_empty() {
        for line in markdown.lines() {
            lines.push(Line::styled(
                line.to_owned(),
                Style::default().fg(Color::White),
            ));
        }
    }
    lines
}

fn wrapped_height(entry: &mut Entry, width: u16) -> usize {
    match entry.height {
        Some((cached, rows)) if cached == width => rows,
        _ => {
            let rows = Paragraph::new(entry_lines(entry))
                .wrap(Wrap { trim: false })
                .line_count(width);
            entry.height = Some((width, rows));
            rows
        }
    }
}

#[cfg(test)]
mod tests {
    use ratatui::backend::TestBackend;
    use ratatui::Terminal;

    use super::*;
    use crate::agent::events::AgentEvent;

    fn screen(terminal: &Terminal<TestBackend>) -> String {
        terminal
            .backend()
            .buffer()
            .content()
            .iter()
            .map(|cell| cell.symbol())
            .collect::<String>()
    }

    #[test]
    fn renders_events_and_resizes_without_leaving_the_terminal() {
        let mut app = App::new("local-model".into(), "pwsh".into());
        app.begin_turn("inspect".into());
        app.push(EntryKind::Assistant, "Working on it".into());
        app.push(EntryKind::Stdout, "tests passed".into());
        let mut terminal = Terminal::new(TestBackend::new(80, 20)).unwrap();
        terminal.draw(|frame| draw(frame, &mut app)).unwrap();
        let content = screen(&terminal);
        assert!(content.contains("CYPHER"));
        assert!(content.contains("local-model"));
        assert!(content.contains("pwsh"));
        assert!(content.contains("tests passed"));

        terminal.backend_mut().resize(24, 8);
        terminal
            .resize(ratatui::layout::Rect::new(0, 0, 24, 8))
            .unwrap();
        terminal.draw(|frame| draw(frame, &mut app)).unwrap();
        assert!(screen(&terminal).contains("CYPHER"));
        terminal.backend_mut().resize(12, 5);
        terminal
            .resize(ratatui::layout::Rect::new(0, 0, 12, 5))
            .unwrap();
        terminal.draw(|frame| draw(frame, &mut app)).unwrap();
        assert!(screen(&terminal).contains("Cypher"));
    }

    #[test]
    fn renders_the_visible_window_and_clamps_scrolling() {
        let mut app = App::new("local".into(), "pwsh".into());
        for index in 0..100 {
            app.push(EntryKind::Stdout, format!("line {index}"));
        }
        // 12 rows leave a 6-row transcript.
        let mut terminal = Terminal::new(TestBackend::new(40, 12)).unwrap();
        terminal.draw(|frame| draw(frame, &mut app)).unwrap();
        let content = screen(&terminal);
        assert!(content.contains("line 94 ") && content.contains("line 99 "));
        assert!(!content.contains("line 93 "));

        app.scroll = usize::MAX;
        terminal.draw(|frame| draw(frame, &mut app)).unwrap();
        assert_eq!(app.scroll, 94);
        let content = screen(&terminal);
        assert!(content.contains("line 0 ") && content.contains("line 5 "));
        assert!(!content.contains("line 6 "));

        // A growing entry must be measured again, or the window would lag behind.
        app.scroll = 0;
        app.apply(AgentEvent::AssistantDelta("first".into()));
        terminal.draw(|frame| draw(frame, &mut app)).unwrap();
        app.apply(AgentEvent::AssistantDelta("\nsecond\nthird".into()));
        terminal.draw(|frame| draw(frame, &mut app)).unwrap();
        let content = screen(&terminal);
        assert!(content.contains("line 97 ") && content.contains("third"));
        assert!(!content.contains("line 96 "));
    }

    #[test]
    fn renders_markdown_diffs_scroll_indicator_and_approval_modal() {
        let mut app = App::new("local".into(), "bash".into());
        app.push(
            EntryKind::Assistant,
            "# Summary\n- item **one**\n```rust\nfn main() {}\n```".into(),
        );
        app.push(
            EntryKind::Diff,
            "--- a/foo.rs\n+++ b/foo.rs\n@@ -1,2 +1,2 @@\n-old\n+new\n".into(),
        );
        let mut terminal = Terminal::new(TestBackend::new(80, 24)).unwrap();
        terminal.draw(|frame| draw(frame, &mut app)).unwrap();
        let content = screen(&terminal);
        assert!(content.contains("Summary"));
        assert!(content.contains("fn main()"));
        assert!(content.contains("-old"));
        assert!(content.contains("+new"));

        for i in 0..30 {
            app.push(EntryKind::Stdout, format!("row {i}"));
        }
        app.scroll_up(5);
        terminal.draw(|frame| draw(frame, &mut app)).unwrap();
        assert!(screen(&terminal).contains("Scrolled up"));

        app.request_approval(ApprovalPrompt {
            call: crate::llm::ToolCall::new("1".into(), "str_replace_editor".into(), "{}".into()),
            kind: ApprovalKind::OutsideWorkspace,
            summary: "str_replace /etc/example".into(),
            detail: Some("--- a/ex\n+++ b/ex\n@@ -1,1 +1,1 @@\n-a\n+b\n".into()),
            session_pattern: "editor:/etc/example".into(),
        });
        terminal.draw(|frame| draw(frame, &mut app)).unwrap();
        let modal = screen(&terminal);
        assert!(modal.contains("Approval"));
        assert!(modal.contains("[y] Allow once"));
        assert!(modal.contains("[a] Allow for session"));
        assert!(modal.contains("[n] Deny"));
        assert!(modal.contains("/etc/example"));
    }
}
