use pulldown_cmark::{Event as MdEvent, HeadingLevel, Options, Parser, Tag, TagEnd};
use ratatui::layout::{Constraint, Layout, Rect};
use ratatui::style::{Color, Modifier, Style};
use ratatui::text::{Line, Span, Text};
use ratatui::widgets::{
    Block, Borders, Clear, Paragraph, Scrollbar, ScrollbarOrientation, ScrollbarState, Wrap,
};
use ratatui::Frame;

use super::app::{
    App, ApprovalView, CompletionItem, Entry, EntryKind, ScrollAnchor, ToolSection, ToolState,
};
use super::prompt::Prompt;
use super::selection::{CopyRow, TranscriptAction, COPY_BUTTON};
use super::theme::{FocusedRowStyle, Theme};
use crate::agent::runtime::{ApprovalKind, ApprovalPrompt};
use crate::config::{AgentMode, ThemeName};

const SPINNER: &[&str] = &["⠋", "⠙", "⠹", "⠸", "⠼", "⠴", "⠦", "⠧", "⠇", "⠏"];

fn spinner_glyph(frame: usize) -> &'static str {
    SPINNER[frame % SPINNER.len()]
}

#[derive(Clone, Copy)]
struct RenderOptions {
    theme: Theme,
    thinking_collapsed: bool,
    tools_collapsed: bool,
    reveal_output: bool,
    section: Option<ToolSection>,
    focused_tool: Option<usize>,
    mouse_capture: bool,
    active: bool,
    spinner_frame: usize,
}

impl RenderOptions {
    fn visit(&mut self, entry: &Entry) {
        match entry.kind {
            EntryKind::Tool => self.section = entry.section,
            EntryKind::Stdout
            | EntryKind::Stderr
            | EntryKind::ToolResult
            | EntryKind::Diff
            | EntryKind::Status
            | EntryKind::Warning
            | EntryKind::Error => {}
            _ => self.section = None,
        }
    }

    fn collapsed(self) -> bool {
        !self.reveal_output && self.section.map_or(self.tools_collapsed, |s| s.collapsed)
    }
}

fn update_search(app: &mut App, width: u16, mut opts: RenderOptions) {
    let Some(search) = &mut app.search else {
        return;
    };
    let changed = app
        .entries
        .iter()
        .position(|entry| entry.height.is_none_or(|cached| cached.width != width))
        .unwrap_or(app.entries.len());
    let Some(from) = search.start_scan(changed) else {
        return;
    };
    opts.reveal_output = true;
    for (idx, entry) in app.entries.iter().enumerate().skip(from) {
        if entry.kind == EntryKind::Thinking && opts.thinking_collapsed {
            continue;
        }
        let prev = idx.checked_sub(1).map(|i| app.entries[i].kind);
        let lines = entry_lines(
            entry,
            opts,
            prev,
            idx + 1 == app.entries.len(),
            &mut Vec::new(),
        );
        search.scan(idx, &lines);
    }
    search.finish_scan();
}

pub fn draw(frame: &mut Frame<'_>, app: &mut App) {
    let effective_theme = app.effective_theme();
    let theme = Theme::for_name(effective_theme);
    let area = frame.area();
    if area.width < 20 || area.height < 7 {
        app.selection = Default::default();
        frame.render_widget(
            Paragraph::new("Cypher: enlarge terminal").style(theme.accent),
            area,
        );
        return;
    }

    let max_input_rows = usize::from((area.height / 3).clamp(5, 14).min(area.height - 6));
    let input_width = area.width.saturating_sub(2).max(1);
    let input_rows = u16::try_from(
        app.input
            .visual_line_count(input_width)
            .clamp(1, max_input_rows),
    )
    .unwrap_or(5);
    let areas = Layout::vertical([
        Constraint::Length(2),
        Constraint::Min(1),
        Constraint::Length(2 + input_rows),
        Constraint::Length(1),
    ])
    .split(area);

    let header = build_header(app, &theme);
    frame.render_widget(
        Paragraph::new(header).block(Block::new().borders(Borders::BOTTOM)),
        areas[0],
    );

    // Keep wrapping and mouse coordinates stable as streaming output starts to overflow.
    let transcript_area = Rect {
        width: areas[1].width - 1,
        ..areas[1]
    };

    let mut opts = RenderOptions {
        theme,
        thinking_collapsed: app.thinking_collapsed,
        tools_collapsed: app.tools_collapsed,
        reveal_output: false,
        section: None,
        focused_tool: app.focused_tool,
        mouse_capture: app.mouse_capture,
        active: app.active,
        spinner_frame: app.spinner_frame,
    };
    let width = transcript_area.width;
    let height = usize::from(transcript_area.height);
    app.transcript_height = height;
    let mut new_lines = 0;
    if app.entries.is_empty() {
        app.anchor = None;
        app.scroll = 0;
        let lines = empty_state_lines(app, width, height, &theme);
        app.selection.render(
            frame,
            transcript_area,
            lines,
            0,
            Vec::new(),
            vec![CopyRow::Plain; height],
        );
    } else {
        update_search(app, width, opts);
        let hit = app.search.as_ref().and_then(|search| search.selected());
        let jump = app.search.as_ref().is_some_and(|search| search.jump)
            || app
                .anchor
                .is_none_or(|a| a.width != width || a.height != height);
        let last_idx = app.entries.len().saturating_sub(1);
        let mut prev_kind = None;
        let mut total = 0usize;
        let mut anchored_top = None;
        let reveal = app.reveal_tool.take();
        let mut tool_row = None;
        let mut match_row = None;
        for (idx, entry) in app.entries.iter_mut().enumerate() {
            let kind = entry.kind;
            opts.visit(entry);
            let target = hit.filter(|hit| hit.entry == idx);
            opts.reveal_output = target.is_some();
            if let Some(hit) = target.filter(|_| jump) {
                let row = if kind == EntryKind::User {
                    Prompt::new(&entry.text, width, prev_kind.is_some()).hit_row(hit)
                } else {
                    let lines =
                        entry_lines(entry, opts, prev_kind, idx == last_idx, &mut Vec::new());
                    hit.row(&lines, width)
                };
                match_row = Some(total + row);
            }
            if entry.section.is_some_and(|s| Some(s.id) == reveal) {
                tool_row = Some(total + usize::from(tool_separator(prev_kind)));
            }
            let rows = wrapped_height(entry, width, opts, prev_kind, idx == last_idx);
            if let Some(anchor) = app.anchor.filter(|anchor| anchor.entry == idx) {
                anchored_top = Some(total + anchor.row.min(rows.saturating_sub(1)));
            }
            total += rows;
            prev_kind = Some(kind);
        }
        let max_scroll = total.saturating_sub(height);
        if app.scroll > 0 {
            if let (Some(anchor), Some(top)) = (app.anchor, anchored_top) {
                // Apply wheel/key movement relative to the last visible row, not the growing tail.
                let moved = top.saturating_add(anchor.scroll).saturating_sub(app.scroll);
                app.scroll = max_scroll.saturating_sub(moved);
                new_lines = anchor.new_lines;
                if anchor.width == width && reveal.is_none() {
                    let previously_seen = anchor.height + anchor.scroll - anchor.new_lines;
                    new_lines = (total - top).saturating_sub(previously_seen);
                }
                new_lines = new_lines.min(app.scroll);
            }
            app.scroll = app.scroll.min(max_scroll);
        }
        if let Some(row) = tool_row {
            let top = max_scroll - app.scroll;
            if row < top || row >= top + height.saturating_sub(1) {
                app.scroll = max_scroll.saturating_sub(row.saturating_sub(height / 4));
                new_lines = new_lines.min(app.scroll);
            }
        }
        if let Some(row) = match_row {
            app.scroll = max_scroll.saturating_sub(row.saturating_sub(height / 2));
            new_lines = new_lines.min(app.scroll);
        }
        // Only entries overlapping the visible rows are laid out again.
        let bottom = total - app.scroll;
        let top = bottom.saturating_sub(height);
        let mut lines = Vec::new();
        let mut actions = Vec::new();
        let mut copy_rows = vec![CopyRow::Plain; height];
        let mut skip = 0;
        let mut position = 0;
        let mut prev_kind = None;
        app.anchor = None;
        opts.section = None;
        for (idx, entry) in app.entries.iter().enumerate() {
            opts.visit(entry);
            let rows = entry.height.map_or(0, |height| height.rows);
            if position + rows > top {
                if lines.is_empty() {
                    skip = top - position;
                    if total >= height {
                        app.anchor = Some(ScrollAnchor {
                            entry: idx,
                            row: skip,
                            scroll: app.scroll,
                            width,
                            height,
                            new_lines,
                        });
                    }
                }
                let mut entry_blocks = Vec::new();
                let target = hit.filter(|hit| hit.entry == idx);
                opts.reveal_output = target.is_some();
                let rendered = if entry.kind == EntryKind::User {
                    let prompt = Prompt::new(&entry.text, width, prev_kind.is_some());
                    // Prompt rows are already wrapped, so only materialize the visible slice.
                    if position < top {
                        skip = 0;
                    }
                    (position.max(top)..(position + rows).min(bottom))
                        .map(|row| {
                            let (line, copy) = prompt.render_row(row - position, target, &theme);
                            copy_rows[row - top] = copy;
                            line
                        })
                        .collect()
                } else {
                    let mut rendered =
                        entry_lines(entry, opts, prev_kind, idx == last_idx, &mut entry_blocks);
                    if let Some(hit) = target {
                        hit.highlight(&mut rendered, theme.search_match);
                    }
                    rendered
                };
                if let Some(section) = opts.section {
                    let button = match entry.kind {
                        EntryKind::Tool => Some(usize::from(tool_separator(prev_kind))),
                        EntryKind::ToolResult
                        | EntryKind::Stdout
                        | EntryKind::Stderr
                        | EntryKind::Diff
                            if section.collapsed =>
                        {
                            Some(0)
                        }
                        _ => None,
                    };
                    if let Some(line) = button {
                        actions
                            .push((lines.len() + line, TranscriptAction::ToggleTool(section.id)));
                    }
                }
                actions.extend(
                    entry_blocks
                        .into_iter()
                        .map(|(line, code)| (lines.len() + line, TranscriptAction::Copy(code))),
                );
                lines.extend(rendered);
            }
            position += rows;
            prev_kind = Some(entry.kind);
            if position >= bottom {
                break;
            }
        }
        let skip = u16::try_from(skip).unwrap_or(u16::MAX);
        app.selection
            .render(frame, transcript_area, lines, skip, actions, copy_rows);
        if max_scroll > 0 {
            let scrollbar = Scrollbar::new(ScrollbarOrientation::VerticalRight)
                .begin_symbol(None)
                .end_symbol(None)
                .track_symbol(Some("│"))
                .track_style(theme.chrome)
                .thumb_symbol("┃")
                .thumb_style(theme.accent);
            let mut state = ScrollbarState::new(max_scroll + 1)
                .viewport_content_length(height)
                .position(top);
            frame.render_stateful_widget(scrollbar, areas[1], &mut state);
        }
    }

    let input_title = if app.focused_tool.is_some() {
        Line::styled(
            " Tools · ↑↓ select · Enter toggle · Esc done ",
            theme.accent,
        )
    } else if app.theme_picker.is_some() {
        Line::styled(
            " Theme · ↑↓ preview · Enter apply · Esc cancel ",
            theme.accent,
        )
    } else if let Some(activity) = app.active_activity_label() {
        let spinner = spinner_glyph(app.spinner_frame);
        Line::from(Span::styled(
            format!(" {spinner} {activity} "),
            theme.warning.add_modifier(Modifier::BOLD),
        ))
    } else {
        let title = match app.mode {
            AgentMode::Agent => " Task ",
            AgentMode::Chat => " Message ",
        };
        Line::from(title)
    };
    let mouse_hint = if app.mouse_capture {
        " Drag to copy · F2 native "
    } else {
        " Native selection · F2 wheel "
    };
    let mut input_block = Block::new().borders(Borders::TOP);
    if input_title.width() + mouse_hint.chars().count() < usize::from(area.width)
        || !app.mouse_capture
    {
        input_block = input_block.title(Line::styled(mouse_hint, theme.accent).right_aligned());
    }
    frame.render_widget(input_block.title(input_title), areas[2]);
    let attached = !app.pending_attachments.is_empty();
    if attached {
        draw_attachments(
            frame,
            Rect::new(areas[2].x, areas[2].y + 1, areas[2].width, 1),
            app,
            &theme,
        );
    }
    let input_area = Rect {
        x: areas[2].x.saturating_add(1),
        y: areas[2].y + 1 + u16::from(attached),
        width: areas[2].width.saturating_sub(2),
        height: input_rows,
    };
    let cursor_style = if app.approval.is_some()
        || app.focused_tool.is_some()
        || app.search.is_some()
        || app.theme_picker.is_some()
    {
        theme.chrome
    } else {
        Style::default().add_modifier(Modifier::REVERSED)
    };
    app.input.render(frame, input_area, cursor_style);

    let (footer, footer_style) = if app.approval.is_some() {
        (
            " ↑↓ PgUp/PgDn Scroll   Home/End Jump   Esc Deny   Ctrl-C Cancel ".to_owned(),
            theme.warning,
        )
    } else if app.theme_picker.is_some() {
        if effective_theme != app.theme {
            (
                format!(
                    " Previewing theme: {}   ↑↓ Select   Enter Apply   Esc Cancel ",
                    effective_theme.as_str()
                ),
                theme.accent,
            )
        } else {
            (
                format!(
                    " Active theme: {}   ↑↓ Preview   Enter Keep   Esc Cancel ",
                    app.theme.as_str()
                ),
                theme.secondary,
            )
        }
    } else if let Some((notice, _)) = &app.notice {
        (format!(" {notice}"), theme.accent)
    } else if app.scroll > 0 {
        let indicator = match new_lines {
            0 => String::new(),
            1 => "↓ 1 new line   ".to_owned(),
            n => format!("↓ {n} new lines   "),
        };
        (
            format!(
                " {indicator}↑ Scrolled up {} lines   End Follow   Ctrl-C {} ",
                app.scroll,
                if app.active {
                    "Cancel"
                } else if app.input.is_empty() {
                    "Quit"
                } else {
                    "Clear"
                }
            ),
            theme.accent,
        )
    } else if app
        .preview_theme()
        .is_some_and(|preview| preview != app.theme)
    {
        (
            format!(
                " Previewing theme: {}   Enter Apply   Esc Revert ",
                effective_theme.as_str()
            ),
            theme.accent,
        )
    } else if app.active {
        (
            " Working   Ctrl-C Cancel   Ctrl-T Thinking   Ctrl-O Tool output   PgUp/PgDn Scroll "
                .to_owned(),
            theme.secondary,
        )
    } else {
        match app.mode {
            AgentMode::Agent => (
                " Ready   Enter Send   Shift+Enter/Ctrl+J Newline   Tab Complete (@file /cmd)   /help "
                    .to_owned(),
                theme.secondary,
            ),
            AgentMode::Chat => (
                " Ready   Enter Send   Shift+Enter/Ctrl+J Newline   /retry /edit /preset /export /help "
                    .to_owned(),
                theme.secondary,
            ),
        }
    };
    if app.approval.is_none() {
        if let Some(search) = app.search.as_mut() {
            search.draw(frame, areas[3], &theme);
        } else {
            frame.render_widget(Paragraph::new(footer).style(footer_style), areas[3]);
        }
    } else {
        frame.render_widget(Paragraph::new(footer).style(footer_style), areas[3]);
    }

    if let Some(selected) = app.theme_picker.filter(|_| app.approval.is_none()) {
        draw_theme_picker(frame, transcript_area, selected, app.theme, &theme);
    }

    let completions = app.completions();
    if !completions.is_empty() && app.approval.is_none() {
        draw_completions(
            frame,
            transcript_area,
            &completions,
            app.completion_index,
            &theme,
        );
    }

    if let Some(prompt) = app.approval.as_ref() {
        draw_approval_modal(frame, area, prompt, &mut app.approval_view, &theme);
    }
}

fn empty_state_lines(app: &App, width: u16, height: usize, theme: &Theme) -> Vec<Line<'static>> {
    let max_width = usize::from(width);
    if max_width == 0 || height == 0 {
        return Vec::new();
    }
    let mut lines = Vec::new();
    if height >= 6 {
        lines.push(Line::raw(""));
    }

    let mut showed_workspace = false;
    if app.mode == AgentMode::Agent {
        if let Some(root) = app.workspace_root.as_deref() {
            let prefix = "  Workspace  ";
            if lines.len() < height && max_width > prefix.len() {
                let raw = format_workspace_path(root);
                let formatted = truncate_to_width(
                    &super::app::display_inline_text(&raw),
                    max_width - prefix.len(),
                );
                lines.push(Line::from(vec![
                    Span::styled(prefix, theme.secondary),
                    Span::raw(formatted),
                ]));
                showed_workspace = true;
            }
        }
    }

    if !app.recent_sessions.is_empty() {
        let gap = usize::from(showed_workspace && height >= 8);
        if lines.len() + gap + 2 <= height {
            if gap > 0 {
                lines.push(Line::raw(""));
            }
            let heading = if max_width >= 34 {
                Line::from(vec![
                    Span::styled("  Recent sessions", theme.accent),
                    Span::styled("  /resume <name>", theme.secondary),
                ])
            } else {
                Line::styled(
                    truncate_to_width("  Recent sessions", max_width),
                    theme.accent,
                )
            };
            lines.push(heading);

            let remaining = height.saturating_sub(lines.len());
            let show_hint = remaining >= 2;
            let session_slots = if show_hint { remaining - 1 } else { remaining }.min(5);

            for session in app.recent_sessions.iter().take(session_slots) {
                let id_raw = super::app::display_inline_text(&session.id);
                let id_budget = max_width.saturating_sub(2);
                let id = truncate_to_width(&id_raw, id_budget);
                let mut used = 2 + Span::raw(id.as_str()).width();
                let id_style = if session.is_latest {
                    theme.warning
                } else {
                    theme.accent
                };
                let mut spans = vec![Span::raw("  "), Span::styled(id, id_style)];
                if session.is_latest && max_width > used + 10 {
                    spans.push(Span::styled(" (unsaved)", theme.secondary));
                    used += 10;
                }
                if max_width > used + 2 {
                    let preview_raw = if session.preview.is_empty() {
                        "(empty)".to_owned()
                    } else {
                        super::app::display_inline_text(&session.preview)
                    };
                    let preview = truncate_to_width(&preview_raw, max_width - used - 2);
                    spans.push(Span::raw("  "));
                    spans.push(Span::styled(preview, theme.secondary));
                }
                lines.push(Line::from(spans));
            }

            if show_hint && lines.len() < height {
                let hint = truncate_to_width("  /resume latest · /sessions", max_width);
                lines.push(Line::styled(hint, theme.secondary));
            }
        }
    }

    lines
}

fn format_workspace_path(path: &std::path::Path) -> String {
    #[cfg(windows)]
    let home = std::env::var_os("USERPROFILE").map(std::path::PathBuf::from);
    #[cfg(not(windows))]
    let home = std::env::var_os("HOME").map(std::path::PathBuf::from);
    if let Some(home) = home.filter(|h| !h.as_os_str().is_empty()) {
        if let Ok(rel) = path.strip_prefix(&home) {
            if rel.as_os_str().is_empty() {
                return "~".to_owned();
            }
            return format!("~{}{}", std::path::MAIN_SEPARATOR, rel.display());
        }
    }
    path.display().to_string()
}

fn truncate_to_width(text: &str, max_width: usize) -> String {
    if max_width == 0 {
        return String::new();
    }
    if Span::raw(text).width() <= max_width {
        return text.to_owned();
    }
    if max_width == 1 {
        return "…".to_owned();
    }
    let mut out = String::new();
    let mut used = 0usize;
    let limit = max_width - 1;
    for glyph in Span::raw(text).styled_graphemes(Style::default()) {
        let gw = Span::raw(glyph.symbol).width();
        if used + gw > limit {
            break;
        }
        out.push_str(glyph.symbol);
        used += gw;
    }
    out.push('…');
    out
}

fn draw_attachments(frame: &mut Frame<'_>, area: Rect, app: &App, theme: &Theme) {
    let mut line = Line::from(Span::styled(
        format!(" {} attached: ", app.pending_attachments.len()),
        theme.accent,
    ));
    for (index, (path, _)) in app.pending_attachments.iter().enumerate() {
        if index > 0 {
            line.push_span(Span::styled(" · ", theme.chrome));
        }
        line.push_span(super::app::display_inline_text(path));
        if line.width() > usize::from(area.width) {
            frame.render_widget(
                line,
                Rect {
                    width: area.width - 1,
                    ..area
                },
            );
            frame.render_widget(Line::raw("…").right_aligned(), area);
            return;
        }
    }
    frame.render_widget(line, area);
}

fn build_header(app: &App, theme: &Theme) -> Line<'static> {
    let mut spans = vec![
        Span::styled(" CYPHER ", theme.accent.add_modifier(Modifier::BOLD)),
        Span::styled(
            format!("[{}] ", app.mode.as_str()),
            match app.mode {
                AgentMode::Agent => theme.warning,
                AgentMode::Chat => theme.success,
            }
            .add_modifier(Modifier::BOLD),
        ),
        Span::styled("model ", theme.secondary),
        Span::raw(app.model.clone()),
    ];
    if app.mode == AgentMode::Agent {
        spans.push(Span::styled("   shell ", theme.secondary));
        spans.push(Span::styled(app.shell.clone(), theme.warning));
        spans.push(Span::styled("   sandbox ", theme.secondary));
        spans.push(Span::styled(
            app.sandbox_mode.as_str().to_owned(),
            theme.accent,
        ));
    }
    if let Some(pct) = app
        .current_tokens
        .saturating_mul(100)
        .checked_div(app.context_window)
        .map(|p| p.min(100))
    {
        let ctx_style = if pct >= 85 {
            theme.error
        } else if pct >= 70 {
            theme.warning
        } else {
            theme.secondary
        };
        spans.push(Span::styled("   ctx ", theme.secondary));
        spans.push(Span::styled(
            format!(
                "{}/{} ({pct}%)",
                format_compact_tokens(app.current_tokens),
                format_compact_tokens(app.context_window)
            ),
            ctx_style,
        ));
    }
    if let Some(tps) = app.live_tok_per_sec() {
        spans.push(Span::styled(format!("   {tps:.1} tok/s"), theme.secondary));
    }
    if let Some(name) = app.session_name.as_deref() {
        spans.push(Span::styled("   session ", theme.secondary));
        spans.push(Span::styled(
            super::app::display_inline_text(name),
            theme.accent,
        ));
    }
    if app.persistence_failed {
        spans.push(Span::styled(
            "   [not saved]",
            theme.warning.add_modifier(Modifier::BOLD),
        ));
    }
    if app.active {
        spans.push(Span::styled(
            "   ●",
            theme.success.add_modifier(Modifier::BOLD),
        ));
    }
    Line::from(spans)
}

fn format_compact_tokens(tokens: usize) -> String {
    if tokens >= 1000 {
        let k = tokens as f64 / 1000.0;
        if k >= 100.0 {
            format!("{:.0}k", k)
        } else {
            format!("{:.1}k", k)
        }
    } else {
        tokens.to_string()
    }
}

fn draw_completions(
    frame: &mut Frame<'_>,
    transcript_area: Rect,
    items: &[CompletionItem],
    selected: usize,
    theme: &Theme,
) {
    if transcript_area.height < 4 || transcript_area.width < 24 {
        return;
    }
    let selected = selected.min(items.len().saturating_sub(1));
    let visible = items
        .len()
        .min(6)
        .min(usize::from(transcript_area.height - 2));
    let start = (selected + 1).saturating_sub(visible);
    let height = visible as u16 + 2;
    let width = transcript_area.width.min(72);
    let popup = Rect {
        x: transcript_area.x + 1,
        y: transcript_area.y + transcript_area.height.saturating_sub(height),
        width: width.saturating_sub(1),
        height,
    };
    let lines: Vec<Line<'static>> = items
        .iter()
        .enumerate()
        .skip(start)
        .take(visible)
        .map(|(idx, item)| {
            let is_selected = idx == selected;
            let marker = if is_selected { "› " } else { "  " };
            let name_style = if is_selected {
                theme.accent.add_modifier(Modifier::BOLD)
            } else {
                theme.text
            };
            Line::from(vec![
                Span::styled(format!("{marker}{:<16}", item.insertion), name_style),
                Span::styled(item.description.clone(), theme.secondary),
            ])
        })
        .collect();
    frame.render_widget(Clear, popup);
    let title = if items
        .first()
        .is_some_and(|item| item.insertion.starts_with("/theme "))
    {
        " Theme · ↑↓ preview · Enter apply · Esc revert "
    } else if items
        .first()
        .is_some_and(|item| item.insertion.starts_with("/resume "))
    {
        " Resume · ↑↓ select · Enter open · Tab complete "
    } else {
        " ↑↓ select · Tab complete "
    };
    let mut block = Block::default()
        .borders(Borders::ALL)
        .border_style(theme.chrome)
        .title(title);
    if items.len() > visible {
        block = block.title_bottom(format!(" {}/{} ", selected + 1, items.len()));
    }
    frame.render_widget(Paragraph::new(Text::from(lines)).block(block), popup);
}

fn draw_theme_picker(
    frame: &mut Frame<'_>,
    transcript_area: Rect,
    selected: usize,
    active: ThemeName,
    theme: &Theme,
) {
    if transcript_area.height < 4 || transcript_area.width < 24 {
        return;
    }
    let items = ThemeName::ALL;
    let selected = selected.min(items.len().saturating_sub(1));
    let visible = items.len().min(usize::from(transcript_area.height - 2));
    let start = (selected + 1).saturating_sub(visible);
    let height = visible as u16 + 2;
    let width = transcript_area.width.min(72);
    let popup = Rect {
        x: transcript_area.x + 1,
        y: transcript_area.y + transcript_area.height.saturating_sub(height),
        width: width.saturating_sub(1),
        height,
    };
    let lines: Vec<Line<'static>> = items
        .iter()
        .enumerate()
        .skip(start)
        .take(visible)
        .map(|(idx, &item)| {
            let is_selected = idx == selected;
            let marker = if is_selected { "› " } else { "  " };
            let name_style = if is_selected {
                theme.accent.add_modifier(Modifier::BOLD)
            } else {
                theme.text
            };
            let desc = if item == active {
                format!("{} (active)", item.description())
            } else {
                item.description().to_owned()
            };
            Line::from(vec![
                Span::styled(format!("{marker}{:<14}", item.as_str()), name_style),
                Span::styled(desc, theme.secondary),
            ])
        })
        .collect();
    frame.render_widget(Clear, popup);
    let mut block = Block::default()
        .borders(Borders::ALL)
        .border_style(theme.accent)
        .title(" Theme · ↑↓ preview · Enter apply · Esc cancel ");
    if items.len() > visible {
        block = block.title_bottom(format!(" {}/{} ", selected + 1, items.len()));
    }
    frame.render_widget(Paragraph::new(Text::from(lines)).block(block), popup);
}

fn approval_rows(prompt: &ApprovalPrompt, width: u16, theme: &Theme) -> Vec<Line<'static>> {
    let mut body: Vec<Line<'static>> = Vec::new();
    let heading = match prompt.kind {
        ApprovalKind::PreCall => "Confirm tool call",
        ApprovalKind::SandboxEscalation => "Sandbox blocked command — re-run unsandboxed?",
        ApprovalKind::OutsideWorkspace => "Editor access requires approval",
    };
    body.push(Line::from(Span::styled(
        heading,
        theme.warning.add_modifier(Modifier::BOLD),
    )));
    let summary = super::app::display_inline_text(&prompt.summary);
    let session_pattern = super::app::display_inline_text(&prompt.session_pattern);
    body.push(Line::from(vec![
        Span::styled("Target:  ", theme.secondary),
        Span::styled(summary, theme.text),
    ]));
    body.push(Line::from(vec![
        Span::styled("Session: ", theme.secondary),
        Span::styled(session_pattern, theme.accent),
    ]));
    if let Some(detail) = prompt.detail.as_deref().filter(|d| !d.is_empty()) {
        let detail = super::app::display_text(detail.to_owned());
        body.push(Line::raw(""));
        if detail.contains("@@ ") || detail.starts_with("--- ") {
            body.extend(diff_lines(&detail, theme));
        } else {
            for line in detail.lines() {
                body.push(Line::styled(line.to_owned(), theme.text));
            }
        }
    }

    // Hard wrap commands and diffs without losing whitespace or splitting graphemes.
    let mut rows = Vec::with_capacity(body.len());
    for line in body {
        if line.width() <= usize::from(width) {
            rows.push(line);
            continue;
        }
        let mut row = Line::default();
        let mut columns = 0;
        for glyph in line.styled_graphemes(Style::default()) {
            let size = Span::raw(glyph.symbol).width();
            if columns + size > usize::from(width) {
                rows.push(std::mem::take(&mut row));
                columns = 0;
            }
            match row.spans.last_mut() {
                Some(span) if span.style == glyph.style => {
                    span.content.to_mut().push_str(glyph.symbol)
                }
                _ => row.push_span(Span::styled(glyph.symbol.to_owned(), glyph.style)),
            }
            columns += size;
        }
        rows.push(row);
    }
    rows
}

fn draw_approval_modal(
    frame: &mut Frame<'_>,
    area: Rect,
    prompt: &ApprovalPrompt,
    view: &mut ApprovalView,
    theme: &Theme,
) {
    let modal_width = area.width.saturating_sub(4).clamp(20, 96);
    let inner_width = modal_width - 2;
    let max_modal_height = area.height.saturating_sub(4).max(7);
    if view.width != inner_width || view.theme != Some(theme.name) {
        view.rows = approval_rows(prompt, inner_width, theme);
        view.width = inner_width;
        view.theme = Some(theme.name);
    }
    let key = |text, style: Style| Span::styled(text, style.add_modifier(Modifier::BOLD));
    let actions = Line::from(vec![
        key("[y] ", theme.success),
        Span::raw("Allow once   "),
        key("[a] ", theme.accent),
        Span::raw("Allow for session   "),
        key("[n] ", theme.error),
        Span::raw("Deny"),
    ]);
    let actions = if actions.width() <= usize::from(inner_width) {
        vec![actions]
    } else {
        vec![
            Line::from(vec![key("[y] ", theme.success), Span::raw("Allow once")]),
            Line::from(vec![key("[a] ", theme.accent), Span::raw("Allow session")]),
            Line::from(vec![key("[n] ", theme.error), Span::raw("Deny")]),
        ]
    };
    let desired_height = u16::try_from(view.rows.len() + actions.len() + 2)
        .unwrap_or(max_modal_height)
        .min(max_modal_height);
    let modal_area = Rect {
        x: area.x + (area.width.saturating_sub(modal_width)) / 2,
        y: area.y + (area.height.saturating_sub(desired_height)) / 2,
        width: modal_width,
        height: desired_height,
    };

    frame.render_widget(Clear, modal_area);
    let mut block = Block::default()
        .borders(Borders::ALL)
        .border_style(theme.warning)
        .title(" Approval ");
    let inner = block.inner(modal_area);
    view.page = usize::from(inner.height) - actions.len();
    view.offset = view.offset.min(view.max_offset());
    let end = view.offset + view.page;
    if view.max_offset() > 0 {
        let range = format!(" {}-{end}/{} ", view.offset + 1, view.rows.len());
        let title = if range.len() + 10 <= usize::from(inner_width) {
            format!("{range}↑↓ Scroll ")
        } else if range.len() <= usize::from(inner_width) {
            range
        } else {
            format!(" ↑↓ {}% ", end * 100 / view.rows.len())
        };
        block = block.title_bottom(title);
    }
    frame.render_widget(block, modal_area);
    for (index, row) in view.rows[view.offset..end]
        .iter()
        .chain(&actions)
        .enumerate()
    {
        frame.render_widget(
            row,
            Rect::new(inner.x, inner.y + index as u16, inner.width, 1),
        );
    }
}

fn entry_lines(
    entry: &Entry,
    opts: RenderOptions,
    prev_kind: Option<EntryKind>,
    is_last: bool,
    blocks: &mut Vec<(usize, String)>,
) -> Vec<Line<'static>> {
    match entry.kind {
        // Search the logical prompt, without its frame or visual line breaks.
        EntryKind::User => entry
            .text
            .split('\n')
            .map(|line| Line::raw(line.to_owned()))
            .collect(),
        EntryKind::Thinking => render_thinking_entry(&entry.text, opts, is_last),
        EntryKind::Tool => render_tool_entry(entry, opts, prev_kind),
        EntryKind::ToolResult => render_tool_result_entry(&entry.text, opts),
        EntryKind::Stdout | EntryKind::Stderr => {
            render_stream_entry(entry.kind, &entry.text, opts, is_last)
        }
        EntryKind::Diff if opts.section.is_some() && opts.collapsed() => {
            let additions = entry
                .text
                .lines()
                .filter(|line| line.starts_with('+') && !line.starts_with("+++ "))
                .count();
            let removals = entry
                .text
                .lines()
                .filter(|line| line.starts_with('-') && !line.starts_with("--- "))
                .count();
            vec![Line::styled(
                format!("  ▸ Changes +{additions} -{removals} · F3 tools"),
                opts.theme.secondary,
            )]
        }
        EntryKind::Diff => diff_lines(&entry.text, &opts.theme)
            .into_iter()
            .map(|mut line| {
                let mut spans = Vec::with_capacity(line.spans.len() + 1);
                spans.push(Span::styled("  │ ", opts.theme.chrome));
                spans.append(&mut line.spans);
                Line::from(spans)
            })
            .collect(),
        EntryKind::Assistant => render_assistant_entry(
            &entry.text,
            prev_kind,
            opts.mouse_capture,
            blocks,
            &opts.theme,
        ),
        EntryKind::TurnFooter => vec![Line::from(Span::styled(
            format!("  ✓ {}", entry.text),
            opts.theme.secondary.add_modifier(Modifier::ITALIC),
        ))],
        EntryKind::Status => {
            render_prefixed_lines("• ", opts.theme.accent, "  ", opts.theme.text, &entry.text)
        }
        EntryKind::Warning => render_prefixed_lines(
            "! ",
            opts.theme.warning,
            "  ",
            opts.theme.warning,
            &entry.text,
        ),
        EntryKind::Error => {
            let indented = matches!(
                prev_kind,
                Some(
                    EntryKind::Tool
                        | EntryKind::Stdout
                        | EntryKind::Stderr
                        | EntryKind::Diff
                        | EntryKind::ToolResult
                )
            );
            let (first, cont) = if indented {
                ("  ✗ ", "    ")
            } else {
                ("✖ ", "  ")
            };
            render_prefixed_lines(first, opts.theme.error, cont, opts.theme.error, &entry.text)
        }
    }
}

fn render_thinking_entry(text: &str, opts: RenderOptions, is_last: bool) -> Vec<Line<'static>> {
    if opts.thinking_collapsed {
        let est_tokens = ((text.chars().count() as f64) / 3.5).ceil() as usize;
        let label = if opts.active && is_last {
            let spinner = spinner_glyph(opts.spinner_frame);
            format!("  {spinner} Thinking… (~{est_tokens} tok)  [Ctrl+T]")
        } else {
            format!("  ▸ Thought (~{est_tokens} tok)  [Ctrl+T]")
        };
        return vec![Line::from(Span::styled(label, opts.theme.thinking_header))];
    }

    let mut lines = vec![Line::from(Span::styled(
        "  ▾ Thinking",
        opts.theme.thinking_header,
    ))];
    for line in text.lines() {
        lines.push(Line::from(vec![
            Span::styled("  │ ", opts.theme.chrome),
            Span::styled(line.to_owned(), opts.theme.thinking_body),
        ]));
    }
    lines
}

fn tool_separator(prev_kind: Option<EntryKind>) -> bool {
    matches!(
        prev_kind,
        Some(EntryKind::User | EntryKind::Assistant | EntryKind::TurnFooter)
    )
}

fn render_tool_entry(
    entry: &Entry,
    opts: RenderOptions,
    prev_kind: Option<EntryKind>,
) -> Vec<Line<'static>> {
    let mut lines = Vec::new();
    if tool_separator(prev_kind) {
        lines.push(Line::raw(""));
    }
    let (icon, icon_style) = match entry.tool_state {
        Some(ToolState::Running) => (spinner_glyph(opts.spinner_frame), opts.theme.warning),
        Some(ToolState::Succeeded) => ("✓", opts.theme.success),
        Some(ToolState::Failed) => ("✗", opts.theme.error),
        None => ("●", opts.theme.warning),
    };
    let (verb, target) = format_tool_call(&entry.text);
    let selected = entry
        .section
        .is_some_and(|s| opts.focused_tool == Some(s.id));
    let (target_style, duration_style) = match (selected, opts.theme.focused_row) {
        (
            true,
            FocusedRowStyle::Tinted {
                text_fg,
                secondary_fg,
                ..
            },
        ) => (Style::new().fg(text_fg), Style::new().fg(secondary_fg)),
        _ => (opts.theme.text, opts.theme.secondary),
    };
    let marker = if opts.collapsed() { "▸ " } else { "▾ " };
    let mut spans = vec![
        Span::styled(if selected { "› " } else { "  " }, opts.theme.accent),
        Span::styled(marker, opts.theme.accent),
        Span::styled(format!("{icon} "), icon_style.add_modifier(Modifier::BOLD)),
        Span::styled(verb, opts.theme.tool_verb.add_modifier(Modifier::BOLD)),
    ];
    if !target.is_empty() {
        spans.push(Span::raw(" "));
        spans.push(Span::styled(target, target_style));
    }
    if let Some(ms) = entry.duration_ms.filter(|&ms| ms >= 100) {
        spans.push(Span::styled(
            format!(" ({:.1}s)", ms as f64 / 1000.0),
            duration_style,
        ));
    }
    let line = if selected {
        match opts.theme.focused_row {
            FocusedRowStyle::Reversed => {
                let normalized = spans
                    .into_iter()
                    .map(|mut span| {
                        let bold = span.style.add_modifier.contains(Modifier::BOLD);
                        let mut style = Style::new()
                            .fg(Color::Reset)
                            .bg(Color::Reset)
                            .add_modifier(Modifier::REVERSED);
                        if bold {
                            style = style.add_modifier(Modifier::BOLD);
                        }
                        span.style = style;
                        span
                    })
                    .collect::<Vec<_>>();
                Line::from(normalized).style(
                    Style::new()
                        .fg(Color::Reset)
                        .bg(Color::Reset)
                        .add_modifier(Modifier::REVERSED),
                )
            }
            FocusedRowStyle::Tinted { bg, .. } => Line::from(spans).style(Style::new().bg(bg)),
        }
    } else {
        Line::from(spans)
    };
    lines.push(line);
    lines
}

fn format_tool_call(summary: &str) -> (String, String) {
    if let Some(rest) = summary.strip_prefix("str_replace_editor: ") {
        if let Some(path) = rest.strip_prefix("view ") {
            return ("Read".to_owned(), path.to_owned());
        }
        if let Some(path) = rest.strip_prefix("str_replace ") {
            return ("Edit".to_owned(), path.to_owned());
        }
        if let Some(path) = rest.strip_prefix("create ") {
            return ("Create".to_owned(), path.to_owned());
        }
        if let Some(path) = rest.strip_prefix("insert ") {
            return ("Insert".to_owned(), path.to_owned());
        }
    }
    if let Some(cmd) = summary
        .strip_prefix("bash: ")
        .or_else(|| summary.strip_prefix("pwsh: "))
    {
        return ("Run".to_owned(), cmd.to_owned());
    }
    if let Some(json_str) = summary.strip_prefix("glob ") {
        if let Ok(val) = serde_json::from_str::<serde_json::Value>(json_str) {
            if let Some(pattern) = val.get("pattern").and_then(|v| v.as_str()) {
                return ("Glob".to_owned(), pattern.to_owned());
            }
        }
    }
    if let Some(json_str) = summary.strip_prefix("grep ") {
        if let Ok(val) = serde_json::from_str::<serde_json::Value>(json_str) {
            if let Some(pattern) = val.get("pattern").and_then(|v| v.as_str()) {
                let target = match val.get("path").and_then(|v| v.as_str()) {
                    Some(path) if !path.is_empty() => format!("{pattern} in {path}"),
                    _ => pattern.to_owned(),
                };
                return ("Grep".to_owned(), target);
            }
        }
    }
    if let Some((name, rest)) = summary.split_once(": ") {
        return (name.to_owned(), rest.to_owned());
    }
    (summary.to_owned(), String::new())
}

fn render_tool_result_entry(text: &str, opts: RenderOptions) -> Vec<Line<'static>> {
    let raw_lines: Vec<&str> = text.lines().collect();
    if raw_lines.is_empty() {
        return vec![Line::from(Span::styled(
            "  └ (empty)",
            opts.theme.secondary,
        ))];
    }
    if opts.collapsed() {
        if raw_lines.len() == 1 {
            return vec![Line::from(vec![
                Span::styled("  └ ", opts.theme.chrome),
                Span::styled(raw_lines[0].to_owned(), opts.theme.secondary),
            ])];
        }
        let summary = if is_numbered_view_line(raw_lines[0]) {
            format!("{} lines read", raw_lines.len())
        } else {
            let first = clip_chars(raw_lines[0].trim(), 60);
            format!("{first} (+{} lines)", raw_lines.len() - 1)
        };
        return vec![Line::from(Span::styled(
            format!("  └ {summary} · F3 tools"),
            opts.theme.secondary,
        ))];
    }
    let last = raw_lines.len() - 1;
    raw_lines
        .into_iter()
        .enumerate()
        .map(|(idx, line)| {
            let rail = if idx == last { "  └ " } else { "  │ " };
            Line::from(vec![
                Span::styled(rail, opts.theme.chrome),
                Span::styled(line.to_owned(), opts.theme.text),
            ])
        })
        .collect()
}

fn is_numbered_view_line(line: &str) -> bool {
    let Some((num, _)) = line.split_once(": ") else {
        return false;
    };
    !num.is_empty() && num.chars().all(|c| c.is_ascii_digit())
}

fn clip_chars(text: &str, max_chars: usize) -> String {
    let mut chars = text.chars();
    let head: String = chars.by_ref().take(max_chars).collect();
    if chars.next().is_some() {
        format!("{head}…")
    } else {
        head
    }
}

fn render_stream_entry(
    kind: EntryKind,
    text: &str,
    opts: RenderOptions,
    is_last: bool,
) -> Vec<Line<'static>> {
    let text_style = if kind == EntryKind::Stderr {
        opts.theme.warning
    } else {
        opts.theme.text
    };
    let raw_lines: Vec<&str> = text.lines().collect();
    if raw_lines.is_empty() {
        return vec![Line::raw("")];
    }
    if opts.collapsed() {
        if opts.active && is_last {
            let mut out = Vec::new();
            let hidden = raw_lines.len().saturating_sub(6);
            if hidden > 0 {
                out.push(Line::from(Span::styled(
                    format!("  │ … (+{hidden} earlier lines)"),
                    opts.theme.secondary,
                )));
            }
            for line in raw_lines.into_iter().skip(hidden) {
                out.push(Line::from(vec![
                    Span::styled("  │ ", opts.theme.chrome),
                    Span::styled(line.to_owned(), text_style),
                ]));
            }
            return out;
        }
        if raw_lines.len() > 3 {
            let stream = if kind == EntryKind::Stderr {
                "stderr"
            } else {
                "stdout"
            };
            return vec![Line::from(Span::styled(
                format!("  │ ({} {stream} lines · F3 tools)", raw_lines.len()),
                opts.theme.secondary,
            ))];
        }
    }
    raw_lines
        .into_iter()
        .map(|line| {
            Line::from(vec![
                Span::styled("  │ ", opts.theme.chrome),
                Span::styled(line.to_owned(), text_style),
            ])
        })
        .collect()
}

fn render_assistant_entry(
    text: &str,
    prev_kind: Option<EntryKind>,
    mouse_capture: bool,
    blocks: &mut Vec<(usize, String)>,
    theme: &Theme,
) -> Vec<Line<'static>> {
    let mut lines = Vec::new();
    let continuing = prev_kind == Some(EntryKind::Assistant);
    if prev_kind.is_some() && !continuing {
        lines.push(Line::raw(""));
    }
    let mut body = markdown_lines(text, blocks, theme);
    if mouse_capture {
        for (line, _) in blocks {
            body[*line]
                .spans
                .insert(0, Span::styled(format!("{COPY_BUTTON} "), theme.accent));
            *line += lines.len();
        }
    } else {
        blocks.clear();
    }
    lines.extend(body);
    lines
}

fn render_prefixed_lines(
    first_prefix: &str,
    prefix_style: Style,
    cont_prefix: &str,
    text_style: Style,
    text: &str,
) -> Vec<Line<'static>> {
    let mut lines: Vec<Line<'static>> = text
        .lines()
        .enumerate()
        .map(|(index, line)| {
            let prefix = if index == 0 {
                first_prefix
            } else {
                cont_prefix
            };
            Line::from(vec![
                Span::styled(prefix.to_owned(), prefix_style.add_modifier(Modifier::BOLD)),
                Span::styled(line.to_owned(), text_style),
            ])
        })
        .collect();
    if lines.is_empty() {
        lines.push(Line::raw(""));
    }
    lines
}

fn diff_lines(diff: &str, theme: &Theme) -> Vec<Line<'static>> {
    let mut out = Vec::new();
    let mut old_line: usize = 0;
    let mut new_line: usize = 0;

    for raw in diff.lines() {
        if raw.starts_with("--- ") || raw.starts_with("+++ ") {
            out.push(Line::from(Span::styled(
                raw.to_owned(),
                theme.text.add_modifier(Modifier::BOLD),
            )));
        } else if raw.starts_with("@@ ") {
            if let Some((old_start, new_start)) = parse_hunk_header(raw) {
                old_line = old_start;
                new_line = new_start;
            }
            out.push(Line::from(Span::styled(raw.to_owned(), theme.accent)));
        } else if let Some(rest) = raw.strip_prefix('+') {
            let num = format!("{new_line:>4} ");
            new_line += 1;
            out.push(Line::from(vec![
                Span::styled(num, theme.chrome),
                Span::styled(format!("+{rest}"), theme.success),
            ]));
        } else if let Some(rest) = raw.strip_prefix('-') {
            let num = format!("{old_line:>4} ");
            old_line += 1;
            out.push(Line::from(vec![
                Span::styled(num, theme.chrome),
                Span::styled(format!("-{rest}"), theme.error),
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
                Span::styled(num, theme.chrome),
                Span::styled(raw.to_owned(), theme.secondary),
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

fn markdown_events(markdown: &str) -> impl Iterator<Item = MdEvent<'_>> {
    let options =
        Options::ENABLE_TABLES | Options::ENABLE_STRIKETHROUGH | Options::ENABLE_TASKLISTS;
    Parser::new_ext(markdown, options)
}

fn read_code_block<'a>(events: &mut impl Iterator<Item = MdEvent<'a>>) -> String {
    let mut code = String::new();
    for event in events {
        match event {
            MdEvent::Text(text) => code.push_str(&text),
            MdEvent::End(TagEnd::CodeBlock) => break,
            _ => {}
        }
    }
    if code.ends_with('\n') {
        code.pop();
    }
    code
}

pub(super) fn last_code_block(markdown: &str) -> Option<String> {
    let mut events = markdown_events(markdown);
    let mut last = None;
    while let Some(event) = events.next() {
        if matches!(
            event,
            MdEvent::Start(Tag::CodeBlock(pulldown_cmark::CodeBlockKind::Fenced(_)))
        ) {
            last = Some(read_code_block(&mut events));
        }
    }
    last
}

fn markdown_lines(
    markdown: &str,
    blocks: &mut Vec<(usize, String)>,
    theme: &Theme,
) -> Vec<Line<'static>> {
    let mut parser = markdown_events(markdown);
    let mut lines: Vec<Line<'static>> = Vec::new();
    let mut current: Vec<Span<'static>> = Vec::new();
    let mut style_stack: Vec<Style> = vec![theme.text];
    let mut in_table = false;
    let mut in_table_head = false;
    let mut table_row: Vec<String> = Vec::new();
    let mut table_cell = String::new();
    let mut list_depth: usize = 0;
    let mut ordered_indices: Vec<Option<u64>> = Vec::new();
    let mut blockquote_depth: usize = 0;
    let mut blockquote_just_opened = false;
    let mut pending_item_marker: Option<Span<'static>> = None;

    let flush = |lines: &mut Vec<Line<'static>>, current: &mut Vec<Span<'static>>| {
        lines.push(Line::from(std::mem::take(current)));
    };
    let prepare_line = |current: &mut Vec<Span<'static>>,
                        blockquote_depth: usize,
                        pending_item_marker: &mut Option<Span<'static>>| {
        if current.is_empty() {
            if blockquote_depth > 0 {
                current.push(Span::styled("│ ".repeat(blockquote_depth), theme.chrome));
            }
            if let Some(marker) = pending_item_marker.take() {
                current.push(marker);
            }
        }
    };

    while let Some(event) = parser.next() {
        let base_style = *style_stack.last().unwrap_or(&theme.text);
        match event {
            MdEvent::Start(tag) => match tag {
                Tag::Heading { level, .. } => {
                    if !current.is_empty() {
                        flush(&mut lines, &mut current);
                    }
                    if !lines.is_empty() {
                        lines.push(Line::raw(""));
                    }
                    let style = match level {
                        HeadingLevel::H1 | HeadingLevel::H2 => theme.accent,
                        _ => theme.heading_sub,
                    };
                    style_stack.push(style.add_modifier(Modifier::BOLD));
                }
                Tag::Paragraph => {
                    if !current.is_empty() {
                        flush(&mut lines, &mut current);
                    }
                    if blockquote_just_opened {
                        blockquote_just_opened = false;
                    } else if pending_item_marker.is_none() && list_depth == 0 && !lines.is_empty()
                    {
                        if blockquote_depth > 0 {
                            lines.push(Line::from(Span::styled(
                                "│ ".repeat(blockquote_depth),
                                theme.chrome,
                            )));
                        } else {
                            lines.push(Line::raw(""));
                        }
                    }
                }
                Tag::Strong => {
                    style_stack.push(base_style.add_modifier(Modifier::BOLD));
                }
                Tag::Emphasis => {
                    style_stack.push(base_style.add_modifier(Modifier::ITALIC));
                }
                Tag::Strikethrough => {
                    style_stack.push(base_style.add_modifier(Modifier::CROSSED_OUT));
                }
                Tag::BlockQuote(_) => {
                    if !current.is_empty() {
                        flush(&mut lines, &mut current);
                    }
                    if !lines.is_empty() && blockquote_depth == 0 && list_depth == 0 {
                        lines.push(Line::raw(""));
                    }
                    blockquote_depth += 1;
                    blockquote_just_opened = true;
                    style_stack.push(theme.blockquote);
                }
                Tag::CodeBlock(kind) => {
                    if !current.is_empty() {
                        flush(&mut lines, &mut current);
                    }
                    let header = lines.len();
                    let lang = match kind {
                        pulldown_cmark::CodeBlockKind::Fenced(lang) if !lang.is_empty() => {
                            format!("┌─ {lang} ──")
                        }
                        _ => "┌────".to_owned(),
                    };
                    lines.push(Line::from(Span::styled(lang, theme.chrome)));
                    let code = read_code_block(&mut parser);
                    for part in code.split('\n') {
                        current.push(Span::styled("│ ", theme.chrome));
                        current.extend(highlight_code_line(part, theme));
                        flush(&mut lines, &mut current);
                    }
                    blocks.push((header, code));
                    lines.push(Line::from(Span::styled("└──────", theme.chrome)));
                }
                Tag::Table(_) => {
                    if !current.is_empty() {
                        flush(&mut lines, &mut current);
                    }
                    in_table = true;
                }
                Tag::TableHead => {
                    in_table_head = true;
                    table_row.clear();
                }
                Tag::TableRow => {
                    table_row.clear();
                }
                Tag::TableCell => {
                    table_cell.clear();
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
                    pending_item_marker = Some(Span::styled(marker, theme.success));
                }
                _ => {}
            },
            MdEvent::End(tag) => match tag {
                TagEnd::Heading(_)
                | TagEnd::Strong
                | TagEnd::Emphasis
                | TagEnd::Strikethrough
                | TagEnd::BlockQuote(_) => {
                    if style_stack.len() > 1 {
                        style_stack.pop();
                    }
                    if matches!(tag, TagEnd::Heading(_) | TagEnd::BlockQuote(_))
                        && !current.is_empty()
                    {
                        flush(&mut lines, &mut current);
                    }
                    if matches!(tag, TagEnd::BlockQuote(_)) {
                        blockquote_depth = blockquote_depth.saturating_sub(1);
                        blockquote_just_opened = false;
                    }
                }
                TagEnd::Table => {
                    in_table = false;
                }
                TagEnd::TableHead => {
                    let row_text = table_row.join(" │ ");
                    lines.push(Line::from(Span::styled(
                        row_text.clone(),
                        theme.accent.add_modifier(Modifier::BOLD),
                    )));
                    lines.push(Line::from(Span::styled(
                        "─".repeat(row_text.chars().count().max(4)),
                        theme.chrome,
                    )));
                    in_table_head = false;
                    table_row.clear();
                }
                TagEnd::TableRow => {
                    lines.push(Line::from(Span::styled(table_row.join(" │ "), theme.text)));
                    table_row.clear();
                }
                TagEnd::TableCell => {
                    table_row.push(table_cell.trim().to_owned());
                    table_cell.clear();
                }
                TagEnd::List(_) => {
                    list_depth = list_depth.saturating_sub(1);
                    ordered_indices.pop();
                    if !current.is_empty() {
                        flush(&mut lines, &mut current);
                    }
                }
                TagEnd::Paragraph => {
                    if !current.is_empty() {
                        flush(&mut lines, &mut current);
                    }
                }
                TagEnd::Item => {
                    if pending_item_marker.is_some() {
                        prepare_line(&mut current, blockquote_depth, &mut pending_item_marker);
                    }
                    if !current.is_empty() {
                        flush(&mut lines, &mut current);
                    }
                }
                _ => {}
            },
            MdEvent::TaskListMarker(checked) => {
                prepare_line(&mut current, blockquote_depth, &mut pending_item_marker);
                let box_str = if checked { "[x] " } else { "[ ] " };
                let style = if checked { theme.success } else { theme.chrome };
                current.push(Span::styled(box_str, style));
            }
            MdEvent::Text(text) | MdEvent::InlineHtml(text) => {
                if in_table {
                    table_cell.push_str(&text);
                } else {
                    for (idx, part) in text.split('\n').enumerate() {
                        if idx > 0 {
                            flush(&mut lines, &mut current);
                        }
                        if !part.is_empty() {
                            prepare_line(&mut current, blockquote_depth, &mut pending_item_marker);
                            current.push(Span::styled(part.to_owned(), base_style));
                        }
                    }
                }
            }
            MdEvent::Html(html) => {
                let text = html.strip_suffix('\n').unwrap_or(&html);
                if in_table {
                    table_cell.push_str(text);
                } else {
                    for (idx, part) in text.split('\n').enumerate() {
                        if idx > 0 {
                            flush(&mut lines, &mut current);
                        }
                        if !part.is_empty() {
                            prepare_line(&mut current, blockquote_depth, &mut pending_item_marker);
                            current.push(Span::styled(part.to_owned(), base_style));
                        }
                    }
                    if !current.is_empty() {
                        flush(&mut lines, &mut current);
                    }
                }
            }
            MdEvent::Code(code) => {
                if in_table {
                    table_cell.push('`');
                    table_cell.push_str(&code);
                    table_cell.push('`');
                } else {
                    prepare_line(&mut current, blockquote_depth, &mut pending_item_marker);
                    current.push(Span::styled(format!("`{code}`"), theme.inline_code));
                }
            }
            MdEvent::SoftBreak | MdEvent::HardBreak => {
                if in_table && !in_table_head {
                    table_cell.push(' ');
                } else if !in_table {
                    flush(&mut lines, &mut current);
                }
            }
            MdEvent::Rule => {
                if !current.is_empty() {
                    flush(&mut lines, &mut current);
                }
                lines.push(Line::from(Span::styled("────────", theme.chrome)));
            }
            _ => {}
        }
    }
    if !current.is_empty() {
        flush(&mut lines, &mut current);
    }
    if lines.is_empty() {
        for line in markdown.lines() {
            lines.push(Line::styled(line.to_owned(), theme.text));
        }
    }
    lines
}

fn highlight_code_line(line: &str, theme: &Theme) -> Vec<Span<'static>> {
    let trimmed = line.trim_start();
    if trimmed.starts_with("//") || trimmed.starts_with('#') {
        return vec![Span::styled(line.to_owned(), theme.code_comment)];
    }

    let mut spans = Vec::new();
    let chars: Vec<char> = line.chars().collect();
    let mut idx = 0usize;
    let mut plain = String::new();

    let flush_plain = |plain: &mut String, spans: &mut Vec<Span<'static>>| {
        if !plain.is_empty() {
            spans.push(Span::styled(std::mem::take(plain), theme.text));
        }
    };

    while idx < chars.len() {
        let ch = chars[idx];
        if ch == '/' && idx + 1 < chars.len() && chars[idx + 1] == '/' {
            flush_plain(&mut plain, &mut spans);
            let rest: String = chars[idx..].iter().collect();
            spans.push(Span::styled(rest, theme.code_comment));
            break;
        }
        if ch == '"' || ch == '\'' {
            flush_plain(&mut plain, &mut spans);
            let quote = ch;
            let mut s = String::from(quote);
            idx += 1;
            while idx < chars.len() {
                let c = chars[idx];
                s.push(c);
                idx += 1;
                if c == '\\' && idx < chars.len() {
                    s.push(chars[idx]);
                    idx += 1;
                } else if c == quote {
                    break;
                }
            }
            spans.push(Span::styled(s, theme.code_string));
            continue;
        }
        if ch.is_ascii_alphabetic() || ch == '_' {
            let start = idx;
            while idx < chars.len() && (chars[idx].is_ascii_alphanumeric() || chars[idx] == '_') {
                idx += 1;
            }
            let ident: String = chars[start..idx].iter().collect();
            if is_code_keyword(&ident) {
                flush_plain(&mut plain, &mut spans);
                spans.push(Span::styled(ident, theme.code_keyword));
            } else {
                plain.push_str(&ident);
            }
            continue;
        }
        if ch.is_ascii_digit()
            && plain
                .chars()
                .last()
                .is_none_or(|p| !p.is_ascii_alphanumeric())
        {
            flush_plain(&mut plain, &mut spans);
            let start = idx;
            while idx < chars.len()
                && (chars[idx].is_ascii_alphanumeric() || chars[idx] == '.' || chars[idx] == '_')
            {
                idx += 1;
            }
            let num: String = chars[start..idx].iter().collect();
            spans.push(Span::styled(num, theme.code_number));
            continue;
        }
        plain.push(ch);
        idx += 1;
    }
    flush_plain(&mut plain, &mut spans);
    spans
}

fn is_code_keyword(word: &str) -> bool {
    matches!(
        word,
        "fn" | "let"
            | "mut"
            | "pub"
            | "struct"
            | "enum"
            | "impl"
            | "trait"
            | "match"
            | "if"
            | "else"
            | "for"
            | "while"
            | "loop"
            | "return"
            | "async"
            | "await"
            | "use"
            | "mod"
            | "const"
            | "type"
            | "func"
            | "package"
            | "import"
            | "var"
            | "defer"
            | "go"
            | "def"
            | "class"
            | "from"
            | "function"
            | "export"
            | "true"
            | "false"
            | "None"
            | "Some"
            | "Ok"
            | "Err"
            | "self"
            | "Self"
    )
}

fn wrapped_height(
    entry: &mut Entry,
    width: u16,
    opts: RenderOptions,
    prev_kind: Option<EntryKind>,
    is_last: bool,
) -> usize {
    let live = is_last && opts.active;
    let compact = match entry.kind {
        EntryKind::Diff => opts.section.is_some() && opts.collapsed(),
        EntryKind::ToolResult | EntryKind::Stdout | EntryKind::Stderr => opts.collapsed(),
        _ => false,
    };
    if let Some(cached) = entry.height {
        if cached.width == width
            && cached.prev_kind == prev_kind
            && cached.compact == compact
            && cached.live == live
        {
            return cached.rows;
        }
    }
    let rows = if entry.kind == EntryKind::User {
        Prompt::new(&entry.text, width, prev_kind.is_some()).height()
    } else {
        Paragraph::new(entry_lines(
            entry,
            opts,
            prev_kind,
            is_last,
            &mut Vec::new(),
        ))
        .wrap(Wrap { trim: false })
        .line_count(width)
    };
    entry.height = Some(super::app::EntryHeight {
        width,
        prev_kind,
        compact,
        live,
        rows,
    });
    rows
}

#[cfg(test)]
mod tests {
    use crossterm::event::{
        KeyCode, KeyEvent, KeyModifiers, MouseButton, MouseEvent, MouseEventKind,
    };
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

    fn mouse(kind: MouseEventKind, column: u16, row: u16) -> MouseEvent {
        MouseEvent {
            kind,
            column,
            row,
            modifiers: KeyModifiers::NONE,
        }
    }

    #[test]
    fn reverse_drag_copies_frozen_visible_text_during_streaming() {
        let mut app = App::new("local".into(), "bash".into());
        app.begin_turn("prompt".into());
        app.apply(AgentEvent::AssistantDelta("one界!\ntwo".into()));
        let mut terminal = Terminal::new(TestBackend::new(40, 12)).unwrap();
        terminal.draw(|frame| draw(frame, &mut app)).unwrap();
        app.selection
            .mouse(mouse(MouseEventKind::Down(MouseButton::Left), 2, 7));
        app.selection
            .mouse(mouse(MouseEventKind::Drag(MouseButton::Left), 1, 6));
        app.apply(AgentEvent::AssistantDelta("\nthree\nfour\nfive".into()));
        terminal.draw(|frame| draw(frame, &mut app)).unwrap();
        assert!(terminal.backend().buffer()[(1, 6)]
            .modifier
            .contains(Modifier::REVERSED));
        let text = app
            .selection
            .mouse(mouse(MouseEventKind::Up(MouseButton::Left), 1, 6));
        assert_eq!(text, Some(TranscriptAction::Copy("ne界!\ntwo".into())));
        assert_eq!(
            app.key(KeyEvent::new(KeyCode::F(2), KeyModifiers::NONE)),
            super::super::app::Action::ToggleMouse
        );
    }

    #[test]
    fn copy_button_targets_the_clicked_block_after_wrapping_and_scrolling() {
        let mut app = App::new("local".into(), "bash".into());
        app.push(EntryKind::Assistant, "A long line of text that wraps before the first code block.\n```rust\nfn one() {\n    test();\n}\n```\n```txt\nsecond\n```".into());
        let mut terminal = Terminal::new(TestBackend::new(30, 14)).unwrap();
        app.scroll_up(1);
        terminal.draw(|frame| draw(frame, &mut app)).unwrap();
        let buffer = terminal.backend().buffer();
        let row = (2..10).find(|&y| buffer[(0, y)].symbol() == "[").unwrap();
        app.selection
            .mouse(mouse(MouseEventKind::Down(MouseButton::Left), 0, row));
        let code = app
            .selection
            .mouse(mouse(MouseEventKind::Up(MouseButton::Left), 0, row));
        assert_eq!(
            code,
            Some(TranscriptAction::Copy("fn one() {\n    test();\n}".into()))
        );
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
    fn scrollbar_tracks_wrapped_rows_and_stays_out_of_copied_text() {
        let mut app = App::new("local".into(), "bash".into());
        let mut terminal = Terminal::new(TestBackend::new(30, 12)).unwrap();
        for n in 0..9 {
            app.push(EntryKind::Status, format!("row {n} {}", "x".repeat(24)));
        }
        let bar = |terminal: &Terminal<TestBackend>| {
            (2..8)
                .map(|y| terminal.backend().buffer()[(29, y)].symbol())
                .collect::<String>()
        };
        terminal.draw(|frame| draw(frame, &mut app)).unwrap();
        assert_eq!(bar(&terminal), "││││┃┃");
        assert!(screen(&terminal).contains("row 6 ") && !screen(&terminal).contains("row 5 "));
        app.scroll_up(6);
        terminal.draw(|frame| draw(frame, &mut app)).unwrap();
        assert_eq!(bar(&terminal), "││┃┃││");
        app.scroll_up(6);
        terminal.draw(|frame| draw(frame, &mut app)).unwrap();
        assert_eq!(bar(&terminal), "┃┃││││");
        app.selection
            .mouse(mouse(MouseEventKind::Down(MouseButton::Left), 0, 2));
        let Some(TranscriptAction::Copy(text)) =
            app.selection
                .mouse(mouse(MouseEventKind::Up(MouseButton::Left), 29, 3))
        else {
            panic!("drag should copy the first row");
        };
        assert!(
            text.contains("row 0") && !text.contains(['│', '┃']),
            "{text}"
        );
        terminal.backend_mut().resize(30, 24);
        terminal.draw(|frame| draw(frame, &mut app)).unwrap();
        assert_eq!(bar(&terminal), "      ");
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
        assert!(
            content.contains("line 98 ")
                && content.contains("line 99 ")
                && content.contains("third")
        );
        assert!(!content.contains("line 97 "));
    }

    #[test]
    fn pending_attachment_names_fit_above_a_multiline_draft() {
        let mut app = App::new("local".into(), "bash".into());
        app.pending_attachments = vec![
            ("a.txt".into(), "private body".into()),
            ("資料/long-name.md".into(), "private body".into()),
        ];
        app.paste("first\nsecond");
        let mut terminal = Terminal::new(TestBackend::new(60, 12)).unwrap();
        terminal.draw(|frame| draw(frame, &mut app)).unwrap();
        let full = screen(&terminal);
        assert!(full.contains("2 attached: a.txt · 資") && full.contains("long-name.md"));
        assert!(
            full.contains("first") && full.contains("second") && !full.contains("private body")
        );
        terminal.backend_mut().resize(20, 7);
        terminal.draw(|frame| draw(frame, &mut app)).unwrap();
        let small = screen(&terminal);
        assert!(
            small.contains("2 attached: a.txt") && small.contains("…") && small.contains("second"),
            "{small}"
        );
    }

    #[test]
    fn transcript_find_navigates_wrapped_and_styled_matches_without_editing_the_draft() {
        let mut app = App::new("local".into(), "bash".into());
        app.push(
            EntryKind::Assistant,
            format!(
                "{}Need**le**界 {}",
                "before ".repeat(60),
                "after ".repeat(60)
            ),
        );
        app.push(EntryKind::Error, "failed: needle界".into());
        app.paste("/mo");
        let mut terminal = Terminal::new(TestBackend::new(40, 12)).unwrap();
        app.key(KeyEvent::new(KeyCode::Char('f'), KeyModifiers::CONTROL));
        app.paste("NEEDLE界");
        terminal.draw(|frame| draw(frame, &mut app)).unwrap();
        let last = screen(&terminal);
        assert!(
            last.contains("2/2") && last.contains("failed: needle界"),
            "{last}"
        );
        assert!(app.completions().is_empty());
        app.key(KeyEvent::new(KeyCode::Enter, KeyModifiers::NONE));
        terminal.draw(|frame| draw(frame, &mut app)).unwrap();
        let first = screen(&terminal);
        assert!(
            first.contains("1/2") && first.contains("Needle界"),
            "{first}"
        );
        let highlight = terminal
            .backend()
            .buffer()
            .content()
            .iter()
            .filter(|cell| cell.bg == Color::Yellow)
            .map(|cell| cell.symbol())
            .collect::<String>();
        assert_eq!(highlight, "Needle界");
        app.key(KeyEvent::new(KeyCode::Up, KeyModifiers::NONE));
        terminal.draw(|frame| draw(frame, &mut app)).unwrap();
        assert!(screen(&terminal).contains("2/2"));
        app.key(KeyEvent::new(KeyCode::Esc, KeyModifiers::NONE));
        assert_eq!(app.input_text(), "/mo");
        assert!(!app.completions().is_empty());
    }

    #[test]
    fn find_updates_during_streaming_and_temporarily_reveals_folded_tool_results() {
        let mut app = App::new("local".into(), "bash".into());
        app.begin_turn("inspect".into());
        app.push(EntryKind::Tool, "bash: cargo test".into());
        app.push(
            EntryKind::ToolResult,
            "first line\nhidden example\nlast line".into(),
        );
        let mut terminal = Terminal::new(TestBackend::new(70, 17)).unwrap();
        app.key(KeyEvent::new(KeyCode::Char('f'), KeyModifiers::CONTROL));
        app.paste("missing");
        terminal.draw(|frame| draw(frame, &mut app)).unwrap();
        assert!(screen(&terminal).contains("No matches"));
        app.apply(AgentEvent::AssistantDelta("missing twice: missing".into()));
        terminal.draw(|frame| draw(frame, &mut app)).unwrap();
        assert!(screen(&terminal).contains("2/2"));
        app.key(KeyEvent::new(KeyCode::Char('u'), KeyModifiers::CONTROL));
        for ch in "cargo".chars() {
            app.key(KeyEvent::new(KeyCode::Char(ch), KeyModifiers::NONE));
        }
        terminal.draw(|frame| draw(frame, &mut app)).unwrap();
        assert!(screen(&terminal).contains("1/1"));
        app.key(KeyEvent::new(KeyCode::Char('u'), KeyModifiers::CONTROL));
        app.paste("hidden");
        terminal.draw(|frame| draw(frame, &mut app)).unwrap();
        assert!(screen(&terminal).contains("hidden example"));
        app.key(KeyEvent::new(KeyCode::Esc, KeyModifiers::NONE));
        terminal.draw(|frame| draw(frame, &mut app)).unwrap();
        assert!(!screen(&terminal).contains("hidden example"));
        assert!(app.input_text().is_empty());
    }

    #[test]
    fn completion_window_scrolls_to_selected_commands_and_files() {
        let mut app = App::new("local".into(), "bash".into());
        let mut terminal = Terminal::new(TestBackend::new(55, 11)).unwrap();
        app.paste("/");
        app.key(KeyEvent::new(KeyCode::Up, KeyModifiers::NONE));
        terminal.draw(|frame| draw(frame, &mut app)).unwrap();
        assert!(screen(&terminal).contains("› /quit"));
        app.key(KeyEvent::new(KeyCode::Tab, KeyModifiers::NONE));
        assert_eq!(app.take_input(), "/quit");

        app.workspace_files = (0..10).map(|i| format!("file{i}.rs")).collect();
        app.paste("@file");
        for _ in 0..7 {
            app.key(KeyEvent::new(KeyCode::Down, KeyModifiers::NONE));
        }
        terminal.draw(|frame| draw(frame, &mut app)).unwrap();
        let popup = screen(&terminal);
        assert!(popup.contains("› @file7.rs") && popup.contains("8/10"));
        assert!(!popup.contains("file0.rs"));
        app.key(KeyEvent::new(KeyCode::Tab, KeyModifiers::NONE));
        assert_eq!(app.input_text(), "@file7.rs ");
    }

    #[test]
    fn pages_follow_the_transcript_height_after_resizing_and_drafting() {
        let mut app = App::new("local".into(), "bash".into());
        app.begin_turn("task".into());
        for i in 0..50 {
            app.push(EntryKind::Status, format!("row {i}"));
        }
        let mut terminal = Terminal::new(TestBackend::new(80, 24)).unwrap();
        terminal.draw(|frame| draw(frame, &mut app)).unwrap();
        app.key(KeyEvent::new(KeyCode::PageUp, KeyModifiers::NONE));
        terminal.draw(|frame| draw(frame, &mut app)).unwrap();
        assert_eq!(app.scroll, 18);
        app.paste("two\nlines");
        terminal.backend_mut().resize(60, 13);
        terminal.draw(|frame| draw(frame, &mut app)).unwrap();
        let before = app.scroll;
        app.key(KeyEvent::new(KeyCode::PageDown, KeyModifiers::NONE));
        assert_eq!(app.scroll, before - 6);
        assert_eq!(app.input_text(), "two\nlines");
    }

    #[test]
    fn scrollback_stays_on_the_same_row_while_a_reply_grows() {
        let mut app = App::new("local".into(), "bash".into());
        app.begin_turn("stream".into());
        for index in 0..50 {
            app.push(EntryKind::Status, format!("line {index}"));
        }
        let mut terminal = Terminal::new(TestBackend::new(80, 24)).unwrap();
        terminal.draw(|frame| draw(frame, &mut app)).unwrap();
        app.scroll_up(10);
        terminal.draw(|frame| draw(frame, &mut app)).unwrap();
        let before = screen(&terminal);
        assert!(before.contains("line 22 "));
        for index in 50..55 {
            app.apply(AgentEvent::Status(format!("line {index}")));
        }
        terminal.draw(|frame| draw(frame, &mut app)).unwrap();
        let after = screen(&terminal);
        assert!(after.contains("line 22 ") && after.contains("↓ 5 new lines"));
        assert_eq!(app.scroll, 15);

        app.key(KeyEvent::new(KeyCode::End, KeyModifiers::NONE));
        app.apply(AgentEvent::AssistantDelta(
            (0..30).map(|i| format!("row {i}\n")).collect(),
        ));
        terminal.draw(|frame| draw(frame, &mut app)).unwrap();
        assert!(!screen(&terminal).contains("new lines"));
        app.scroll_up(5);
        terminal.draw(|frame| draw(frame, &mut app)).unwrap();
        assert!(screen(&terminal).contains("row 7 "));
        app.apply(AgentEvent::AssistantDelta("x".repeat(100)));
        terminal.draw(|frame| draw(frame, &mut app)).unwrap();
        let content = screen(&terminal);
        assert!(content.contains("row 7 ") && content.contains("↓ 2 new lines"));
        app.scroll_down(6);
        terminal.draw(|frame| draw(frame, &mut app)).unwrap();
        assert!(screen(&terminal).contains("↓ 1 new line "));
        app.scroll_down(3);
        app.apply(AgentEvent::AssistantDelta("\nlatest".into()));
        terminal.draw(|frame| draw(frame, &mut app)).unwrap();
        assert!(screen(&terminal).contains("latest"));
        assert_eq!(app.scroll, 0);
    }

    #[test]
    fn scrollback_survives_transcript_eviction_and_reflow() {
        let mut app = App::new("local".into(), "bash".into());
        for n in 0..512 {
            app.push(EntryKind::Status, format!("old {n}"));
        }
        let mut terminal = Terminal::new(TestBackend::new(50, 12)).unwrap();
        app.scroll_up(6);
        terminal.draw(|frame| draw(frame, &mut app)).unwrap();
        app.push(EntryKind::Status, "a new line".into());
        terminal.draw(|frame| draw(frame, &mut app)).unwrap();
        let content = screen(&terminal);
        assert!(content.contains("old 500 ") && content.contains("↓ 1 new line "));
        terminal.backend_mut().resize(30, 14);
        terminal.draw(|frame| draw(frame, &mut app)).unwrap();
        assert!(screen(&terminal).contains("old 500 "));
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

    #[test]
    fn renders_chat_mode_context_meter_tables_and_collapsed_thinking() {
        let mut app = App::new("writer-model".into(), "bash".into())
            .with_mode(AgentMode::Chat)
            .with_context_window(100_000);
        app.current_tokens = 12_500;
        app.push(EntryKind::Thinking, "internal chain of thought".into());
        app.push(
            EntryKind::Assistant,
            "| ColA | ColB |\n| --- | --- |\n| one | two |\n".into(),
        );
        let mut terminal = Terminal::new(TestBackend::new(90, 20)).unwrap();
        terminal.draw(|frame| draw(frame, &mut app)).unwrap();
        let content = screen(&terminal);
        assert!(content.contains("[chat]"));
        assert!(!content.contains("sandbox"));
        assert!(content.contains("12.5k/100k (12%)"));
        assert!(content.contains("Thought (~"));
        assert!(!content.contains("internal chain of thought"));
        assert!(content.contains("ColA │ ColB"));
        assert!(content.contains("one │ two"));
    }

    #[test]
    fn prompts_fit_their_contents_on_the_right_and_replies_start_at_the_left() {
        let mut wide = App::new("writer-model".into(), "bash".into()).with_mode(AgentMode::Chat);
        wide.push(EntryKind::User, "hello\n  world".into());
        wide.push(EntryKind::Assistant, "reply".into());
        let mut wide_term = Terminal::new(TestBackend::new(140, 12)).unwrap();
        wide_term.draw(|frame| draw(frame, &mut wide)).unwrap();
        let buf = wide_term.backend().buffer();
        let row = |y| (0..139).map(|x| buf[(x, y)].symbol()).collect::<String>();
        assert_eq!(row(2).trim_start(), "╭─────────╮");
        assert_eq!(row(3).trim_start(), "│ hello   │");
        assert_eq!(row(4).trim_start(), "│   world │");
        assert_eq!(row(5).trim_start(), "╰─────────╯");
        assert_eq!(buf[(128, 3)].fg, Color::Cyan);
        assert!(row(6).trim().is_empty());
        assert!(row(7).starts_with("reply"));
    }

    #[test]
    fn prompt_wraps_to_the_available_width_and_copies_without_layout_characters() {
        let mut app = App::new("local".into(), "bash".into());
        let prompt = format!("{}\n  let 界 = 1;\n\n│ literal │", "x".repeat(80));
        app.push(EntryKind::User, prompt.clone());
        let mut terminal = Terminal::new(TestBackend::new(81, 24)).unwrap();
        terminal.draw(|frame| draw(frame, &mut app)).unwrap();
        let buf = terminal.backend().buffer();
        assert_eq!(buf[(16, 2)].symbol(), "╭");
        assert_eq!(buf[(79, 2)].symbol(), "╮");
        assert_eq!(buf[(18, 4)].symbol(), "x");
        assert_eq!(buf[(79, 5)].symbol(), "│");
        app.selection
            .mouse(mouse(MouseEventKind::Down(MouseButton::Left), 0, 2));
        let copied = app
            .selection
            .mouse(mouse(MouseEventKind::Up(MouseButton::Left), 79, 8));
        assert_eq!(copied, Some(TranscriptAction::Copy(prompt.clone())));

        terminal.backend_mut().resize(20, 24);
        terminal.draw(|frame| draw(frame, &mut app)).unwrap();
        let buf = terminal.backend().buffer();
        assert_eq!(buf[(0, 2)].symbol(), "╭");
        assert_eq!(buf[(18, 2)].symbol(), "╮");
        app.selection
            .mouse(mouse(MouseEventKind::Down(MouseButton::Left), 18, 12));
        let reverse = app
            .selection
            .mouse(mouse(MouseEventKind::Up(MouseButton::Left), 0, 2));
        assert_eq!(reverse, Some(TranscriptAction::Copy(prompt)));
    }

    #[test]
    fn search_finds_prompt_text_across_a_wrap_without_matching_the_frame() {
        let mut app = App::new("local".into(), "bash".into());
        app.push(EntryKind::Status, "previous turn".into());
        app.push(
            EntryKind::User,
            format!("{}alpha beta gamma\n{}", "a\n".repeat(20), "b\n".repeat(20)),
        );
        let mut terminal = Terminal::new(TestBackend::new(20, 12)).unwrap();
        app.key(KeyEvent::new(KeyCode::Char('f'), KeyModifiers::CONTROL));
        app.paste("beta gamma");
        terminal.draw(|frame| draw(frame, &mut app)).unwrap();
        let highlight = terminal
            .backend()
            .buffer()
            .content()
            .iter()
            .filter(|cell| cell.bg == Color::Yellow)
            .map(|cell| cell.symbol())
            .collect::<String>();
        assert_eq!(highlight, "beta gamma");
        assert!(screen(&terminal).contains("1/1"));
        app.key(KeyEvent::new(KeyCode::Char('u'), KeyModifiers::CONTROL));
        app.paste("╭");
        terminal.draw(|frame| draw(frame, &mut app)).unwrap();
        assert!(screen(&terminal).contains("No matches"));
    }

    #[test]
    fn narrowing_a_short_transcript_keeps_the_selected_prompt_match_in_view() {
        let mut app = App::new("local".into(), "bash".into());
        app.push(
            EntryKind::User,
            format!("find this {}", "more text ".repeat(40)),
        );
        let mut terminal = Terminal::new(TestBackend::new(120, 22)).unwrap();
        app.key(KeyEvent::new(KeyCode::Char('f'), KeyModifiers::CONTROL));
        app.paste("find");
        terminal.draw(|frame| draw(frame, &mut app)).unwrap();
        assert!(screen(&terminal).contains("find this"));
        terminal.backend_mut().resize(20, 12);
        terminal.draw(|frame| draw(frame, &mut app)).unwrap();
        assert!(screen(&terminal).contains("find this"));
    }

    #[test]
    fn renders_agent_hierarchy_tool_folding_and_active_spinner() {
        use crate::llm::ToolCall;
        use crate::tools::ToolResult;

        let mut app = App::new("local".into(), "bash".into());
        app.begin_turn("fix add".into());
        app.apply(AgentEvent::ReasoningDelta("checking lib".into()));
        app.apply(AgentEvent::ToolStarted(ToolCall::new(
            "t1".into(),
            "str_replace_editor".into(),
            r#"{"command":"view","path":"src/lib.rs"}"#.into(),
        )));

        let mut terminal = Terminal::new(TestBackend::new(90, 24)).unwrap();
        terminal.draw(|frame| draw(frame, &mut app)).unwrap();
        let active_screen = screen(&terminal);
        assert!(
            active_screen.contains("Running str_replace_editor: view src/lib.rs"),
            "{active_screen}"
        );

        app.apply(AgentEvent::ToolFinished(ToolResult {
            call_id: "t1".into(),
            content: "1: fn add() {}\n2: // line two\n".into(),
            is_error: false,
            diff: Some("--- a/src/lib.rs\n+++ b/src/lib.rs\n@@ -1,1 +1,1 @@\n-a\n+b\n".into()),
        }));
        app.apply(AgentEvent::AssistantDelta(
            "Fixed it.\n\n```rust\nfn add() {}\n```\n".into(),
        ));
        app.apply(AgentEvent::Completed);

        terminal.draw(|frame| draw(frame, &mut app)).unwrap();
        let settled = screen(&terminal);
        assert!(settled.contains("│ fix add │"), "{settled}");
        assert!(settled.contains("✓ Read src/lib.rs"), "{settled}");
        assert!(
            settled.contains("2 lines read") && settled.contains("Changes +1 -1"),
            "{settled}"
        );
        assert!(
            settled.contains("Fixed it.") && !settled.contains("◆ Cypher"),
            "{settled}"
        );
        assert!(settled.contains("└──────"), "{settled}");
        assert!(settled.contains("✓ Turn complete"), "{settled}");

        // Expanding tools reveals the full numbered file lines.
        app.toggle_tools_collapsed();
        terminal.draw(|frame| draw(frame, &mut app)).unwrap();
        let expanded = screen(&terminal);
        assert!(expanded.contains("1: fn add() {}"), "{expanded}");
        assert!(expanded.contains("2: // line two"), "{expanded}");
        assert!(expanded.contains("+b") && expanded.contains("-a"));
    }

    #[test]
    fn mouse_and_keyboard_fold_individual_resumed_calls_without_touching_the_draft() {
        use crate::llm::{Message, ToolCall};
        let mut app = App::new("local".into(), "bash".into());
        app.load_history(&[
            Message::Assistant {
                content: None,
                reasoning_content: None,
                tool_calls: vec![
                    ToolCall::new("a".into(), "bash".into(), r#"{"command":"first"}"#.into()),
                    ToolCall::new("b".into(), "bash".into(), r#"{"command":"second"}"#.into()),
                ],
            },
            Message::Tool {
                tool_call_id: "a".into(),
                content: "first result\nfirst detail".into(),
            },
            Message::Tool {
                tool_call_id: "b".into(),
                content: "second result\nsecond detail".into(),
            },
        ]);
        app.paste("keep draft");
        let mut terminal = Terminal::new(TestBackend::new(60, 16)).unwrap();
        terminal.draw(|frame| draw(frame, &mut app)).unwrap();
        let initial = screen(&terminal);
        assert!(initial.contains("▸ ✓ Run first") && !initial.contains("first detail"));
        app.selection
            .mouse(mouse(MouseEventKind::Down(MouseButton::Left), 2, 2));
        let Some(TranscriptAction::ToggleTool(id)) =
            app.selection
                .mouse(mouse(MouseEventKind::Up(MouseButton::Left), 2, 2))
        else {
            panic!("clicking the first tool should toggle its output");
        };
        app.toggle_tool(id);
        terminal.draw(|frame| draw(frame, &mut app)).unwrap();
        let opened = screen(&terminal);
        assert!(opened.contains("first detail") && !opened.contains("second detail"));
        let press = |app: &mut App, code| app.key(KeyEvent::new(code, KeyModifiers::NONE));
        press(&mut app, KeyCode::F(3));
        press(&mut app, KeyCode::Enter);
        press(&mut app, KeyCode::Up);
        press(&mut app, KeyCode::Char(' '));
        terminal.draw(|frame| draw(frame, &mut app)).unwrap();
        let swapped = screen(&terminal);
        assert!(swapped.contains("› ▸ ✓ Run first"));
        assert!(!swapped.contains("first detail") && swapped.contains("second detail"));
        press(&mut app, KeyCode::Esc);
        assert_eq!(app.input_text(), "keep draft");
        for expanded in [true, false] {
            app.key(KeyEvent::new(KeyCode::Char('o'), KeyModifiers::CONTROL));
            terminal.draw(|frame| draw(frame, &mut app)).unwrap();
            let output = screen(&terminal);
            assert_eq!(output.contains("first detail"), expanded);
            assert_eq!(output.contains("second detail"), expanded);
        }
    }

    #[test]
    fn switching_streams_remeasures_the_preview_and_honors_the_current_fold() {
        use crate::llm::ToolCall;
        use crate::tools::OutputStream;
        let mut app = App::new("local".into(), "bash".into());
        app.begin_turn("check".into());
        app.apply(AgentEvent::ToolStarted(ToolCall::new(
            "a".into(),
            "bash".into(),
            "{}".into(),
        )));
        app.apply(AgentEvent::ToolOutput {
            call_id: "a".into(),
            stream: OutputStream::Stdout,
            chunk: "one\ntwo\nthree\nfour\nfive\nsix\n".into(),
        });
        let mut terminal = Terminal::new(TestBackend::new(60, 12)).unwrap();
        terminal.draw(|frame| draw(frame, &mut app)).unwrap();
        assert!(screen(&terminal).contains("six"));
        app.apply(AgentEvent::ToolOutput {
            call_id: "a".into(),
            stream: OutputStream::Stderr,
            chunk: "warning\n".into(),
        });
        terminal.draw(|frame| draw(frame, &mut app)).unwrap();
        let folded = screen(&terminal);
        assert!(
            folded.contains("6 stdout lines") && folded.contains("warning"),
            "{folded}"
        );
        app.key(KeyEvent::new(KeyCode::F(3), KeyModifiers::NONE));
        app.key(KeyEvent::new(KeyCode::Enter, KeyModifiers::NONE));
        app.apply(AgentEvent::ToolOutput {
            call_id: "a".into(),
            stream: OutputStream::Stderr,
            chunk: "more output\n".into(),
        });
        terminal.draw(|frame| draw(frame, &mut app)).unwrap();
        let opened = screen(&terminal);
        assert!(opened.contains("one") && opened.contains("two"), "{opened}");
    }

    #[test]
    fn inspection_reveals_offscreen_calls_and_groups_streams_by_invocation() {
        use crate::llm::ToolCall;
        use crate::tools::{OutputStream, ToolResult};
        let mut app = App::new("local".into(), "bash".into());
        app.begin_turn("run".into());
        for cmd in ["first", "second"] {
            app.apply(AgentEvent::ToolStarted(ToolCall::new(
                "same".into(),
                "bash".into(),
                format!(r#"{{"command":"{cmd}"}}"#),
            )));
            for stream in [OutputStream::Stdout, OutputStream::Stderr] {
                app.apply(AgentEvent::ToolOutput {
                    call_id: "same".into(),
                    chunk: format!("{cmd} detail {stream:?}\na\nb\nc\n"),
                    stream,
                });
            }
            app.apply(AgentEvent::ToolFinished(ToolResult {
                call_id: "same".into(),
                content: "exit code: 0".into(),
                is_error: false,
                diff: None,
            }));
        }
        let mut terminal = Terminal::new(TestBackend::new(60, 13)).unwrap();
        terminal.draw(|frame| draw(frame, &mut app)).unwrap();
        for code in [KeyCode::F(3), KeyCode::Up, KeyCode::Enter] {
            app.key(KeyEvent::new(code, KeyModifiers::NONE));
        }
        terminal.draw(|frame| draw(frame, &mut app)).unwrap();
        let first = screen(&terminal);
        assert!(
            first.contains("› ▾ ✓ Run first") && first.contains("first detail Stdout"),
            "{first}"
        );
        terminal.backend_mut().resize(60, 28);
        terminal.draw(|frame| draw(frame, &mut app)).unwrap();
        let both = screen(&terminal);
        assert!(both.contains("first detail Stderr") && !both.contains("second detail"));
        app.key(KeyEvent::new(KeyCode::Down, KeyModifiers::NONE));
        terminal.draw(|frame| draw(frame, &mut app)).unwrap();
        assert!(screen(&terminal).contains("› ▸ ✓ Run second"));
    }

    #[test]
    fn approval_pages_through_the_full_diff_with_fixed_decisions() {
        let mut app = App::new("local".into(), "bash".into());
        app.begin_turn("edit".into());
        for n in 0..40 {
            app.push(EntryKind::Status, format!("line {n}"));
        }
        app.scroll_up(5);
        let mut diff = String::from("--- a/foo\n+++ b/foo\n@@ -1,1 +1,24 @@\n");
        for i in 1..=24 {
            diff.push_str(&format!("+new line {i}\n"));
        }
        let prompt = ApprovalPrompt {
            call: crate::llm::ToolCall::new("1".into(), "str_replace_editor".into(), "{}".into()),
            kind: ApprovalKind::OutsideWorkspace,
            summary: "Edit foo".into(),
            detail: Some(diff),
            session_pattern: "editor:foo".into(),
        };
        app.request_approval(prompt.clone());
        let mut terminal = Terminal::new(TestBackend::new(80, 24)).unwrap();
        terminal.draw(|frame| draw(frame, &mut app)).unwrap();
        let first = screen(&terminal);
        assert!(first.contains("1-17/31") && first.contains("+new line 1 "));
        assert!(!first.contains("+new line 24"));
        let keys = "[y] Allow once   [a] Allow for session   [n] Deny";
        let key_row = first.find(keys).unwrap();
        app.scroll_down(3);
        terminal.draw(|frame| draw(frame, &mut app)).unwrap();
        assert!(screen(&terminal).contains("4-20/31"));
        app.key(KeyEvent::new(KeyCode::PageDown, KeyModifiers::NONE));
        terminal.draw(|frame| draw(frame, &mut app)).unwrap();
        let last = screen(&terminal);
        assert!(last.contains("15-31/31") && last.contains("+new line 24"));
        assert_eq!(last.find(keys), Some(key_row));
        assert_eq!(app.scroll, 5);
        app.key(KeyEvent::new(KeyCode::Esc, KeyModifiers::NONE));
        app.request_approval(prompt);
        terminal.draw(|frame| draw(frame, &mut app)).unwrap();
        assert!(screen(&terminal).contains("1-17/31"));
    }

    #[test]
    fn narrow_approvals_wrap_commands_and_keep_all_choices_visible_after_resize() {
        let mut app = App::new("local".into(), "bash".into());
        app.request_approval(ApprovalPrompt {
            call: crate::llm::ToolCall::new("2".into(), "bash".into(), "{}".into()),
            kind: ApprovalKind::PreCall,
            summary: "review command".into(),
            detail: Some(format!(
                "{}{}done",
                "echo line\n".repeat(15),
                "界".repeat(18)
            )),
            session_pattern: "bash:echo".into(),
        });
        let mut terminal = Terminal::new(TestBackend::new(20, 7)).unwrap();
        terminal.draw(|frame| draw(frame, &mut app)).unwrap();
        app.key(KeyEvent::new(KeyCode::End, KeyModifiers::NONE));
        terminal.draw(|frame| draw(frame, &mut app)).unwrap();
        let small = screen(&terminal);
        for text in ["done", "[y] Allow once", "[a] Allow session", "[n] Deny"] {
            assert!(small.contains(text), "{small}");
        }
        app.key(KeyEvent::new(KeyCode::Up, KeyModifiers::NONE));
        terminal.draw(|frame| draw(frame, &mut app)).unwrap();
        assert!(!screen(&terminal).contains("done"));
        terminal.backend_mut().resize(90, 40);
        terminal.draw(|frame| draw(frame, &mut app)).unwrap();
        let large = screen(&terminal);
        assert!(large.contains("review command") && large.contains("done"));
    }

    #[test]
    fn approval_modal_strips_ansi_and_control_sequences() {
        let mut app = App::new("local".into(), "bash".into());
        app.request_approval(ApprovalPrompt {
            call: crate::llm::ToolCall::new("1".into(), "bash".into(), "{}".into()),
            kind: ApprovalKind::PreCall,
            summary: "bash: echo \x1b[31mhacked\x1b[0m\r\nnext".into(),
            detail: Some("echo \x1b]52;c;AAAA\x07ok\r\nline2".into()),
            session_pattern: "bash:echo\x1b[2J".into(),
        });
        let stored = app.approval.as_ref().unwrap();
        assert!(!stored.summary.contains('\x1b') && !stored.summary.contains('\r'));
        assert!(!stored.summary.contains('\n'));
        assert!(!stored.session_pattern.contains('\x1b'));
        assert!(stored
            .detail
            .as_deref()
            .is_some_and(|d| !d.contains('\x1b') && !d.contains('\x07') && !d.contains('\r')));

        // Also verify direct field assignment is sanitized during draw.
        app.approval = Some(ApprovalPrompt {
            call: crate::llm::ToolCall::new("2".into(), "bash".into(), "{}".into()),
            kind: ApprovalKind::SandboxEscalation,
            summary: "cmd \x1b[31mred".into(),
            detail: Some("det \x1b]52;c;x\x07end".into()),
            session_pattern: "pat\x1b[0m".into(),
        });
        let mut terminal = Terminal::new(TestBackend::new(90, 24)).unwrap();
        terminal.draw(|frame| draw(frame, &mut app)).unwrap();
        let rendered = screen(&terminal);
        assert!(!rendered.contains('\x1b') && !rendered.contains('\x07'));
        assert!(rendered.contains("cmd  [31mred"), "{rendered}");
    }

    #[test]
    fn header_renders_session_name_when_bound() {
        let mut app = App::new("local".into(), "bash".into());
        let mut terminal = Terminal::new(TestBackend::new(90, 24)).unwrap();
        terminal.draw(|frame| draw(frame, &mut app)).unwrap();
        assert!(!screen(&terminal).contains("session "));

        app.session_name = Some("auth-refactor".into());
        terminal.draw(|frame| draw(frame, &mut app)).unwrap();
        let rendered = screen(&terminal);
        assert!(rendered.contains("session auth-refactor"), "{rendered}");
    }

    #[test]
    fn warning_entry_and_not_saved_header_badge_render_prominently() {
        let mut app = App::new("local".into(), "bash".into());
        app.persistence_failed = true;
        app.push(
            EntryKind::Warning,
            "Session persistence failed (continuing in memory): permission denied".into(),
        );
        let mut terminal = Terminal::new(TestBackend::new(90, 24)).unwrap();
        terminal.draw(|frame| draw(frame, &mut app)).unwrap();
        let rendered = screen(&terminal);
        assert!(rendered.contains("[not saved]"), "{rendered}");
        assert!(
            rendered.contains("! Session persistence failed"),
            "{rendered}"
        );
    }

    #[test]
    fn prompt_input_soft_wraps_scrolls_and_navigates_before_history() {
        let mut app = App::new("local".into(), "bash".into());
        app.paste("previous");
        assert_eq!(
            app.key(KeyEvent::new(KeyCode::Enter, KeyModifiers::NONE)),
            super::super::app::Action::Submit
        );
        let _ = app.take_input();

        // Width 20 -> input_width 18, height 15 -> max_input_rows 5.
        let mut terminal = Terminal::new(TestBackend::new(20, 15)).unwrap();
        let long_prompt = "alpha beta gamma delta epsilon zeta eta theta iota kappa lambda mu";
        app.paste(long_prompt);
        terminal.draw(|frame| draw(frame, &mut app)).unwrap();
        let rendered = screen(&terminal);
        assert!(rendered.contains("alpha beta"), "{rendered}");
        assert!(
            rendered.contains("lambda") && rendered.contains("mu"),
            "{rendered}"
        );

        // Overlong prompt exceeds max_input_rows (5) and scrolls vertically keeping tail visible.
        app.paste(" one two three four five six seven eight nine ten eleven twelve");
        terminal.draw(|frame| draw(frame, &mut app)).unwrap();
        let scrolled = screen(&terminal);
        assert!(scrolled.contains("twelve"), "{scrolled}");
        assert!(!scrolled.contains("alpha beta"), "{scrolled}");

        // Up moves within wrapped visual rows before pulling input history.
        app.set_input_text("first second third fourth");
        terminal.draw(|frame| draw(frame, &mut app)).unwrap();
        app.key(KeyEvent::new(KeyCode::Up, KeyModifiers::NONE));
        assert_eq!(app.input_text(), "first second third fourth");
        app.key(KeyEvent::new(KeyCode::Up, KeyModifiers::NONE));
        assert_eq!(app.input_text(), "previous");
    }

    #[test]
    fn empty_state_shows_workspace_and_recent_sessions_until_first_entry() {
        use std::path::PathBuf;

        use crate::agent::session::SessionSummary;

        let mut app = App::new("local".into(), "bash".into());
        app.workspace_root = Some(PathBuf::from("/tmp/example-project"));
        app.recent_sessions = vec![
            SessionSummary {
                id: "latest".into(),
                path: PathBuf::from("/tmp/latest.jsonl"),
                created_at: 2,
                workspace: Some("/tmp/example-project".into()),
                model: Some("local".into()),
                mode: Some(AgentMode::Agent),
                message_count: 4,
                preview: "Fix parser bug".into(),
                is_latest: true,
            },
            SessionSummary {
                id: "auth-refactor".into(),
                path: PathBuf::from("/tmp/auth-refactor.jsonl"),
                created_at: 1,
                workspace: Some("/tmp/example-project".into()),
                model: Some("local".into()),
                mode: Some(AgentMode::Agent),
                message_count: 2,
                preview: String::new(),
                is_latest: false,
            },
        ];

        let mut terminal = Terminal::new(TestBackend::new(80, 20)).unwrap();
        terminal.draw(|frame| draw(frame, &mut app)).unwrap();
        let rendered = screen(&terminal);
        assert!(rendered.contains("Workspace"), "{rendered}");
        assert!(rendered.contains("/tmp/example-project"), "{rendered}");
        assert!(rendered.contains("Recent sessions"), "{rendered}");
        assert!(rendered.contains("/resume <name>"), "{rendered}");
        assert!(rendered.contains("latest (unsaved)"), "{rendered}");
        assert!(rendered.contains("Fix parser bug"), "{rendered}");
        assert!(rendered.contains("auth-refactor"), "{rendered}");
        assert!(rendered.contains("(empty)"), "{rendered}");
        assert!(rendered.contains("/resume latest"), "{rendered}");

        // Chat mode omits the workspace line.
        app.mode = AgentMode::Chat;
        terminal.draw(|frame| draw(frame, &mut app)).unwrap();
        let chat = screen(&terminal);
        assert!(!chat.contains("Workspace"), "{chat}");
        assert!(chat.contains("Recent sessions"), "{chat}");

        // Narrow terminal renders without panicking.
        app.mode = AgentMode::Agent;
        let mut narrow = Terminal::new(TestBackend::new(20, 7)).unwrap();
        narrow.draw(|frame| draw(frame, &mut app)).unwrap();
        assert!(screen(&narrow).contains("CYPHER"));

        // First transcript entry replaces the empty state immediately.
        app.push(EntryKind::User, "hello".into());
        terminal.draw(|frame| draw(frame, &mut app)).unwrap();
        let active = screen(&terminal);
        assert!(!active.contains("Recent sessions"), "{active}");
        assert!(active.contains("hello"), "{active}");
    }

    #[test]
    fn renders_distinct_palettes_and_avoids_dark_gray_or_gray_muted_text() {
        use crate::config::ThemeName;

        let build = |theme| {
            let mut app = App::new("local".into(), "bash".into()).with_theme(theme);
            app.push(EntryKind::Status, "ready status".into());
            app.push(EntryKind::Thinking, "reasoning line".into());
            app.push(
                EntryKind::Assistant,
                "```rust\nlet x = 1; // hi\n```".into(),
            );
            let mut terminal = Terminal::new(TestBackend::new(80, 16)).unwrap();
            terminal.draw(|frame| draw(frame, &mut app)).unwrap();
            terminal.backend().buffer().clone()
        };

        let default_buf = build(ThemeName::Default);
        let dark_buf = build(ThemeName::Dark);
        let light_buf = build(ThemeName::Light);
        let hc_buf = build(ThemeName::HighContrast);

        // Default theme keeps Cyan accent and uses DIM on Reset rather than DarkGray/Gray.
        assert_eq!(default_buf[(1, 0)].fg, Color::Cyan);
        let footer_row = 15;
        let ready_cell = (0..80)
            .map(|x| &default_buf[(x, footer_row)])
            .find(|c| c.symbol() == "R")
            .unwrap();
        assert_eq!(ready_cell.fg, Color::Reset);
        assert!(ready_cell.modifier.contains(Modifier::DIM));

        // Status body uses Reset rather than ANSI Gray.
        let status_cell = (0..80)
            .map(|x| &default_buf[(x, 2)])
            .find(|c| c.symbol() == "r")
            .unwrap();
        assert_eq!(status_cell.fg, Color::Reset);

        // Dark and Light themes produce distinct 256-color accents.
        assert_eq!(dark_buf[(1, 0)].fg, Color::Indexed(81));
        assert_eq!(light_buf[(1, 0)].fg, Color::Indexed(24));

        // HighContrast emits no ANSI colors anywhere in the rendered frame.
        assert!(hc_buf
            .content()
            .iter()
            .all(|cell| cell.fg == Color::Reset && cell.bg == Color::Reset));
    }

    #[test]
    fn focused_tool_row_keeps_high_contrast_and_drag_selection_toggles_reversed() {
        use crate::agent::events::AgentEvent;
        use crate::config::ThemeName;
        use crate::llm::ToolCall;
        use crate::tools::ToolResult;

        for theme in ThemeName::ALL {
            let mut app = App::new("local".into(), "bash".into()).with_theme(*theme);
            app.begin_turn("check".into());
            app.apply(AgentEvent::ToolStarted(ToolCall::new(
                "t1".into(),
                "bash".into(),
                r#"{"command":"echo ok"}"#.into(),
            )));
            app.apply(AgentEvent::ToolFinished(ToolResult {
                call_id: "t1".into(),
                content: "ok".into(),
                is_error: false,
                diff: None,
            }));
            let tool = app
                .entries
                .iter_mut()
                .find(|entry| entry.kind == EntryKind::Tool)
                .expect("tool entry");
            tool.duration_ms = Some(1200);
            tool.height = None;

            // Enter F3 tool browsing mode to focus the tool row.
            app.key(KeyEvent::new(KeyCode::F(3), KeyModifiers::NONE));
            assert!(app.focused_tool.is_some());

            let mut terminal = Terminal::new(TestBackend::new(80, 14)).unwrap();
            terminal.draw(|frame| draw(frame, &mut app)).unwrap();
            let buf = terminal.backend().buffer();

            let row_y = (0..14)
                .find(|&y| {
                    (0..79)
                        .map(|x| buf[(x, y)].symbol())
                        .collect::<String>()
                        .contains("(1.2s)")
                })
                .expect("focused tool row with duration");
            let row_text: String = (0..79).map(|x| buf[(x, row_y)].symbol()).collect();
            let dur_start = row_text[..row_text.find("(1.2s)").unwrap()].chars().count() as u16;
            let row_end = row_text.trim_end().chars().count() as u16;

            for x in 0..row_end {
                let cell = &buf[(x, row_y)];
                assert_ne!(cell.bg, Color::DarkGray, "theme={theme:?} x={x}");
                if cell.fg != Color::Reset || cell.bg != Color::Reset {
                    assert_ne!(cell.fg, cell.bg, "theme={theme:?} x={x}");
                }
            }
            for x in dur_start..dur_start + 6 {
                let cell = &buf[(x, row_y)];
                assert!(
                    !cell.modifier.contains(Modifier::DIM),
                    "duration must not be DIM on focused row for {theme:?}"
                );
            }

            match theme {
                ThemeName::Default | ThemeName::HighContrast => {
                    for x in 0..row_end {
                        let cell = &buf[(x, row_y)];
                        assert_eq!(cell.fg, Color::Reset, "theme={theme:?} x={x}");
                        assert_eq!(cell.bg, Color::Reset, "theme={theme:?} x={x}");
                        assert!(
                            cell.modifier.contains(Modifier::REVERSED),
                            "theme={theme:?} x={x}"
                        );
                    }

                    // Dragging across the focused row toggles REVERSED off so selection is visible.
                    app.selection
                        .mouse(mouse(MouseEventKind::Down(MouseButton::Left), 0, row_y));
                    app.selection.mouse(mouse(
                        MouseEventKind::Drag(MouseButton::Left),
                        dur_start + 5,
                        row_y,
                    ));
                    terminal.draw(|frame| draw(frame, &mut app)).unwrap();
                    let dragged = terminal.backend().buffer();
                    assert!(
                        !dragged[(dur_start, row_y)]
                            .modifier
                            .contains(Modifier::REVERSED),
                        "drag selection should invert REVERSED on focused row for {theme:?}"
                    );
                }
                ThemeName::Dark => {
                    assert_eq!(buf[(0, row_y)].bg, Color::Indexed(237));
                    assert_eq!(buf[(dur_start, row_y)].fg, Color::Indexed(250));
                }
                ThemeName::Light => {
                    assert_eq!(buf[(0, row_y)].bg, Color::Indexed(254));
                    assert_eq!(buf[(dur_start, row_y)].fg, Color::Indexed(238));
                }
            }
        }
    }

    #[test]
    fn theme_picker_updates_rendered_colors_live_and_reverts_on_escape() {
        let mut app = App::new("local".into(), "bash".into()).with_theme(ThemeName::Default);
        app.open_theme_picker();
        let mut terminal = Terminal::new(TestBackend::new(80, 16)).unwrap();

        terminal.draw(|frame| draw(frame, &mut app)).unwrap();
        assert_eq!(terminal.backend().buffer()[(1, 0)].fg, Color::Cyan);
        let initial = screen(&terminal);
        assert!(initial.contains("Theme · ↑↓ preview"), "{initial}");
        assert!(initial.contains("(active)"), "{initial}");

        app.key(KeyEvent::new(KeyCode::Down, KeyModifiers::NONE));
        terminal.draw(|frame| draw(frame, &mut app)).unwrap();
        assert_eq!(app.theme, ThemeName::Default);
        assert_eq!(terminal.backend().buffer()[(1, 0)].fg, Color::Indexed(81));
        let previewing = screen(&terminal);
        assert!(
            previewing.contains("Previewing theme: dark"),
            "{previewing}"
        );

        app.key(KeyEvent::new(KeyCode::Esc, KeyModifiers::NONE));
        terminal.draw(|frame| draw(frame, &mut app)).unwrap();
        assert_eq!(terminal.backend().buffer()[(1, 0)].fg, Color::Cyan);
        assert!(!screen(&terminal).contains("Theme · ↑↓ preview"));
    }

    #[test]
    fn resume_completion_popup_shows_enter_open_hint() {
        use std::path::PathBuf;

        use crate::agent::session::SessionSummary;

        let mut app = App::new("local".into(), "bash".into());
        app.saved_sessions = vec![
            SessionSummary {
                id: "latest".into(),
                path: PathBuf::from("/tmp/latest.jsonl"),
                created_at: 2,
                workspace: None,
                model: Some("local".into()),
                mode: Some(AgentMode::Agent),
                message_count: 2,
                preview: "In progress".into(),
                is_latest: true,
            },
            SessionSummary {
                id: "target".into(),
                path: PathBuf::from("/tmp/target.jsonl"),
                created_at: 1,
                workspace: None,
                model: Some("local".into()),
                mode: Some(AgentMode::Agent),
                message_count: 2,
                preview: "Saved work".into(),
                is_latest: false,
            },
        ];
        app.paste("/resume ");
        let mut terminal = Terminal::new(TestBackend::new(80, 16)).unwrap();
        terminal.draw(|frame| draw(frame, &mut app)).unwrap();
        let rendered = screen(&terminal);
        assert!(
            rendered.contains("Resume · ↑↓ select · Enter open · Tab complete"),
            "{rendered}"
        );
    }

    #[test]
    fn markdown_renders_blockquotes_loose_lists_and_inline_html() {
        let theme = Theme::for_name(ThemeName::Default);
        let render = |md: &str| -> Vec<String> {
            let mut blocks = Vec::new();
            markdown_lines(md, &mut blocks, &theme)
                .into_iter()
                .map(|line| {
                    line.spans
                        .into_iter()
                        .map(|s| s.content.into_owned())
                        .collect::<String>()
                })
                .collect()
        };

        assert_eq!(render("> quoted line"), vec!["│ quoted line"]);
        assert_eq!(render("> line 1\n> line 2"), vec!["│ line 1", "│ line 2"]);
        assert_eq!(render("- alpha\n\n- beta"), vec!["• alpha", "• beta"]);
        assert_eq!(
            render("1. first\n\n2. second"),
            vec!["1. first", "2. second"]
        );
        assert_eq!(
            render("Returns Option<String> or Result<Vec<u8>, Error>"),
            vec!["Returns Option<String> or Result<Vec<u8>, Error>"]
        );
        assert_eq!(render("<div>hi</div>"), vec!["<div>hi</div>"]);
    }
}
