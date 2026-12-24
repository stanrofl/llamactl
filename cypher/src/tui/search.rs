use std::ops::Range;

use crossterm::event::{KeyCode, KeyEvent, KeyModifiers};
use ratatui::layout::Rect;
use ratatui::style::Style;
use ratatui::text::{Line, Span};
use ratatui::widgets::{Paragraph, Wrap};
use ratatui::Frame;

use super::app::display_inline_text;
use super::input::Input;
use super::theme::Theme;

pub(super) struct Hit {
    pub entry: usize,
    pub line: usize,
    pub bytes: Range<usize>,
}

impl Hit {
    pub fn highlight(&self, lines: &mut [Line<'static>], highlight: Style) {
        if let Some(line) = lines.get_mut(self.line) {
            self.highlight_line(line, 0, highlight);
        }
    }

    pub fn highlight_line(&self, line: &mut Line<'static>, mut offset: usize, highlight: Style) {
        for span in std::mem::take(&mut line.spans) {
            let text = span.content.as_ref();
            let start = self.bytes.start.saturating_sub(offset).min(text.len());
            let end = self.bytes.end.saturating_sub(offset).min(text.len());
            offset += text.len();
            if start == end {
                line.push_span(span);
                continue;
            }
            if start > 0 {
                line.push_span(Span::styled(text[..start].to_owned(), span.style));
            }
            line.push_span(Span::styled(
                text[start..end].to_owned(),
                span.style.patch(highlight),
            ));
            if end < text.len() {
                line.push_span(Span::styled(text[end..].to_owned(), span.style));
            }
        }
    }

    pub fn row(&self, lines: &[Line<'static>], width: u16) -> usize {
        let wrap = Wrap { trim: false };
        let preceding: usize = lines[..self.line]
            .iter()
            .map(|line| Paragraph::new(line.clone()).wrap(wrap).line_count(width))
            .sum();
        let text = lines[self.line].to_string();
        let prefix = &text[..self.bytes.end];
        preceding
            + Paragraph::new(prefix)
                .wrap(wrap)
                .line_count(width)
                .saturating_sub(1)
    }
}

pub(super) struct Search {
    field: Input,
    query: String,
    hits: Vec<Hit>,
    selected: Option<usize>,
    movement: isize,
    pub jump: bool,
    pub invalidated: bool,
}

impl Search {
    pub fn new() -> Self {
        Self {
            field: Input::new(),
            query: String::new(),
            hits: Vec::new(),
            selected: None,
            movement: 0,
            jump: false,
            invalidated: true,
        }
    }

    pub fn key(&mut self, key: KeyEvent) {
        match key.code {
            KeyCode::Up => self.movement -= 1,
            KeyCode::Down => self.movement += 1,
            KeyCode::Enter if key.modifiers.contains(KeyModifiers::SHIFT) => self.movement -= 1,
            KeyCode::Enter => self.movement += 1,
            KeyCode::Char('u' | 'U') if key.modifiers.contains(KeyModifiers::CONTROL) => {
                self.field.clear();
            }
            KeyCode::Char(c)
                if !c.is_control()
                    && (!key.modifiers.contains(KeyModifiers::CONTROL)
                        || key.modifiers.contains(KeyModifiers::ALT)) =>
            {
                self.field.insert_char(c);
            }
            KeyCode::Left
            | KeyCode::Right
            | KeyCode::Home
            | KeyCode::End
            | KeyCode::Backspace
            | KeyCode::Delete => {
                self.field.handle_key(key);
            }
            _ => {}
        }
    }

    pub fn paste(&mut self, text: &str) {
        self.field.insert_str(&display_inline_text(text));
    }

    pub fn start_scan(&mut self, changed_from: usize) -> Option<usize> {
        let query = self.field.text().to_ascii_lowercase();
        if query != self.query {
            self.query = query;
            self.invalidated = true;
            self.selected = None;
        }
        let from = if std::mem::take(&mut self.invalidated) {
            0
        } else {
            changed_from
        };
        self.hits
            .truncate(self.hits.partition_point(|hit| hit.entry < from));
        if self.query.is_empty() {
            self.movement = 0;
            self.jump = false;
            None
        } else {
            Some(from)
        }
    }

    pub fn scan(&mut self, entry: usize, lines: &[Line<'static>]) {
        for (line, rendered) in lines.iter().enumerate() {
            // ASCII folding keeps byte offsets valid across styles and UTF-8 text.
            let text = rendered.to_string().to_ascii_lowercase();
            for (start, matched) in text.match_indices(&self.query) {
                self.hits.push(Hit {
                    entry,
                    line,
                    bytes: start..start + matched.len(),
                });
            }
        }
    }

    pub fn finish_scan(&mut self) {
        let movement = std::mem::take(&mut self.movement);
        let count = self.hits.len();
        if count == 0 {
            self.selected = None;
            self.jump = false;
            return;
        }
        let current = self.selected.unwrap_or(count - 1).min(count - 1);
        self.jump = self.selected != Some(current) || movement != 0;
        self.selected = Some((current as isize + movement).rem_euclid(count as isize) as usize);
    }

    pub fn selected(&self) -> Option<&Hit> {
        self.selected.map(|idx| &self.hits[idx])
    }

    pub fn draw(&mut self, frame: &mut Frame<'_>, area: Rect, theme: &Theme) {
        let label = " Find: ";
        let mut status = match self.selected {
            Some(idx) => format!(" {}/{} ", idx + 1, self.hits.len()),
            None if self.query.is_empty() => String::new(),
            None => " No matches ".to_owned(),
        };
        let help = "↑↓/Enter navigate · Esc close ";
        if usize::from(area.width) >= label.len() + status.len() + help.len() + 10 {
            status.push_str(help);
        }
        let status = Line::styled(status, theme.accent).right_aligned();
        let width = area
            .width
            .saturating_sub(label.len() as u16 + status.width() as u16);
        frame.render_widget(Line::raw(label), area);
        frame.render_widget(status, area);
        let cursor_style = Style::default().add_modifier(ratatui::style::Modifier::REVERSED);
        self.field.render_single_line(
            frame,
            Rect::new(area.x + label.len() as u16, area.y, width, 1),
            cursor_style,
        );
    }
}
