use ratatui::style::Style;
use ratatui::text::{Line, Span};

use super::search::Hit;
use super::selection::CopyRow;
use super::theme::Theme;

struct Row<'a> {
    text: &'a str,
    columns: usize,
    line: usize,
    offset: usize,
}

pub(super) struct Prompt<'a> {
    rows: Vec<Row<'a>>,
    inner: usize,
    width: usize,
    gap: usize,
}

impl<'a> Prompt<'a> {
    pub fn new(text: &'a str, width: u16, gap: bool) -> Self {
        let width = usize::from(width);
        let max_box = if width < 48 { width } else { width * 4 / 5 };
        let limit = max_box - 4; // Two borders and a space on each side.
        let mut rows = Vec::new();
        let mut inner = 1;
        for (line, source) in text.split('\n').enumerate() {
            let mut offset = 0;
            loop {
                let rest = &source[offset..];
                let (bytes, columns) = wrap_row(rest, limit);
                rows.push(Row {
                    text: &rest[..bytes],
                    columns,
                    line,
                    offset,
                });
                inner = inner.max(columns);
                offset += bytes;
                if offset == source.len() {
                    break;
                }
            }
        }
        Self {
            rows,
            inner,
            width,
            gap: usize::from(gap),
        }
    }

    pub fn height(&self) -> usize {
        self.gap + self.rows.len() + 2
    }

    pub fn hit_row(&self, hit: &Hit) -> usize {
        let row = self.rows.partition_point(|row| {
            row.line < hit.line
                || (row.line == hit.line && row.offset + row.text.len() <= hit.bytes.start)
        });
        self.gap + 1 + row
    }

    pub fn render_row(
        &self,
        index: usize,
        hit: Option<&Hit>,
        theme: &Theme,
    ) -> (Line<'static>, CopyRow) {
        if index < self.gap {
            return (Line::raw(""), CopyRow::Plain);
        }
        let border = theme.accent;
        if index == self.gap || index + 1 == self.height() {
            let (left, right) = if index == self.gap {
                ("╭", "╮")
            } else {
                ("╰", "╯")
            };
            let edge = format!("{left}{}{right}", "─".repeat(self.inner + 2));
            return (Line::styled(edge, border).right_aligned(), CopyRow::Border);
        }
        let row = &self.rows[index - self.gap - 1];
        let mut line = Line::raw(row.text.to_owned());
        if let Some(hit) = hit.filter(|hit| hit.line == row.line) {
            hit.highlight_line(&mut line, row.offset, theme.search_match);
        }
        line.spans.insert(0, Span::styled("│ ", border));
        line.push_span(Span::styled(
            format!("{}│", " ".repeat(self.inner - row.columns + 1)),
            border,
        ));
        let start = (self.width - self.inner - 2) as u16;
        let copy = CopyRow::Prompt {
            start,
            end: start + row.columns as u16,
            continuation: row.offset != 0,
        };
        (line.right_aligned(), copy)
    }
}

// Retain whitespace at word breaks so selection can reconstruct the original line.
pub(super) fn wrap_row(text: &str, limit: usize) -> (usize, usize) {
    let mut bytes = 0;
    let mut columns = 0;
    let mut word_break = None;
    let mut has_word = false;
    for glyph in Span::raw(text).styled_graphemes(Style::default()) {
        let size = Span::raw(glyph.symbol).width();
        if columns + size > limit {
            // A single oversized grapheme must still advance the UTF-8 cursor.
            if bytes == 0 {
                let first = glyph.symbol.chars().next().expect("nonempty grapheme");
                return (first.len_utf8(), Span::raw(first.to_string()).width());
            }
            return word_break.unwrap_or((bytes, columns));
        }
        columns += size;
        bytes += glyph.symbol.len();
        if glyph.symbol.chars().all(char::is_whitespace) {
            if has_word {
                word_break = Some((bytes, columns));
            }
        } else {
            has_word = true;
        }
    }
    (bytes, columns)
}
