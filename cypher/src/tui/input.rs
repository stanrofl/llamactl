use crossterm::event::{KeyCode, KeyEvent, KeyModifiers};
use ratatui::layout::Rect;
use ratatui::style::Style;
use ratatui::text::{Line, Span};
use ratatui::Frame;

use super::prompt::wrap_row;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct VisualRow {
    start: usize,
    end: usize,
}

#[derive(Default)]
pub(super) struct Input {
    text: String,
    cursor: usize,
    scroll_y: usize,
    scroll_x: usize,
    goal_col: Option<usize>,
    wrap_width: usize,
}

impl Input {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn text(&self) -> &str {
        &self.text
    }

    pub fn is_empty(&self) -> bool {
        self.text.is_empty()
    }

    pub fn clear(&mut self) {
        self.text.clear();
        self.cursor = 0;
        self.scroll_x = 0;
        self.scroll_y = 0;
        self.goal_col = None;
    }

    pub fn set_text(&mut self, text: &str) {
        self.text.clear();
        self.text.push_str(text);
        self.cursor = self.text.len();
        self.scroll_x = 0;
        self.scroll_y = 0;
        self.goal_col = None;
    }

    pub fn insert_char(&mut self, c: char) {
        self.text.insert(self.cursor, c);
        self.cursor += c.len_utf8();
        self.goal_col = None;
    }

    pub fn insert_str(&mut self, s: &str) {
        if s.is_empty() {
            return;
        }
        self.text.insert_str(self.cursor, s);
        self.cursor += s.len();
        self.goal_col = None;
    }

    pub fn insert_newline(&mut self) {
        self.insert_char('\n');
    }

    pub fn line_before_cursor(&self) -> &str {
        let start = self.current_line_start();
        &self.text[start..self.cursor]
    }

    pub fn replace_before_cursor(&mut self, byte_len: usize, replacement: &str) {
        let start = self.cursor.saturating_sub(byte_len);
        if self.text.is_char_boundary(start) {
            self.text.replace_range(start..self.cursor, replacement);
            self.cursor = start + replacement.len();
            self.goal_col = None;
        }
    }

    pub fn visual_line_count(&self, width: u16) -> usize {
        self.visual_rows(usize::from(width)).len().max(1)
    }

    #[cfg(test)]
    pub fn set_width(&mut self, width: u16) {
        self.wrap_width = usize::from(width);
    }

    pub fn move_up(&mut self) -> bool {
        let rows = self.visual_rows(self.wrap_width);
        let (cur_row, cur_col) = self.cursor_visual_pos(&rows);
        if cur_row == 0 {
            return false;
        }
        let target_col = self.goal_col.unwrap_or(cur_col);
        self.goal_col = Some(target_col);
        let target_idx = cur_row - 1;
        let target = rows[target_idx];
        let cap_before_end = target.start < target.end
            && rows
                .get(target_idx + 1)
                .is_some_and(|n| n.start == target.end);
        self.cursor = self.offset_for_column(target, target_col, cap_before_end);
        true
    }

    pub fn move_down(&mut self) -> bool {
        let rows = self.visual_rows(self.wrap_width);
        let (cur_row, cur_col) = self.cursor_visual_pos(&rows);
        if cur_row + 1 >= rows.len() {
            return false;
        }
        let target_col = self.goal_col.unwrap_or(cur_col);
        self.goal_col = Some(target_col);
        let target_idx = cur_row + 1;
        let target = rows[target_idx];
        let cap_before_end = target.start < target.end
            && rows
                .get(target_idx + 1)
                .is_some_and(|n| n.start == target.end);
        self.cursor = self.offset_for_column(target, target_col, cap_before_end);
        true
    }

    pub fn move_left(&mut self) {
        self.cursor = self.prev_grapheme_start();
        self.goal_col = None;
    }

    pub fn move_right(&mut self) {
        self.cursor = self.next_grapheme_end();
        self.goal_col = None;
    }

    pub fn move_word_left(&mut self) {
        self.cursor = self.prev_word_start();
        self.goal_col = None;
    }

    pub fn move_word_right(&mut self) {
        self.cursor = self.next_word_end();
        self.goal_col = None;
    }

    pub fn move_line_start(&mut self) {
        self.cursor = self.current_line_start();
        self.goal_col = None;
    }

    pub fn move_line_end(&mut self) {
        self.cursor = self.current_line_end();
        self.goal_col = None;
    }

    pub fn backspace(&mut self) {
        let prev = self.prev_grapheme_start();
        if prev < self.cursor {
            self.text.drain(prev..self.cursor);
            self.cursor = prev;
        }
        self.goal_col = None;
    }

    pub fn delete(&mut self) {
        let next = self.next_grapheme_end();
        if next > self.cursor {
            self.text.drain(self.cursor..next);
        }
        self.goal_col = None;
    }

    pub fn delete_word_left(&mut self) {
        let start = self.prev_word_start();
        if start < self.cursor {
            self.text.drain(start..self.cursor);
            self.cursor = start;
        }
        self.goal_col = None;
    }

    pub fn delete_word_right(&mut self) {
        let end = self.next_word_end();
        if end > self.cursor {
            self.text.drain(self.cursor..end);
        }
        self.goal_col = None;
    }

    pub fn delete_to_line_end(&mut self) {
        let end = self.current_line_end();
        if end > self.cursor {
            self.text.drain(self.cursor..end);
        } else if self.cursor < self.text.len() {
            // At a newline, delete the line break itself (matches standard kill-line).
            self.text.remove(self.cursor);
        }
        self.goal_col = None;
    }

    pub fn handle_key(&mut self, key: KeyEvent) {
        let ctrl = key.modifiers.contains(KeyModifiers::CONTROL);
        let alt = key.modifiers.contains(KeyModifiers::ALT);
        match key.code {
            KeyCode::Left if ctrl || alt => self.move_word_left(),
            KeyCode::Right if ctrl || alt => self.move_word_right(),
            KeyCode::Left => self.move_left(),
            KeyCode::Right => self.move_right(),
            KeyCode::Home => self.move_line_start(),
            KeyCode::End => self.move_line_end(),
            KeyCode::Backspace if ctrl || alt => self.delete_word_left(),
            KeyCode::Backspace => self.backspace(),
            KeyCode::Delete if ctrl || alt => self.delete_word_right(),
            KeyCode::Delete => self.delete(),
            KeyCode::Char('a' | 'A') if ctrl && !alt => self.move_line_start(),
            KeyCode::Char('e' | 'E') if ctrl && !alt => self.move_line_end(),
            KeyCode::Char('b' | 'B') if ctrl && !alt => self.move_left(),
            KeyCode::Char('f' | 'F') if ctrl && !alt => self.move_right(),
            KeyCode::Char('b' | 'B') if alt && !ctrl => self.move_word_left(),
            KeyCode::Char('f' | 'F') if alt && !ctrl => self.move_word_right(),
            KeyCode::Char('h' | 'H') if ctrl && !alt => self.backspace(),
            KeyCode::Char('d' | 'D') if ctrl && !alt => self.delete(),
            KeyCode::Char('d' | 'D') if alt && !ctrl => self.delete_word_right(),
            KeyCode::Char('k' | 'K') if ctrl && !alt => self.delete_to_line_end(),
            KeyCode::Char('w' | 'W') if ctrl && !alt => self.delete_word_left(),
            _ => {}
        }
    }

    pub fn render(&mut self, frame: &mut Frame<'_>, area: Rect, cursor_style: Style) {
        if area.width == 0 || area.height == 0 {
            return;
        }
        let width = usize::from(area.width);
        let height = usize::from(area.height);
        self.wrap_width = width;
        let rows = self.visual_rows(width);
        let (cursor_row, cursor_col) = self.cursor_visual_pos(&rows);
        if cursor_row < self.scroll_y {
            self.scroll_y = cursor_row;
        } else if cursor_row >= self.scroll_y + height {
            self.scroll_y = cursor_row + 1 - height;
        }
        self.scroll_y = self.scroll_y.min(rows.len().saturating_sub(height));

        for (dy, row) in rows.iter().skip(self.scroll_y).take(height).enumerate() {
            let line = Line::raw(&self.text[row.start..row.end]);
            frame.render_widget(line, Rect::new(area.x, area.y + dy as u16, area.width, 1));
        }

        let screen_y = area.y + (cursor_row - self.scroll_y) as u16;
        let screen_x = area.x + cursor_col.min(width - 1) as u16;
        let cursor_w = self.cursor_display_width().max(1);
        let span_w = cursor_w.min(usize::from(area.right().saturating_sub(screen_x))) as u16;
        if span_w > 0 {
            frame
                .buffer_mut()
                .set_style(Rect::new(screen_x, screen_y, span_w, 1), cursor_style);
        }
    }

    pub fn render_single_line(&mut self, frame: &mut Frame<'_>, area: Rect, cursor_style: Style) {
        if area.width == 0 || area.height == 0 {
            return;
        }
        let width = usize::from(area.width);
        let cursor_col = display_width(&self.text[..self.cursor]);
        let cursor_w = self.cursor_display_width().max(1).min(width);
        if cursor_col < self.scroll_x {
            self.scroll_x = cursor_col;
        } else if cursor_col + cursor_w > self.scroll_x + width {
            self.scroll_x = (cursor_col + cursor_w).saturating_sub(width);
        }
        let max_col = display_width(&self.text);
        if max_col < self.scroll_x + width && self.cursor < self.text.len() {
            self.scroll_x = max_col.saturating_sub(width);
            if cursor_col + cursor_w > self.scroll_x + width {
                self.scroll_x = (cursor_col + cursor_w).saturating_sub(width);
            }
        }

        let mut visible = String::new();
        let mut col = 0usize;
        let end_col = self.scroll_x + width;
        for glyph in Span::raw(self.text.as_str()).styled_graphemes(Style::default()) {
            let gw = Span::raw(glyph.symbol).width();
            if col + gw <= self.scroll_x {
                col += gw;
                continue;
            }
            if col >= end_col {
                break;
            }
            if col < self.scroll_x {
                // Wide grapheme straddling the left scroll edge: pad with spaces.
                for _ in self.scroll_x..(col + gw).min(end_col) {
                    visible.push(' ');
                }
                col += gw;
                continue;
            }
            if col + gw > end_col {
                break;
            }
            visible.push_str(glyph.symbol);
            col += gw;
        }

        frame.render_widget(Line::raw(visible), Rect::new(area.x, area.y, area.width, 1));

        let screen_x = area.x + cursor_col.saturating_sub(self.scroll_x).min(width - 1) as u16;
        let cursor_w = self.cursor_display_width().max(1);
        let span_w = cursor_w.min(usize::from(area.right().saturating_sub(screen_x))) as u16;
        if span_w > 0 {
            frame
                .buffer_mut()
                .set_style(Rect::new(screen_x, area.y, span_w, 1), cursor_style);
        }
    }

    fn visual_rows(&self, width: usize) -> Vec<VisualRow> {
        let mut rows = Vec::new();
        let mut line_start = 0;
        for line in self.text.split('\n') {
            let line_end = line_start + line.len();
            if width == 0 || line.is_empty() {
                rows.push(VisualRow {
                    start: line_start,
                    end: line_end,
                });
            } else {
                let mut offset = 0;
                let mut last_cols;
                loop {
                    let rest = &line[offset..];
                    let (bytes, cols) = wrap_row(rest, width);
                    rows.push(VisualRow {
                        start: line_start + offset,
                        end: line_start + offset + bytes,
                    });
                    last_cols = cols;
                    offset += bytes;
                    if offset == line.len() {
                        break;
                    }
                }
                if last_cols >= width && self.cursor == line_end {
                    rows.push(VisualRow {
                        start: line_end,
                        end: line_end,
                    });
                }
            }
            line_start = line_end + 1;
        }
        rows
    }

    fn cursor_visual_pos(&self, rows: &[VisualRow]) -> (usize, usize) {
        let idx = rows
            .iter()
            .enumerate()
            .position(|(i, row)| {
                (self.cursor >= row.start && self.cursor < row.end)
                    || (self.cursor == row.end
                        && rows.get(i + 1).is_none_or(|next| next.start != self.cursor))
            })
            .unwrap_or(rows.len().saturating_sub(1));
        let row = rows[idx];
        let col = display_width(&self.text[row.start..self.cursor]);
        (idx, col)
    }

    fn offset_for_column(&self, row: VisualRow, target_col: usize, cap_before_end: bool) -> usize {
        let slice = &self.text[row.start..row.end];
        let mut best_offset = 0usize;
        let mut best_diff = target_col;
        let mut rel = 0usize;
        let mut col = 0usize;
        let mut last_grapheme_start = 0usize;
        for glyph in Span::raw(slice).styled_graphemes(Style::default()) {
            last_grapheme_start = rel;
            let gw = Span::raw(glyph.symbol).width();
            let diff = col.abs_diff(target_col);
            if diff <= best_diff {
                best_diff = diff;
                best_offset = rel;
            }
            rel += glyph.symbol.len();
            col += gw;
        }
        if !cap_before_end && col.abs_diff(target_col) <= best_diff {
            best_offset = rel;
        }
        if cap_before_end && best_offset >= slice.len() {
            best_offset = last_grapheme_start;
        }
        row.start + best_offset
    }

    fn cursor_display_width(&self) -> usize {
        if self.cursor >= self.text.len() || self.text[self.cursor..].starts_with('\n') {
            return 1;
        }
        let end = self.current_line_end();
        Span::raw(&self.text[self.cursor..end])
            .styled_graphemes(Style::default())
            .next()
            .map_or(1, |g| Span::raw(g.symbol).width().max(1))
    }

    fn current_line_start(&self) -> usize {
        self.text[..self.cursor]
            .rfind('\n')
            .map_or(0, |idx| idx + 1)
    }

    fn current_line_end(&self) -> usize {
        self.text[self.cursor..]
            .find('\n')
            .map_or(self.text.len(), |idx| self.cursor + idx)
    }

    fn prev_grapheme_start(&self) -> usize {
        if self.cursor == 0 {
            return 0;
        }
        if self.text[..self.cursor].ends_with('\n') {
            return self.cursor - 1;
        }
        let start = self.current_line_start();
        let mut last = start;
        let mut offset = start;
        for glyph in Span::raw(&self.text[start..self.cursor]).styled_graphemes(Style::default()) {
            last = offset;
            offset += glyph.symbol.len();
        }
        last
    }

    fn next_grapheme_end(&self) -> usize {
        if self.cursor >= self.text.len() {
            return self.text.len();
        }
        if self.text[self.cursor..].starts_with('\n') {
            return self.cursor + 1;
        }
        let end = self.current_line_end();
        Span::raw(&self.text[self.cursor..end])
            .styled_graphemes(Style::default())
            .next()
            .map_or(self.text.len(), |g| self.cursor + g.symbol.len())
    }

    fn grapheme_ranges(&self) -> Vec<(usize, usize, bool)> {
        let mut out = Vec::new();
        let mut offset = 0usize;
        for (line_idx, line) in self.text.split('\n').enumerate() {
            if line_idx > 0 {
                out.push((offset, offset + 1, false));
                offset += 1;
            }
            for glyph in Span::raw(line).styled_graphemes(Style::default()) {
                let start = offset;
                offset += glyph.symbol.len();
                let is_word = glyph.symbol.chars().next().is_some_and(is_word_char);
                out.push((start, offset, is_word));
            }
        }
        out
    }

    fn prev_word_start(&self) -> usize {
        let mut iter = self
            .grapheme_ranges()
            .into_iter()
            .rev()
            .filter(|&(start, _, _)| start < self.cursor);
        while let Some((start, _, is_word)) = iter.next() {
            if is_word {
                let mut idx = start;
                for (prev_start, _, prev_is_word) in iter {
                    if prev_is_word {
                        idx = prev_start;
                    } else {
                        return idx;
                    }
                }
                return 0;
            }
        }
        0
    }

    fn next_word_end(&self) -> usize {
        let mut iter = self
            .grapheme_ranges()
            .into_iter()
            .filter(|&(_, end, _)| end > self.cursor);
        while let Some((_, end, is_word)) = iter.next() {
            if is_word {
                let mut idx = end;
                for (_, next_end, next_is_word) in iter {
                    if next_is_word {
                        idx = next_end;
                    } else {
                        return idx;
                    }
                }
                return self.text.len();
            }
        }
        self.text.len()
    }
}

fn is_word_char(c: char) -> bool {
    c.is_alphanumeric() || c == '_'
}

fn display_width(text: &str) -> usize {
    Span::raw(text).width()
}

#[cfg(test)]
mod tests {
    use ratatui::backend::TestBackend;
    use ratatui::style::Modifier;
    use ratatui::Terminal;

    use super::*;

    fn row_texts(input: &Input, width: usize) -> Vec<&str> {
        input
            .visual_rows(width)
            .into_iter()
            .map(|r| &input.text[r.start..r.end])
            .collect()
    }

    #[test]
    fn wraps_words_long_tokens_and_wide_graphemes() {
        let mut input = Input::new();
        input.set_text("hello world again");
        assert_eq!(row_texts(&input, 12), ["hello world ", "again"]);

        input.set_text("abcdefghij");
        assert_eq!(row_texts(&input, 4), ["abcd", "efgh", "ij"]);

        input.set_text("界界界");
        assert_eq!(row_texts(&input, 5), ["界界", "界"]);

        // Single oversized wide grapheme at width 1 must still make progress.
        input.set_text("界a");
        assert_eq!(row_texts(&input, 1), ["界", "a", ""]);
        input.move_left();
        assert_eq!(row_texts(&input, 1), ["界", "a"]);

        // Cursor at end of a full-width line gets a trailing empty row.
        input.set_text("abcd");
        assert_eq!(row_texts(&input, 4), ["abcd", ""]);
        input.move_left();
        assert_eq!(row_texts(&input, 4), ["abcd"]);
    }

    #[test]
    fn moves_up_and_down_across_wrapped_rows_with_goal_column() {
        let mut input = Input::new();
        input.set_width(10);
        input.set_text("aaaa bbbb cc\ndd");
        let rows = input.visual_rows(10);
        assert_eq!(rows.len(), 3);
        assert_eq!(input.cursor_visual_pos(&rows).0, 2);

        // Move up into soft-wrapped row 1 ("bbbb cc"), then row 0 ("aaaa ").
        assert!(input.move_up());
        let rows = input.visual_rows(10);
        let (r1, _) = input.cursor_visual_pos(&rows);
        assert_eq!(r1, 1);
        assert_eq!(input.goal_col, Some(2));

        assert!(input.move_up());
        let rows = input.visual_rows(10);
        let (r0, c0) = input.cursor_visual_pos(&rows);
        assert_eq!((r0, c0), (0, 2));
        assert!(!input.move_up());

        // Move down from end of "aaaa " must cap inside row 0 -> row 1 without snapping.
        input.move_line_end();
        let rows = input.visual_rows(10);
        assert_eq!(input.cursor_visual_pos(&rows).0, 1);
        input.move_left();
        input.move_left();
        assert!(input.move_up());
        assert_eq!(input.cursor_visual_pos(&input.visual_rows(10)).0, 0);
        assert!(input.move_down());
        assert_eq!(input.cursor_visual_pos(&input.visual_rows(10)).0, 1);
        assert!(input.move_down());
        assert_eq!(input.cursor_visual_pos(&input.visual_rows(10)).0, 2);
        assert!(!input.move_down());

        // Goal column stays intact across a shorter middle line.
        input.set_width(20);
        input.set_text("0123456789\nhi\nabcdefghij");
        input.move_up();
        assert_eq!(input.cursor_visual_pos(&input.visual_rows(20)), (1, 2));
        input.move_up();
        assert_eq!(input.cursor_visual_pos(&input.visual_rows(20)), (0, 10));
    }

    #[test]
    fn grapheme_and_word_edits_preserve_boundaries() {
        let mut input = Input::new();
        input.set_text("one two e\u{0301} three");
        input.move_word_left();
        assert_eq!(&input.text[input.cursor..], "three");
        input.delete_word_left();
        assert_eq!(input.text(), "one two three");

        input.move_line_start();
        input.delete_word_right();
        assert_eq!(input.text(), " two three");
        input.move_line_end();
        input.insert_str(" e\u{0301}");
        input.backspace();
        assert_eq!(input.text(), " two three ");

        input.move_line_start();
        input.insert_str("x\n");
        input.move_line_start();
        input.insert_str("ab");
        input.move_left();
        input.delete_to_line_end();
        assert_eq!(input.text(), "x\na");
    }

    #[test]
    fn single_line_render_scrolls_horizontally_and_tracks_cursor() {
        let mut input = Input::new();
        input.set_text("0123456789abcdef");
        let mut terminal = Terminal::new(TestBackend::new(6, 1)).unwrap();
        let cursor_style = Style::default().add_modifier(Modifier::REVERSED);
        terminal
            .draw(|frame| input.render_single_line(frame, frame.area(), cursor_style))
            .unwrap();
        let buf = terminal.backend().buffer();
        let line: String = (0..6).map(|x| buf[(x, 0)].symbol()).collect();
        assert_eq!(line, "bcdef ");
        assert!(buf[(5, 0)].modifier.contains(Modifier::REVERSED));

        for _ in 0..16 {
            input.move_left();
        }
        terminal
            .draw(|frame| input.render_single_line(frame, frame.area(), cursor_style))
            .unwrap();
        let buf = terminal.backend().buffer();
        let line: String = (0..6).map(|x| buf[(x, 0)].symbol()).collect();
        assert_eq!(line, "012345");
        assert!(buf[(0, 0)].modifier.contains(Modifier::REVERSED));
    }

    #[test]
    fn single_line_render_scrolls_wide_char_under_cursor_into_view() {
        let mut input = Input::new();
        input.set_text("abcd中");
        input.move_left();
        assert_eq!(input.cursor, 4);
        let mut terminal = Terminal::new(TestBackend::new(5, 1)).unwrap();
        let cursor_style = Style::default().add_modifier(Modifier::REVERSED);
        terminal
            .draw(|frame| input.render_single_line(frame, frame.area(), cursor_style))
            .unwrap();
        let buf = terminal.backend().buffer();
        let line: String = (0..5).map(|x| buf[(x, 0)].symbol()).collect();
        assert!(
            line.contains('中'),
            "expected '中' to be visible in {line:?}"
        );
    }

    #[test]
    fn word_navigation_and_deletion_preserve_combining_mark_clusters() {
        let mut input = Input::new();
        input.set_text("cafe\u{0301} bar");
        input.move_line_start();
        input.move_word_right();
        assert_eq!(&input.text()[..input.cursor], "cafe\u{0301}");

        input.move_word_right();
        assert_eq!(input.cursor, input.text().len());

        input.move_word_left();
        assert_eq!(&input.text()[input.cursor..], "bar");

        input.move_word_left();
        assert_eq!(input.cursor, 0);

        input.delete_word_right();
        assert_eq!(input.text(), " bar");

        input.set_text("cafe\u{0301} bar");
        input.move_line_start();
        input.move_word_right();
        input.delete_word_left();
        assert_eq!(input.text(), " bar");
    }
}
