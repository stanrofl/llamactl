use crossterm::event::{MouseButton, MouseEvent, MouseEventKind};
use ratatui::buffer::Buffer;
use ratatui::layout::{Position, Rect};
use ratatui::style::{Modifier, Style};
use ratatui::text::{Line, Span};
use ratatui::widgets::{Paragraph, Widget, Wrap};
use ratatui::Frame;

pub(super) const COPY_BUTTON: &str = "[Copy]";

#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) enum TranscriptAction {
    Copy(String),
    ToggleTool(usize),
}

#[derive(Default)]
pub(super) struct Selection {
    area: Rect,
    paragraph: Paragraph<'static>,
    buttons: Vec<(Rect, TranscriptAction)>,
    drag: Option<(Position, Position)>,
}

impl Selection {
    pub fn cancel(&mut self) {
        self.drag = None;
    }

    pub fn last_visible_tool(&self) -> Option<usize> {
        self.buttons
            .iter()
            .rev()
            .find_map(|(_, action)| match action {
                TranscriptAction::ToggleTool(id) => Some(*id),
                TranscriptAction::Copy(_) => None,
            })
    }

    pub fn render(
        &mut self,
        frame: &mut Frame<'_>,
        area: Rect,
        lines: Vec<Line<'static>>,
        skip: u16,
        actions: Vec<(usize, TranscriptAction)>,
    ) {
        if self.area != area {
            self.cancel();
        }
        // Keep the exact frame the user pressed on, even as new tokens arrive.
        if self.drag.is_none() {
            self.area = area;
            self.buttons.clear();
            let mut row = 0;
            let mut from = 0;
            for (line, action) in actions {
                for prior in &lines[from..line] {
                    row += Paragraph::new(prior.clone())
                        .wrap(Wrap { trim: false })
                        .line_count(area.width);
                }
                from = line;
                if let Some(y) = row.checked_sub(usize::from(skip)) {
                    if y >= usize::from(area.height) {
                        break;
                    }
                    let (x, width) = match action {
                        TranscriptAction::Copy(_) => (area.x + 2, COPY_BUTTON.len() as u16),
                        TranscriptAction::ToggleTool(_) => (area.x, area.width),
                    };
                    self.buttons
                        .push((Rect::new(x, area.y + y as u16, width, 1), action));
                }
            }
            self.paragraph = Paragraph::new(lines)
                .wrap(Wrap { trim: false })
                .scroll((skip, 0));
        }
        frame.render_widget(&self.paragraph, area);
        if let Some((start, end)) = self.drag {
            for row in self.rows(start, end) {
                frame
                    .buffer_mut()
                    .set_style(row, Style::new().add_modifier(Modifier::REVERSED));
            }
        }
    }

    fn rows(&self, a: Position, b: Position) -> impl Iterator<Item = Rect> + '_ {
        let (start, end) = if (a.y, a.x) <= (b.y, b.x) {
            (a, b)
        } else {
            (b, a)
        };
        (start.y..=end.y).map(move |y| {
            let left = if y == start.y {
                start.x
            } else {
                self.area.left()
            };
            let right = if y == end.y {
                end.x + 1
            } else {
                self.area.right()
            };
            Rect::new(left, y, right - left, 1)
        })
    }

    pub fn mouse(&mut self, event: MouseEvent) -> Option<TranscriptAction> {
        let mut pos = Position::new(event.column, event.row);
        if event.kind == MouseEventKind::Down(MouseButton::Left) {
            self.drag = self.area.contains(pos).then_some((pos, pos));
            return None;
        }
        let (start, _) = self.drag?;
        pos.x = pos.x.clamp(self.area.left(), self.area.right() - 1);
        pos.y = pos.y.clamp(self.area.top(), self.area.bottom() - 1);
        match event.kind {
            MouseEventKind::Drag(MouseButton::Left) => {
                self.drag = Some((start, pos));
                None
            }
            MouseEventKind::Up(MouseButton::Left) => {
                self.cancel();
                if start == pos {
                    return self
                        .buttons
                        .iter()
                        .find(|(button, _)| button.contains(pos))
                        .map(|(_, action)| action.clone());
                }
                let mut buffer = Buffer::empty(self.area);
                (&self.paragraph).render(self.area, &mut buffer);
                let mut text = String::new();
                for row in self.rows(start, pos) {
                    let mut line = String::new();
                    let mut x = self.area.left();
                    while x < row.right() {
                        let symbol = buffer[(x, row.y)].symbol();
                        // Wide graphemes occupy several cells but only the first holds text.
                        x += Span::raw(symbol).width().max(1) as u16;
                        if x > row.left() {
                            line.push_str(symbol);
                        }
                    }
                    text.push_str(line.trim_end());
                    text.push('\n');
                }
                text.pop();
                (!text.trim().is_empty()).then_some(TranscriptAction::Copy(text))
            }
            _ => None,
        }
    }
}
