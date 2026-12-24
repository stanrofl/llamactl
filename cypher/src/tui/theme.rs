use ratatui::style::{Color, Modifier, Style};

use crate::config::ThemeName;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FocusedRowStyle {
    Reversed,
    Tinted {
        bg: Color,
        text_fg: Color,
        secondary_fg: Color,
    },
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Theme {
    pub name: ThemeName,
    pub accent: Style,
    pub text: Style,
    pub secondary: Style,
    pub chrome: Style,
    pub thinking_header: Style,
    pub thinking_body: Style,
    pub success: Style,
    pub warning: Style,
    pub error: Style,
    pub tool_verb: Style,
    pub heading_sub: Style,
    pub inline_code: Style,
    pub blockquote: Style,
    pub code_keyword: Style,
    pub code_string: Style,
    pub code_number: Style,
    pub code_comment: Style,
    pub search_match: Style,
    pub focused_row: FocusedRowStyle,
}

impl Theme {
    pub fn for_name(name: ThemeName) -> Self {
        match name {
            ThemeName::Default => Self::default_theme(),
            ThemeName::Dark => Self::dark(),
            ThemeName::Light => Self::light(),
            ThemeName::HighContrast => Self::high_contrast(),
        }
    }

    fn default_theme() -> Self {
        let reset = Style::new().fg(Color::Reset);
        let dim = reset.add_modifier(Modifier::DIM);
        Self {
            name: ThemeName::Default,
            accent: Style::new().fg(Color::Cyan),
            text: reset,
            secondary: dim,
            chrome: dim,
            thinking_header: dim.add_modifier(Modifier::ITALIC),
            thinking_body: reset.add_modifier(Modifier::ITALIC),
            success: Style::new().fg(Color::Green),
            warning: Style::new().fg(Color::Yellow),
            error: Style::new().fg(Color::Red),
            tool_verb: Style::new().fg(Color::Yellow),
            heading_sub: Style::new().fg(Color::Yellow),
            inline_code: Style::new().fg(Color::Yellow),
            blockquote: dim.add_modifier(Modifier::ITALIC),
            code_keyword: Style::new().fg(Color::Magenta).add_modifier(Modifier::BOLD),
            code_string: Style::new().fg(Color::Green),
            code_number: Style::new().fg(Color::Yellow),
            code_comment: dim,
            search_match: Style::new()
                .fg(Color::Black)
                .bg(Color::Yellow)
                .remove_modifier(Modifier::DIM),
            focused_row: FocusedRowStyle::Reversed,
        }
    }

    fn dark() -> Self {
        Self {
            name: ThemeName::Dark,
            accent: Style::new().fg(Color::Indexed(81)),
            text: Style::new().fg(Color::Reset),
            secondary: Style::new().fg(Color::Indexed(248)),
            chrome: Style::new().fg(Color::Indexed(242)),
            thinking_header: Style::new()
                .fg(Color::Indexed(248))
                .add_modifier(Modifier::ITALIC),
            thinking_body: Style::new()
                .fg(Color::Indexed(250))
                .add_modifier(Modifier::ITALIC),
            success: Style::new().fg(Color::Indexed(114)),
            warning: Style::new().fg(Color::Indexed(221)),
            error: Style::new().fg(Color::Indexed(210)),
            tool_verb: Style::new().fg(Color::Indexed(221)),
            heading_sub: Style::new().fg(Color::Indexed(180)),
            inline_code: Style::new().fg(Color::Indexed(180)),
            blockquote: Style::new()
                .fg(Color::Indexed(248))
                .add_modifier(Modifier::ITALIC),
            code_keyword: Style::new()
                .fg(Color::Indexed(176))
                .add_modifier(Modifier::BOLD),
            code_string: Style::new().fg(Color::Indexed(114)),
            code_number: Style::new().fg(Color::Indexed(215)),
            code_comment: Style::new().fg(Color::Indexed(245)),
            search_match: Style::new()
                .fg(Color::Indexed(232))
                .bg(Color::Indexed(221))
                .remove_modifier(Modifier::DIM),
            focused_row: FocusedRowStyle::Tinted {
                bg: Color::Indexed(237),
                text_fg: Color::Indexed(255),
                secondary_fg: Color::Indexed(250),
            },
        }
    }

    fn light() -> Self {
        Self {
            name: ThemeName::Light,
            accent: Style::new().fg(Color::Indexed(24)),
            text: Style::new().fg(Color::Reset),
            secondary: Style::new().fg(Color::Indexed(240)),
            chrome: Style::new().fg(Color::Indexed(246)),
            thinking_header: Style::new()
                .fg(Color::Indexed(240))
                .add_modifier(Modifier::ITALIC),
            thinking_body: Style::new()
                .fg(Color::Indexed(238))
                .add_modifier(Modifier::ITALIC),
            success: Style::new().fg(Color::Indexed(22)),
            warning: Style::new().fg(Color::Indexed(94)),
            error: Style::new().fg(Color::Indexed(124)),
            tool_verb: Style::new().fg(Color::Indexed(94)),
            heading_sub: Style::new().fg(Color::Indexed(24)),
            inline_code: Style::new().fg(Color::Indexed(94)),
            blockquote: Style::new()
                .fg(Color::Indexed(240))
                .add_modifier(Modifier::ITALIC),
            code_keyword: Style::new()
                .fg(Color::Indexed(127))
                .add_modifier(Modifier::BOLD),
            code_string: Style::new().fg(Color::Indexed(22)),
            code_number: Style::new().fg(Color::Indexed(94)),
            code_comment: Style::new().fg(Color::Indexed(241)),
            search_match: Style::new()
                .fg(Color::Indexed(232))
                .bg(Color::Indexed(221))
                .remove_modifier(Modifier::DIM),
            focused_row: FocusedRowStyle::Tinted {
                bg: Color::Indexed(254),
                text_fg: Color::Indexed(232),
                secondary_fg: Color::Indexed(238),
            },
        }
    }

    fn high_contrast() -> Self {
        let reset = Style::new().fg(Color::Reset);
        let bold = reset.add_modifier(Modifier::BOLD);
        let italic = reset.add_modifier(Modifier::ITALIC);
        Self {
            name: ThemeName::HighContrast,
            accent: bold,
            text: reset,
            secondary: reset,
            chrome: reset,
            thinking_header: bold.add_modifier(Modifier::ITALIC),
            thinking_body: italic,
            success: bold,
            warning: bold,
            error: bold,
            tool_verb: bold,
            heading_sub: bold.add_modifier(Modifier::UNDERLINED),
            inline_code: bold,
            blockquote: italic,
            code_keyword: bold,
            code_string: reset,
            code_number: reset,
            code_comment: italic,
            search_match: reset
                .bg(Color::Reset)
                .add_modifier(Modifier::REVERSED | Modifier::BOLD)
                .remove_modifier(Modifier::DIM),
            focused_row: FocusedRowStyle::Reversed,
        }
    }
}

impl From<ThemeName> for Theme {
    fn from(name: ThemeName) -> Self {
        Self::for_name(name)
    }
}
