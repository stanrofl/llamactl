use std::borrow::Cow;
use std::collections::BTreeMap;
use std::env;
use std::ffi::OsString;
use std::fs;
use std::path::{Path, PathBuf};

use anyhow::{bail, Context, Result};
use serde::{Deserialize, Serialize};

pub const DEFAULT_AGENT_SYSTEM_PROMPT: &str = "You are a coding assistant.";
pub const DEFAULT_CHAT_SYSTEM_PROMPT: &str =
    "You are a helpful writing and conversation assistant.";

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Deserialize, Serialize)]
#[serde(rename_all = "kebab-case")]
pub enum AgentMode {
    #[default]
    Agent,
    Chat,
}

impl AgentMode {
    pub fn parse(value: &str) -> Result<Self> {
        match value.trim().to_ascii_lowercase().as_str() {
            "agent" | "coding" => Ok(Self::Agent),
            "chat" | "writing" => Ok(Self::Chat),
            other => bail!("invalid mode '{other}'; expected agent or chat"),
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Agent => "agent",
            Self::Chat => "chat",
        }
    }

    pub fn default_system_prompt(self) -> &'static str {
        match self {
            Self::Agent => DEFAULT_AGENT_SYSTEM_PROMPT,
            Self::Chat => DEFAULT_CHAT_SYSTEM_PROMPT,
        }
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Deserialize, Serialize)]
#[serde(rename_all = "kebab-case")]
pub enum SandboxMode {
    ReadOnly,
    #[default]
    WorkspaceWrite,
    Off,
}

impl SandboxMode {
    pub fn parse(value: &str) -> Result<Self> {
        match value.trim().to_ascii_lowercase().as_str() {
            "read-only" => Ok(Self::ReadOnly),
            "workspace-write" => Ok(Self::WorkspaceWrite),
            "off" => Ok(Self::Off),
            other => {
                bail!("invalid sandbox mode '{other}'; expected read-only, workspace-write, or off")
            }
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::ReadOnly => "read-only",
            Self::WorkspaceWrite => "workspace-write",
            Self::Off => "off",
        }
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Deserialize, Serialize)]
#[serde(rename_all = "kebab-case")]
pub enum ThemeName {
    #[default]
    Default,
    Dark,
    Light,
    HighContrast,
}

impl ThemeName {
    pub const ALL: &'static [Self] = &[Self::Default, Self::Dark, Self::Light, Self::HighContrast];

    pub fn parse(value: &str) -> Result<Self> {
        match value.trim().to_ascii_lowercase().as_str() {
            "default" => Ok(Self::Default),
            "dark" => Ok(Self::Dark),
            "light" => Ok(Self::Light),
            "high-contrast" => Ok(Self::HighContrast),
            other => {
                bail!("invalid theme '{other}'; expected default, dark, light, or high-contrast")
            }
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Default => "default",
            Self::Dark => "dark",
            Self::Light => "light",
            Self::HighContrast => "high-contrast",
        }
    }

    pub fn description(self) -> &'static str {
        match self {
            Self::Default => "Adaptive ANSI palette (default)",
            Self::Dark => "256-color palette tuned for dark terminals",
            Self::Light => "256-color palette tuned for light terminals",
            Self::HighContrast => "Monochrome high-contrast (NO_COLOR compatible)",
        }
    }
}

#[derive(Clone, Default, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct Config {
    pub llm: LlmConfig,
    pub agent: AgentConfig,
    pub workspace: WorkspaceConfig,
    pub ui: UiConfig,
    pub presets: BTreeMap<String, PresetConfig>,
}

#[derive(Clone, Debug, Default, PartialEq, Eq, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct UiConfig {
    pub theme: ThemeName,
}

#[derive(Clone, Debug, Default, PartialEq, Eq, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct PresetConfig {
    pub mode: Option<AgentMode>,
    pub system_prompt: String,
}

#[derive(Clone, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct LlmConfig {
    pub base_url: String,
    pub model: String,
    pub api_key: Option<String>,
    pub idle_timeout: u64,
    pub context_window: usize,
}

impl Default for LlmConfig {
    fn default() -> Self {
        Self {
            base_url: "http://localhost:8080/v1".to_owned(),
            model: String::new(),
            api_key: None,
            idle_timeout: 600,
            context_window: 128_000,
        }
    }
}

#[derive(Clone, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct AgentConfig {
    pub mode: AgentMode,
    pub system_prompt: String,
    pub max_iterations: usize,
    pub max_history_bytes: Option<usize>,
    pub confirm_commands: bool,
}

impl Default for AgentConfig {
    fn default() -> Self {
        Self {
            mode: AgentMode::Agent,
            system_prompt: DEFAULT_AGENT_SYSTEM_PROMPT.to_owned(),
            max_iterations: 100,
            max_history_bytes: None,
            confirm_commands: false,
        }
    }
}

#[derive(Default, Deserialize)]
#[serde(default, deny_unknown_fields)]
struct RawConfig {
    llm: LlmConfig,
    agent: RawAgentConfig,
    workspace: WorkspaceConfig,
    ui: RawUiConfig,
    presets: BTreeMap<String, PresetConfig>,
}

#[derive(Default, Deserialize)]
#[serde(default, deny_unknown_fields)]
struct RawUiConfig {
    theme: Option<ThemeName>,
}

#[derive(Deserialize)]
#[serde(default, deny_unknown_fields)]
struct RawAgentConfig {
    mode: Option<AgentMode>,
    system_prompt: Option<String>,
    max_iterations: usize,
    max_history_bytes: Option<usize>,
    confirm_commands: bool,
}

impl Default for RawAgentConfig {
    fn default() -> Self {
        let defaults = AgentConfig::default();
        Self {
            mode: None,
            system_prompt: None,
            max_iterations: defaults.max_iterations,
            max_history_bytes: defaults.max_history_bytes,
            confirm_commands: defaults.confirm_commands,
        }
    }
}

#[derive(Clone, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct WorkspaceConfig {
    pub root: PathBuf,
    pub command_timeout: u64,
    pub max_command_timeout: u64,
    pub max_tool_output_bytes: usize,
    pub sandbox_mode: SandboxMode,
}

impl Default for WorkspaceConfig {
    fn default() -> Self {
        Self {
            root: PathBuf::from("."),
            command_timeout: 120,
            max_command_timeout: 600,
            max_tool_output_bytes: 16 * 1024,
            sandbox_mode: SandboxMode::WorkspaceWrite,
        }
    }
}

#[derive(Default)]
pub struct Overrides {
    pub base_url: Option<String>,
    pub model: Option<String>,
    pub context_window: Option<usize>,
    pub root: Option<PathBuf>,
    pub mode: Option<AgentMode>,
    pub preset: Option<String>,
    pub system_prompt: Option<String>,
    pub max_iterations: Option<usize>,
    pub command_timeout: Option<u64>,
    pub confirm_commands: bool,
    pub sandbox_mode: Option<SandboxMode>,
    pub theme: Option<ThemeName>,
}

pub fn builtin_presets() -> BTreeMap<String, PresetConfig> {
    BTreeMap::from([
        (
            "coding".to_owned(),
            PresetConfig {
                mode: Some(AgentMode::Agent),
                system_prompt: DEFAULT_AGENT_SYSTEM_PROMPT.to_owned(),
            },
        ),
        (
            "writing".to_owned(),
            PresetConfig {
                mode: Some(AgentMode::Chat),
                system_prompt: "You are an insightful creative writing partner and editor. Focus on voice, pacing, clarity, and vivid prose.".to_owned(),
            },
        ),
        (
            "concise".to_owned(),
            PresetConfig {
                mode: Some(AgentMode::Chat),
                system_prompt: "You are a clear, concise assistant. Give direct answers without unnecessary filler.".to_owned(),
            },
        ),
    ])
}

impl Config {
    pub fn load(path: Option<&Path>, overrides: Overrides) -> Result<Self> {
        // Never pick up ./cypher.toml from the workspace implicitly.
        let file = path
            .map(Path::to_path_buf)
            .or_else(|| {
                env::current_exe()
                    .ok()
                    .and_then(|executable| executable_config_path(&executable))
            })
            .or_else(|| default_path(|name| env::var_os(name)));
        let contents = match file {
            Some(file) if path.is_some() || file.exists() => fs::read_to_string(&file)
                .with_context(|| format!("cannot read configuration {}", file.display()))?,
            _ => String::new(),
        };
        Self::parse_with_env(&contents, overrides, |name| env::var(name).ok())
    }

    pub fn resolve_preset(&self, name: &str) -> Option<&PresetConfig> {
        self.presets.get(name)
    }

    fn parse_with_env(
        contents: &str,
        overrides: Overrides,
        env_value: impl Fn(&str) -> Option<String>,
    ) -> Result<Self> {
        let contents = normalize_blank_api_key(contents);
        let raw: RawConfig = if contents.is_empty() {
            RawConfig::default()
        } else {
            toml::from_str(contents.as_ref()).context("invalid TOML configuration")?
        };

        let mut presets = builtin_presets();
        for (name, preset) in raw.presets {
            presets.insert(name, preset);
        }

        let selected_preset = match overrides.preset.as_deref() {
            Some(name) => {
                let preset = presets
                    .get(name)
                    .ok_or_else(|| anyhow::anyhow!("unknown preset '{name}'"))?;
                Some(preset.clone())
            }
            None => None,
        };

        let mut mode = raw.agent.mode.unwrap_or(AgentMode::Agent);
        if let Some(preset_mode) = selected_preset.as_ref().and_then(|p| p.mode) {
            mode = preset_mode;
        }
        if let Some(env_mode) = env_value("CYPHER_MODE") {
            mode = AgentMode::parse(&env_mode)?;
        }
        if let Some(cli_mode) = overrides.mode {
            mode = cli_mode;
        }

        let system_prompt = overrides
            .system_prompt
            .or_else(|| selected_preset.map(|p| p.system_prompt))
            .or(raw.agent.system_prompt)
            .unwrap_or_else(|| mode.default_system_prompt().to_owned());

        let mut theme = raw.ui.theme.unwrap_or_else(|| {
            if env_value("NO_COLOR").is_some_and(|value| !value.is_empty()) {
                ThemeName::HighContrast
            } else {
                ThemeName::Default
            }
        });
        if let Some(env_theme) = env_value("CYPHER_THEME") {
            theme = ThemeName::parse(&env_theme)?;
        }
        if let Some(cli_theme) = overrides.theme {
            theme = cli_theme;
        }

        let mut config = Self {
            llm: raw.llm,
            agent: AgentConfig {
                mode,
                system_prompt,
                max_iterations: raw.agent.max_iterations,
                max_history_bytes: raw.agent.max_history_bytes,
                confirm_commands: raw.agent.confirm_commands,
            },
            workspace: raw.workspace,
            ui: UiConfig { theme },
            presets,
        };

        if let Some(base_url) = env_value("CYPHER_BASE_URL") {
            config.llm.base_url = base_url;
        }
        if let Some(model) = env_value("CYPHER_MODEL") {
            config.llm.model = model;
        }
        if let Some(api_key) = env_value("CYPHER_API_KEY") {
            config.llm.api_key = Some(api_key);
        }
        if let Some(context_window) = env_value("CYPHER_CONTEXT_WINDOW") {
            config.llm.context_window = context_window
                .trim()
                .parse()
                .context("CYPHER_CONTEXT_WINDOW must be a positive integer")?;
        }
        if let Some(root) = env_value("CYPHER_ROOT") {
            config.workspace.root = root.into();
        }
        if let Some(sandbox_mode) = env_value("CYPHER_SANDBOX_MODE") {
            config.workspace.sandbox_mode = SandboxMode::parse(&sandbox_mode)?;
        }

        if let Some(base_url) = overrides.base_url {
            config.llm.base_url = base_url;
        }
        if let Some(model) = overrides.model {
            config.llm.model = model;
        }
        if let Some(context_window) = overrides.context_window {
            config.llm.context_window = context_window;
        }
        if let Some(root) = overrides.root {
            config.workspace.root = root;
        }
        if let Some(max_iterations) = overrides.max_iterations {
            config.agent.max_iterations = max_iterations;
        }
        if let Some(command_timeout) = overrides.command_timeout {
            config.workspace.command_timeout = command_timeout;
        }
        if overrides.confirm_commands {
            config.agent.confirm_commands = true;
        }
        if let Some(sandbox_mode) = overrides.sandbox_mode {
            config.workspace.sandbox_mode = sandbox_mode;
        }

        config.validate()?;
        Ok(config)
    }

    fn validate(&mut self) -> Result<()> {
        if self.llm.model.trim().is_empty() {
            bail!("set llm.model in the config file or pass --model");
        }
        crate::llm::chat_completions::endpoint(&self.llm.base_url)?;
        if self.agent.max_iterations == 0 || self.agent.max_history_bytes == Some(0) {
            bail!("agent.max_iterations and agent.max_history_bytes must be positive");
        }
        if self.llm.idle_timeout == 0 || self.llm.context_window == 0 {
            bail!("llm.idle_timeout and llm.context_window must be positive");
        }
        if self.workspace.command_timeout == 0
            || self.workspace.max_command_timeout == 0
            || self.workspace.max_tool_output_bytes == 0
        {
            bail!("workspace command timeouts and output limit must be positive");
        }
        self.workspace.root = self.workspace.root.canonicalize().with_context(|| {
            format!(
                "workspace root does not exist: {}",
                self.workspace.root.display()
            )
        })?;
        if !self.workspace.root.is_dir() {
            bail!("workspace root must be a directory");
        }
        self.llm.api_key = self.llm.api_key.take().filter(|key| !key.trim().is_empty());
        Ok(())
    }
}

fn normalize_blank_api_key(contents: &str) -> Cow<'_, str> {
    let is_blank_api_key = |line: &str| {
        let Some((key, value)) = line.split_once('=') else {
            return false;
        };
        let value = value.split_once('#').map_or(value, |(value, _)| value);
        key.trim() == "api_key" && value.trim().is_empty()
    };
    if !contents.lines().any(is_blank_api_key) {
        return Cow::Borrowed(contents);
    }

    Cow::Owned(
        contents
            .lines()
            .map(|line| {
                if is_blank_api_key(line) {
                    let (key, value) = line.split_once('=').unwrap();
                    let comment = value
                        .split_once('#')
                        .map(|(_, comment)| format!(" #{comment}"))
                        .unwrap_or_default();
                    format!("{key}= \"\"{comment}")
                } else {
                    line.to_owned()
                }
            })
            .collect::<Vec<_>>()
            .join("\n"),
    )
}

fn executable_config_path(executable: &Path) -> Option<PathBuf> {
    let config = executable.parent()?.join("config.toml");
    config.is_file().then_some(config)
}

fn default_path(var: impl Fn(&str) -> Option<OsString>) -> Option<PathBuf> {
    #[cfg(windows)]
    let base = var("APPDATA").map(PathBuf::from);
    #[cfg(not(windows))]
    let base = var("XDG_CONFIG_HOME")
        .map(PathBuf::from)
        .filter(|path| path.is_absolute())
        .or_else(|| var("HOME").map(|home| PathBuf::from(home).join(".config")));
    base.filter(|base| base.is_absolute())
        .map(|base| base.join("cypher").join("cypher.toml"))
}

#[cfg(test)]
mod tests {
    use std::fs;
    use std::path::Path;

    use super::{default_path, executable_config_path, Config, Overrides};
    use crate::test_support::TempWorkspace;

    #[test]
    fn requires_a_model_and_valid_limits() {
        assert!(Config::parse_with_env("", Overrides::default(), |_| None).is_err());
        let invalid = "[llm]\nmodel = 'local'\n[agent]\nmax_iterations = 0\n";
        assert!(Config::parse_with_env(invalid, Overrides::default(), |_| None).is_err());
        let invalid = "[llm]\nmodel = 'local'\nidle_timeout = 0\n";
        assert!(Config::parse_with_env(invalid, Overrides::default(), |_| None).is_err());
        let invalid = "[llm]\nmodel = 'local'\n[agent]\nmax_history_bytes = 0\n";
        assert!(Config::parse_with_env(invalid, Overrides::default(), |_| None).is_err());
        let invalid = "[llm]\nmodel = 'local'\n[workspace]\nmax_command_timeout = 0\n";
        assert!(Config::parse_with_env(invalid, Overrides::default(), |_| None).is_err());
    }

    #[test]
    fn default_configuration_lives_in_the_user_config_directory() {
        #[cfg(windows)]
        let (name, base) = ("APPDATA", r"C:\Users\someone\AppData\Roaming");
        #[cfg(not(windows))]
        let (name, base) = ("HOME", "/home/someone");
        let path = default_path(|key| (key == name).then(|| base.into())).unwrap();
        assert!(path.starts_with(base), "{}", path.display());
        assert!(path.ends_with(Path::new("cypher").join("cypher.toml")));
        assert!(default_path(|_| Some(".".into())).is_none());
        assert!(default_path(|_| None).is_none());
    }

    #[test]
    fn finds_config_next_to_the_executable() {
        let temp = TempWorkspace::new();
        let executable = temp.0.join("cypher");
        let config = temp.0.join("config.toml");

        assert!(executable_config_path(&executable).is_none());
        fs::write(&config, "[llm]\nmodel = 'local'\n").unwrap();
        assert_eq!(executable_config_path(&executable), Some(config));
    }

    #[test]
    fn cli_overrides_environment_and_toml() {
        let file = "[llm]\nmodel = 'file'\nbase_url = 'http://localhost:8080/v1'\napi_key = 'file-secret'\ncontext_window = 64000\n";
        let overrides = Overrides {
            model: Some("cli".to_owned()),
            context_window: Some(262_144),
            ..Overrides::default()
        };
        let config = Config::parse_with_env(file, overrides, |name| match name {
            "CYPHER_MODEL" => Some("environment".to_owned()),
            "CYPHER_API_KEY" => Some("environment-secret".to_owned()),
            "CYPHER_CONTEXT_WINDOW" => Some("128000".to_owned()),
            _ => None,
        })
        .expect("valid configuration");
        assert_eq!(config.llm.model, "cli");
        assert_eq!(config.llm.api_key.as_deref(), Some("environment-secret"));
        assert_eq!(config.llm.context_window, 262_144);
        assert!(config.workspace.root.is_absolute());
    }

    #[test]
    fn env_context_window_overrides_toml_and_rejects_invalid_values() {
        let file = "[llm]\nmodel = 'file'\ncontext_window = 64000\n";
        let config = Config::parse_with_env(file, Overrides::default(), |name| match name {
            "CYPHER_CONTEXT_WINDOW" => Some("131072".to_owned()),
            _ => None,
        })
        .expect("valid configuration");
        assert_eq!(config.llm.context_window, 131_072);

        assert!(
            Config::parse_with_env(file, Overrides::default(), |name| match name {
                "CYPHER_CONTEXT_WINDOW" => Some("0".to_owned()),
                _ => None,
            })
            .is_err()
        );
        assert!(
            Config::parse_with_env(file, Overrides::default(), |name| match name {
                "CYPHER_CONTEXT_WINDOW" => Some("abc".to_owned()),
                _ => None,
            })
            .is_err()
        );
    }

    #[test]
    fn empty_key_is_not_sent() {
        for contents in [
            "[llm]\nmodel = 'local'\napi_key = ''\n",
            "[llm]\nmodel = 'local'\napi_key =\n",
            "[llm]\nmodel = 'local'\napi_key = # no key required\n",
            "[llm]\nmodel = 'local'\n",
        ] {
            let config = Config::parse_with_env(contents, Overrides::default(), |_| None)
                .expect("valid configuration");
            assert!(config.llm.api_key.is_none());
        }
    }

    #[test]
    fn rejects_credentials_in_base_url_without_echoing_them() {
        let error = Config::parse_with_env(
            "[llm]\nmodel = 'local'\nbase_url = 'https://user:a-secret@example.test/v1'\n",
            Overrides::default(),
            |_| None,
        )
        .err()
        .expect("embedded credentials must be rejected");
        assert!(error.to_string().contains("credentials"));
        assert!(!error.to_string().contains("a-secret"));
    }

    #[test]
    fn rejects_unknown_configuration_fields() {
        let result = Config::parse_with_env(
            "[llm]\nmodel = 'local'\n[workspace]\nmax_tool_ouput_bytes = 10\n",
            Overrides::default(),
            |_| None,
        );
        assert!(
            result.is_err(),
            "misspelled limits must not silently use defaults"
        );
    }

    #[test]
    fn mode_and_presets_follow_precedence_and_defaults() {
        use super::{AgentMode, DEFAULT_CHAT_SYSTEM_PROMPT};

        let cfg = Config::parse_with_env(
            "[llm]\nmodel = 'local'\n",
            Overrides {
                mode: Some(AgentMode::Chat),
                ..Overrides::default()
            },
            |_| None,
        )
        .unwrap();
        assert_eq!(cfg.agent.mode, AgentMode::Chat);
        assert_eq!(cfg.agent.system_prompt, DEFAULT_CHAT_SYSTEM_PROMPT);

        let toml = "[llm]\nmodel = 'local'\n[presets.prose]\nmode = 'chat'\nsystem_prompt = 'Write vividly.'\n";
        let cfg = Config::parse_with_env(
            toml,
            Overrides {
                preset: Some("prose".into()),
                ..Overrides::default()
            },
            |name| (name == "CYPHER_MODE").then(|| "agent".into()),
        )
        .unwrap();
        assert_eq!(cfg.agent.mode, AgentMode::Agent);
        assert_eq!(cfg.agent.system_prompt, "Write vividly.");

        let cfg_err = Config::parse_with_env(
            toml,
            Overrides {
                preset: Some("missing".into()),
                ..Overrides::default()
            },
            |_| None,
        );
        assert!(cfg_err.is_err());
    }

    #[test]
    fn max_history_bytes_defaults_to_none_and_accepts_positive_override() {
        let default_cfg =
            Config::parse_with_env("[llm]\nmodel = 'local'\n", Overrides::default(), |_| None)
                .unwrap();
        assert_eq!(default_cfg.agent.max_history_bytes, None);

        let override_cfg = Config::parse_with_env(
            "[llm]\nmodel = 'local'\n[agent]\nmax_history_bytes = 65536\n",
            Overrides::default(),
            |_| None,
        )
        .unwrap();
        assert_eq!(override_cfg.agent.max_history_bytes, Some(65_536));
    }

    #[test]
    fn theme_follows_precedence_no_color_and_rejects_invalid_values() {
        use super::ThemeName;

        assert_eq!(ThemeName::parse("default").unwrap(), ThemeName::Default);
        assert_eq!(ThemeName::parse(" DARK ").unwrap(), ThemeName::Dark);
        assert_eq!(ThemeName::parse("light").unwrap(), ThemeName::Light);
        assert_eq!(
            ThemeName::parse("High-Contrast").unwrap(),
            ThemeName::HighContrast
        );
        assert!(ThemeName::parse("sepia").is_err());

        let base = "[llm]\nmodel = 'local'\n";
        let cfg = Config::parse_with_env(base, Overrides::default(), |_| None).unwrap();
        assert_eq!(cfg.ui.theme, ThemeName::Default);

        // Empty NO_COLOR is ignored per no-color.org.
        let cfg = Config::parse_with_env(base, Overrides::default(), |name| {
            (name == "NO_COLOR").then(String::new)
        })
        .unwrap();
        assert_eq!(cfg.ui.theme, ThemeName::Default);

        let cfg = Config::parse_with_env(base, Overrides::default(), |name| {
            (name == "NO_COLOR").then(|| "1".to_owned())
        })
        .unwrap();
        assert_eq!(cfg.ui.theme, ThemeName::HighContrast);

        // TOML overrides NO_COLOR.
        let with_toml = "[llm]\nmodel = 'local'\n[ui]\ntheme = 'light'\n";
        let cfg = Config::parse_with_env(with_toml, Overrides::default(), |name| {
            (name == "NO_COLOR").then(|| "1".to_owned())
        })
        .unwrap();
        assert_eq!(cfg.ui.theme, ThemeName::Light);

        // CYPHER_THEME overrides TOML.
        let cfg = Config::parse_with_env(with_toml, Overrides::default(), |name| match name {
            "NO_COLOR" => Some("1".to_owned()),
            "CYPHER_THEME" => Some("dark".to_owned()),
            _ => None,
        })
        .unwrap();
        assert_eq!(cfg.ui.theme, ThemeName::Dark);

        // CLI overrides CYPHER_THEME.
        let cfg = Config::parse_with_env(
            with_toml,
            Overrides {
                theme: Some(ThemeName::Default),
                ..Overrides::default()
            },
            |name| match name {
                "CYPHER_THEME" => Some("dark".to_owned()),
                _ => None,
            },
        )
        .unwrap();
        assert_eq!(cfg.ui.theme, ThemeName::Default);

        // Invalid CYPHER_THEME and unknown [ui] fields are rejected.
        assert!(Config::parse_with_env(base, Overrides::default(), |name| {
            (name == "CYPHER_THEME").then(|| "neon".to_owned())
        })
        .is_err());
        assert!(Config::parse_with_env(
            "[llm]\nmodel = 'local'\n[ui]\nthme = 'dark'\n",
            Overrides::default(),
            |_| None
        )
        .is_err());
    }
}
