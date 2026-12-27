use std::{
    cell::Cell,
    collections::VecDeque,
    fs::{self, File},
    io::{self, Write},
    path::PathBuf,
    sync::{Arc, Mutex},
};

use log::{Level, Log, Metadata, Record};
use thiserror::Error;

pub use log::LevelFilter;

#[derive(Error, Debug)]
pub enum LoggingError {
    #[error("opening log file {path}: {source}")]
    File { path: PathBuf, source: io::Error },

    #[error(transparent)]
    Init(#[from] log::SetLoggerError),
}

pub struct LogConfig {
    pub level: LevelFilter,
    /// Every record is also appended here; parent directories are created.
    pub file: Option<PathBuf>,
    /// Number of recent lines kept in memory for in-game consoles. `0` keeps none.
    pub history: usize,
}

impl Default for LogConfig {
    fn default() -> Self {
        Self { level: LevelFilter::Info, file: None, history: 0 }
    }
}

/// The most recent log lines, shared with the logger.
#[derive(Clone)]
pub struct LogHistory {
    lines: Arc<Mutex<VecDeque<String>>>,
    capacity: usize,
}

impl LogHistory {
    fn new(capacity: usize) -> Self {
        Self { lines: Arc::new(Mutex::new(VecDeque::with_capacity(capacity))), capacity }
    }

    fn push(&self, line: &str) {
        if self.capacity == 0 {
            return;
        }
        let mut lines = self.lines.lock().expect("log history poisoned");
        if lines.len() == self.capacity {
            lines.pop_front();
        }
        lines.push_back(line.to_string());
    }

    pub fn snapshot(&self) -> Vec<String> {
        self.lines.lock().expect("log history poisoned").iter().cloned().collect()
    }
}

struct TeeWriter {
    file: Option<File>,
    history: LogHistory,
}

impl Write for TeeWriter {
    fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
        io::stderr().write_all(buf)?;
        if let Some(file) = &mut self.file {
            file.write_all(buf)?;
        }
        for line in String::from_utf8_lossy(buf).lines().filter(|l| !l.is_empty()) {
            self.history.push(line);
        }
        Ok(buf.len())
    }

    fn flush(&mut self) -> io::Result<()> {
        if let Some(file) = &mut self.file {
            file.flush()?;
        }
        io::stderr().flush()
    }
}

/// Module through which wgpu logs what the Vulkan loader and the validation layers report.
const VULKAN: &str = "wgpu_hal::vulkan::instance";

thread_local! {
    static LOADER_MESSAGE: Cell<bool> = const { Cell::new(false) };
}

/// Takes the Vulkan loader's own messages down to debug level: they are about other programs'
/// overlays on the machine (missing files, old versions), not the engine. Validation errors, from
/// the same module, still pass.
struct QuietLoader(env_logger::Logger);

impl QuietLoader {
    fn hides(&self, record: &Record) -> bool {
        if record.target() != VULKAN || self.0.enabled(&Metadata::builder().target(VULKAN).level(Level::Debug).build()) {
            return false;
        }
        let text = record.args().to_string();
        // A message's objects follow it as a record of their own.
        if text.starts_with("\tobjects:") {
            return LOADER_MESSAGE.get();
        }
        let loader = text.contains("[Loader Message (");
        LOADER_MESSAGE.set(loader);
        loader
    }
}

impl Log for QuietLoader {
    fn enabled(&self, metadata: &Metadata) -> bool {
        self.0.enabled(metadata)
    }

    fn log(&self, record: &Record) {
        if self.0.matches(record) && !self.hides(record) {
            self.0.log(record);
        }
    }

    fn flush(&self) {
        self.0.flush();
    }
}

/// Installs the global logger: stderr, plus the optional file and in-memory history.
/// `RUST_LOG` still overrides `config.level`.
pub fn init(config: LogConfig) -> Result<LogHistory, LoggingError> {
    let file = match &config.file {
        Some(path) => {
            let open = || {
                if let Some(dir) = path.parent() {
                    fs::create_dir_all(dir)?;
                }
                File::create(path)
            };
            Some(open().map_err(|source| LoggingError::File { path: path.clone(), source })?)
        }
        None => None,
    };

    let history = LogHistory::new(config.history);
    let logger = env_logger::builder()
        .filter_level(config.level)
        .format_source_path(true)
        .format_level(true)
        .format_timestamp_millis()
        .parse_default_env()
        .target(env_logger::Target::Pipe(Box::new(TeeWriter { file, history: history.clone() })))
        .build();
    let level = logger.filter();
    log::set_boxed_logger(Box::new(QuietLoader(logger)))?;
    log::set_max_level(level);
    Ok(history)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_the_vulkan_loaders_messages_are_hidden_until_debug() {
        let logger = |level| QuietLoader(env_logger::builder().filter_level(level).build());
        let hides = |logger: &QuietLoader, target: &str, text: &str| {
            logger.hides(&Record::builder().target(target).level(Level::Error).args(format_args!("{text}")).build())
        };
        let loader = "GENERAL [Loader Message (0x0)]\n\tloader_get_json: Failed to open JSON file";
        let validation = "VALIDATION [VUID-vkCmdDraw-None-02721 (0x1)]\n\tout of bounds";
        let objects = "\tobjects: (type: INSTANCE, hndl: 0x1, name: ?)";
        let info = logger(LevelFilter::Info);
        assert!(hides(&info, VULKAN, loader) && hides(&info, VULKAN, objects));
        assert!(!hides(&info, VULKAN, validation) && !hides(&info, VULKAN, objects), "a validation error keeps its objects");
        assert!(!hides(&info, "game", loader));
        assert!(!hides(&logger(LevelFilter::Debug), VULKAN, loader));
    }
}
