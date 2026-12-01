/*! Structured Zero-Dependency `tracing::Subscriber` (`Pretty` Console and Single-Line `Json`) */

use std::collections::BTreeMap;
use std::fmt;
use std::sync::atomic::{AtomicU8, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

use tracing::field::{Field, Visit};
use tracing::span::{Attributes, Id, Record};
use tracing::{Event, Level, Metadata, Subscriber};

/** Output encoding for structured `tracing` events. */
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LogFormat {
    Pretty = 0,
    Json = 1,
}

static ACTIVE_MAX_LEVEL: AtomicU8 = AtomicU8::new(3); /* INFO */
static ACTIVE_FORMAT: AtomicU8 = AtomicU8::new(0); /* Pretty */
static SUBSCRIBER_INSTALLED: AtomicU8 = AtomicU8::new(0);

fn level_to_u8(level: Level) -> u8 {
    match level {
        Level::ERROR => 1,
        Level::WARN => 2,
        Level::INFO => 3,
        Level::DEBUG => 4,
        Level::TRACE => 5,
    }
}

/** Parses a textual log level (`trace`/`debug`/`info`/`warn`/`error`), honoring `RUST_LOG` fallback. */
pub fn parse_log_level(raw: &str) -> Level {
    let trimmed = raw.trim();
    if trimmed.is_empty()
        && let Ok(env_raw) = std::env::var("RUST_LOG")
    {
        return parse_log_level(&env_raw);
    }
    if trimmed.eq_ignore_ascii_case("trace") {
        Level::TRACE
    } else if trimmed.eq_ignore_ascii_case("debug") {
        Level::DEBUG
    } else if trimmed.eq_ignore_ascii_case("warn") || trimmed.eq_ignore_ascii_case("warning") {
        Level::WARN
    } else if trimmed.eq_ignore_ascii_case("error") || trimmed.eq_ignore_ascii_case("err") {
        Level::ERROR
    } else {
        Level::INFO
    }
}

/** Installs or updates the global structured logging subscriber (idempotent across calls). */
pub fn init_logging(max_level: Level, format: LogFormat) {
    let effective_level = std::env::var("RUST_LOG")
        .ok()
        .filter(|s| !s.trim().is_empty())
        .map_or(max_level, |s| parse_log_level(&s));
    ACTIVE_MAX_LEVEL.store(level_to_u8(effective_level), Ordering::Relaxed);
    ACTIVE_FORMAT.store(format as u8, Ordering::Relaxed);
    if SUBSCRIBER_INSTALLED
        .compare_exchange(0, 1, Ordering::AcqRel, Ordering::Acquire)
        .is_ok()
    {
        let _ = tracing::subscriber::set_global_default(StructuredSubscriber);
    }
}

struct StructuredSubscriber;

#[derive(Default)]
struct FieldRecorder {
    message: String,
    fields: BTreeMap<&'static str, serde_json::Value>,
}

impl Visit for FieldRecorder {
    fn record_str(&mut self, field: &Field, value: &str) {
        if field.name() == "message" {
            self.message = value.to_string();
        } else {
            self.fields
                .insert(field.name(), serde_json::Value::String(value.to_string()));
        }
    }

    fn record_bool(&mut self, field: &Field, value: bool) {
        self.fields
            .insert(field.name(), serde_json::Value::Bool(value));
    }

    fn record_i64(&mut self, field: &Field, value: i64) {
        self.fields
            .insert(field.name(), serde_json::Value::from(value));
    }

    fn record_u64(&mut self, field: &Field, value: u64) {
        self.fields
            .insert(field.name(), serde_json::Value::from(value));
    }

    fn record_f64(&mut self, field: &Field, value: f64) {
        self.fields
            .insert(field.name(), serde_json::Value::from(value));
    }

    fn record_debug(&mut self, field: &Field, value: &dyn fmt::Debug) {
        let rendered = format!("{value:?}");
        if field.name() == "message" {
            self.message = rendered;
        } else {
            self.fields
                .insert(field.name(), serde_json::Value::String(rendered));
        }
    }
}

impl Subscriber for StructuredSubscriber {
    fn enabled(&self, metadata: &Metadata<'_>) -> bool {
        level_to_u8(*metadata.level()) <= ACTIVE_MAX_LEVEL.load(Ordering::Relaxed)
    }

    fn new_span(&self, _span: &Attributes<'_>) -> Id {
        Id::from_u64(1)
    }

    fn record(&self, _span: &Id, _values: &Record<'_>) {}

    fn record_follows_from(&self, _span: &Id, _follows: &Id) {}

    fn event(&self, event: &Event<'_>) {
        let meta = event.metadata();
        if !self.enabled(meta) {
            return;
        }
        let mut recorder = FieldRecorder::default();
        event.record(&mut recorder);

        let is_json = ACTIVE_FORMAT.load(Ordering::Relaxed) == LogFormat::Json as u8;
        if is_json {
            let ts_ms = SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .map_or(0u128, |d| d.as_millis());
            let mut obj = serde_json::Map::new();
            obj.insert("ts_ms".to_string(), serde_json::Value::from(ts_ms as u64));
            obj.insert(
                "level".to_string(),
                serde_json::Value::String(meta.level().as_str().to_string()),
            );
            obj.insert(
                "target".to_string(),
                serde_json::Value::String(meta.target().to_string()),
            );
            obj.insert(
                "message".to_string(),
                serde_json::Value::String(recorder.message),
            );
            for (k, v) in recorder.fields {
                obj.insert(k.to_string(), v);
            }
            println!("{}", serde_json::Value::Object(obj));
        } else {
            let mut line = format!("[{} {}] {}", meta.level(), meta.target(), recorder.message);
            for (k, v) in &recorder.fields {
                match v {
                    serde_json::Value::String(s) => {
                        line.push_str(&format!(" {k}={s}"));
                    }
                    _ => {
                        line.push_str(&format!(" {k}={v}"));
                    }
                }
            }
            if *meta.level() == Level::ERROR || *meta.level() == Level::WARN {
                eprintln!("{line}");
            } else {
                println!("{line}");
            }
        }
    }

    fn enter(&self, _span: &Id) {}

    fn exit(&self, _span: &Id) {}
}
