//! Pipeline keys a renderer has used, kept per title and as one union of
//! all titles, in small text files (one hex key per line under a header
//! naming the key set and its format).

use super::{PipeKey, write_atomic};
use std::collections::HashSet;
use std::path::{Path, PathBuf};

/// Most keys one file keeps (games use a few dozen; the union of a whole
/// library stays far below this).
const MAX_KEYS: usize = 4096;

/// One file's keys in first-use order.
struct Set<K> {
    order: Vec<K>,
    has: HashSet<K>,
    dirty: bool,
}

impl<K: PipeKey> Set<K> {
    fn new() -> Self {
        Set {
            order: Vec::new(),
            has: HashSet::new(),
            dirty: false,
        }
    }

    fn add(&mut self, k: K) -> bool {
        if self.order.len() >= MAX_KEYS || !self.has.insert(k) {
            return false;
        }
        self.order.push(k);
        true
    }
}

/// The recorded keys of one renderer (`name`) in `dir`; without a dir
/// everything stays in memory.
pub struct KeyLog<K: PipeKey> {
    dir: Option<PathBuf>,
    name: String,
    title: Option<String>,
    global: Set<K>,
    titled: Set<K>,
}

fn header(name: &str, format: u32) -> String {
    format!("pipeline-keys {name} {format}")
}

/// A file name for a title id: letters, digits, '-' and '_' kept, the
/// rest hex-escaped.
fn file_stem(title: &str) -> String {
    let mut s = String::new();
    for c in title.chars() {
        if c.is_ascii_alphanumeric() || c == '-' || c == '_' {
            s.push(c);
        } else {
            for b in c.to_string().bytes() {
                s.push_str(&format!("%{b:02X}"));
            }
        }
    }
    if s.is_empty() { "_".into() } else { s }
}

fn hex(b: &[u8]) -> String {
    b.iter().map(|x| format!("{x:02x}")).collect()
}

fn unhex(s: &str) -> Option<Vec<u8>> {
    let s = s.trim();
    if s.len() % 2 != 0 || !s.is_ascii() {
        return None;
    }
    (0..s.len())
        .step_by(2)
        .map(|i| u8::from_str_radix(&s[i..i + 2], 16).ok())
        .collect()
}

impl<K: PipeKey> KeyLog<K> {
    /// The log of renderer `name` in `dir` (None: memory only), with the
    /// union of every title's keys loaded.
    pub fn new(dir: Option<PathBuf>, name: &str) -> Self {
        let mut log = KeyLog {
            dir,
            name: name.into(),
            title: None,
            global: Set::new(),
            titled: Set::new(),
        };
        if let Some(p) = log.global_path() {
            for k in log.read(&p) {
                log.global.add(k);
            }
        }
        log
    }

    fn global_path(&self) -> Option<PathBuf> {
        self.dir.as_ref().map(|d| d.join("global.keys"))
    }

    fn title_path(&self) -> Option<PathBuf> {
        let t = self.title.as_ref()?;
        Some(
            self.dir
                .as_ref()?
                .join("titles")
                .join(format!("{}.keys", file_stem(t))),
        )
    }

    /// The keys in file `p` (none when it is missing, of another key set
    /// or format; unreadable lines are skipped).
    fn read(&self, p: &Path) -> Vec<K> {
        let Ok(text) = std::fs::read_to_string(p) else {
            return Vec::new();
        };
        let mut lines = text.lines();
        if lines.next().map(str::trim) != Some(header(&self.name, K::FORMAT).as_str()) {
            return Vec::new();
        }
        lines
            .filter_map(|l| K::decode(&unhex(l)?))
            .take(MAX_KEYS)
            .collect()
    }

    /// Switches to `title` (None: no title file), loading its keys.
    /// Unsaved keys of the previous title are written first.
    pub fn set_title(&mut self, title: Option<&str>) {
        let _ = self.save();
        self.title = title.map(Into::into);
        self.titled = Set::new();
        if let Some(p) = self.title_path() {
            for k in self.read(&p) {
                self.titled.add(k);
            }
        }
    }

    pub fn title(&self) -> Option<&str> {
        self.title.as_deref()
    }

    /// The current title's keys, in first-use order.
    pub fn title_keys(&self) -> &[K] {
        &self.titled.order
    }

    /// Every title's keys (the union), in first-use order.
    pub fn global_keys(&self) -> &[K] {
        &self.global.order
    }

    /// Notes a key in use; true when it was new to the title or the union.
    pub fn record(&mut self, k: K) -> bool {
        let mut new = false;
        if self.global.add(k) {
            self.global.dirty = true;
            new = true;
        }
        if self.title.is_some() && self.titled.add(k) {
            self.titled.dirty = true;
            new = true;
        }
        new
    }

    /// Keys recorded since the last `save`.
    pub fn dirty(&self) -> bool {
        self.global.dirty || self.titled.dirty
    }

    /// Writes the changed files (merged with what is on disk, so two
    /// processes recording at once lose nothing). A no-op without a dir.
    pub fn save(&mut self) -> std::io::Result<()> {
        if self.global.dirty {
            if let Some(p) = self.global_path() {
                self.write(&p, Kind::Global)?;
            }
            self.global.dirty = false;
        }
        if self.titled.dirty {
            if let Some(p) = self.title_path() {
                self.write(&p, Kind::Title)?;
            }
            self.titled.dirty = false;
        }
        Ok(())
    }

    fn write(&mut self, p: &Path, kind: Kind) -> std::io::Result<()> {
        let on_disk = self.read(p);
        let set = match kind {
            Kind::Global => &mut self.global,
            Kind::Title => &mut self.titled,
        };
        for k in on_disk {
            set.add(k);
        }
        let mut text = header(&self.name, K::FORMAT);
        text.push('\n');
        let mut b = Vec::new();
        for k in &set.order {
            b.clear();
            k.encode(&mut b);
            text.push_str(&hex(&b));
            text.push('\n');
        }
        write_atomic(p, text.as_bytes())
    }
}

enum Kind {
    Global,
    Title,
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    /// A test key: (attachment, state).
    #[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
    pub struct K2(pub u8, pub u16);

    impl PipeKey for K2 {
        const FORMAT: u32 = 7;
        fn encode(&self, out: &mut Vec<u8>) {
            out.push(self.0);
            out.extend_from_slice(&self.1.to_le_bytes());
        }
        fn decode(b: &[u8]) -> Option<Self> {
            (b.len() == 3).then(|| K2(b[0], u16::from_le_bytes([b[1], b[2]])))
        }
        fn distance(&self, o: &Self) -> Option<u32> {
            (self.0 == o.0).then(|| (self.1 ^ o.1).count_ones())
        }
    }

    pub fn temp_dir(tag: &str) -> PathBuf {
        use std::sync::atomic::{AtomicU32, Ordering};
        static N: AtomicU32 = AtomicU32::new(0);
        std::env::temp_dir().join(format!(
            "hostgpu-{tag}-{}-{}",
            std::process::id(),
            N.fetch_add(1, Ordering::Relaxed)
        ))
    }

    #[test]
    fn recorded_keys_reload_per_title_and_as_a_union() {
        let d = temp_dir("keylog");
        let mut log = KeyLog::<K2>::new(Some(d.clone()), "test");
        assert!(log.global_keys().is_empty());
        log.set_title(Some("0004000000033500"));
        assert!(log.record(K2(1, 5)));
        assert!(log.record(K2(0, 9)));
        assert!(!log.record(K2(1, 5)), "already recorded");
        log.save().unwrap();
        log.set_title(Some("other/game"));
        assert!(log.title_keys().is_empty());
        assert!(log.record(K2(1, 5)), "new to this title");
        log.record(K2(2, 1));
        log.save().unwrap();

        let mut again = KeyLog::<K2>::new(Some(d.clone()), "test");
        assert_eq!(again.global_keys(), &[K2(1, 5), K2(0, 9), K2(2, 1)]);
        again.set_title(Some("0004000000033500"));
        assert_eq!(again.title_keys(), &[K2(1, 5), K2(0, 9)]);
        again.set_title(Some("other/game"));
        assert_eq!(again.title_keys(), &[K2(1, 5), K2(2, 1)]);

        // Another key set's (or format's) file is not read.
        let other = KeyLog::<K2>::new(Some(d.clone()), "test2");
        assert!(other.global_keys().is_empty());
        let _ = std::fs::remove_dir_all(&d);
    }

    #[test]
    fn concurrent_logs_merge_and_bad_lines_are_skipped() {
        let d = temp_dir("keymerge");
        let mut a = KeyLog::<K2>::new(Some(d.clone()), "t");
        let mut b = KeyLog::<K2>::new(Some(d.clone()), "t");
        a.record(K2(0, 1));
        b.record(K2(0, 2));
        a.save().unwrap();
        b.save().unwrap();
        let p = d.join("global.keys");
        let mut text = std::fs::read_to_string(&p).unwrap();
        text.push_str("zz\n0102\n\n");
        std::fs::write(&p, text).unwrap();
        let c = KeyLog::<K2>::new(Some(d.clone()), "t");
        let mut keys = c.global_keys().to_vec();
        keys.sort_by_key(|k| k.1);
        assert_eq!(keys, vec![K2(0, 1), K2(0, 2)]);
        let _ = std::fs::remove_dir_all(&d);
    }

    #[test]
    fn without_a_dir_keys_stay_in_memory() {
        let mut log = KeyLog::<K2>::new(None, "t");
        log.set_title(Some("x"));
        assert!(log.record(K2(0, 1)));
        assert!(log.dirty());
        log.save().unwrap();
        assert!(!log.dirty());
        assert_eq!(log.title_keys(), &[K2(0, 1)]);
    }

    #[test]
    fn title_file_names_are_safe() {
        assert_eq!(file_stem("0004000000033500"), "0004000000033500");
        assert_eq!(file_stem("../x"), "%2E%2E%2Fx");
        assert_eq!(file_stem(""), "_");
    }
}
