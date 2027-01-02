//! A single writer owns this directory. A new checkpoint replaces only the older slot.
use serde::{Deserialize, Serialize, de::DeserializeOwned};
use std::{
    cell::Cell,
    fs::{self, File, OpenOptions},
    io::{self, Write},
    path::{Path, PathBuf},
};

const SLOTS: [&str; 2] = ["checkpoint-0.json", "checkpoint-1.json"];
const LOG_BYTES: u64 = 1024 * 1024;

pub struct Store {
    root: PathBuf,
    log_dir: PathBuf,
    _lock: File,
    generation: Cell<Option<u64>>,
}

fn rename(from: &Path, to: &Path) -> io::Result<()> {
    // A Windows reader may briefly hold the destination without FILE_SHARE_DELETE.
    #[cfg(windows)]
    for delay_ms in [5, 10, 20, 40, 80] {
        match fs::rename(from, to) {
            Err(e) if matches!(e.raw_os_error(), Some(5 | 32 | 33)) => {
                std::thread::sleep(std::time::Duration::from_millis(delay_ms));
            }
            result => return result,
        }
    }
    fs::rename(from, to)
}

#[derive(Serialize, Deserialize)]
struct Checkpoint {
    generation: u64,
    checksum: u64,
    data: String,
}

// FNV-1a over the exact stored bytes, independent of map iteration and float formatting.
fn checksum(generation: u64, data: &str) -> u64 {
    generation
        .to_le_bytes()
        .into_iter()
        .chain(data.bytes())
        .fold(0xcbf29ce484222325, |h, b| {
            (h ^ u64::from(b)).wrapping_mul(0x100000001b3)
        })
}

fn decode<T: DeserializeOwned>(bytes: &[u8], slot: usize) -> Result<(u64, T), String> {
    let c: Checkpoint = serde_json::from_slice(bytes).map_err(|e| e.to_string())?;
    if c.generation == 0
        || c.generation % 2 != slot as u64
        || checksum(c.generation, &c.data) != c.checksum
    {
        return Err("invalid checkpoint generation or checksum".into());
    }
    let value = serde_json::from_str(&c.data).map_err(|e| e.to_string())?;
    Ok((c.generation, value))
}

impl Store {
    pub fn open(root: &Path) -> Result<Self, String> {
        fs::create_dir_all(root).map_err(|e| format!("{}: {e}", root.display()))?;
        let path = root.join("habitat.lock");
        let mut options = OpenOptions::new();
        options.read(true).write(true).create(true).truncate(false);
        // File::try_lock requires Rust 1.89. These locks die with the process.
        #[cfg(windows)]
        {
            use std::os::windows::fs::OpenOptionsExt;
            options.share_mode(0);
        }
        #[cfg(target_os = "macos")]
        {
            use std::os::unix::fs::OpenOptionsExt;
            const O_EXLOCK: i32 = 0x20;
            const O_NONBLOCK: i32 = 0x04;
            options.custom_flags(O_EXLOCK | O_NONBLOCK);
        }
        // On other targets a crash leaves a marker for manual inspection.
        #[cfg(not(any(windows, target_os = "macos")))]
        options.create_new(true);
        let lock = options
            .open(&path)
            .map_err(|e| format!("cannot lock {}: {e}", path.display()))?;
        let empty = SLOTS
            .iter()
            .all(|name| matches!(root.join(name).try_exists(), Ok(false)));
        Ok(Self {
            root: root.to_owned(),
            log_dir: root.to_owned(),
            _lock: lock,
            generation: Cell::new(empty.then_some(0)),
        })
    }

    pub fn records(&mut self, dir: &Path) -> Result<(), String> {
        fs::create_dir_all(dir).map_err(|e| format!("{}: {e}", dir.display()))?;
        self.log_dir = dir.to_owned();
        Ok(())
    }

    pub fn load<T: DeserializeOwned>(&self) -> Result<Option<T>, String> {
        self.generation.set(None);
        let mut best = None;
        let mut invalid = Vec::new();
        for (slot, name) in SLOTS.iter().enumerate() {
            let path = self.root.join(name);
            let bytes = match fs::read(&path) {
                Ok(bytes) => bytes,
                Err(e) if e.kind() == io::ErrorKind::NotFound => continue,
                Err(e) => return Err(format!("{}: {e}", path.display())),
            };
            match decode(&bytes, slot) {
                Ok((n, state)) if best.as_ref().is_none_or(|&(last, _)| n > last) => {
                    best = Some((n, state));
                }
                Ok(_) => {}
                Err(e) => invalid.push(format!("{}: {e}", path.display())),
            }
        }
        if let Some((n, state)) = best {
            for error in invalid {
                eprintln!("{error}, recovering generation {n}");
            }
            self.generation.set(Some(n));
            Ok(Some(state))
        } else if invalid.is_empty() {
            self.generation.set(Some(0));
            Ok(None)
        } else {
            Err(invalid.join(", "))
        }
    }

    pub fn save<T: Serialize>(&mut self, value: &T) -> Result<(), String> {
        let last = self.generation.get().ok_or("load before saving")?;
        let generation = last
            .checked_add(1)
            .ok_or("checkpoint generation overflow")?;
        let data = serde_json::to_string(value).map_err(|e| e.to_string())?;
        let checkpoint = Checkpoint {
            generation,
            checksum: checksum(generation, &data),
            data,
        };
        self.replace(SLOTS[(generation % 2) as usize], &checkpoint)?;
        self.generation.set(Some(generation));
        Ok(())
    }

    pub fn status(&self, value: &impl Serialize) -> Result<(), String> {
        self.replace("status.json", value)
    }

    pub fn reader(&self, value: &impl Serialize) -> Result<(), String> {
        self.replace("reader.json", value)
    }

    fn replace(&self, name: &str, value: &impl Serialize) -> Result<(), String> {
        let path = self.root.join(name);
        let tmp = path.with_extension("tmp");
        let bytes = serde_json::to_vec(value).map_err(|e| e.to_string())?;
        let write = || -> io::Result<()> {
            let mut file = File::create(&tmp)?;
            file.write_all(&bytes)?;
            file.sync_all()?;
            drop(file);
            rename(&tmp, &path)?;
            #[cfg(unix)]
            File::open(&self.root)?.sync_all()?;
            Ok(())
        };
        write().map_err(|e| format!("{}: {e}", path.display()))
    }

    pub fn log(&self, value: &impl Serialize) -> Result<(), String> {
        self.append("events", value)
    }

    pub fn log_reading(&self, value: &impl Serialize) -> Result<(), String> {
        self.append("reading", value)
    }

    fn append(&self, name: &str, value: &impl Serialize) -> Result<(), String> {
        let mut line = serde_json::to_vec(value).map_err(|e| e.to_string())?;
        line.push(b'\n');
        if line.len() as u64 > LOG_BYTES {
            return Err("event exceeds log size limit".into());
        }
        let path = self.log_dir.join(format!("{name}.jsonl"));
        let append = || -> io::Result<()> {
            match fs::metadata(&path) {
                Ok(info) if info.len() > LOG_BYTES - line.len() as u64 => {
                    rename(&path, &self.log_dir.join(format!("{name}.previous.jsonl")))?;
                }
                Err(e) if e.kind() != io::ErrorKind::NotFound => return Err(e),
                _ => {}
            }
            OpenOptions::new()
                .create(true)
                .append(true)
                .open(&path)?
                .write_all(&line)
        };
        append().map_err(|e| format!("{}: {e}", path.display()))
    }
}

#[cfg(not(any(windows, target_os = "macos")))]
impl Drop for Store {
    fn drop(&mut self) {
        let _ = fs::remove_file(self.root.join("habitat.lock"));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    struct TestDir(PathBuf);

    impl TestDir {
        fn new(name: &str) -> Self {
            let tmp = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tmp");
            fs::create_dir_all(&tmp).unwrap();
            let path = tmp.join(format!("habitat-store-{name}-{}", std::process::id()));
            fs::create_dir(&path).unwrap();
            Self(path)
        }
    }

    impl Drop for TestDir {
        fn drop(&mut self) {
            fs::remove_dir_all(&self.0).unwrap();
        }
    }

    #[test]
    fn lock_and_recover_last_good_generation() {
        let dir = TestDir::new("checkpoint");
        let mut store = Store::open(&dir.0).unwrap();
        assert!(Store::open(&dir.0).is_err());
        assert_eq!(store.load::<u64>().unwrap(), None);
        store.save(&10).unwrap();
        store.save(&20).unwrap();
        drop(store);

        let mut store = Store::open(&dir.0).unwrap();
        assert!(store.save(&0).is_err());
        assert_eq!(store.load::<u64>().unwrap(), Some(20));
        let path = dir.0.join(SLOTS[0]);
        let mut damaged: Checkpoint = serde_json::from_slice(&fs::read(&path).unwrap()).unwrap();
        damaged.data = "21".into();
        fs::write(&path, serde_json::to_vec(&damaged).unwrap()).unwrap();
        assert_eq!(store.load::<u64>().unwrap(), Some(10));
        store.save(&30).unwrap();
        assert_eq!(store.load::<u64>().unwrap(), Some(30));
        for name in SLOTS {
            fs::write(dir.0.join(name), b"{").unwrap();
        }
        assert!(store.load::<u64>().is_err());
        assert!(store.save(&0).is_err());
    }

    #[test]
    fn publish_status_and_rotate_log_at_record_boundaries() {
        let dir = TestDir::new("log");
        let mut store = Store::open(&dir.0).unwrap();
        store.log(&0).unwrap();
        let logs = dir.0.join("records");
        store.records(&logs).unwrap();
        store.save(&7).unwrap();
        assert!(dir.0.join(SLOTS[1]).is_file());
        store.status(&1).unwrap();
        store.status(&2).unwrap();
        assert_eq!(fs::read(dir.0.join("status.json")).unwrap(), b"2");
        store.reader(&[1, 2]).unwrap();
        store.reader(&[3]).unwrap();
        assert_eq!(fs::read(dir.0.join("reader.json")).unwrap(), b"[3]");
        let max_event = "x".repeat(LOG_BYTES as usize - 3);
        for _ in 0..2 {
            store.log(&max_event).unwrap();
        }
        store.log(&3).unwrap();
        assert!(store.log(&format!("{max_event}x")).is_err());
        let prev = fs::read(logs.join("events.previous.jsonl")).unwrap();
        assert_eq!(prev.len() as u64, LOG_BYTES);
        assert_eq!(serde_json::from_slice::<String>(&prev).unwrap(), max_event);
        store.log_reading(&max_event).unwrap();
        store.log_reading(&4).unwrap();
        assert_eq!(fs::read(logs.join("reading.previous.jsonl")).unwrap(), prev);
        assert_eq!(fs::read(logs.join("reading.jsonl")).unwrap(), b"4\n");
        assert_eq!(fs::read(logs.join("events.jsonl")).unwrap(), b"3\n");
        assert_eq!(fs::read(dir.0.join("events.jsonl")).unwrap(), b"0\n");
    }
}
