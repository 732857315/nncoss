//! Bounded non-recursive inputs shared by the persistent host and the read-only CLI.
use nncoss_encoder::validate_turn;
use std::{
    collections::BTreeMap,
    fs::{self, File, OpenOptions},
    io::{self, Read},
    path::Path,
};

pub const FILE_BYTES: u64 = 64 * 1024;
const TOTAL_BYTES: u64 = 512 * 1024;
type Snapshot = BTreeMap<String, Vec<u8>>;

pub fn live_dialogues(dir: &Path, base: &[Vec<String>]) -> Vec<Vec<String>> {
    match scan(dir) {
        Ok((files, _)) => merged(&files, base).0,
        Err(_) => base.to_vec(),
    }
}

pub fn merged(files: &Snapshot, base: &[Vec<String>]) -> (Vec<Vec<String>>, Vec<String>, usize) {
    let mut dialogues = Vec::new();
    let mut names = Vec::new();
    let mut errors = 0;
    for (name, bytes) in files {
        if !name.to_ascii_lowercase().ends_with(".json") {
            continue;
        }
        let bytes = bytes.strip_prefix(&[0xef, 0xbb, 0xbf]).unwrap_or(bytes);
        let Ok(records) = serde_json::from_slice::<Vec<Vec<String>>>(bytes) else {
            errors += 1;
            continue;
        };
        // A single demonstration may be paired with another file or the original book.
        if records.is_empty()
            || records.len() + dialogues.len() > 512
            || records
                .iter()
                .any(|r| !(2..=5).contains(&r.len()) || r.iter().any(|s| validate_turn(s).is_err()))
        {
            errors += 1;
            continue;
        }
        names.push(name.clone());
        dialogues.extend(records);
    }
    // Preserve a usable pair from the original book if live examples saturate the budget.
    dialogues.truncate(512 - base.len().min(2));
    dialogues.extend(base.iter().take(512 - dialogues.len()).cloned());
    (dialogues, names, errors)
}

fn metadata(path: &Path) -> io::Result<fs::Metadata> {
    let meta = fs::symlink_metadata(path)?;
    #[cfg(windows)]
    {
        use std::os::windows::fs::MetadataExt;
        if meta.file_attributes() & 0x400 != 0 {
            return Err(io::Error::other("reparse point"));
        }
    }
    if meta.is_symlink() {
        return Err(io::Error::other("symbolic link"));
    }
    Ok(meta)
}

pub fn regular_file(path: &Path) -> io::Result<File> {
    if !metadata(path)?.is_file() {
        return Err(io::Error::other("not a regular file"));
    }
    let mut opts = OpenOptions::new();
    opts.read(true);
    // Refuse a link substituted between the metadata check and open.
    #[cfg(windows)]
    {
        use std::os::windows::fs::OpenOptionsExt;
        opts.custom_flags(0x0020_0000); // FILE_FLAG_OPEN_REPARSE_POINT
    }
    #[cfg(any(target_os = "macos", target_os = "linux"))]
    {
        use std::os::unix::fs::OpenOptionsExt;
        #[cfg(target_os = "macos")]
        opts.custom_flags(0x100 | 0x04); // O_NOFOLLOW | O_NONBLOCK
        #[cfg(target_os = "linux")]
        opts.custom_flags(0x20000 | 0x800);
    }
    let file = opts.open(path)?;
    if !file.metadata()?.is_file() {
        return Err(io::Error::other("not a regular file"));
    }
    Ok(file)
}

pub fn scan(dir: &Path) -> io::Result<(Snapshot, usize)> {
    if !metadata(dir)?.is_dir() {
        return Err(io::Error::other("invalid feed directory"));
    }
    let mut paths = Vec::new();
    let mut errors = 0;
    for (index, entry) in fs::read_dir(dir)?.enumerate() {
        if index >= 256 {
            errors += 1;
            break;
        }
        let Ok(entry) = entry else {
            errors += 1;
            continue;
        };
        let path = entry.path();
        if path
            .extension()
            .and_then(|ext| ext.to_str())
            .is_some_and(|ext| ext.eq_ignore_ascii_case("txt") || ext.eq_ignore_ascii_case("json"))
        {
            paths.push(path);
        }
    }
    paths.sort();
    errors += paths.len().saturating_sub(64);
    let mut files = BTreeMap::new();
    let mut remaining = TOTAL_BYTES;
    for path in paths.into_iter().take(64) {
        let mut bytes = Vec::new();
        let limit = remaining.min(FILE_BYTES);
        if regular_file(&path)
            .and_then(|f| {
                if f.metadata()?.len() > limit {
                    return Err(io::Error::other("feed byte budget exceeded"));
                }
                f.take(limit + 1).read_to_end(&mut bytes)
            })
            .is_err()
            || bytes.len() as u64 > limit
        {
            errors += 1;
            continue;
        }
        remaining -= bytes.len() as u64;
        if let Some(name) = path.file_name().and_then(|s| s.to_str()) {
            files.insert(name.to_owned(), bytes);
        } else {
            errors += 1;
        }
    }
    Ok((files, errors))
}
