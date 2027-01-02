//! Local reader snapshots and external knowledge shared by native hosts.
//! The host supplies these paths. They are never read from a chat message.
use super::{Reader, relay};
use serde::de::DeserializeOwned;
use std::{
    io::Read,
    path::{Path, PathBuf},
    sync::Arc,
};

pub mod materials;
mod novels;
pub mod scenes;

#[derive(Clone, Debug)]
pub struct Sources {
    pub state: PathBuf,
    pub book: Option<PathBuf>,
    pub feed: Option<PathBuf>,
    pub listening: Option<PathBuf>,
    pub novels: Option<PathBuf>,
}

/// The external index and optional frozen expression model are shared.
/// Every conversation gets its own encoder snapshot and decoder KV state.
pub struct Library {
    state: PathBuf,
    base: Vec<Vec<String>>,
    feed: Option<PathBuf>,
    scenes: Arc<relay::Library>,
    novels: Arc<relay::narrative::Shelf>,
    surface: Option<Arc<super::surface::Surface>>,
    semantic: Option<Arc<super::semantic::Semantic>>,
    joint: Option<Arc<super::joint::Joint>>,
}

impl Sources {
    pub fn load(&self) -> Result<Library, String> {
        let mut reader = load_reader(&self.state)?;
        load_surface(&mut reader, &self.state)?;
        let base = load_materials(
            &mut reader,
            self.book.as_deref(),
            self.feed.as_deref(),
            self.listening.as_deref(),
            self.novels.as_deref(),
        )?;
        Ok(Library {
            state: self.state.clone(),
            base,
            feed: self.feed.clone(),
            scenes: reader.library,
            novels: reader.novels,
            surface: reader.surface,
            semantic: reader.semantic,
            joint: reader.joint,
        })
    }
}

impl Library {
    pub fn joint_gpu(&self) -> Option<bool> {
        self.joint.as_ref().map(|model| model.gpu())
    }
    pub fn has_surface(&self) -> bool {
        self.surface.is_some()
    }

    /// Normalized titles with at least one available passage, in shelf order.
    pub fn titles(&self) -> Vec<String> {
        self.novels.titles()
    }

    /// Take a new snapshot when a conversation starts. A missing or broken
    /// checkpoint must not silently replace the model with default weights.
    pub fn reader(&self) -> Result<Reader, String> {
        let mut reader = load_reader(&self.state)?;
        reader.library = self.scenes.clone();
        reader.novels = self.novels.clone();
        reader.surface = self.surface.clone();
        reader.semantic = self.semantic.clone();
        reader.joint = self.joint.clone();
        Ok(reader)
    }

    pub fn examples(&self) -> Vec<Vec<String>> {
        match &self.feed {
            Some(dir) => materials::live_dialogues(dir, &self.base),
            None => self.base.clone(),
        }
    }
}

fn read_bytes(path: &Path, limit: u64) -> Result<Vec<u8>, String> {
    let mut bytes = Vec::new();
    materials::regular_file(path)
        .and_then(|f| f.take(limit + 1).read_to_end(&mut bytes))
        .map_err(|e| format!("{}: {e}", path.display()))?;
    if bytes.len() as u64 > limit {
        return Err(format!("{} 超过 {limit} 字节", path.display()));
    }
    Ok(bytes)
}

fn read_json<T: DeserializeOwned>(path: &Path, limit: u64) -> Result<T, String> {
    serde_json::from_slice(&read_bytes(path, limit)?)
        .map_err(|e| format!("{}: {e}", path.display()))
}

/// An absent directory keeps legacy readers working. An incomplete install
/// is an error, never an implicit switch to unconditioned decoding.
pub fn load_surface(reader: &mut Reader, dir: &Path) -> Result<(), String> {
    reader.joint = super::joint::Joint::open(dir)?;
    let base = dir.join("encoder.base");
    match base.symlink_metadata() {
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => (),
        Ok(meta) if meta.is_file() => {
            reader.semantic = Some(Arc::new(super::semantic::Semantic::open(&base)?));
        }
        _ => return Err(format!("无法读取编码器底座 {}", base.display())),
    }
    let path = dir.join("surface");
    match path.symlink_metadata() {
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(()),
        Ok(info) if info.is_dir() => (),
        _ => return Err(format!("无法读取表达模型目录 {}", path.display())),
    }
    reader.attach_surface(
        &read_bytes(&path.join("alphabet.json"), 131072)?,
        &read_bytes(&path.join("weights.nncossllm"), 1048576)?,
    )
}

pub fn load_reader(dir: &Path) -> Result<Reader, String> {
    let reader: Reader = read_json(&dir.join("reader.json"), 1024 * 1024)?;
    reader.validate()?;
    Ok(reader)
}

/// Attach the external knowledge to a fresh reader, returning the base
/// dialogue demonstrations. Frozen evaluations skip this step entirely.
pub fn load_materials(
    reader: &mut Reader,
    book: Option<&Path>,
    feed: Option<&Path>,
    listening: Option<&Path>,
    novels: Option<&Path>,
) -> Result<Vec<Vec<String>>, String> {
    if let Some(dir) = novels {
        novels::separate(dir, [listening, feed, book])?;
    }
    if let Some(dir) = listening {
        scenes::separate(dir, feed, book)?;
        let (files, _) = scenes::scan(dir).map_err(|e| format!("{}: {e}", dir.display()))?;
        let catalog = scenes::Catalog::from_files(&files);
        reader.set_scenes(&catalog.lines())?;
    }
    if let Some(dir) = novels {
        novels::load(dir, |title, author, groups| {
            reader.index_novel(title, author, groups)
        })?;
    }
    let Some(path) = book else {
        return Ok(Vec::new());
    };
    let examples: Vec<Vec<String>> = read_json(path, 512 * 1024)?;
    if examples.len() > 512
        || examples.iter().any(|turns| {
            !(2..=5).contains(&turns.len())
                || turns.iter().any(|s| crate::validate_turn(s).is_err())
        })
    {
        return Err(format!("{} 对话示范格式无效或超限", path.display()));
    }
    Ok(examples)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;

    #[test]
    fn sessions_share_indexes_but_reload_weights_and_live_dialogues() {
        let tmp = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tmp");
        fs::create_dir_all(&tmp).unwrap();
        let dir = tmp.join(format!("reader-host-{}", std::process::id()));
        fs::create_dir(&dir).unwrap();
        let snapshot = dir.join("reader.json");
        let book = dir.join("book.json");
        let feed = dir.join("feed");
        fs::create_dir(&feed).unwrap();
        fs::write(&book, r#"[["门外有谁？","小河。"]]"#).unwrap();
        let paths = Sources {
            state: dir.clone(),
            book: Some(book),
            feed: Some(feed.clone()),
            listening: None,
            novels: None,
        };
        assert!(paths.load().is_err());
        fs::write(&snapshot, serde_json::to_vec(&Reader::default()).unwrap()).unwrap();
        let host = paths.load().unwrap();
        assert!(host.titles().is_empty());
        assert!(!host.has_surface());
        fs::create_dir(dir.join("surface")).unwrap();
        assert!(paths.load().is_err());
        let first = host.reader().unwrap();
        assert_eq!(host.examples().len(), 1);
        fs::write(feed.join("new.json"), r#"[["今天晴天吗？","下雨。"]]"#).unwrap();
        assert_eq!(host.examples().len(), 2);
        let newer = Reader {
            storyteller: Some(crate::Brain::storyteller()),
            ..Reader::default()
        };
        fs::write(&snapshot, serde_json::to_vec(&newer).unwrap()).unwrap();
        let second = host.reader().unwrap();
        assert!(first.storyteller.is_none());
        assert_eq!(second.storyteller, newer.storyteller);
        assert!(Arc::ptr_eq(&first.library, &second.library));
        assert!(Arc::ptr_eq(&first.novels, &second.novels));
        fs::write(&snapshot, b"{}").unwrap();
        assert!(host.reader().is_err());
        assert!(second.validate().is_ok());
        fs::remove_dir_all(&dir).unwrap();
    }
}
