//! Read only the ordered, reviewed batches from tools/prepare_novel_txt.py.
//! Source TXT files, URLs and the mixed listening sample are never read here.
use super::{materials, scenes};
use crate::validate_turn;
use serde::Deserialize;
use std::{collections::BTreeSet, fs, io::Read, path::Path};

// Each batch also has materials::scan's 512 KiB limit and per-file limits.
const MAX_BATCHES: usize = 64;
const MAX_GROUPS: usize = 65_536;

#[derive(Deserialize)]
struct Inventory {
    books: Vec<Book>,
    batches: Vec<Batch>,
}

#[derive(Deserialize)]
struct Book {
    file: String,
    author: Option<String>,
    groups: usize,
    lines: Option<usize>,
}

#[derive(Deserialize)]
struct Batch {
    part: String,
    groups: usize,
}

fn plain_dir(path: &Path) -> Result<(), String> {
    let meta = fs::symlink_metadata(path).map_err(|e| format!("{}: {e}", path.display()))?;
    #[cfg(windows)]
    {
        use std::os::windows::fs::MetadataExt;
        if meta.file_attributes() & 0x400 != 0 {
            return Err("--novels 不接受重解析点".into());
        }
    }
    if !meta.is_dir() {
        return Err("--novels 需要独立的本地目录".into());
    }
    Ok(())
}

fn inventory(root: &Path) -> Result<Inventory, String> {
    let mut bytes = vec![];
    materials::regular_file(&root.join("inventory.json"))
        .and_then(|f| f.take(materials::FILE_BYTES + 1).read_to_end(&mut bytes))
        .map_err(|e| format!("--novels inventory.json: {e}"))?;
    if bytes.len() as u64 > materials::FILE_BYTES {
        return Err("--novels 清单过大".into());
    }
    let inv: Inventory =
        serde_json::from_slice(&bytes).map_err(|e| format!("--novels inventory.json: {e}"))?;
    if inv.books.is_empty()
        || inv.books.len() > inv.batches.len()
        || inv.batches.len() > MAX_BATCHES
    {
        return Err("--novels 书目或批次数量无效".into());
    }
    Ok(inv)
}

fn title(file: &str) -> Result<&str, String> {
    let stem = file
        .strip_suffix(".txt")
        .ok_or("--novels 需要 TXT 文件名")?;
    let name = match stem.split_once('_') {
        Some((prefix, name))
            if !prefix.is_empty() && prefix.bytes().all(|b| b.is_ascii_digit()) =>
        {
            name
        }
        _ => stem,
    };
    if name.contains(['/', '\\', ':']) || scenes::blocked(name) || validate_turn(name).is_err() {
        return Err("--novels 书名无效".into());
    }
    Ok(name)
}

fn read_batch(batches: &Path, part: &str, groups: usize) -> Result<scenes::Catalog, String> {
    let (files, errors) =
        scenes::scan(&batches.join(part)).map_err(|e| format!("--novels {part}: {e}"))?;
    // The exporter numbers at most eight pages from zero. Lexical order in
    // the snapshot is consequently also the original page order.
    if errors != 0
        || !(1..=8).contains(&files.len())
        || files
            .keys()
            .enumerate()
            .any(|(n, name)| *name != format!("{part}-{n}.json"))
    {
        return Err(format!("--novels {part} 分页缺失、命名错误或超限"));
    }
    let catalog = scenes::Catalog::from_files(&files);
    if catalog.invalid != 0 || catalog.passages.len() != groups {
        return Err(format!("--novels {part} 段落缺失或内容无效"));
    }
    Ok(catalog)
}

pub(super) fn separate(root: &Path, other_sources: [Option<&Path>; 3]) -> Result<(), String> {
    let root = root.canonicalize().map_err(|e| e.to_string())?;
    if other_sources
        .into_iter()
        .flatten()
        .any(|p| p.canonicalize().is_ok_and(|p| p.starts_with(&root)))
    {
        return Err("--novels 目录不能兼作倾听或对话示范来源".into());
    }
    Ok(())
}

pub(super) fn load(
    root: &Path,
    mut index: impl FnMut(&str, &str, &[&[String]]) -> Result<(), String>,
) -> Result<(), String> {
    plain_dir(root)?;
    let batches = root.join("batches");
    plain_dir(&batches)?;
    let inv = inventory(root)?;
    let mut pending = inv.batches.into_iter();
    let mut budget = MAX_GROUPS;
    let mut titles = BTreeSet::new();
    for (i, book) in inv.books.iter().enumerate() {
        let name = title(&book.file)?;
        let author = book.author.as_deref().unwrap_or_default();
        if !titles.insert(name)
            || (!author.is_empty() && (scenes::blocked(author) || validate_turn(author).is_err()))
        {
            return Err("--novels 书名重复或作者无效".into());
        }
        if !(1..=budget).contains(&book.groups) {
            return Err("--novels 书目段落数无效或超限".into());
        }
        budget -= book.groups;
        let mut remaining = book.groups;
        let mut lines = 0;
        let mut number = 1;
        while remaining > 0 {
            // Construct paths exclusively from local counters, never from
            // names supplied by inventory.json.
            let part = format!("book{:02}-{number:02}", i + 1);
            let batch = pending.next().ok_or("--novels 批次缺失")?;
            if batch.part != part || !(1..=remaining).contains(&batch.groups) {
                return Err(format!("--novels 需要按顺序提供完整的 {part}"));
            }
            let catalog = read_batch(&batches, &part, batch.groups)?;
            let groups = catalog.lines();
            lines += groups.iter().map(|g| g.len()).sum::<usize>();
            index(name, author, &groups)?;
            remaining -= batch.groups;
            number += 1;
        }
        if book.lines.is_some_and(|n| n != lines) {
            return Err("--novels 书目句数与清单不符".into());
        }
    }
    if pending.next().is_some() {
        return Err("--novels 存在多余批次".into());
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;

    const INVENTORY: &str = r#"{
        "books":[{"file":"96_小镇_春天.txt","author":"小麦","groups":3,"lines":6},
                 {"file":"山里的雨.txt","groups":1}],
        "batches":[{"part":"book01-01","groups":2},{"part":"book01-02","groups":1},
                   {"part":"book02-01","groups":1}],
        "mixed":["ignored.json"]
    }"#;

    struct Fixture(PathBuf);
    impl Fixture {
        fn new(name: &str) -> Self {
            let tmp = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tmp");
            fs::create_dir_all(&tmp).unwrap();
            let root = tmp.join(format!("readchat-novels-{name}-{}", std::process::id()));
            fs::create_dir(&root).unwrap();
            fs::write(root.join("inventory.json"), INVENTORY).unwrap();
            for (page, text) in [
                ("book01-01-1", "乙"),
                ("book01-01-0", "甲"),
                ("book01-02-0", "丙"),
                ("book02-01-0", "丁"),
            ] {
                let dir = root.join("batches").join(&page[..9]);
                fs::create_dir_all(&dir).unwrap();
                fs::write(
                    dir.join(format!("{page}.json")),
                    format!(r#"[["{text}","春风吹来了。"]]"#),
                )
                .unwrap();
            }
            Self(root)
        }

        fn rejected(&self) -> bool {
            load(&self.0, |_, _, _| Ok(())).is_err()
        }
    }
    impl Drop for Fixture {
        fn drop(&mut self) {
            fs::remove_dir_all(&self.0).unwrap();
        }
    }

    #[test]
    fn titles_and_pages_follow_book_order_across_batches() {
        let fixture = Fixture::new("ordered");
        let mut seen = vec![];
        load(&fixture.0, |name, author, groups| {
            seen.push((
                name.to_owned(),
                author.to_owned(),
                groups.iter().map(|g| g[0].as_str()).collect::<String>(),
            ));
            Ok(())
        })
        .unwrap();
        assert_eq!(
            seen,
            [
                ("小镇_春天".into(), "小麦".into(), "甲乙".into()),
                ("小镇_春天".into(), "小麦".into(), "丙".into()),
                ("山里的雨".into(), "".into(), "丁".into()),
            ]
        );
        let part = fixture.0.join("batches/book01-01");
        assert!(separate(&fixture.0, [Some(&part), None, None]).is_err());
    }

    #[test]
    fn a_title_appears_once_across_batches_and_the_index_is_reused() {
        use crate::reading::{Reader, host::Sources};

        let fixture = Fixture::new("shelf");
        fs::write(
            fixture.0.join("reader.json"),
            serde_json::to_vec(&Reader::default()).unwrap(),
        )
        .unwrap();
        let host = Sources {
            state: fixture.0.clone(),
            book: None,
            feed: None,
            listening: None,
            novels: Some(fixture.0.clone()),
        }
        .load()
        .unwrap();
        // The second work contains only a held-out group.
        assert_eq!(host.titles(), ["小镇_春天"]);
        fs::remove_file(fixture.0.join("inventory.json")).unwrap();
        assert_eq!(host.reader().unwrap().novels.titles(), host.titles());
    }

    #[test]
    fn rejects_escapes_missing_or_unreviewed_pages_and_excess_size() {
        let fixture = Fixture::new("invalid");
        let inventory = fixture.0.join("inventory.json");
        for invalid in [
            INVENTORY.replace("book01-01", "../escape"),
            INVENTORY.replace("96_小镇_春天", "x/escape"),
            INVENTORY.replace("book01-02", "book01-03"),
            INVENTORY.replace(r#""groups":2"#, r#""groups":1"#),
            INVENTORY.replace(r#""lines":6"#, r#""lines":7"#),
            INVENTORY.replace(r#""groups":3"#, r#""groups":65537"#),
            INVENTORY.to_owned() + &" ".repeat(materials::FILE_BYTES as usize),
        ] {
            fs::write(&inventory, invalid).unwrap();
            assert!(fixture.rejected());
        }
        fs::write(&inventory, INVENTORY).unwrap();
        let page = fixture.0.join("batches/book01-01/book01-01-0.json");
        fs::write(&page, r#"[["/open https://example.org","不能当成指令"]]"#).unwrap();
        assert!(fixture.rejected());
        fs::remove_file(&page).unwrap();
        assert!(fixture.rejected());
    }

    #[cfg(unix)]
    #[test]
    fn rejects_symlinked_batch_parent() {
        let fixture = Fixture::new("links");
        let path = fixture.0.join("batches");
        fs::rename(&path, fixture.0.join("elsewhere")).unwrap();
        std::os::unix::fs::symlink("elsewhere", path).unwrap();
        assert!(fixture.rejected());
    }
}
