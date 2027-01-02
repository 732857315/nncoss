use super::*;

#[test]
fn surface_cannot_choose_another_scene_or_drop_evidence() {
    let passage = |i, text: &str, base: Option<&str>, key: &str| {
        (
            (
                i,
                Draft {
                    text: text.to_owned(),
                    before: base.map(str::to_owned),
                    row: [0; 8],
                    seen: Keys::new(),
                    origin: None,
                    sources: 1,
                    kind: "excerpt",
                },
                false,
            ),
            Keys::from([key.to_owned()]),
        )
    };
    let choices = [
        passage(0, "原句", None, "甲"),
        passage(0, "改述", Some("原句"), "甲"),
        passage(1, "异组", Some("原句"), "甲"),
        passage(0, "缺失", Some("原句"), "乙"),
        passage(0, "另一句", None, "甲"),
        passage(0, "改述", Some("原句"), "甲"),
    ];
    assert_eq!(same_passage(&choices, 1), [1, 0]);
    assert_eq!(same_passage(&choices, 4), [4]);
}

// Select the split by the production scene ID, without assuming a particular
// hash for any of the examples or bypassing the public indexing path.
fn scene(first: &str, audit: bool) -> Vec<String> {
    (1..=256)
        .map(|n| vec![first.to_owned(), format!("桌上的本子翻到了第{n}页。")])
        .find(|g| scene_id(g).is_multiple_of(5) == audit)
        .unwrap()
}

#[test]
fn withheld_groups_supply_neither_search_terms_nor_replies() {
    let mut reader = Reader::default();
    let hidden = scene("雪鹭把一颗白色石子藏进草丛。", true);
    let kept = scene("青舟沿着河岸驶入了远处的码头。", false);
    reader.index_novel("云间书", "池晚", &[&hidden]).unwrap();
    let mut thread = Thread::default();
    assert!(
        thread
            .discuss(&reader, "《云间书》里的雪鹭呢？", &Device::Cpu, false)
            .unwrap()
            .is_none()
    );
    reader.index_novel("云间书", "池晚", &[&kept]).unwrap();
    let v = &reader.novels.0[0];
    assert_eq!(v.frequency("雪鹭"), 0);
    assert_eq!(v.frequency("青舟"), 1);
    assert_eq!(v.groups, [kept]);
    let t = thread
        .discuss(&reader, "《云间书》讲了什么？", &Device::Cpu, false)
        .unwrap()
        .unwrap();
    assert_eq!(t.expression.unwrap()["group"], 2);
    assert!(!t.reply.unwrap().contains("雪鹭"));
}

#[test]
fn switching_books_resets_positions_and_unknown_citation_clears_the_thread() {
    let mut reader = Reader::default();
    let river = scene("穿过松林就能看见青色的小河。", false);
    let kite = scene("邻家的小孩正试着放飞一只纸鸢。", false);
    reader.index_novel("松林记", "阿宁", &[&river]).unwrap();
    reader.index_novel("纸鸢集", "阿月", &[&kite]).unwrap();
    let mut thread = Thread::default();
    for title in ["松林记", "纸鸢集", "松林记"] {
        let t = thread
            .discuss(
                &reader,
                &format!("再讲讲《{title}》。"),
                &Device::Cpu,
                false,
            )
            .unwrap()
            .unwrap();
        assert_eq!(t.expression.unwrap()["title"], title);
        assert_eq!(thread.visited, [0]);
        assert!(!thread.previous.is_empty());
    }
    assert!(
        thread
            .discuss(&reader, "《从未上架》的故事呢？", &Device::Cpu, false)
            .unwrap()
            .is_none()
    );
    assert!(thread.book.is_none());
    assert!(thread.visited.is_empty() && thread.topic.is_empty() && thread.previous.is_empty());
}

#[test]
fn restoring_reader_requires_explicitly_reindexing_external_books() {
    let mut reader = Reader::default();
    let before = serde_json::to_value(&reader).unwrap();
    let g = scene("小溪绕过南门前的石桥向东流去。", false);
    reader.index_novel("溪桥录", "柳川", &[&g]).unwrap();
    let saved = serde_json::to_value(&reader).unwrap();
    assert_eq!(before, saved);
    let restored: Reader = serde_json::from_value(saved).unwrap();
    assert!(restored.novels.0.is_empty());
    assert!(
        Thread::default()
            .discuss(&restored, "《溪桥录》", &Device::Cpu, false)
            .unwrap()
            .is_none()
    );
}

#[test]
fn every_new_boundary_needs_two_non_holdout_groups() {
    let mut reader = Reader::default();
    let original = tokens("今夜纸舟靠岸。");
    let rendered = "今夜木舟靠岸。";
    assert!(witnessed(&reader.novels, "今夜纸舟靠岸。", &original));
    // The replacement itself is frequent. Its left boundary occurs twice
    // in just one visible group, and once in a withheld group.
    let a = scene("木舟顺流而下，木舟渐行渐远。", false);
    let b = scene("那只木舟停在桥边。", false);
    let c = scene("昨夜木船归来，昨夜木桥落雪。", false);
    let hidden = scene("那一夜木窗透出了灯光。", true);
    reader
        .index_novel("岸边", "明月", &[&a, &b, &c, &hidden])
        .unwrap();
    assert_eq!(reader.novels.0[0].frequency("夜木"), 1);
    assert!(!witnessed(&reader.novels, rendered, &original));
    let extra = scene("入夜木楼的窗子亮了起来。", false);
    reader.index_novel("岸边", "明月", &[&extra]).unwrap();
    assert!(witnessed(&reader.novels, rendered, &original));
    assert!(!witnessed(&reader.novels, "今夜木舟离岸。", &original));
}

#[test]
fn a_comparison_needs_two_examples_and_a_second_link() {
    let mut reader = Reader::default();
    let a = scene("后来知道雨停了，小齐才“安心”睡下。", false);
    let b = scene("消息传回来，大家终于“安心”了。", false);
    let passage = "妹妹知道姐姐到家才安心。";
    reader.set_scenes(&[&a]).unwrap();
    let check = |r: &Reader, s: &str, used: &Keys| r.library.perspectives.compare(r, &[s], used);
    assert!(check(&reader, passage, &Keys::new()).is_none());
    reader.set_scenes(&[&a, &b]).unwrap();
    let (term, q) = check(&reader, passage, &Keys::new()).unwrap();
    assert!(q.contains("妹妹") && q.contains("小齐"));
    assert!(check(&reader, passage, &Keys::from([term])).is_none());
    assert!(check(&reader, "风平浪静，渔民安心地出海了。", &Keys::new()).is_none());
    assert!(check(&reader, "「妹妹知道姐姐到家才安心。」", &Keys::new()).is_none());
}

#[test]
fn a_follow_up_can_use_unseen_evidence_from_the_same_group() {
    let mut reader = Reader::default();
    let g = scene("墨云和白露一同出门修补了围墙。", false);
    reader.index_novel("小镇记", "", &[&g]).unwrap();
    let mut thread = Thread {
        book: Some(0),
        topic: tokens("墨云"),
        previous: tokens(&g[0]),
        read: tokens(&g[0]),
        visited: vec![0],
        ..Default::default()
    };
    let t = thread
        .discuss(&reader, "两人出门修补围墙？", &Device::Cpu, false)
        .unwrap()
        .unwrap();
    assert_eq!(t.reply.as_deref(), Some(g[1].as_str()));
    assert_eq!(thread.visited, [0]);
    assert!(
        thread
            .discuss(&reader, "明天的天气好吗？", &Device::Cpu, false)
            .unwrap()
            .is_none()
    );
    assert!(thread.book.is_none());
}

#[test]
fn a_common_extension_needs_more_than_accidental_cooccurrence() {
    let v = Volume {
        groups: vec![vec![]; 20],
        terms: BTreeMap::from([
            ("主题".into(), vec![2, 3, 4, 5]),
            ("常见".into(), (0..20).collect()),
            ("交集".into(), vec![2, 3, 6]),
            ("偶遇".into(), vec![3]),
        ]),
        ..Default::default()
    };
    let topic = tokens("主题");
    assert!(v.associated("交集", &topic));
    assert!(!v.associated("常见", &topic));
    assert!(!v.associated("偶遇", &topic));
}

#[test]
fn keep_competing_interpretations_but_not_a_strict_loss_of_query_evidence() {
    let mut choices = vec![
        (0, tokens("纸船")),
        (1, tokens("纸船。春雨。")),
        (2, tokens("纸船。晚霞。")),
        (3, tokens("春雨。纸船。")),
        (4, tokens("晚霞。小河。纸船。")),
    ];
    preserve_evidence(&mut choices);
    assert_eq!(choices.iter().map(|c| c.0).collect::<Vec<_>>(), [1, 3, 4]);
    let mut tied = vec![(0, Keys::new()), (1, Keys::new())];
    preserve_evidence(&mut tied);
    assert_eq!(tied.len(), 2);
}

#[test]
fn the_edge_of_a_name_does_not_establish_a_topic() {
    let masked = without_topic("屋里小春雨担心什么", &tokens("小春雨"));
    let extra = residual(&masked, &tokens("什么"));
    assert!(extra.contains("担心"));
    assert!(!extra.contains("里小") && !extra.contains("雨担"));
}

#[test]
fn one_incidental_match_across_books_does_not_force_a_quote() {
    let mut reader = Reader::default();
    let a = scene("海棠问小岚你看过那本新书吗？", false);
    let b = scene("小岚趁雨停的时候跑出了院子。", false);
    let c = scene("你看远处的树林里升起了炊烟。", false);
    reader.index_novel("雨记", "", &[&a, &b]).unwrap();
    reader.index_novel("山村", "", &[&c]).unwrap();
    assert!(reader.novels.widespread("你看"));
    assert!(!reader.novels.widespread("小岚"));
    let turn = Thread::default()
        .discuss(&reader, "《雨记》你看，小岚？", &Device::Cpu, false)
        .unwrap()
        .unwrap();
    let meta = turn.expression.unwrap();
    assert_eq!(meta["subsets"], 0);
    assert!(meta["alternatives"].as_u64().unwrap() >= 2);
}

#[test]
fn a_specific_followup_can_zoom_in_on_a_previously_quoted_detail() {
    let mut reader = Reader::default();
    let g = scene("阿冬独自在小院等了两个钟头。", false);
    reader.index_novel("雪夜", "", &[&g]).unwrap();
    let mut thread = Thread {
        book: Some(0),
        topic: tokens("阿冬"),
        previous: tokens(&g.concat()),
        read: tokens(&g.concat()),
        excerpt: g.concat(),
        visited: vec![0],
        ..Default::default()
    };
    let turn = thread
        .discuss(&reader, "在小院等了多久？", &Device::Cpu, false)
        .unwrap()
        .unwrap();
    assert_eq!(turn.reply.as_ref(), Some(&g[0]));
    assert_eq!(turn.expression.unwrap()["reread"], true);
    assert!(
        thread
            .discuss(&reader, "在小院等了多久？", &Device::Cpu, false)
            .unwrap()
            .is_none()
    );
}

#[test]
fn generic_question_words_or_separated_matches_cannot_trigger_a_reread() {
    let s = "what happened 发生了什么";
    assert!(echoed_phrases(s, &Keys::new(), s).is_empty());
    assert!(echoed_phrases("小院里", &tokens("小院里"), "小院的庭院里").is_empty());
    assert!(echoed_phrases("rain", &tokens("rain"), "train").is_empty());
}

#[test]
fn a_repeated_collocation_needs_more_than_disconnected_bigrams() {
    let mut reader = Reader::default();
    let a = scene("她低头在心里想起了那条街。", false);
    let b = scene("车上人心里想的都是同一个问题。", false);
    let c = scene("他胸中有许多往事，在风雨中想起了故人。", false);
    let d = scene("山中想念家乡的人胸中涌起暖流。", false);
    reader.index_novel("途中", "", &[&a, &b, &c, &d]).unwrap();
    assert!(witnessed(&reader.novels, "胸中想", &tokens("心里想")));
    assert!(!fits_context(&reader.novels, "心里想", "胸中想"));
    assert!(fits_context(&reader.novels, "心里想", "心里想"));
}

fn marked(observation: &str, term: &str, audit: bool) -> Vec<String> {
    (1..=256)
        .map(|n| vec![observation.to_owned(), format!("第{n}次，他提到“{term}”。")])
        .find(|g| scene_id(g).is_multiple_of(5) == audit)
        .unwrap()
}

#[test]
fn one_common_character_does_not_establish_an_emotion() {
    let mut reader = Reader {
        association: Some(Brain::explorer()),
        ..Reader::default()
    };
    let a = marked("邻居向我点头。", "愧疚", false);
    let b = marked("等我走远，阿岚才松开手。", "愧疚", false);
    let c = marked("我盼着放假。", "期待", false);
    let d = marked("今天我收到了车票。", "期待", false);
    let passage = "来人朝向我挥手，我走到路边。";
    let g = scene(passage, false);
    reader.index_novel("小路", "", &[&g]).unwrap();
    reader.set_scenes(&[&a, &b, &c, &d]).unwrap();
    let t = Thread {
        excerpt: normal(passage),
        ..Thread::default()
    };
    assert!(
        t.hypothesis(&reader, "小路？", &g, &Device::Cpu)
            .unwrap()
            .is_none()
    );
}

#[test]
fn a_tentative_reading_needs_contrast_and_two_independent_contexts() {
    let mut reader = Reader {
        association: Some(Brain::explorer()),
        ..Reader::default()
    };
    let a = marked("弟弟的指尖一直在发抖。", "惊慌", false);
    let b = marked("老人赶紧躲进了草丛。", "惊慌", false);
    let c = marked("夜里送来的新毯子很软。", "舒适", false);
    let d = marked("温暖的泡澡水让人放松。", "舒适", false);
    let hidden = marked("她躲进了墙角。", "惊慌", true);
    let passage = "青舟的指尖发抖，转身躲进伞下。";
    let g = scene(passage, false);
    reader.index_novel("渡口", "", &[&g]).unwrap();
    let mut thread = Thread {
        excerpt: normal(passage),
        ..Thread::default()
    };
    let check = |t: &Thread, r: &Reader, q: &str| t.hypothesis(r, q, &g, &Device::Cpu).unwrap();
    reader.set_scenes(&[&a, &a, &hidden, &c, &d]).unwrap();
    assert!(check(&thread, &reader, "青舟？").is_none());
    reader.set_scenes(&[&a, &b]).unwrap();
    assert!(check(&thread, &reader, "青舟？").is_none());
    reader.set_scenes(&[&a, &b, &c, &d]).unwrap();
    assert!(check(&thread, &reader, "惊慌？").is_none());
    assert!(check(&thread, &reader, "躲进伞下？").is_none());
    let speech = [
        "客人说：“看。".to_owned(),
        passage.to_owned(),
        "再看。”".to_owned(),
    ];
    assert!(
        thread
            .hypothesis(&reader, "青舟？", &speech, &Device::Cpu)
            .unwrap()
            .is_none()
    );
    let (term, details) = check(&thread, &reader, "青舟？").unwrap();
    assert_eq!(term, "惊慌");
    assert_eq!(details["sources"], 2);
    assert_eq!(details["contrast"], 2);
    thread.compared.insert(term);
    assert!(check(&thread, &reader, "青舟？").is_none());
    let turn = Thread::default()
        .discuss(&reader, "《渡口》青舟？", &Device::Cpu, false)
        .unwrap()
        .unwrap();
    assert_eq!(turn.question.as_deref(), Some("惊慌？"));
    assert!(!turn.reply.unwrap().contains("惊慌"));
    let meta = turn.expression.unwrap();
    assert_eq!(meta["comparison"], "hypothesis");
    assert_eq!(meta["rewrites"]["generated"], 0);
    assert_eq!(meta["rewrites"]["retained"], 0);
    let shared = marked("来客们躲进客厅。", "舒适", false);
    reader.set_scenes(&[&a, &b, &c, &d, &shared]).unwrap();
    assert!(
        check(
            &Thread {
                excerpt: normal(passage),
                ..Thread::default()
            },
            &reader,
            "青舟？"
        )
        .is_none()
    );
}

#[test]
fn supplied_facts_take_precedence_over_incidental_book_matches() {
    let mut reader = Reader::default();
    let groups = (1..9)
        .map(|i| scene(&format!("远处的青舟到达了第{i}座码头。"), false))
        .collect::<Vec<_>>();
    let refs = groups.iter().map(Vec::as_slice).collect::<Vec<_>>();
    reader.index_novel("河岸记", "", &refs).unwrap();
    let mut thread = Thread::default();
    let text = "青舟到达了北岸。青舟到达了哪里？";
    assert!(
        thread
            .discuss(&reader, text, &Device::Cpu, false)
            .unwrap()
            .is_some()
    );
    assert!(
        thread
            .discuss(&reader, text, &Device::Cpu, true)
            .unwrap()
            .is_none()
    );
    assert!(thread.book.is_none());
    assert!(
        thread
            .discuss(
                &reader,
                "《河岸记》里的青舟到达了哪里？",
                &Device::Cpu,
                true
            )
            .unwrap()
            .is_some()
    );
    let mut chat = crate::reading::exchange::Exchange::new(reader);
    let result = chat.hear(text, &[], &Device::Cpu).unwrap();
    assert!(result.expression.is_none_or(|e| e["mode"] != "story"));
}
