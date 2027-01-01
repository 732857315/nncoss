//! Host expert cache tests. The synthetic pages never enter a projection.
use super::*;

fn slab(bytes: Vec<u8>) -> Arc<CachedExpertWeights> {
    let region = GgmlRegion {
        ty: GgmlType::Q4K,
        row_bytes: 144,
        range: 0..144,
    };
    Arc::new(CachedExpertWeights::GgmlSlab {
        bytes,
        gate: region.clone(),
        up: None,
        down: region,
    })
}

#[test]
fn recycle_skips_borrowed_and_mismatched_pages_and_respects_protection() {
    let cache = PagedExpertCache::new(5 * 512);
    let pinned = slab(vec![1; 512]);
    cache.insert((0, 1), Arc::clone(&pinned), 512);
    cache.insert((1, 1), slab(vec![2; 1024]), 1024);
    cache.insert((2, 1), slab(vec![3; 512]), 512);
    cache.lookup((2, 1), true).unwrap();
    cache.insert((3, 1), slab(vec![4; 512]), 512);
    assert_eq!(cache.take_slab(512).unwrap()[0], 4);
    cache.insert((4, 1), slab(vec![5; 512]), 512);
    // Expiration uses the cache clock, including failed lookups.
    for _ in 0..6 {
        assert!(cache.get((9, 9)).is_none());
    }
    assert_eq!(cache.take_slab(512).unwrap()[0], 3);
    cache.insert((5, 1), slab(vec![6; 512]), 512);
    drop(pinned);
    assert_eq!(cache.take_slab(512).unwrap()[0], 1);
    assert_eq!(cache.stats().evictions, 3);
    assert_eq!(cache.stats().used_bytes, 2048);
}

#[test]
fn replacement_and_multi_eviction_honor_global_lru() {
    let cache = PagedExpertCache::new(2048);
    cache.insert((0, 0), slab(vec![0; 1024]), 1024);
    cache.insert((1, 0), slab(vec![1; 512]), 512);
    cache.lookup((0, 0), true).unwrap();
    cache.insert((0, 0), slab(vec![2; 512]), 512);
    cache.insert((2, 0), slab(vec![3; 1024]), 1024);
    cache.lookup((1, 0), true).unwrap();
    cache.insert((3, 0), slab(vec![4; 1536]), 1536);
    assert!(cache.get((1, 0)).is_some());
    assert!(cache.get((0, 0)).is_none());
    assert!(cache.get((2, 0)).is_none());
    assert_eq!(cache.stats().evictions, 2);
    assert_eq!(cache.stats().used_bytes, 2048);
    // Recycled buffers come from the free list even when a page is resident.
    assert_eq!(cache.take_slab(512).unwrap()[0], 2);
    assert_eq!(cache.stats().evictions, 2);
}

#[test]
fn protected_pages_are_still_evictable_in_age_order() {
    let cache = PagedExpertCache::new(1024);
    cache.insert((0, 0), slab(vec![0; 512]), 512);
    cache.insert((0, 1), slab(vec![1; 512]), 512);
    for id in [1, 0, 1] {
        cache.lookup((0, id), true).unwrap();
    }
    assert_eq!(cache.take_slab(512).unwrap()[0], 0);
    assert_eq!(cache.stats().entries, 1);
}

/// Isolate lookup, victim selection, recycling and insertion from disk and GPU time.
/// Run with cargo test --release -p nncoss-nn --lib bench_expert_cache -- --ignored --nocapture
#[test]
#[ignore = "manual timing benchmark"]
fn bench_expert_cache() {
    use std::time::Instant;
    const STEPS: usize = 16_384;
    for pages in [32, 512, 2048] {
        let cache = PagedExpertCache::new(pages * 512);
        for i in 0..pages {
            cache.insert((0, i), slab(vec![0; 512]), 512);
        }
        for hits in [true, false] {
            let mut ns = Vec::new();
            for pass in 0..7 {
                let start = Instant::now();
                for i in 0..STEPS {
                    let key = if hits { (0, i % pages) } else { (pass + 1, i) };
                    if let Some(page) = cache.lookup(key, hits) {
                        std::hint::black_box(page);
                    } else {
                        let buf = cache.take_slab(512).unwrap();
                        cache.insert(key, slab(buf), 512);
                    }
                }
                ns.push(start.elapsed().as_nanos() / STEPS as u128);
            }
            ns.sort_unstable();
            println!("pages={pages} hits={hits} ns/op={} samples={ns:?}", ns[3]);
        }
        assert_eq!(cache.stats().hits, (7 * STEPS) as u64);
        assert_eq!(cache.stats().evictions, (7 * STEPS) as u64);
    }
}
