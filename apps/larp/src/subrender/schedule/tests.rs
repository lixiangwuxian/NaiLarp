use super::*;

#[test]
fn scheduling_requires_explicit_one() {
    assert!(enabled(Some(OsStr::new(" 1 "))));
    for value in [
        None,
        Some(""),
        Some("0 "),
        Some("off"),
        Some("yes"),
        Some("true"),
        Some("2"),
    ] {
        assert!(!enabled(value.map(OsStr::new)), "{value:?}");
    }
}

#[test]
fn scheduler_requires_both_retail_hash_and_runner() {
    let hash = larp_game::KNOWN_BUILDS[0].blake3;
    let run = larp_game::hooks::hooks(hash)
        .unwrap()
        .subrender
        .unwrap()
        .run_phases;
    assert!(supported(hash, run));
    assert!(!supported(&format!("0{}", &hash[1..]), run));
    assert!(!supported(hash, run + 1));
}

#[test]
fn ema_seeds_once_and_bounds_outliers_before_averaging() {
    assert_eq!(ema(0, 8_000), 8_000);
    assert_eq!(ema(8_000, 4_000), 7_500);
    assert_eq!(ema(2_000, u128::MAX), 8_000);
}

fn jobs(weights: &[u32]) -> Vec<Job> {
    weights
        .iter()
        .enumerate()
        .map(|(i, &us)| Job {
            task: i + 1,
            us,
            ready: true,
        })
        .collect()
}

fn order(jobs: &[Job]) -> Vec<usize> {
    jobs.iter().map(|j| j.task).collect()
}

#[test]
fn wave_hoists_only_ready_heavy_jobs_with_stable_ties_and_three_fifo_workers() {
    let mut batch = jobs(&[1, 1199, 8000, 1200, 7000, 9000, 7000, 6000, 4000, 10_000]);
    batch[2].ready = false;
    batch[8].task = 0;
    assert_eq!(prioritize(&mut batch, 6), 3);
    assert_eq!(order(&batch), [6, 5, 7, 1, 2, 3, 4, 8, 0, 10]);
    let mut small = jobs(&[100, 1199, 1200]);
    assert_eq!(prioritize(&mut small, 8), 1);
    assert_eq!(order(&small), [3, 1, 2]);
}

#[test]
fn submission_order_weighting_keeps_early_heavy_and_fifo_slots_unstarved() {
    // 8 workers: wave hoists at most 4 (leaving 4 early FIFO slots).
    // Task 2 is an early heavy G-buffer phase (2_600 us at index 1); tasks 10..15
    // are late phases where 10..12 are longest-tail (7_500, 6_000, 5_500 us) and
    // 13..15 are medium-late (3_100, 2_900, 2_800 us). Early bonus lets task 2
    // beat task 13 (3_100) while preserving the top-3 longest-tail phases.
    let mut batch = jobs(&[
        150, 2_600, 300, 400, 200, 250, 180, 220, 350, 7_500, 6_000, 5_500, 3_100, 2_900, 2_800,
    ]);
    assert_eq!(prioritize(&mut batch, 8), 4);
    // Top-3 tail + early heavy task 2 occupy slots 0..4; earliest FIFO tasks 1, 3, 4, 5
    // fill slots 4..8 so early phases are never starved to 2 workers.
    assert_eq!(&order(&batch)[..8], &[10, 11, 12, 2, 1, 3, 4, 5]);
}

#[test]
fn late_pop_rotates_to_first_ready_heavy_without_crossing_sentinel() {
    let mut batch = jobs(&[100, 9000, 1399, 1000, 6000]);
    batch[1].ready = false;
    batch[3].task = 0;
    assert!(!pick(&mut batch));
    batch[1].ready = true;
    assert!(pick(&mut batch));
    assert_eq!(order(&batch), [2, 1, 3, 0, 5]);
    assert!(!pick(&mut batch));

    // LATE_US = 1_400 promotes a 1_400 us job over a lighter head, but not 1_399 us.
    let mut boundary = jobs(&[200, 1399, 1400]);
    assert!(pick(&mut boundary));
    assert_eq!(order(&boundary), [3, 1, 2]);
    assert!(!pick(&mut boundary));
}

const BASE: usize = 0x1400_0000;
fn phase(addr: usize) -> Phase {
    match addr {
        11 => Phase {
            dep: 99,
            entry: BASE + 0x1258ad0,
            id: 11,
            object: 123,
            arg: 456,
        },
        1 => Phase {
            dep: 0,
            entry: BASE + 0x15b4aa0,
            id: 1,
            object: 789,
            arg: 42,
        },
        _ => Phase::default(),
    }
}

#[test]
fn splits_wrap_and_keep_submission_order_arguments_and_single_dependency_owner() {
    let mut entries = [0; CAP];
    entries[126..].copy_from_slice(&[50, 1]);
    entries[..2].copy_from_slice(&[11, 51]);
    let mut ring = Ring {
        entries: &mut entries,
        read: 125,
        count: 4,
        write: 1,
    };
    let mut extra = Default::default();
    let frame = ring.split(BASE, &mut extra, phase, |_| true);
    assert_eq!((frame.lighting, frame.water), (1, 11));
    assert!(!frame.water_ready);
    assert_eq!((ring.count, ring.write), (8, 5));
    assert_eq!(&ring.entries[126..], &[50, 1]);
    let [a2, b, c, w] = extra.each_ref().map(|e| std::ptr::from_ref(e) as usize);
    assert_eq!(&ring.entries[..6], &[a2, b, c, 11, w, 51]);
    for (i, e) in extra.iter().enumerate() {
        let p = e.phase;
        assert_eq!(p.dep, 0);
        assert_ne!(p.entry, 0);
        assert_eq!(
            (p.id, p.object, p.arg),
            if i == 3 { (11, 123, 456) } else { (1, 789, 42) }
        );
    }
}

#[test]
fn split_rejects_bad_rings_serial_flags_wrong_entries_and_dependent_lighting() {
    for (count, write, base, parallel, dep) in [
        (121, 121, BASE, true, 0),
        (4, 6, BASE, true, 0),
        (4, 4, BASE, false, 0),
        (4, 4, BASE + 1, true, 0),
        (4, 4, BASE, true, 9),
    ] {
        let mut entries = [0; CAP];
        entries[1..5].copy_from_slice(&[50, 1, 51, 52]);
        let before = entries;
        let mut ring = Ring {
            entries: &mut entries,
            read: 0,
            count,
            write,
        };
        let frame = ring.split(
            base,
            &mut Default::default(),
            |addr| Phase { dep, ..phase(addr) },
            |_| parallel,
        );
        assert_eq!(frame.lighting, 0);
        assert_eq!((ring.count, ring.write), (count, write));
        assert_eq!(entries, before);
    }
}

#[test]
fn live_estimates_change_the_next_wave_without_promoting_waiting_water() {
    let mut state = State::default();
    state.frame.lighting = 1;
    state.frame.water = 11;
    state.frame.extra = [2, 3, 4, 12];
    let mut entries = [0; CAP];
    entries[127] = 1;
    entries[..5].copy_from_slice(&[2, 3, 4, 11, 12]);
    let mut ring = Ring {
        entries: &mut entries,
        read: 126,
        count: 6,
        write: 4,
    };
    let job = |s: &State, task| s.job(task, task, phase(task), BASE, task != 11);
    let wave = |r: &Ring<'_>| {
        (0..r.count)
            .map(|i| r.entries[r.slot(i)])
            .collect::<Vec<_>>()
    };
    state.reorder(&mut ring, 8, true, job);
    assert_eq!(wave(&ring), [3, 2, 4, 1, 11, 12]);
    let a1 = estimate(Part::A1, phase(1), BASE).slot;
    let water_b = estimate(Part::WaterB, phase(12), BASE).slot;
    state.timings[a1] = ema(0, 12_000);
    state.timings[water_b] = ema(0, 20_000);
    state.reorder(&mut ring, 8, true, job);
    assert_eq!(wave(&ring), [1, 3, 2, 4, 11, 12]);
    state.frame.water_ready = true;
    state.reorder(&mut ring, 8, true, job);
    assert_eq!(wave(&ring), [12, 1, 3, 2, 4, 11]);
    assert_eq!((ring.read, ring.write, ring.count), (126, 4, 6));
}

#[test]
fn late_pop_reserves_three_workers_and_never_looks_past_the_wave() {
    let mut state = State::default();
    let mut entries = [0; CAP];
    entries[1..5].copy_from_slice(&[1, 2, 0, 3]);
    let mut ring = Ring {
        entries: &mut entries,
        read: 0,
        count: 4,
        write: 4,
    };
    let job = |_: &State, task| {
        assert_ne!(task, 3, "read beyond the sentinel");
        Job {
            task,
            us: if task == 1 { 50 } else { 4000 },
            ready: true,
        }
    };
    for _ in 0..6 {
        assert!(!state.reorder(&mut ring, 6, false, job));
    }
    state.promoted = 3;
    assert!(!state.reorder(&mut ring, 6, false, job));
    state.promoted = 2;
    assert!(state.reorder(&mut ring, 6, false, job));
    assert_eq!(&ring.entries[1..5], &[2, 1, 0, 3]);
    assert_eq!(state.promoted, 3);
}

#[test]
fn water_b_promotes_on_next_late_pop_while_keeping_three_fifo_workers() {
    let mut state = State::default();
    state.frame.lighting = 1;
    state.frame.water = 11;
    state.frame.extra = [2, 3, 4, 12];
    // 7950X3D-calibrated WaterB EMA (1_800 us): below old 3_000 LATE_US, above 1_400.
    let water_b_slot = estimate(Part::WaterB, phase(12), BASE).slot;
    state.timings[water_b_slot] = ema(0, 1_800);

    let mut entries = [0; CAP];
    // 10 phases: early light phases 20..23, lighting parts 1..4, water 11, water_b 12.
    entries[1..11].copy_from_slice(&[20, 21, 22, 23, 1, 2, 3, 4, 11, 12]);
    let mut ring = Ring {
        entries: &mut entries,
        read: 0,
        count: 10,
        write: 10,
    };
    let job = |s: &State, task| {
        if task >= 20 {
            Job {
                task,
                us: 200,
                ready: true,
            }
        } else {
            s.job(task, task, phase(task), BASE, true)
        }
    };

    // Initial wave on 8 workers hoists 4 lighting parts, keeping 4 early FIFO slots.
    assert!(!state.reorder(&mut ring, 8, true, job));
    assert_eq!(state.wave_hoisted, 4);
    assert_eq!(&ring.entries[1..9], &[3, 2, 4, 1, 20, 21, 22, 23]);

    // First 4 pops claim the 4 wave-hoisted slots (counted in state.promoted).
    for expected in 1..=4 {
        assert!(state.reorder(&mut ring, 8, false, job));
        assert_eq!(state.promoted, expected);
        ring.read = (ring.read + 1) % CAP;
        ring.count -= 1;
    }
    // Next 4 pops claim the 4 reserved early FIFO jobs (not promoted).
    for _ in 0..4 {
        assert!(!state.reorder(&mut ring, 8, false, job));
        assert_eq!(state.promoted, 4);
        ring.read = (ring.read + 1) % CAP;
        ring.count -= 1;
    }

    // Remaining ring: [11 (WaterA), 12 (WaterB)]. Add a light early head 24 ahead of them.
    let mut late_entries = [0; CAP];
    late_entries[1..4].copy_from_slice(&[24, 12, 25]);
    let mut late_ring = Ring {
        entries: &mut late_entries,
        read: 0,
        count: 3,
        write: 3,
    };
    // Before water_ready flips true, WaterB (12) is not promoted.
    assert!(!state.reorder(&mut late_ring, 8, false, job));
    assert_eq!(&late_ring.entries[1..4], &[24, 12, 25]);

    // Once WaterA signals water_ready, WaterB (1_800 us >= 1_400) promotes immediately,
    // bringing promoted to 5 (= 8 - 3 FIFO workers).
    state.frame.water_ready = true;
    assert!(state.reorder(&mut late_ring, 8, false, job));
    assert_eq!(&late_ring.entries[1..4], &[12, 24, 25]);
    assert_eq!(state.promoted, 5);

    // Further late pops stay FIFO because 3 workers are reserved (promoted == 5 == 8 - 3).
    assert!(!state.reorder(&mut late_ring, 8, false, job));
}

#[test]
fn split_only_changes_the_matching_instance_and_fits_the_last_slot() {
    let mut entries = [0; CAP];
    entries[1..5].copy_from_slice(&[50, 1, 11, 51]);
    let mut ring = Ring {
        entries: &mut entries,
        read: 0,
        count: 120,
        write: 120,
    };
    let mut extra = Default::default();
    let frame = ring.split(
        BASE,
        &mut extra,
        |addr| Phase {
            dep: 0,
            ..phase(addr)
        },
        |_| true,
    );
    assert_eq!(frame.part(1), Part::Whole);
    assert_eq!(frame.part(11), Part::WaterA);
    assert_eq!(frame.part(ring.entries[4]), Part::WaterB);
    assert_eq!(frame.part(51), Part::Whole);
    assert!(frame.water_ready);
    assert_eq!((ring.count, ring.write), (121, 121));
    assert_eq!(ring.entries[5], 51);
}
