use super::*;

use std::os::windows::io::{AsRawHandle, FromRawHandle, OwnedHandle};

// Own the bytes until after unregister, including early returns and unwinding.
struct Registered {
    storage: Vec<u8>,
    start: usize,
}

impl Drop for Registered {
    fn drop(&mut self) {
        crate::shadow::unregister(self.start, self.start as u64);
    }
}

const SIZE: usize = 1 << 20;

fn mirrored() -> Option<(&'static Host, Registered, std::sync::Arc<crate::shadow::Shadow>)> {
    let Some(host) = host() else {
        eprintln!("skipping compare: no usable D3D12 device");
        return None;
    };
    let mut storage = vec![0u8; SIZE + 65536];
    let start = (storage.as_mut_ptr() as usize).next_multiple_of(65536);
    crate::shadow::register(start, start as u64, SIZE as u64);
    let registered = Registered { storage, start };
    let Some(shadow) = crate::shadow::found(start as u64, SIZE as u64).map(|found| found.shared()) else {
        eprintln!("skipping compare: no shadow available");
        return None;
    };
    if !shadow.carded() {
        eprintln!("skipping compare: GPU-local mirroring unavailable");
        return None;
    }
    Some((host, registered, shadow))
}

fn executor(host: &Host) -> impl Fn(&ID3D12GraphicsCommandList, u64) + '_ {
    // SAFETY: create a private fence and an unnamed auto-reset event on the live device.
    let fence: ID3D12Fence = unsafe { host.device.CreateFence(0, D3D12_FENCE_FLAG_NONE) }.unwrap();
    // SAFETY: transfer the new event's only handle to the closure's owner.
    let event = unsafe { OwnedHandle::from_raw_handle(CreateEventW(None, false, false, None).unwrap().0) };
    move |list, value| {
        let handle = HANDLE(event.as_raw_handle());
        // SAFETY: the closure owns the event through the wait. Arm it before
        // submitting so registration cannot fail with a list in flight.
        unsafe { fence.SetEventOnCompletion(value, handle) }.unwrap();
        host.run_own(list, &fence, value, None).unwrap();
        wait_card(handle, "the mirrored compare test");
    }
}

#[test]
#[ignore = "requires a D3D12 device and GPU-local mirrored buffers"]
fn disjoint_writes_in_one_piece_land_without_widening() {
    let Some((host, registered, shadow)) = mirrored() else { return };
    let start = registered.start;
    let (upload, mapped) = host.upload_buffer(Pool::Copies, SIZE as u64).unwrap();
    let execute = executor(host);
    let clear = host.new_list().unwrap();
    // SAFETY: the mapped upload covers SIZE bytes. The list and both resources
    // live until execute waits for completion before any reuse.
    unsafe {
        std::ptr::write_bytes(mapped, 0, SIZE);
        clear
            .list
            .CopyBufferRegion(&shadow.buffer, 0, &upload, 0, SIZE as u64);
        clear.list.Close().unwrap();
    }
    execute(&clear.list, 1);
    let declarations = [(
        shadow.clone(),
        vec![(start + 64, start + 65), (start + 4096, start + 4097)],
    )];
    let plan = host
        .card_before(&[], &declarations, true)
        .expect("card comparison");
    let writes = host.new_list().unwrap();
    // SAFETY: the clear completed; every write and copy is within the mapped upload.
    unsafe {
        mapped.add(64).write(0xa1);
        mapped.add(2048).write(0xcc);
        mapped.add(4096).write(0xb2);
        writes
            .list
            .CopyBufferRegion(&shadow.buffer, 0, &upload, 0, 65536);
        writes.list.Close().unwrap();
    }
    execute(&writes.list, 2);
    execute(&plan.check.as_ref().unwrap().cast().unwrap(), 3);
    host.relay_card_back(&[&plan], &mut None);
    host.card_done(plan);
    let storage = &registered.storage;
    let offset = start - storage.as_ptr() as usize;
    let title = &storage[offset..offset + SIZE];
    assert_eq!((title[64], title[4096]), (0xa1, 0xb2));
    assert_eq!(title[2048], 0, "undeclared GPU write must not land");
    assert_eq!(title.iter().filter(|&&byte| byte != 0).count(), 2);
}

#[test]
#[ignore = "requires a D3D12 device and GPU-local mirrored buffers"]
fn profile_disjoint_compare_cost() {
    let Some((host, registered, shadow)) = mirrored() else { return };
    let start = registered.start;
    let (upload, mapped) = host.upload_buffer(Pool::Copies, SIZE as u64).unwrap();
    let execute = executor(host);
    let clear = host.new_list().unwrap();
    // SAFETY: the mapped upload covers SIZE bytes. The list and both resources
    // live until execute waits for completion before any reuse.
    unsafe {
        std::ptr::write_bytes(mapped, 0, SIZE);
        clear
            .list
            .CopyBufferRegion(&shadow.buffer, 0, &upload, 0, SIZE as u64);
        clear.list.Close().unwrap();
    }
    execute(&clear.list, 1);

    let mut value = 1;

    for stride in [65536, 256] {
        let ranges: Vec<_> = (0..SIZE)
            .step_by(stride)
            .map(|offset| (start + offset, start + offset + 1))
            .collect();
        let declarations = [(shadow.clone(), ranges)];
        let mut times = Vec::new();
        for round in 0..11 {
            let began = std::time::Instant::now();
            let count = CARD_PASSES[2].load(Ordering::Relaxed);
            let plan = host.card_before(&[], &declarations, true).unwrap();
            let dispatches = CARD_PASSES[2].load(Ordering::Relaxed) - count;
            value += 1;
            execute(&plan.check.as_ref().unwrap().cast().unwrap(), value);
            host.relay_card_back(&[&plan], &mut None);
            host.card_done(plan);
            if round > 1 {
                times.push((began.elapsed().as_micros(), dispatches));
            }
        }
        times.sort_unstable();
        eprintln!(
            "COMPARE ranges={} gpu_dispatches={} median_us={} trials={times:?}",
            declarations[0].1.len(),
            times[times.len() / 2].1, times[times.len() / 2].0
        );
    }
}
