//! A host pad that connects while the keyboard's stand-in pad is connected
//! takes over the stand-in's device: the title has taken that device as its
//! gamepad (the keyboard pressed A on it), and a device that goes shows the
//! title's "controller disconnected" screen. So the stand-in's device stays,
//! now carrying the pad's state (the keys on top, as on every pad) and
//! passing its rumble to the pad, and the pad's own device stays
//! disconnected. Until the pad goes: then the stand-in's device is the
//! keyboard's again, or goes too when the pad was the device in use
//! ([`super::drop_pause`]).
//!
//! Only a pad the title has not seen takes over: one whose own device is
//! connected stays there.

use super::{PADS, PadState};

#[derive(Default)]
pub(super) struct Takeover {
    slot: Option<usize>,
}

impl Takeover {
    /// The host slot whose pad is on the stand-in's device.
    pub(super) fn slot(&self) -> Option<usize> {
        self.slot
    }

    /// One poll: takes the pad that is on the stand-in's device out of its
    /// host slot in `pads` and returns it. `own`: per host slot, its own
    /// device was connected at the last poll; `stand_in`: the stand-in's was.
    pub(super) fn poll(
        &mut self,
        pads: &mut [Option<PadState>; PADS],
        own: [bool; PADS],
        stand_in: bool,
    ) -> Option<PadState> {
        if self.slot.is_some_and(|slot| pads[slot].is_none()) {
            tracing::info!("input: the pad on the stand-in pad's device is gone");
            self.slot = None;
        }
        if self.slot.is_none() && stand_in {
            self.slot = (0..PADS).find(|&slot| pads[slot].is_some() && !own[slot]);
            if let Some(slot) = self.slot {
                tracing::info!(
                    slot,
                    "input: a pad connected while the keyboard's stand-in pad was: it takes over the stand-in's device"
                );
            }
        }
        pads[self.slot?].take()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const NONE: [Option<PadState>; PADS] = [None; PADS];
    const NO_DEVICE: [bool; PADS] = [false; PADS];

    fn pad(buttons: u32) -> Option<PadState> {
        Some(PadState {
            buttons,
            ..Default::default()
        })
    }

    #[test]
    fn a_pad_connecting_beside_the_stand_in_goes_on_its_device_until_it_leaves() {
        let mut t = Takeover::default();
        let mut pads = NONE;
        assert_eq!(t.poll(&mut pads, NO_DEVICE, true), None);
        assert_eq!(t.slot(), None);
        // Slot 1 connects: its state moves to the stand-in's device and its
        // own slot is left empty, on this poll and on every later one.
        for buttons in [0x4, 0x8, 0] {
            let mut pads = [None, pad(buttons), None, None];
            assert_eq!(t.poll(&mut pads, NO_DEVICE, true), pad(buttons));
            assert_eq!(pads, NONE);
            assert_eq!(t.slot(), Some(1));
        }
        let mut pads = NONE;
        assert_eq!(t.poll(&mut pads, NO_DEVICE, true), None);
        assert_eq!(t.slot(), None);
    }

    #[test]
    fn a_second_pad_keeps_its_own_device() {
        let mut t = Takeover::default();
        assert_eq!(t.poll(&mut [pad(1), None, None, None], NO_DEVICE, true), pad(1));
        // A lower or higher slot filling later is another pad.
        let mut pads = [pad(1), pad(2), None, None];
        assert_eq!(t.poll(&mut pads, NO_DEVICE, true), pad(1));
        assert_eq!(pads, [None, pad(2), None, None]);
    }

    #[test]
    fn no_takeover_without_the_stand_in_or_of_a_pad_the_title_has_seen() {
        // The stand-in is not connected (a pad was there from the start, or
        // the stand-in is held back): the pad is its own device.
        let mut t = Takeover::default();
        let mut pads = [pad(1), None, None, None];
        assert_eq!(t.poll(&mut pads, NO_DEVICE, false), None);
        assert_eq!(pads, [pad(1), None, None, None]);
        // The pad on the stand-in's device goes while slot 2's pad has its
        // own device: that one stays where the title knows it.
        let mut t = Takeover::default();
        assert_eq!(t.poll(&mut [None, pad(1), None, None], NO_DEVICE, true), pad(1));
        let seen = [false, false, true, false];
        assert_eq!(t.poll(&mut [None, pad(1), pad(2), None], seen, true), pad(1));
        let mut pads = [None, None, pad(2), None];
        assert_eq!(t.poll(&mut pads, seen, true), None);
        assert_eq!(pads, [None, None, pad(2), None]);
        // A pad the title has not seen, in the same poll, takes over.
        let mut t = Takeover::default();
        assert_eq!(t.poll(&mut [None, pad(1), None, None], NO_DEVICE, true), pad(1));
        let mut pads = [None, None, pad(2), pad(3)];
        assert_eq!(t.poll(&mut pads, seen, true), pad(3));
        assert_eq!(pads, [None, None, pad(2), None]);
    }
}
