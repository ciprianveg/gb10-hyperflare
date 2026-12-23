/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

//! Bounded host-admission state for two-shot peer chunks.
//!
//! The cursor authorizes posting and retirement only. Payload readiness still comes from the
//! kernel-visible flag on every rail, and send-buffer reuse still requires every local RDMA write
//! to complete.

pub const PEER_WAVE_WIDTH: usize = 3;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PeerWaveCursor {
    pub chunk: u32,
    next_wave: u32,
    slot_wave: [Option<u32>; PEER_WAVE_WIDTH],
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WaveAction {
    Wait,
    Post { slot: usize, wave: u32 },
    Retired,
    Advanced,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WaveError {
    Poisoned,
    Stopped,
    InvalidGeneration,
}

impl PeerWaveCursor {
    pub const fn new() -> Self {
        Self {
            chunk: 0,
            next_wave: 1,
            slot_wave: [None; PEER_WAVE_WIDTH],
        }
    }

    pub const fn destination(rank: usize, world: usize, wave: u32) -> usize {
        (rank + wave as usize) % world
    }

    pub const fn source(rank: usize, world: usize, wave: u32) -> usize {
        (rank + world - wave as usize) % world
    }

    pub fn next_free_slot(&self) -> Option<usize> {
        self.slot_wave.iter().position(Option::is_none)
    }

    pub fn outstanding(&self) -> usize {
        self.slot_wave.iter().flatten().count()
    }

    pub fn slot_wave(&self, slot: usize) -> Option<u32> {
        self.slot_wave[slot]
    }

    /// Consume a slot only after all of its stripes were posted successfully.
    pub fn mark_posted(&mut self, slot: usize) -> Result<(), WaveError> {
        if slot >= PEER_WAVE_WIDTH
            || self.slot_wave[slot].is_some()
            || self.next_wave == 0
            || self.next_wave > i32::MAX as u32
        {
            return Err(WaveError::InvalidGeneration);
        }
        self.slot_wave[slot] = Some(self.next_wave);
        self.next_wave += 1;
        Ok(())
    }

    /// Retire at most one eligible slot, otherwise admit at most one new wave.
    #[cfg(test)]
    pub fn step(
        &mut self,
        world: usize,
        seq: u64,
        ready: u64,
        credit_blocked: bool,
        outgoing_done: [bool; PEER_WAVE_WIDTH],
        incoming_reached: [Option<bool>; PEER_WAVE_WIDTH],
        poisoned: bool,
        running: bool,
    ) -> Result<WaveAction, WaveError> {
        self.step_with_limit(
            i32::MAX as u64,
            world,
            seq,
            ready,
            credit_blocked,
            outgoing_done,
            incoming_reached,
            poisoned,
            running,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn step_with_limit(
        &mut self,
        max_seq: u64,
        world: usize,
        seq: u64,
        ready: u64,
        credit_blocked: bool,
        outgoing_done: [bool; PEER_WAVE_WIDTH],
        incoming_reached: [Option<bool>; PEER_WAVE_WIDTH],
        poisoned: bool,
        running: bool,
    ) -> Result<WaveAction, WaveError> {
        if poisoned {
            return Err(WaveError::Poisoned);
        }
        if !running {
            return Err(WaveError::Stopped);
        }
        if !(2..=16).contains(&world)
            || max_seq == 0
            || max_seq > i64::MAX as u64
            || seq == 0
            || seq > max_seq
            || self.next_wave == 0
            || self.next_wave > world as u32
        {
            return Err(WaveError::InvalidGeneration);
        }
        for slot in 0..PEER_WAVE_WIDTH {
            if self.slot_wave[slot].is_some() && incoming_reached[slot].is_none() {
                return Err(WaveError::InvalidGeneration);
            }
        }
        for slot in 0..PEER_WAVE_WIDTH {
            if self.slot_wave[slot].is_none()
                || !outgoing_done[slot]
                || incoming_reached[slot] != Some(true)
            {
                continue;
            }
            self.slot_wave[slot] = None;
            if self.outstanding() == 0 && self.next_wave == world as u32 {
                self.next_wave = 1;
                self.chunk = self.chunk.checked_add(1).ok_or(WaveError::InvalidGeneration)?;
                return Ok(WaveAction::Advanced);
            }
            return Ok(WaveAction::Retired);
        }
        if let Some(slot) = self.next_free_slot()
            && self.next_wave < world as u32
        {
            if !credit_blocked && ready == seq {
                return Ok(WaveAction::Post {
                    slot,
                    wave: self.next_wave,
                });
            }
        }
        Ok(WaveAction::Wait)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn post_all(cursor: &mut PeerWaveCursor, world: usize, seq: u64) {
        while cursor.next_wave < world as u32 {
            let action = cursor
                .step(world, seq, seq, false, [false; 3], [Some(false); 3], false, true)
                .unwrap();
            match action {
                WaveAction::Post { slot, wave } => {
                    assert_eq!(wave, cursor.next_wave);
                    cursor.mark_posted(slot).unwrap();
                }
                WaveAction::Wait => {
                    let slot = cursor.slot_wave.iter().position(Option::is_some).unwrap();
                    let mut outgoing = [false; 3];
                    let mut incoming = [Some(false); 3];
                    outgoing[slot] = true;
                    incoming[slot] = Some(true);
                    assert_eq!(
                        cursor.step(world, seq, seq, false, outgoing, incoming, false, true),
                        Ok(WaveAction::Retired)
                    );
                }
                other => panic!("expected post or bounded wait, got {other:?}"),
            }
        }
    }

    #[test]
    fn destinations_cover_every_world_including_tp16_odd_wave() {
        for world in [2usize, 3, 4, 8, 16] {
            for rank in 0..world {
                let mut cursor = PeerWaveCursor::new();
                post_all(&mut cursor, world, 7);
                assert_eq!(cursor.outstanding(), (world - 1).min(PEER_WAVE_WIDTH));
                assert_eq!(
                    cursor.next_free_slot(),
                    if world >= PEER_WAVE_WIDTH + 1 { None } else { Some(world - 1) }
                );
                assert_eq!(cursor.next_wave, world as u32);
                for wave in 1..world as u32 {
                    assert_eq!(PeerWaveCursor::destination(rank, world, wave), (rank + wave as usize) % world);
                    assert_eq!(PeerWaveCursor::source(rank, world, wave), (rank + world - wave as usize) % world);
                    assert_ne!(PeerWaveCursor::destination(rank, world, wave), rank);
                    assert_ne!(PeerWaveCursor::source(rank, world, wave), rank);
                }
            }
        }
        assert_eq!(PeerWaveCursor::destination(15, 16, 15), 14);
        assert_eq!(PeerWaveCursor::source(0, 16, 15), 1);
    }

    #[test]
    fn occupancy_is_bounded_and_post_failure_does_not_consume_a_slot() {
        let mut cursor = PeerWaveCursor::new();
        let outgoing = [false; PEER_WAVE_WIDTH];
        for slot in 0..PEER_WAVE_WIDTH {
            assert_eq!(cursor.next_free_slot(), Some(slot));
            let action = cursor.step(16, 1, 1, false, outgoing, [Some(false); 3], false, true).unwrap();
            assert_eq!(action, WaveAction::Post { slot, wave: slot as u32 + 1 });
            // A failed engine post returns before mark_posted, leaving the same slot and wave.
            assert_eq!(cursor.next_free_slot(), Some(slot));
            assert_eq!(cursor.next_wave, slot as u32 + 1);
            cursor.mark_posted(slot).unwrap();
        }
        assert_eq!(cursor.outstanding(), 3);
        assert_eq!(cursor.next_free_slot(), None);
        assert_eq!(cursor.step(16, 1, 1, false, outgoing, [Some(false); 3], false, true), Ok(WaveAction::Wait));
        assert_eq!(cursor.next_wave, 4);
    }

    #[test]
    fn out_of_order_retire_refill_and_chunk_barrier() {
        let mut cursor = PeerWaveCursor::new();
        for _ in 0..3 {
            let WaveAction::Post { slot, .. } = cursor.step(5, 9, 9, false, [false; 3], [Some(false); 3], false, true).unwrap() else { panic!() };
            cursor.mark_posted(slot).unwrap();
        }
        let mut outgoing = [false; 3];
        let mut incoming = [Some(false); 3];
        outgoing[1] = true;
        incoming[1] = Some(true);
        assert_eq!(cursor.step(5, 9, 9, false, outgoing, incoming, false, true), Ok(WaveAction::Retired));
        assert_eq!(cursor.slot_wave(1), None);
        assert_eq!(cursor.chunk, 0);
        let WaveAction::Post { slot, wave } = cursor.step(5, 9, 9, false, [false; 3], [Some(false); 3], false, true).unwrap() else { panic!() };
        assert_eq!((slot, wave), (1, 4));
        cursor.mark_posted(slot).unwrap();
        // Retirement precedes refill: completing the fourth wave cannot cross the chunk until waves 1 and 3 retire.
        outgoing[1] = true;
        incoming[1] = Some(true);
        assert_eq!(cursor.step(5, 9, 9, false, outgoing, incoming, false, true), Ok(WaveAction::Retired));
        assert_eq!(cursor.chunk, 0);
        assert_eq!(cursor.next_wave, 5);
        outgoing = [true, false, true];
        incoming = [Some(true), Some(false), Some(true)];
        assert_eq!(cursor.step(5, 9, 9, false, outgoing, incoming, false, true), Ok(WaveAction::Retired));
        assert_eq!(cursor.chunk, 0);
        outgoing[2] = true;
        incoming[2] = Some(true);
        assert_eq!(cursor.step(5, 9, 9, false, outgoing, incoming, false, true), Ok(WaveAction::Advanced));
        assert_eq!(cursor.chunk, 1);
        assert_eq!(cursor.next_wave, 1);
        assert_eq!(cursor.outstanding(), 0);
        // The next chunk cannot post until its own ready word is published.
        assert_eq!(cursor.step(5, 9, 0, false, [false; 3], [None; 3], false, true), Ok(WaveAction::Wait));
    }

    #[test]
    fn final_lone_wave_retires_then_advances() {
        for world in [2usize, 3, 4, 8, 16] {
            let mut cursor = PeerWaveCursor::new();
            post_all(&mut cursor, world, 1);
            let mut remaining = cursor.outstanding();
            while remaining > 0 {
                let slot = cursor.slot_wave.iter().position(Option::is_some).unwrap();
                let mut outgoing = [false; 3];
                let mut incoming = [Some(false); 3];
                outgoing[slot] = true;
                incoming[slot] = Some(true);
                let action = cursor.step(world, 1, 1, false, outgoing, incoming, false, true).unwrap();
                remaining -= 1;
                assert_eq!(action, if remaining == 0 { WaveAction::Advanced } else { WaveAction::Retired });
            }
            assert_eq!(cursor.chunk, 1);
            assert_eq!(cursor.next_wave, 1);
        }
    }

    #[test]
    fn credit_delay_missing_flags_and_faults_do_not_admit_or_retire() {
        let mut cursor = PeerWaveCursor::new();
        assert_eq!(cursor.step(4, 1, 1, true, [false; 3], [None; 3], false, true), Ok(WaveAction::Wait));
        assert_eq!(cursor.step(4, 1, 0, false, [false; 3], [None; 3], false, true), Ok(WaveAction::Wait));
        assert_eq!(cursor.step(4, 1, 1, false, [false; 3], [None; 3], true, true), Err(WaveError::Poisoned));
        assert_eq!(cursor.step(4, 1, 1, false, [false; 3], [None; 3], false, false), Err(WaveError::Stopped));
        assert_eq!(cursor.step(4, 0, 0, false, [false; 3], [None; 3], false, true), Err(WaveError::InvalidGeneration));
        assert_eq!(cursor.step(4, i32::MAX as u64 + 1, 0, false, [false; 3], [None; 3], false, true), Err(WaveError::InvalidGeneration));
        let WaveAction::Post { slot, .. } = cursor.step(4, 1, 1, false, [false; 3], [None; 3], false, true).unwrap() else { panic!() };
        cursor.mark_posted(slot).unwrap();
        assert_eq!(cursor.step(4, 1, 1, false, [true, false, false], [None, None, None], false, true), Err(WaveError::InvalidGeneration));
        assert_eq!(
            cursor.step(4, 1, 1, false, [false, false, false], [Some(false), None, None], false, true),
            Ok(WaveAction::Post { slot: 1, wave: 2 })
        );
        assert!(cursor.slot_wave(0).is_some());
    }
}
