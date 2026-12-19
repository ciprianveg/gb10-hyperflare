#ifndef FLARE_ROCE_PEER_WAVE_H
#define FLARE_ROCE_PEER_WAVE_H

#include <stdint.h>

// Three independent slots per phase; worlds with fewer peer waves use only world-1 slots.
enum { ROCE_PEER_WAVE_WIDTH = 3 };

typedef struct {
  uint32_t chunk;
  uint32_t wave;
  uint32_t posted;
  uint32_t slot_wave[ROCE_PEER_WAVE_WIDTH];
} roce_peer_wave_t;

enum {
  ROCE_WAVE_INVALID = -3,
  ROCE_WAVE_POISONED = -2,
  ROCE_WAVE_STOPPED = -1,
  ROCE_WAVE_WAIT = 0,
  ROCE_WAVE_POST = 1,
  ROCE_WAVE_ADVANCED = 2,
  ROCE_WAVE_RETIRED = 3
};

static inline int roce_peer_wave_dest(int rank, int world, uint32_t wave) {
  return (rank + (int)wave) % world;
}

static inline int roce_peer_wave_source(int rank, int world, uint32_t wave) {
  return (rank + world - (int)wave) % world;
}

static inline int roce_peer_wave_next_slot(const roce_peer_wave_t* cursor) {
  for (int slot = 0; slot < ROCE_PEER_WAVE_WIDTH; slot++) {
    if ((cursor->posted & (1u << slot)) == 0) {
      return slot;
    }
  }
  return ROCE_PEER_WAVE_WIDTH;
}

static inline int roce_peer_wave_outstanding(const roce_peer_wave_t* cursor) {
  return __builtin_popcount(cursor->posted & ((1u << ROCE_PEER_WAVE_WIDTH) - 1u));
}

// Historical host-admission progress only: never authorize payload reads or buffer reuse.
static inline int roce_peer_wave_seen(uint32_t seq, uint32_t seen) {
  if (seq == 0 || seq > INT32_MAX || seen > INT32_MAX) {
    return -1;
  }
  return seen >= seq;
}

// The caller marks a slot only after successfully posting its stripes. `wave` is the next
// unposted wave, while each active slot retains its own wave until it retires independently.
static inline void roce_peer_wave_mark_posted(roce_peer_wave_t* cursor, int slot) {
  cursor->slot_wave[slot] = cursor->wave;
  cursor->posted |= 1u << slot;
  cursor->wave++;
}

// POST selects a free slot without consuming it. RETIRED frees one completed slot immediately.
// ADVANCED is the retirement of the final outstanding wave after every wave was posted.
static inline int roce_peer_wave_step(
    roce_peer_wave_t* cursor, int world, uint32_t seq, uint32_t ready, int credit_blocked,
    const int outgoing_done[ROCE_PEER_WAVE_WIDTH],
    const int incoming_reached[ROCE_PEER_WAVE_WIDTH], uint32_t poison, int running) {
  if (poison != 0) {
    return ROCE_WAVE_POISONED;
  }
  if (!running) {
    return ROCE_WAVE_STOPPED;
  }
  if (seq == 0 || seq > INT32_MAX) {
    return ROCE_WAVE_INVALID;
  }
  for (int slot = 0; slot < ROCE_PEER_WAVE_WIDTH; slot++) {
    if ((cursor->posted & (1u << slot)) != 0 && incoming_reached[slot] < 0) {
      return ROCE_WAVE_INVALID;
    }
  }
  for (int slot = 0; slot < ROCE_PEER_WAVE_WIDTH; slot++) {
    if ((cursor->posted & (1u << slot)) == 0 || !outgoing_done[slot] || !incoming_reached[slot]) {
      continue;
    }
    cursor->posted &= ~(1u << slot);
    if (cursor->posted == 0 && cursor->wave == (uint32_t)world) {
      cursor->wave = 1;
      cursor->chunk++;
      return ROCE_WAVE_ADVANCED;
    }
    return ROCE_WAVE_RETIRED;
  }
  if (roce_peer_wave_next_slot(cursor) < ROCE_PEER_WAVE_WIDTH &&
      cursor->wave < (uint32_t)world) {
    return !credit_blocked && ready == seq ? ROCE_WAVE_POST : ROCE_WAVE_WAIT;
  }
  return ROCE_WAVE_WAIT;
}

#endif
