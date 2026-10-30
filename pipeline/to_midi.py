"""Very small MIDI writer (no dependencies) for a playback DEMO of recognised balungan.

Only the balungan skeleton plus gong / kenong / kempul hits are played; this is not a gamelan performance
(no garap, no bonang/gender elaboration). Gamelan tunings are approximated with pitch bend on one channel.
"""
import struct

# approximate cents above degree 1 (tunings differ per gamelan set; these are typical textbook values)
PELOG = {'1': 0, '2': 120, '3': 270, '4': 540, '5': 670, '6': 785, '7': 950}
SLENDRO = {'1': 0, '2': 240, '3': 480, '5': 720, '6': 960}
OCT_SHIFT = {'low': -1200, 'mid': 0, 'high': 1200, '': 0}
BASE = 62            # degree 1 (mid) ~ D4
TPB = 480            # ticks per beat


def _vlq(n):
    out = [n & 0x7F]; n >>= 7
    while n: out.append((n & 0x7F) | 0x80); n >>= 7
    return bytes(reversed(out))


def _track(events):
    """events: list of (abs_tick, bytes). Returns an MTrk chunk."""
    events.sort(key=lambda e: e[0]); data = b''; t = 0
    for tick, msg in events:
        data += _vlq(tick - t) + msg; t = tick
    data += _vlq(0) + b'\xff\x2f\x00'
    return b'MTrk' + struct.pack('>I', len(data)) + data


def rows_to_midi(rows, path, laras='pelog', bpm=60):
    scale = PELOG if laras == 'pelog' else SLENDRO
    notes = [n for r in rows for n in r]
    # timing: one beat per note; notes under one duration line share a beat
    times, t, i = [], 0, 0
    while i < len(notes):
        if 'garis' in notes[i]['marks']:
            j = i
            while j < len(notes) and 'garis' in notes[j]['marks'] and j - i < 4: j += 1
            k = j - i; d = TPB // k
            for q in range(k): times.append((t + q * d, d))
            t += TPB; i = j
        else:
            times.append((t, TPB)); t += TPB; i += 1
    bal = [(0, b'\xff\x51\x03' + int(60e6 / bpm).to_bytes(3, 'big')), (0, bytes([0xC0, 11]))]  # vibraphone
    hits = [(0, bytes([0xC1, 14])), (0, bytes([0xC2, 12])), (0, bytes([0xC3, 14]))]  # gong / kenong / kempul
    last_on = None
    for n, (start, dur) in zip(notes, times):
        if n['note'] == '.':  # pin: hold the previous tone
            pass
        elif n['note'] in scale:
            cents = scale[n['note']] + OCT_SHIFT[n['octave']]
            semis = cents / 100.0; key = BASE + int(round(semis)); frac = semis - round(semis)
            bend = int(8192 + frac / 2.0 * 8192); bend = max(0, min(16383, bend))
            if last_on is not None: bal.append((start, bytes([0x80, last_on, 0])))
            bal.append((start, bytes([0xE0, bend & 0x7F, bend >> 7])))
            bal.append((start, bytes([0x90, key, 90]))); last_on = key
        for m in n['marks']:
            if m == 'gong': hits += [(start, bytes([0x91, 38, 120])), (start + 4 * TPB, bytes([0x81, 38, 0]))]
            elif m == 'kenong': hits += [(start, bytes([0x92, 74, 90])), (start + 2 * TPB, bytes([0x82, 74, 0]))]
            elif m == 'kempul': hits += [(start, bytes([0x93, 50, 100])), (start + 2 * TPB, bytes([0x83, 50, 0]))]
    if last_on is not None: bal.append((t + TPB, bytes([0x80, last_on, 0])))
    head = b'MThd' + struct.pack('>IHHH', 6, 1, 2, TPB)
    open(path, 'wb').write(head + _track(bal) + _track(hits))
