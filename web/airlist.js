// Turns the once-a-second identification snapshots into a list that holds still.
//
//  * a weak signal has to be around for a few seconds before it gets a row
//  * a row that goes quiet stays put, dimmed, for a while before it moves to "Recently heard"
//  * wording (name, confidence, pattern, strength) only changes once the new wording has stuck
//  * rows are ordered by frequency, not by strength, so they don't trade places
//
// Alerts skip all of that and show immediately.
"use strict";

class AirList {
  static CONFIRM = 4;        // snapshots a weak signal must be active in before it's listed
  static RELABEL = 3;        // snapshots in a row a new wording must hold
  static QUIET_MS = 30000;   // how long a silent row keeps its place
  static VANISH_MS = 10000;  // how long to keep a row the server no longer reports

  constructor() { this.clear(); }
  clear() { this.rows = []; }

  static wording(it) { return [it.label, it.category, it.confidence, it.behavior_text, it.strength].join("|"); }

  // Same signal? Ids restart when the radio restarts, and a signal can come back under a new id.
  static near(row, it) {
    if (row.it.band || it.band) return row.it.band === it.band && row.it.label === it.label;
    return Math.abs(row.it.f - it.f) <= Math.max(row.it.bw, it.bw, 20e3) / 2;
  }

  update(snap, now, onNewId) {
    const free = new Set(this.rows), pairs = [], rest = [];
    for (const it of snap.items) {
      const row = this.rows.find((r) => free.has(r) && r.it.id === it.id && (it.band || AirList.near(r, it)));
      if (row) { free.delete(row); pairs.push([row, it]); } else rest.push(it);
    }
    for (const it of rest) {
      let row = [...free].find((r) => AirList.near(r, it) && r.held.label === it.label);
      if (row) { free.delete(row); if (onNewId) onNewId(row.it.id, it.id); }
      else {
        row = { it, held: it, seen: 0, shown: false, next: null, nextN: 0, lastActive: it.active ? now : -Infinity, sortF: it.f, snr: it.snr_db };
        this.rows.push(row);
      }
      pairs.push([row, it]);
    }
    for (const [row, it] of pairs) {
      row.it = it; row.gone = null;
      if (it.active) { row.lastActive = now; row.seen++; }
      row.snr += 0.2 * (it.snr_db - row.snr);
      if (it.alert || it.strength !== "weak" || row.seen >= AirList.CONFIRM) row.shown = true;
      const w = AirList.wording(it);
      if (it.alert || !row.shown || w === AirList.wording(row.held)) { row.held = it; row.nextN = 0; }
      else {
        row.nextN = w === row.next ? row.nextN + 1 : 1;
        row.next = w;
        if (row.nextN >= AirList.RELABEL) { row.held = it; row.nextN = 0; }
      }
    }
    for (const row of free) if (row.gone == null) row.gone = now;
    this.rows = this.rows.filter((r) => r.gone == null || (r.shown && now - r.gone < AirList.VANISH_MS));
    return this.view(now);
  }

  view(now) {
    return this.rows.filter((r) => r.shown).map((r) => {
      const { it, held } = r, on = it.active && r.gone == null;
      return {
        ...it,
        label: held.label, category: held.category, confidence: held.confidence, desc: held.desc, why: held.why,
        behavior_text: held.behavior_text, strength: held.strength,
        alert: on ? it.alert : null,
        state: on ? "on" : now - r.lastActive < AirList.QUIET_MS ? "quiet" : "recent",
        sortF: r.sortF, rank: Math.round(r.snr / 5),
      };
    });
  }
}
if (typeof module !== "undefined") module.exports = { AirList };
