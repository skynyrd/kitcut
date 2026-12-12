/** Lanes for bars that may overlap (shorts on the seek bar): each bar goes
 *  into the first lane where it does not overlap the bar before it; with
 *  every lane taken, into the one that frees up first. DOM-free. */
export function lanes(spans: [number, number][], maxLanes: number): number[] {
  const order = spans.map((_, i) => i).sort((a, b) => spans[a][0] - spans[b][0] || spans[a][1] - spans[b][1])
  const ends: number[] = []
  const out = new Array<number>(spans.length).fill(0)
  for (const i of order) {
    const [a, b] = spans[i]
    let lane = ends.findIndex((e) => e <= a)
    if (lane < 0) {
      if (ends.length < maxLanes) lane = ends.length
      else lane = ends.indexOf(Math.min(...ends))
    }
    ends[lane] = Math.max(ends[lane] ?? -Infinity, b)
    out[i] = lane
  }
  return out
}
