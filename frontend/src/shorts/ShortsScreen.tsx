/** Short vertical clips of the best moments of the finished video. */
import type { ReactNode } from 'react'
import type { ClipSummary, Reel } from '../api'

interface Props {
  reel: Reel
  clips: ClipSummary[]
  /** shown in the side column (the processing panel) */
  side?: ReactNode
  onOpenReview: () => void
}

export function ShortsScreen({ reel, side }: Props) {
  return (
    <div className="reel-layout">
      <section className="panel" aria-label="Shorts">
        <h2>Shorts</h2>
        <p className="muted">The shorts of “{reel.name}”.</p>
      </section>
      {side}
    </div>
  )
}
