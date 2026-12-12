/** The text of the finished video: what the proofreader changed or is unsure
 *  about, and the subtitles in each language. */
import type { ReactNode } from 'react'
import type { ClipSummary, Reel } from '../api'

interface Props {
  reel: Reel
  clips: ClipSummary[]
  /** shown in the side column (the processing panel) */
  side?: ReactNode
  onOpenEditor: () => void
}

export function SubtitlesScreen({ reel, side }: Props) {
  return (
    <div className="reel-layout">
      <section className="panel" aria-label="Subtitles">
        <h2>Subtitles</h2>
        <p className="muted">The subtitles of “{reel.name}”.</p>
      </section>
      {side}
    </div>
  )
}
