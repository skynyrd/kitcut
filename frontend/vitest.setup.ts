import "@testing-library/jest-dom"
import { afterEach } from "vitest"
import { forgetPlaces } from "./src/place"

// where a test left a video (playhead, selection) is not where the next one finds it
afterEach(() => forgetPlaces())

// jsdom plays nothing: pausing or emptying a <video>/<audio> there only logs
// "not implemented". A test that looks at these calls puts its own spy on them.
if (typeof HTMLMediaElement !== "undefined") {
  HTMLMediaElement.prototype.pause = () => {}
  HTMLMediaElement.prototype.load = () => {}
}
