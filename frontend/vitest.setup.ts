import "@testing-library/jest-dom"

// jsdom plays nothing: pausing or emptying a <video>/<audio> there only logs
// "not implemented". A test that looks at these calls puts its own spy on them.
if (typeof HTMLMediaElement !== "undefined") {
  HTMLMediaElement.prototype.pause = () => {}
  HTMLMediaElement.prototype.load = () => {}
}
