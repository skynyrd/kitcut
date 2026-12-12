import { describe, it, expect, vi } from "vitest";
import { fireEvent, render, screen } from "@testing-library/react";
import { ReelSidebar } from "../components/ReelSidebar";
import type { ClipSummary } from "../api";

describe("ReelSidebar Component", () => {
  const mockClips: ClipSummary[] = [
    {
      id: "clip-1",
      name: "video1.mp4",
      duration: 100,
      width: 1920,
      height: 1080,
      fps: 30,
      status: "transcribed",
      language: "en",
      transcribed: true,
      proxy_ready: true,
    },
    {
      id: "clip-2",
      name: "video2.mp4",
      duration: 200,
      width: 1920,
      height: 1080,
      fps: 30,
      status: "created",
      language: null,
      transcribed: false,
      proxy_ready: false,
    },
  ];

  const mockProps = {
    clips: mockClips,
    activeId: "clip-1",
    busyIds: [],
    progressMsg: "",
    pageSize: 5,
    onSelect: vi.fn(),
    onReorder: vi.fn(),
    onRemove: vi.fn(),
    onAddVideos: vi.fn(),
    onTranscribeAll: vi.fn(),
    onStopTranscribe: vi.fn(),
  };

  it("should render sidebar with clips", () => {
    render(<ReelSidebar {...mockProps} />);
    expect(screen.getByText("Videos")).toBeInTheDocument();
    expect(screen.getByText("video1.mp4")).toBeInTheDocument();
    expect(screen.getByText("video2.mp4")).toBeInTheDocument();
  });

  it("should display clip list", () => {
    render(<ReelSidebar {...mockProps} />);
    expect(screen.getByText("Videos")).toBeInTheDocument();
  });

  it("should have Add videos button", () => {
    render(<ReelSidebar {...mockProps} />);
    expect(screen.getByText("+ Add videos")).toBeInTheDocument();
  });

  it("should show Transcribe all button when clips exist", () => {
    render(<ReelSidebar {...mockProps} />);
    expect(screen.getByText("Transcribe all")).toBeInTheDocument();
  });

  it("should show empty state when no clips", () => {
    const emptyProps = { ...mockProps, clips: [] };
    render(<ReelSidebar {...emptyProps} />);
    expect(screen.getByText("No videos yet.")).toBeInTheDocument();
  });

  it("should render clip names", () => {
    render(<ReelSidebar {...mockProps} />);
    // Check that both video files are rendered
    expect(screen.getByText("video1.mp4")).toBeInTheDocument();
  });

  it("should show loading indicator during progress", () => {
    const progressProps = { ...mockProps, progressMsg: "uploading…" };
    render(<ReelSidebar {...progressProps} />);
    expect(screen.getByText(/uploading/)).toBeInTheDocument();
  });

  it("should show Stop transcribing button when transcribing", () => {
    const busyProps = { ...mockProps, busyIds: ["clip-2"] };
    render(<ReelSidebar {...busyProps} />);
    expect(screen.getByText("Stop transcribing")).toBeInTheDocument();
  });

  it("shows the processing stage and a missing source per clip", () => {
    const clips = [
      { ...mockClips[0], source_missing: true },
      mockClips[1],
    ];
    render(
      <ReelSidebar
        {...mockProps}
        model="small"
        clips={clips}
        busyIds={["clip-2"]}
        stageText={{ "clip-2": "transcribing 40%" }}
      />,
    );
    expect(screen.getByText(/source missing: reconnect the drive/)).toBeInTheDocument();
    expect(screen.getByText(/transcribing 40%/)).toBeInTheDocument();
    expect(screen.getByText("Stop transcribing")).toBeInTheDocument();
  });

  it("says once and plainly that a clip without sound is kept whole", () => {
    const silent: ClipSummary = {
      ...mockClips[1],
      id: "clip-3",
      name: "broll.mp4",
      status: "transcribed",
      transcribed: true,
      no_sound: "no_track",
    };
    const { container } = render(<ReelSidebar {...mockProps} clips={[mockClips[0], silent]} />);
    const line = screen.getByText(/No sound: kept whole/);
    expect(line).toHaveTextContent("200.0s · No sound: kept whole");
    expect(line.getAttribute("title")).toMatch(/has no sound.*stays whole unless you cut it by hand/);
    expect(container.querySelectorAll(".bad, .error, .error-box")).toHaveLength(0);
    expect(screen.getAllByText(/No sound/)).toHaveLength(1);
    // processed: nothing left to transcribe
    expect(screen.queryByText("Transcribe all")).toBeNull();
  });

  it("says of a processed clip in which nothing is said that it has no words", () => {
    const ambient: ClipSummary = {
      ...mockClips[1],
      id: "clip-4",
      name: "street.mp4",
      status: "transcribed",
      language: null,
      transcribed: true,
      has_words: false,
    };
    render(<ReelSidebar {...mockProps} clips={[mockClips[0], ambient]} />);
    expect(screen.getByText(/no words/)).toHaveTextContent("200.0s · no words");
    expect(screen.queryByText("Transcribe all")).toBeNull();
  });

  it("asks for room for three clips, or for all of them when there are fewer", () => {
    // the style sheet turns the number into a minimum height: the panels under the list
    // (processing, library) cannot squeeze it away in a short window
    const rows = (container: HTMLElement) =>
      (container.querySelector(".clip-list") as HTMLElement).style.getPropertyValue("--min-rows");
    const { container, rerender } = render(<ReelSidebar {...mockProps} />);
    expect(rows(container)).toBe("2");
    const many = [0, 1, 2, 3, 4].map((i) => ({ ...mockClips[1], id: `clip-${i}`, name: `v${i}.mp4` }));
    rerender(<ReelSidebar {...mockProps} clips={many} />);
    expect(rows(container)).toBe("3");
    rerender(<ReelSidebar {...mockProps} clips={[]} />);
    expect(rows(container)).toBe("0");
  });

  it("offers the run for what changed once every clip is transcribed", () => {
    const onTranscribeAll = vi.fn();
    const done: ClipSummary[] = mockClips.map((c) => ({ ...c, status: "transcribed", transcribed: true }));
    const { rerender } = render(<ReelSidebar {...mockProps} clips={done} onTranscribeAll={onTranscribeAll} />);
    expect(screen.queryByText("Transcribe all")).toBeNull();
    const button = screen.getByText("Process changes");
    expect(button).toBeEnabled();
    expect(button.getAttribute("title")).toMatch(/Proofreading, clean-up and subtitles for what they have not covered yet/);
    fireEvent.click(button);
    expect(onTranscribeAll).toHaveBeenCalledTimes(1);
    // not while a clip is being transcribed, and not while something uploads
    rerender(<ReelSidebar {...mockProps} clips={done} busyIds={["clip-2"]} onTranscribeAll={onTranscribeAll} />);
    expect(screen.queryByText("Process changes")).toBeNull();
    rerender(<ReelSidebar {...mockProps} clips={done} progressMsg="uploading…" onTranscribeAll={onTranscribeAll} />);
    expect(screen.getByText("Process changes")).toBeDisabled();
    // a clip still to transcribe: the button transcribes
    rerender(<ReelSidebar {...mockProps} onTranscribeAll={onTranscribeAll} />);
    expect(screen.getByText("Transcribe all")).toBeEnabled();
    expect(screen.queryByText("Process changes")).toBeNull();
  });
});
