"""Slide 5–9 excerpts. Frame numbers are zero-based. End indices are exclusive."""

# All rectangles use the 720-square reference grid. The input is four times larger.
CUTS = {
    "leaf": (
        960,
        720,
        [
            (152, 226, (222, 216, 352, 264)),
            (151, 183, (285, 256, 256, 192)),
            (187, 225, (266, 263, 240, 180)),
        ],
    ),
    "roll": (
        960,
        720,
        [
            (290, 375, (148, 262, 336, 252)),
            (295, 327, (191, 292, 228, 171)),
            (317, 376, (137, 356, 216, 162)),
        ],
    ),
    "push": (880, 960, [(16, 123, (44, 38, 528, 576))]),
    "recoil": (880, 960, [(24, 105, (85, 126, 352, 384))]),
}


def segment(movie, i, start, stop, rect, width, height):
    x, y, w, h = rect
    if not (
        w * height == h * width
        and 0 <= start < stop <= 468
        and 0 <= x <= 720 - w
        and 0 <= y <= 720 - h
    ):
        raise ValueError(f"Invalid shot {start}:{stop}, {rect}")
    # Exactly 96 source frames occupy five seconds in the released 19.2 fps MP4.
    anchor = (start // 96) * 96
    args = ["-ss", str((anchor // 96) * 5), "-threads", "3", "-i", movie]
    graph = (
        f"[{i}:v]trim=start_frame={start - anchor}:end_frame={stop - anchor},setpts=PTS-STARTPTS,"
        f"crop={w * 4}:{h * 4}:{x * 4}:{y * 4},scale={width}:{height}:flags=lanczos,"
        f"setsar=1,format=yuv420p[s{i}]"
    )
    return args, graph


def clips(movie, out, encode):
    for name, (width, height, segments) in CUTS.items():
        inputs, filters, ends = [], [], []
        count = 0
        for i, (start, stop, rect) in enumerate(segments):
            args, graph = segment(movie, i, start, stop, rect, width, height)
            inputs.extend(args)
            filters.append(graph)
            count += stop - start
            ends.append(count)
        sources = "".join(f"[s{i}]" for i in range(len(segments)))
        filters.append(
            f"{sources}concat=n={len(segments)}:v=1:a=0,settb=1/12000,setpts=N*600[out]"
        )
        encode(out, inputs, ";".join(filters), name, count, 20, ends[:-1])


def section_clip(movie, out, encode):
    # 36 real-time frames to locate the first landing, then one frame per
    # mechanical substep. The latter is 384/24 = 16 times slower than physics.
    inputs, wide = segment(movie, 0, 154, 190, (134, 209, 444, 333), 960, 720)
    for frame in range(528, 690):
        if not (out / f"shot_{frame:04d}.png").is_file():
            raise FileNotFoundError(
                f"Missing step {frame}. Run the impact render stage first."
            )
    inputs.extend(
        ["-framerate", "24", "-start_number", "528", "-i", out / "shot_%04d.png"]
    )
    filters = [
        wide,
        "[1:v]trim=end_frame=162,scale=960:720:out_color_matrix=bt709:out_range=tv,format=yuv420p,setsar=1[s1]",
        "[s0][s1]concat=n=2:v=1:a=0,settb=1/12000,setpts=N*500[out]",
    ]
    encode(out, inputs, ";".join(filters), "belly", 198, 24, [36])
