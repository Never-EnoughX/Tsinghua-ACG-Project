"""Quasi-static lotus load experiment. No playback or offline result lookup.

Runs check_lotus_load.run in a temporary directory to check the default settings.
At each user input, evaluate the production elastic basis, moving hub compliance
and petiole rotation for a mass-weighted Gaussian patch on the actual leaf.
"""

from __future__ import annotations
import os
import math
import sys
from pathlib import Path
import contextlib
import io
import json
import tempfile
import argparse

for key in [
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "OMP_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
]:
    os.environ[key] = "1"
os.environ.setdefault("QT_API", "pyside6")
import numpy as np  # noqa: E402 - set thread limits before starting BLAS

DEFAULT_POINT = (0.58, 0.10)
PRESETS = (0.5, 1.0, 2.0)
SIGMA = 0.072

# Resolve the checked-out solver relative to this script, even outside the repo cwd.
PROJECT = Path(__file__).resolve().parents[2] / "Naiwa_Final/variants/lotus_buoyant"
if not (PROJECT / "cache/lotus_elastic_basis.npz").is_file():
    raise SystemExit("Run this file from a full checkout including the lotus basis.")
sys.path.insert(0, str(PROJECT))
from checks.check_lotus_load import run as reference_run  # noqa: E402
from dynamics.lotus_contact import LotusSystem, HUB_K, HUB_KR  # noqa: E402
from dynamics.bunny_contact import figurine_masses  # noqa: E402


class StaticLeaf:
    def __init__(self):
        leaf = self.leaf = LotusSystem()
        self.xyz = leaf.paint_state()["vertices"].copy()
        self.uv = leaf.rest[:, :2]
        self.mass = float(figurine_masses()[0])
        self.arms = self.xyz - leaf.hub
        self.vertices = len(self.uv)
        self.modes = leaf.B.shape[1]

    def contains(self, point):
        return self.leaf.lookup.query(np.array([point], dtype=float))[0][0] >= 0

    def respond(self, point, multiplier):
        """Input coordinates in m and forces in N. Deflection in mm is positive downwards."""
        if not 0.0 <= multiplier <= 2.0 or not self.contains(point):
            raise ValueError("Load must be between 0 and 2 on the leaf.")
        leaf = self.leaf
        d2 = np.sum((self.uv - point) ** 2, axis=1)
        rho = np.exp(-0.5 * d2 / SIGMA**2) * leaf.mass
        rho /= rho.sum()
        force = -9.81 * self.mass * multiplier
        modal_load = force * (rho @ leaf.B)
        delta_q = modal_load / leaf.eig
        hub_z = force / HUB_K[2]
        moment = np.cross(rho @ self.xyz - leaf.hub, [0.0, 0.0, force])
        omega = moment / HUB_KR
        tissue_mm = -1000 * (leaf.B @ delta_q)
        tilt_mm = -1000 * np.cross(omega, self.arms)[:, 2]
        stem_mm = -1000 * hub_z
        field = tissue_mm + tilt_mm + stem_mm
        measured = float(rho @ field)
        parts = [float(rho @ tissue_mm), float(stem_mm), float(rho @ tilt_mm)]
        if not np.isfinite(field).all() or abs(measured - sum(parts)) > 1e-8:
            raise ArithmeticError("Inconsistent nodal displacement.")
        return dict(
            mass=self.mass * multiplier,
            force=-force,
            total=measured,
            parts=parts,
            field=field,
            residual=float(abs(leaf.eig * delta_q - modal_load).max()),
        )

    def verify(self):
        # Keep the project's recorded results untouched.
        with tempfile.TemporaryDirectory(prefix="naiwa-load-") as temp:
            output = Path(temp) / "check.json"
            with contextlib.redirect_stdout(io.StringIO()):
                reference_run(output)
            ref = json.loads(output.read_text(encoding="utf-8"))[
                "measured_mass_deflection"
            ]
        print(
            "Static load test on the production leaf   |   %d vertices, %d modes"
            % (self.vertices, self.modes)
        )
        print("Weight       Mass    Force    Leaf    Hub    Tilt    Total")
        print("              kg        N       mm     mm      mm       mm")
        for factor, row in zip(PRESETS, ref, strict=True):
            state = self.respond(DEFAULT_POINT, factor)
            values = np.array(
                [state["mass"], state["force"], *state["parts"], state["total"]]
            )
            target = np.array(
                [
                    row["applied_mass_kg"],
                    row["vertical_load_N"],
                    row["blade_deflection_m"] * 1e3,
                    row["petiole_translation_m"] * 1e3,
                    row["petiole_rotation_contribution_m"] * 1e3,
                    row["total_deflection_m"] * 1e3,
                ]
            )
            np.testing.assert_allclose(values, target, rtol=2e-12, atol=1e-11)
            print(
                ("%4.1f x    %6.2f  %7.2f   %5.2f  %5.2f  %6.2f  %7.2f")
                % (factor, *values)
            )
        print("Reference check passed at all three loads.")


def interactive(model, preview_dir=None, smoke=False):
    from PySide6 import QtCore as C, QtGui as G, QtWidgets as W
    from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg as Canvas
    from matplotlib.figure import Figure
    from matplotlib.tri import Triangulation
    from matplotlib.colors import LinearSegmentedColormap, Normalize
    from matplotlib.patches import Circle

    app = W.QApplication.instance() or W.QApplication([])
    app.setApplicationName("荷叶承重实验")
    app.setStyle("Fusion")
    if "Microsoft YaHei" not in G.QFontDatabase.families():
        for filename in ["msyh.ttc", "msyhbd.ttc"]:
            ttc = Path(os.environ.get("WINDIR", "C:/Windows")) / "Fonts" / filename
            if ttc.is_file():
                G.QFontDatabase.addApplicationFont(str(ttc))
    family = next(
        (
            f
            for f in (
                "Microsoft YaHei",
                "Noto Sans CJK SC",
                "PingFang SC",
                "WenQuanYi Zen Hei",
            )
            if f in G.QFontDatabase.families()
        ),
        app.font().family(),
    )
    app.setFont(G.QFont(family, 12))
    ui = W.QWidget()
    ui.setObjectName("base")
    ui.setWindowTitle("悠闲的奶蛙    |    荷叶承重实验")
    ui.setMinimumSize(920, 565)
    ui.setStyleSheet("""
    QWidget#base {background:#F7FAF7; color:#0C3233}
    QLabel {color:#0C3233; background:transparent}
    QPushButton {background:#E3EFEB; border:1px solid #C6DDD5; color:#144843; border-radius:6px;
                   padding:8px 13px; font-size:17px; font-weight:600}
    QPushButton:hover {background:#D0E8DF; border:1px solid #7CB7A8}
    QPushButton:checked {background:#007668; border:1px solid #007668; color:#FFFFFF}
    QPushButton:focus {border:2px solid #0D7668}
    QSlider::groove:horizontal {height:6px; background:#CBDDD7; border-radius:3px}
    QSlider::sub-page:horizontal {background:#007668; border-radius:3px}
    QSlider::handle:horizontal {width:20px; margin:-7px 0; border-radius:10px; background:#075C54}
    QCheckBox {font-size:15px; color:#315856; padding:0px; spacing:8px}
    """)
    wide = W.QSizePolicy.Policy.Expanding
    qt = C.Qt
    right = qt.AlignmentFlag.AlignRight | qt.AlignmentFlag.AlignVCenter

    def label(t, sz=17, b=False, col="#0C3233", alignment=None):
        widget = W.QLabel(t)
        widget.setStyleSheet(
            f"font-size:{sz}px; font-weight:{700 if b else 400}; color:{col}"
        )
        if alignment is not None:
            widget.setAlignment(alignment)
        return widget

    def row(target, gap=10):
        line = W.QHBoxLayout()
        line.setContentsMargins(0, 0, 0, 0)
        line.setSpacing(gap)
        target.addLayout(line)
        return line

    layout = W.QVBoxLayout(ui)
    layout.setContentsMargins(38, 22, 38, 18)
    layout.setSpacing(0)
    top = row(layout)
    top.addWidget(label("荷叶承重实验", 33, True))
    top.addStretch()
    top.addWidget(
        label(
            f"准静态平衡    /    {model.vertices:,} 个节点    /    {model.modes} 个振动模态",
            16,
            False,
            "#365E5B",
        )
    )
    layout.addSpacing(5)
    layout.addWidget(
        label(
            "点击叶面改变受力位置，或拖动滑块改变重量。颜色表示竖直位移，向下为正。",
            17,
            False,
            "#345E5B",
        )
    )
    layout.addSpacing(13)
    body = W.QHBoxLayout()
    body.setContentsMargins(0, 0, 0, 0)
    body.setSpacing(34)
    layout.addLayout(body, 1)
    left = W.QVBoxLayout()
    left.setSpacing(3)
    body.addLayout(left, 14)
    lefttop = row(left)
    lefttop.addWidget(label("叶面位移分布（mm）", 20, True))
    lefttop.addStretch()
    mesh = W.QCheckBox("显示三角网格")
    mesh.setFocusPolicy(qt.FocusPolicy.NoFocus)
    lefttop.addWidget(mesh)
    fig = Figure(figsize=(6.4, 4.6), dpi=100, facecolor="#F7FAF7")
    ax = fig.add_axes([0.024, 0.14, 0.95, 0.855], aspect="equal", frameon=False)
    cax = fig.add_axes([0.11, 0.083, 0.78, 0.029])
    ax.set_axis_off()
    xx, yy = model.uv.T
    tri = Triangulation(xx, yy, model.leaf.faces)
    plot = ax.tripcolor(
        tri, np.zeros_like(xx), shading="gouraud", edgecolors="none", antialiased=True
    )
    ax.set_xlim(xx.min() - 0.06, xx.max() + 0.06)
    ax.set_ylim(yy.min() - 0.06, yy.max() + 0.06)
    outlines = ax.triplot(tri, color="#092E30", lw=0.30, alpha=0.48, zorder=2)
    for item in outlines:
        item.set_visible(False)
    rim = np.flatnonzero(model.leaf.radii >= 1.0 - 1e-10)
    ai = np.r_[rim, rim[0]]
    ax.plot(xx[ai], yy[ai], color="#47726E", lw=1.05)
    ax.plot(
        [0],
        [0],
        marker="+",
        markersize=12,
        markeredgewidth=2.3,
        color="#123E40",
        zorder=4,
    )
    patch = Circle(
        DEFAULT_POINT, SIGMA, facecolor="none", edgecolor="#BD511D", lw=1.6, zorder=5
    )
    ax.add_patch(patch)
    (dot,) = ax.plot(
        *DEFAULT_POINT,
        marker="o",
        ms=9,
        mec="#fffef5",
        mew=1.6,
        color="#DA6123",
        zorder=6,
    )
    cb = fig.colorbar(plot, cax=cax, orientation="horizontal")
    cb.outline.set_visible(False)
    cb.ax.tick_params(colors="#224943", labelsize=11, length=0, pad=4)
    canvas = Canvas(fig)
    canvas.setSizePolicy(wide, wide)
    canvas.setMinimumSize(225, 245)
    canvas.setCursor(qt.CursorShape.CrossCursor)
    left.addWidget(canvas, 1)
    keyrow = row(left)
    keyrow.addWidget(label("●  载荷中心", 15, True, "#B44A1D"))
    keyrow.addWidget(label("＋  叶柄连接点", 15, False, "#234D49"))
    keyrow.addStretch()
    loc = label("", 15, False, "#315F5B", right)
    keyrow.addWidget(loc)

    panel = W.QVBoxLayout()
    panel.setSpacing(3)
    body.addLayout(panel, 10)
    r = row(panel)
    r.addWidget(label("相对载荷", 20, True))
    r.addStretch()
    ratio = label("", 23, True, "#007668", right)
    r.addWidget(ratio)
    force = label("", 17, False, "#315A55")
    panel.addWidget(force)
    slider = W.QSlider(qt.Orientation.Horizontal)
    slider.setRange(0, 200)
    slider.setValue(100)
    slider.setSingleStep(5)
    slider.setPageStep(25)
    slider.setMinimumHeight(29)
    panel.addWidget(slider)
    presets = row(panel)
    buttons = []
    for txt in ["0.5 倍", "1 倍", "2 倍"]:
        btn = W.QPushButton(txt)
        btn.setCheckable(True)
        btn.setFocusPolicy(qt.FocusPolicy.NoFocus)
        buttons.append(btn)
        presets.addWidget(btn)
    panel.addStretch(2)
    panel.addWidget(label("加载区域的平均挠度", 20, True))
    total = label("", 48, True, "#007668")
    panel.addWidget(total)
    panel.addWidget(label("相对静载前的叶面，按载荷分布加权", 15, False, "#456964"))
    panel.addStretch(1)
    components = []
    for item in ["叶片弯曲", "叶柄平移", "叶柄转动"]:
        one = row(panel)
        one.addWidget(label(item, 17))
        one.addStretch()
        value = label("", 18, True, "#0C4440", right)
        components.append(value)
        one.addWidget(value)
    panel.addStretch(2)
    reset = W.QPushButton("恢复标准落点与 1 倍载荷")
    reset.setFocusPolicy(qt.FocusPolicy.NoFocus)
    panel.addWidget(reset)
    layout.addSpacing(15)
    footer = row(layout)
    footer.addWidget(
        label("按 1、2、3 切换载荷     R 复位     F11 全屏", 15, False, "#416763")
    )
    footer.addStretch()
    footer.addWidget(
        label(
            "高斯载荷宽度 72 mm，基准质量取第 1 只兔子。", 15, False, "#416763", right
        )
    )
    now = {"point": DEFAULT_POINT}

    def recolor():
        # Use a common physical color scale for all weights at a given point.
        envelope = model.respond(now["point"], 2.0)["field"]
        low = min(-10, 10 * math.floor(envelope.min() / 10))
        high = max(20, 10 * math.ceil(envelope.max() / 10))
        scale = Normalize(low, high)
        colors = [
            (0, "#4387BB"),
            (scale(0), "#E2EDE4"),
            (scale(high * 0.36), "#74C9AA"),
            (scale(high * 0.68), "#128475"),
            (1, "#073837"),
        ]
        plot.set_cmap(LinearSegmentedColormap.from_list("physical", colors, 512))
        plot.set_norm(scale)
        steps = 10 if high - low <= 75 else (20 if high - low <= 140 else 40)
        ticks = sorted(
            set(
                [low, 0, high]
                + [
                    k
                    for k in range(-160, 220, steps)
                    if low + steps * 0.7 <= k <= high - steps * 0.7
                ]
            )
        )
        cb.set_ticks(ticks)

    def refresh(*_):
        value = slider.value() / 100.0
        data = model.respond(now["point"], value)
        now["data"] = data
        ratio.setText(f"{value:.2f} 倍")
        total.setText(f"{data['total']:.2f} mm")
        force.setText(f"质量 {data['mass']:.2f} kg     向下 {data['force']:.2f} N")
        for v, x in zip(components, data["parts"]):
            v.setText(f"{abs(x) if abs(x) < 0.0001 else x:.2f} mm")
        for f, btn in zip(PRESETS, buttons):
            btn.setChecked(abs(f - value) < 1e-7)
        point = now["point"]
        patch.center = point
        dot.set_data([point[0]], [point[1]])
        loc.setText(f"落点  ({point[0]:.2f}, {point[1]:.2f})  m")
        plot.set_array(data["field"])
        canvas.draw_idle()

    def move_point(x, y):
        xy = (float(x), float(y))
        if not model.contains(xy):
            return False
        now["point"] = xy
        recolor()
        refresh()
        return True

    def click(event):
        if event.inaxes is ax and event.button == 1:
            move_point(event.xdata, event.ydata)

    def restore(*_):
        slider.blockSignals(True)
        slider.setValue(100)
        slider.blockSignals(False)
        move_point(*DEFAULT_POINT)

    def show_mesh(active):
        for item in outlines:
            item.set_visible(active)
        canvas.draw_idle()

    def toggle_screen():
        ui.showMaximized() if ui.isFullScreen() else ui.showFullScreen()

    shortcuts = []

    def bind(key, fn):
        s = G.QShortcut(G.QKeySequence(key), ui)
        s.activated.connect(fn)
        shortcuts.append(s)

    canvas.mpl_connect("button_press_event", click)
    mesh.toggled.connect(show_mesh)
    reset.clicked.connect(restore)
    slider.valueChanged.connect(refresh)
    for i, btn in enumerate(buttons):

        def choose(*_, k=i):
            slider.setValue(round(100 * PRESETS[k]))
            refresh()

        btn.clicked.connect(choose)
        bind(str(i + 1), choose)
    bind("R", restore)
    bind("F11", toggle_screen)
    bind("Esc", lambda: ui.showMaximized() if ui.isFullScreen() else ui.close())
    restore()
    if preview_dir or smoke:
        if not G.QFontMetrics(ui.font()).inFont("荷"):
            print("Install a Chinese font for the interface labels.")
        from PySide6.QtTest import QTest

        def snap(name):
            app.processEvents()
            canvas.draw()
            app.processEvents()
            if preview_dir:
                filename = Path(preview_dir) / (name + ".png")
                if not ui.grab().save(str(filename)):
                    raise OSError(str(filename))

        ui.resize(1240, 710)
        ui.show()
        ui.activateWindow()
        app.processEvents()
        snap("base")
        for i, f in enumerate(PRESETS):
            QTest.keyClick(ui, getattr(qt.Key, "Key_" + str(i + 1)))
            app.processEvents()
            np.testing.assert_allclose(now["data"]["mass"], model.mass * f)
        snap("double")
        mesh.setChecked(True)
        slider.setValue(135)
        app.processEvents()
        # A synthetic click uses the displayed mesh transform and the real Qt event path.
        dest = (-0.53, 0.36)
        px, py = ax.transData.transform(dest)
        dpr = canvas.devicePixelRatioF()
        QTest.mouseClick(
            canvas,
            qt.MouseButton.LeftButton,
            pos=C.QPoint(round(px / dpr), round(canvas.height() - py / dpr)),
        )
        app.processEvents()
        assert np.linalg.norm(np.array(now["point"]) - dest) < 0.02
        assert not move_point(9.0, -6.0)
        snap("offset")
        ui.resize(960, 575)
        QTest.keyClick(ui, qt.Key.Key_R)
        app.processEvents()
        snap("small")
        assert now["point"] == DEFAULT_POINT and slider.value() == 100
        assert all(o.isVisible() and o.text() for o in [total, *components])
        ui.close()
        app.processEvents()
        print("UI checks passed.")
        return 0
    ui.resize(1190, 716)
    ui.showMaximized()
    return app.exec()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--check",
        action="store_true",
        help="run numerical checks without opening a window",
    )
    parser.add_argument("--preview", type=Path, help="write local UI QA frames")
    parser.add_argument("--smoke", action="store_true", help="test UI and close")
    args = parser.parse_args()
    if args.preview:
        args.preview.mkdir(parents=True, exist_ok=True)
    if args.preview or args.smoke:
        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    m = StaticLeaf()
    m.verify()
    if args.check:
        sys.exit(0)
    try:
        sys.exit(interactive(m, args.preview, args.smoke))
    except ImportError as e:
        print("The interactive view requires PySide6 and Matplotlib:", e)
        print(
            "The numerical comparison above is available without the graphical packages."
        )
        sys.exit(2)
