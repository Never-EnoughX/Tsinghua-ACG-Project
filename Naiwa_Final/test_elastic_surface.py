"""Run with python test_elastic_surface.py, or collect using pytest."""

import numpy as np

from elastic_surface import ElasticSurface


def swatch():
    x, y = np.meshgrid(np.linspace(-0.135, 0.135, 5), np.linspace(-0.52, 0.52, 17))
    z = -0.042 * (1.0 - (y / 0.52) ** 2)
    return ElasticSurface(np.stack((x, y, z), axis=-1), (0.0, 0.0, 1.0))


def test_contact_reaction():
    sheet = swatch()
    sheet.set_load(0.36, 0.155)
    sheet.load_q -= 0.012
    before, q_before = sheet.x.copy(), sheet.load_q
    # Probe only the position projection, independently of gravity and pins.
    sheet._contact(1 / 144)
    nodes = sheet.free
    cloth = np.sum(((sheet.x[nodes] - before[nodes]) @ sheet.normal) / sheet.w[nodes])
    ball = sheet.mass * (sheet.load_q - q_before)
    assert ball > 0 and cloth < 0
    assert abs(cloth + ball) < 1.0e-12
    print(f"Contact: sphere {ball:+.7f}, swatch {cloth:+.7f} (mass x displacement)")


def test_hinge_gradient():
    sheet = swatch()
    index = len(sheet.hinge) // 3
    corners = sheet.hinge[index]
    sheet.x[corners[-1], 2] += 0.014
    angle, gradient = sheet._angles(sheet.x)
    differences = []
    epsilon = 1.0e-7
    for slot, vertex in enumerate(corners):
        for axis in range(3):
            p = sheet.x.copy()
            p[vertex, axis] += epsilon
            measured = (sheet._angles(p)[0][index] - angle[index]) / epsilon
            differences.append(abs(measured - gradient[index, slot, axis]))
    assert max(differences) < 0.0001
    print(f"Dihedral derivative: largest absolute error {max(differences):.2e}")


def test_load_and_relaxation():
    samples_per_second = 144
    traces, impulses = [], []
    for loaded in (False, True):
        sheet = swatch()
        if loaded:
            sheet.set_load(0.36, 0.155)
        trace, impulse = [], 0.0
        for step in range(5 * samples_per_second):
            if step == 3 * samples_per_second:
                sheet.remove_load()
            impulse += sheet.step(1 / samples_per_second)
            assert np.isfinite(sheet.x).all()
            assert np.array_equal(sheet.x[~sheet.free], sheet.rest[~sheet.free])
            trace.append(sheet.x[sheet.center, 2])
        traces.append(np.asarray(trace))
        impulses.append(impulse)
    empty, loaded = traces
    second = samples_per_second
    dent = np.mean(empty[2 * second : 3 * second] - loaded[2 * second : 3 * second])
    early = np.ptp(loaded[3 * second : 4 * second])
    late = np.ptp(loaded[4 * second :])
    assert impulses[0] == 0 and impulses[1] > 0
    assert dent > 0.01
    assert 0 < late < 0.2 * early
    assert abs(loaded[-1] - empty[-1]) < 0.001
    print(
        f"Mean extra deflection {dent:.6f}; rebound peak-to-peak {early:.6f} then {late:.6f}."
    )
    print("All ten fixed vertices remain at rest.")


if __name__ == "__main__":
    test_contact_reaction()
    test_hinge_gradient()
    test_load_and_relaxation()
