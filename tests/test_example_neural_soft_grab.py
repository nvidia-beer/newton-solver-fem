# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0
"""The Baymax of the neural soft optimizer example is grabbed, held and released with the mouse, with both solvers.

No window is opened. A stand-in for the viewer's window records the handlers that the pick tool pushes on it, and
the tests call them with the events that pyglet would dispatch. The camera is a pinhole camera with the
conventions of the viewer's camera: rays through framebuffer pixels and column-major view and projection matrices.
"""

import contextlib
import math
import os
import sys
import types
import unittest
from unittest import mock

import numpy as np
import warp as wp
from newton.viewer import ViewerNull

from newton_solver_fem import MaterialHolds, boundary_faces
from newton_solver_fem.examples import example_neural_soft_optimizer as example_module

DEVICE = os.environ.get("NEWTON_TEST_DEVICE", "cpu")
ON_CUDA = wp.get_device(DEVICE).is_cuda

# The codes of pyglet for the right and middle mouse buttons and the Esc key, and what a handler returns for a
# consumed event. The pick tool reads them from pyglet when the viewer has a window; this module stands in for it
# so that building the tool loads no window system.
RIGHT, MIDDLE, ESCAPE = 4, 2, 65307
PYGLET = types.SimpleNamespace(
    window=types.SimpleNamespace(
        mouse=types.SimpleNamespace(RIGHT=RIGHT, MIDDLE=MIDDLE), key=types.SimpleNamespace(ESCAPE=ESCAPE)
    ),
    event=types.SimpleNamespace(EVENT_HANDLED=True),
)
HANDLERS = ("on_deactivate", "on_key_press", "on_mouse_drag", "on_mouse_press", "on_mouse_release", "on_resize")
HOLD_ARRAYS = ("nodes", "parents", "weights", "enabled", "fractions", "offsets", "requested", "driven")

# Frames for which the grabbed body hangs before its rest is checked, and the bound [m] on the distance of the
# grip from the point m g / k below the target.
HANG_FRAMES = 150
SAG_TOLERANCE = 5.0e-5
# Frames after which the released body has to lie at rest.
REST_FRAMES = 150
# Frames of the catch that the CPU can afford with the neural solver.
CATCH_FRAMES = 3
# Frames after which the dropped body lies at rest, as in the tests of the example, and frames after which a body
# that was released from a request it could not follow has to lie at rest again.
LYING_FRAMES = 180
RELEASE_FRAMES = 120
# Frames of free fall before a grab whose clearance is checked, frames for which a part of the falling body is
# held, and the length [m] and the frames of a drag that makes the lying body turn under its hold: the target
# arrives after 240 of them.
FALL_FRAMES = 6
HELD_FRAMES = 300
LONG_DRAG = 2.0
LONG_DRAG_FRAMES = 420


class Window:
    """What the pick tool reads of a window: its size [px], its framebuffer size [px] and the pushed handlers."""

    size = (1280, 720)
    framebuffer = (2560, 1440)

    def __init__(self):
        self.handlers = {}

    def get_size(self):
        return self.size

    def get_framebuffer_size(self):
        return self.framebuffer

    def push_handlers(self, **handlers):
        self.handlers.update(handlers)


class Camera:
    """A pinhole camera with z up, a vertical field of view of 45 degrees and the pose arguments of the viewer."""

    def __init__(self, width, height):
        self.width, self.height = width, height
        self.slope = math.tan(math.radians(45.0) / 2.0)
        self.near, self.far = 0.01, 1000.0
        self.pos = np.zeros(3)
        self.pitch, self.yaw = 0.0, -180.0

    def get_front(self):
        pitch, yaw = math.radians(self.pitch), math.radians(self.yaw)
        return np.array([math.cos(yaw) * math.cos(pitch), math.sin(yaw) * math.cos(pitch), math.sin(pitch)])

    def frame(self):
        front = self.get_front()
        right = np.cross(front, (0.0, 0.0, 1.0))
        right /= np.linalg.norm(right)
        return front, right, np.cross(right, front)

    def get_world_ray(self, x, y):
        """Return origin [m] and unit direction of the ray through the framebuffer pixel (x, y), origin bottom left."""
        front, right, up = self.frame()
        u, v = 2.0 * x / self.width - 1.0, 2.0 * y / self.height - 1.0
        direction = front + right * (u * self.slope * self.width / self.height) + up * (v * self.slope)
        return self.pos.copy(), direction / np.linalg.norm(direction)

    def get_view_matrix(self):
        front, right, up = self.frame()
        view = np.eye(4)
        view[:3, :3] = (right, up, -front)
        view[:3, 3] = -view[:3, :3] @ self.pos
        return view.flatten(order="F")

    def get_projection_matrix(self):
        projection = np.zeros((4, 4))
        projection[0, 0] = self.height / (self.width * self.slope)
        projection[1, 1] = 1.0 / self.slope
        projection[2, 2] = -(self.far + self.near) / (self.far - self.near)
        projection[2, 3] = -2.0 * self.far * self.near / (self.far - self.near)
        projection[3, 2] = -1.0
        return projection.flatten(order="F")


class Viewer(ViewerNull):
    """A viewer that draws nothing and has what the pick tool reads of the OpenGL viewer."""

    def __init__(self):
        super().__init__()
        self.renderer = types.SimpleNamespace(window=Window())
        self.camera = Camera(*Window.framebuffer)
        self.ui_callbacks = []

    def set_camera(self, pos, pitch=None, yaw=None):
        self.camera.pos = np.asarray(pos, dtype=np.float64)
        self.camera.pitch, self.camera.yaw = pitch, yaw

    def register_ui_callback(self, callback, position="side"):
        self.ui_callbacks.append((callback, position))


class Mouse:
    """Sends mouse and key events to the handlers on the window, at window pixels with the origin bottom left."""

    def __init__(self, viewer):
        self.camera = viewer.camera
        self.handlers = viewer.renderer.window.handlers

    def pixel(self, point):
        """Return the window pixel at which the camera sees the world ``point`` [m]."""
        view = self.camera.get_view_matrix().reshape((4, 4), order="F")
        projection = self.camera.get_projection_matrix().reshape((4, 4), order="F")
        clip = projection @ view @ np.append(np.asarray(point, dtype=np.float64), 1.0)
        return (clip[:2] / clip[3] + 1.0) * np.asarray(Window.size) / 2.0

    def press(self, pixel, button=RIGHT):
        return self.handlers["on_mouse_press"](float(pixel[0]), float(pixel[1]), button, 0)

    def drag(self, pixel, button=RIGHT):
        return self.handlers["on_mouse_drag"](float(pixel[0]), float(pixel[1]), 0.0, 0.0, button, 0)

    def release(self, pixel, button=RIGHT):
        return self.handlers["on_mouse_release"](float(pixel[0]), float(pixel[1]), button, 0)

    def key(self, symbol):
        return self.handlers["on_key_press"](symbol, 0)


class Panel:
    """Collects the lines that the example writes to its side panel and presses the buttons named in ``press``."""

    def __init__(self, press=()):
        self.lines, self.buttons, self.pressed = [], [], set(press)

    def text(self, line):
        self.lines.append(line)

    text_wrapped = text

    def button(self, label):
        self.buttons.append(label)
        return label in self.pressed


@contextlib.contextmanager
def grabbing_example(*arguments):
    """Yield the example built from ``arguments`` on the test device, with the stand-in window and its mouse."""
    args = example_module.Example.create_parser().parse_args(arguments)
    with wp.ScopedDevice(DEVICE):
        viewer = Viewer()
        try:
            with mock.patch.dict(sys.modules, {"pyglet": PYGLET}):
                example = example_module.Example(viewer, args)
            yield example, Mouse(viewer)
        finally:
            viewer.close()


def pointers(holds):
    """Return the device addresses of the arrays of ``holds`` that a recorded frame reads."""
    return {name: getattr(holds, name).ptr for name in HOLD_ARRAYS}


def measures(example):
    """Return positions [m], velocities [m/s] and the determinant of the deformation gradient of every tetrahedron."""
    q = example.state_0.particle_q.numpy().astype(np.float64)
    qd = example.state_0.particle_qd.numpy().astype(np.float64)
    corners = q[example.model.tet_indices.numpy().reshape(-1, 4)]
    gradients = (corners[:, 1:] - corners[:, :1]).transpose(0, 2, 1) @ example.model.tet_poses.numpy()
    return q, qd, np.linalg.det(gradients)


def centre_of_mass(example, q):
    mass = example.model.particle_mass.numpy().astype(np.float64)
    return mass @ q / mass.sum()


def kinetic_energy(example, qd):
    """Return the kinetic energy [J] of the body at the velocities ``qd`` [m/s]."""
    mass = example.model.particle_mass.numpy().astype(np.float64)
    return 0.5 * float(mass @ np.sum(qd * qd, axis=1))


def aim(example, q, vertex):
    """Return the centroid [m] of the surface triangle at ``vertex`` that the camera sees most squarely.

    The pointer aims inside a triangle. A ray through a vertex of the mesh can pass between the triangles around
    it in single precision, and the pick, which is two-sided, then finds the far side of the body: aimed at the
    highest vertex of the lying body, it grabbed a point 0.09 m behind that vertex.
    """
    surface = boundary_faces(example.model.tet_indices.numpy().reshape(-1, 4))[0]
    corners = q[surface[(surface == vertex).any(axis=1)]]
    normals = np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])
    normals /= np.linalg.norm(normals, axis=1, keepdims=True)
    centroids = corners.mean(axis=1)
    views = example.viewer.camera.pos - centroids
    views /= np.linalg.norm(views, axis=1, keepdims=True)
    return centroids[np.argmax(np.abs(np.sum(normals * views, axis=1)))]


def parts(example):
    """Return the surface vertices of the head, of the feet and of one arm, told apart in the upright rest shape."""
    shape = example.model.particle_q.numpy().astype(np.float64)
    surface = np.unique(boundary_faces(example.model.tet_indices.numpy().reshape(-1, 4))[0])
    height, reach = ((shape[surface, axis] - shape[:, axis].min()) / np.ptp(shape[:, axis]) for axis in (2, 0))
    return {"head": surface[height > 0.85], "foot": surface[height < 0.08], "arm": surface[reach > 0.9]}


def grab(case, example, mouse, q, vertices):
    """Press the right button on the highest of ``vertices`` that the camera sees; return the grabbed point [m].

    A vertex behind another part of the body is passed over: the pick finds that part, and Esc cancels the grab.
    """
    tool = example.screen_pick
    for vertex in vertices[np.argsort(-q[vertices, 2])]:
        point = aim(example, q, vertex)
        case.assertTrue(mouse.press(mouse.pixel(point)))
        if tool.active and np.linalg.norm(tool.target - point) < 1.0e-3:
            return tool.target.copy()
        mouse.key(ESCAPE)
    case.fail("The camera sees none of the vertices")


def put_aside(example, offset):
    """Move the whole body of the reference solver by ``offset`` [m] between two frames.

    No solver does this. It draws the targets of the holds after their grips in the next substep, as a body does
    that a hold cannot keep, without the frames that such a body takes.
    """
    for state in (example.state_0, example.state_1):
        state.particle_q.assign(state.particle_q.numpy() + np.asarray(offset, dtype=np.float32))


def gate(example):
    """Return the balance gate of the neural solver, or ``None`` for the reference solver, which has none."""
    return int(example.solver.balance_gate.numpy()[0]) if example.neural else None


def expected_gate(example, held):
    """Return the gate that the example has to show: 0 exactly while a hold exists, with the neural solver."""
    if not example.neural:
        return None
    return 0 if held else 1


class TestGrabWiring(unittest.TestCase):
    """The mouse reaches the holds, with both solvers on any device; no frame is stepped here."""

    def check_events(self, solver):
        with grabbing_example("--solver", solver) as (example, mouse):
            tool, holds, viewer = example.screen_pick, example.holds, example.viewer
            self.assertIsInstance(holds, MaterialHolds)
            self.assertEqual(sorted(mouse.handlers), list(HANDLERS))
            for name in HANDLERS:
                self.assertEqual(mouse.handlers[name], getattr(tool, name))
            # The overlay is registered after set_model, which would have dropped it.
            self.assertIs(viewer.model, example.model)
            self.assertEqual(viewer.ui_callbacks, [(tool.draw_overlay, "free")])
            self.assertEqual((holds.count, holds.capacity, gate(example)), (0, 16, expected_gate(example, False)))
            weight = float(example.model.particle_mass.numpy().astype(np.float64).sum()) * example.args.gravity
            # The limit is the weight plus the force that accelerates the body at 9.81 m/s^2: twice the weight here.
            self.assertAlmostEqual(holds.maximum_force, 2.0 * weight, delta=1.0e-3 * weight)
            # The spring of the cutting example, on a smaller patch that follows the pointer at half the speed.
            self.assertEqual((holds.stiffness, holds.radius, holds.maximum_speed), (10000.0, 0.03, 0.5))
            before = pointers(holds)
            graph, stepper = example.graph, example.solver

            # A press on the sky is consumed, so that the viewer's own picking stays off, and grabs nothing.
            self.assertTrue(mouse.press((5.0, 715.0)))
            self.assertFalse(tool.active)
            self.assertEqual((holds.count, gate(example)), (0, expected_gate(example, False)))

            # A press on the body: the camera sees the centre of mass through the front of the belly.
            q = example.state_0.particle_q.numpy().astype(np.float64)
            pixel = mouse.pixel(centre_of_mass(example, q))
            self.assertTrue(mouse.press(pixel))
            self.assertTrue(tool.active)
            self.assertEqual((holds.count, holds.active, gate(example)), (1, 0, expected_gate(example, True)))
            hit = tool.target.copy()
            # The grabbed point is on the surface, on the ray of the pixel, between the camera and the centre.
            np.testing.assert_allclose(mouse.pixel(hit), pixel, atol=1.0e-3)
            eye = viewer.camera.pos
            self.assertLess(np.linalg.norm(hit - eye), np.linalg.norm(centre_of_mass(example, q) - eye))
            self.assertLess(np.abs(q - hit).sum(axis=1).min(), 0.03)
            np.testing.assert_allclose(holds.requested.numpy()[0], hit, atol=1.0e-6)
            np.testing.assert_allclose(holds.driven.numpy()[0], hit, atol=1.0e-6)
            enabled = holds.enabled.numpy()
            self.assertGreater(int(enabled[:64].sum()), 16)
            self.assertFalse(enabled[64:].any())
            self.assertAlmostEqual(float(holds.fractions.numpy()[:64][enabled[:64] != 0].sum()), 1.0, delta=1.0e-5)

            # A drag moves the request in the plane through the grabbed point that faces the camera; the window
            # has two framebuffer pixels per window pixel, and the target is seen at the pixel of the pointer.
            pointer = pixel + (40.0, 60.0)
            self.assertTrue(mouse.drag(pointer))
            target = tool.target.copy()
            np.testing.assert_allclose(mouse.pixel(target), pointer, atol=1.0e-3)
            self.assertAlmostEqual(float(np.dot(target - hit, viewer.camera.get_front())), 0.0, delta=1.0e-9)
            np.testing.assert_allclose(holds.requested.numpy()[0], target, atol=1.0e-6)
            # The driven target, which the springs pull to, waits for the substeps to move it.
            np.testing.assert_allclose(holds.driven.numpy()[0], hit, atol=1.0e-6)

            # Esc cancels the grab and leaves no marker; without a grab Esc is left to the viewer.
            self.assertTrue(mouse.key(ESCAPE))
            self.assertFalse(tool.active)
            self.assertEqual((holds.count, holds.active, len(tool.pins)), (0, None, 0))
            self.assertEqual(gate(example), expected_gate(example, False))
            self.assertFalse(holds.enabled.numpy().any())
            self.assertIsNone(mouse.key(ESCAPE))

            # A release leaves a hold at a marker; the panel button releases all holds and removes the markers.
            self.assertTrue(mouse.press(pixel))
            self.assertTrue(mouse.drag(pointer))
            self.assertTrue(mouse.release(pointer))
            self.assertFalse(tool.active)
            self.assertEqual((holds.count, holds.active, len(tool.pins)), (1, None, 1))
            np.testing.assert_allclose(tool.pins[0], target, atol=1.0e-9)
            self.assertEqual(gate(example), expected_gate(example, True))
            panel = Panel()
            example.gui(panel)
            self.assertEqual(panel.buttons, ["Clear holds"])
            self.assertIn("Holds: 1/16", panel.lines)
            self.assertEqual((holds.count, len(tool.pins)), (1, 1))
            panel = Panel(press=["Clear holds"])
            example.gui(panel)
            self.assertIn("Holds: 0/16", panel.lines)
            self.assertEqual((holds.count, len(tool.pins), gate(example)), (0, 0, expected_gate(example, False)))
            self.assertFalse(holds.enabled.numpy().any())

            # A release outside the window cancels the grab.
            self.assertTrue(mouse.press(pixel))
            self.assertTrue(mouse.release((pixel[0], Window.size[1] + 10.0)))
            self.assertEqual((holds.count, len(tool.pins), gate(example)), (0, 0, expected_gate(example, False)))

            # A middle click on the marker of a hold releases it, and the momentum balance acts again.
            self.assertTrue(mouse.press(pixel))
            self.assertTrue(mouse.release(pixel))
            self.assertEqual((holds.count, len(tool.pins), gate(example)), (1, 1, expected_gate(example, True)))
            # Released where it was pressed, the hold has its marker at the grabbed point.
            np.testing.assert_allclose(tool.pins[0], hit, atol=1.0e-9)
            marker = mouse.pixel(tool.pins[0])
            self.assertIsNone(mouse.press(marker, MIDDLE))
            self.assertIsNone(mouse.release(marker, MIDDLE))
            self.assertEqual((holds.count, len(tool.pins), gate(example)), (0, 0, expected_gate(example, False)))
            self.assertEqual(example.released_holds, 0)

            # Nothing was built or recorded anew, and the arrays that the recorded frame reads are where they were.
            self.assertIs(example.graph, graph)
            self.assertIs(example.solver, stepper)
            self.assertEqual(pointers(holds), before)
            # No event touched the state.
            np.testing.assert_array_equal(example.state_0.particle_q.numpy(), example.model.particle_q.numpy())

    def test_events_reach_the_holds_of_the_neural_solver(self):
        self.check_events("neural")

    def test_events_reach_the_holds_of_the_reference_solver(self):
        self.check_events("cg")

    def test_all_sixteen_holds_can_be_placed_and_a_seventeenth_press_grabs_nothing(self):
        with grabbing_example("--solver", "cg") as (example, mouse):
            tool, holds = example.screen_pick, example.holds
            q = example.state_0.particle_q.numpy().astype(np.float64)
            pixel = mouse.pixel(centre_of_mass(example, q))
            for count in range(1, 17):
                self.assertTrue(mouse.press(pixel))
                self.assertTrue(mouse.release(pixel))
                self.assertEqual((holds.count, len(tool.pins)), (count, count))
            self.assertTrue(mouse.press(pixel))
            self.assertFalse(tool.active)
            self.assertEqual((holds.count, len(tool.pins)), (16, 16))
            panel = Panel()
            example.gui(panel)
            self.assertIn("Holds: 16/16", panel.lines)
            example.clear_holds()
            self.assertEqual((holds.count, len(tool.pins)), (0, 0))

    def check_lowest_request(self, drop_height):
        """Drag a grab far below the floor and check where the request and the marker of the hold are kept."""
        with grabbing_example("--solver", "cg", "--drop_height", str(drop_height)) as (example, mouse):
            tool, holds = example.screen_pick, example.holds
            q = example.state_0.particle_q.numpy().astype(np.float64)
            self.assertAlmostEqual(float(q[:, 2].min()), drop_height, delta=1.0e-6)
            pixel = mouse.pixel(centre_of_mass(example, q))
            self.assertTrue(mouse.press(pixel))
            hit = tool.target.copy()
            pointer = np.array([pixel[0] + 25.0, 2.0])
            self.assertTrue(mouse.drag(pointer))
            # At the lower edge of the window the pointer is under the floor. The request follows it sideways
            # and goes down by the clearance of the body at the press, so that the lowest vertex just meets
            # the floor.
            self.assertLess(tool.target[2], -0.1)
            kept = np.array([tool.target[0], tool.target[1], hit[2] - drop_height])
            np.testing.assert_allclose(holds.requested.numpy()[0], kept, atol=1.0e-6)
            # An upward request is not changed.
            self.assertTrue(mouse.drag(pixel + (25.0, 40.0)))
            np.testing.assert_allclose(holds.requested.numpy()[0], tool.target, atol=1.0e-6)
            # Released below the floor, the hold and its marker are where the request was kept.
            self.assertTrue(mouse.drag(pointer))
            self.assertTrue(mouse.release(pointer))
            self.assertEqual((holds.count, len(tool.pins)), (1, 1))
            np.testing.assert_allclose(tool.pins[0], kept, atol=1.0e-9)
            np.testing.assert_allclose(holds.requested.numpy()[0], kept, atol=1.0e-6)
            # The marker is where a middle click finds it.
            marker = mouse.pixel(tool.pins[0])
            self.assertIsNone(mouse.press(marker, MIDDLE))
            self.assertIsNone(mouse.release(marker, MIDDLE))
            self.assertEqual((holds.count, len(tool.pins)), (0, 0))

    def test_a_request_goes_down_by_the_clearance_of_a_body_in_the_air(self):
        self.check_lowest_request(0.2)

    def test_a_request_stays_at_the_height_of_the_press_on_a_body_on_the_floor(self):
        self.check_lowest_request(0.0)


def hold_gradient_rms(example):
    """Return the root mean square over the vertices of the gradient [N] of the hold energy alone."""
    q = example.state_0.particle_q
    energy = wp.zeros(1, dtype=wp.float64, device=q.device)
    gradient = wp.zeros_like(q)
    example.holds.add_energy_gradient(q, energy, gradient)
    values = gradient.numpy().astype(np.float64)
    return math.sqrt(float(np.sum(values * values)) / len(values))


class TestGrabSequence(unittest.TestCase):
    """Press, drag, release, Esc, middle click and Clear holds on the stepping body."""

    def check_sequence(self, solver):
        with grabbing_example("--solver", solver) as (example, mouse):
            tool, holds = example.screen_pick, example.holds
            before = pointers(holds)
            graph, stepper = example.graph, example.solver
            self.assertEqual(graph is not None, ON_CUDA)
            mass = example.model.particle_mass.numpy().astype(np.float64)
            sag = float(mass.sum()) * example.args.gravity / holds.stiffness
            self.assertAlmostEqual(sag, 7.372e-3, delta=1.0e-6)

            # Grab the standing body in the air, before its first step, and drag 60 window pixels up.
            q = example.state_0.particle_q.numpy().astype(np.float64)
            pixel = mouse.pixel(centre_of_mass(example, q))
            self.assertTrue(mouse.press(pixel))
            hit = tool.target.copy()
            pointer = pixel + (0.0, 60.0)
            self.assertTrue(mouse.drag(pointer))
            target = tool.target.copy()
            self.assertGreater(target[2] - hit[2], 0.12)
            self.assertEqual(gate(example), expected_gate(example, True))

            # The driven target, which the springs pull to, follows the request at the speed limit in every
            # substep: one frame takes it a sixtieth of that speed towards the request.
            example.step()
            travelled = holds.driven.numpy()[0].astype(np.float64) - hit
            self.assertAlmostEqual(float(np.linalg.norm(travelled)), holds.maximum_speed / 60.0, delta=1.0e-6)
            np.testing.assert_allclose(
                travelled / np.linalg.norm(travelled), (target - hit) / np.linalg.norm(target - hit), atol=1.0e-4
            )
            np.testing.assert_allclose(holds.requested.numpy()[0], target, atol=1.0e-6)

            # The body hangs from the hold and comes to rest with the grip m g / k below the target.
            for _ in range(HANG_FRAMES - 1):
                example.step()
            np.testing.assert_allclose(holds.driven.numpy()[0], target, atol=1.0e-6)
            grip = holds.grip_position(example.state_0.particle_q, 0)
            np.testing.assert_allclose(grip, target - (0.0, 0.0, sag), atol=SAG_TOLERANCE)
            q, qd, determinants = measures(example)
            self.assertLess(float(np.linalg.norm(qd, axis=1).max()), 0.05)
            self.assertGreater(float(q[:, 2].min()), 0.1)
            self.assertGreater(float(determinants.min()), 0.1)
            self.assertEqual(gate(example), expected_gate(example, True))

            # The panel residual includes the hold: it is far below the gradient of the hold alone, which the
            # weight of the body balances.
            example.render()
            panel = Panel()
            example.gui(panel)
            alone = hold_gradient_rms(example)
            self.assertGreater(alone, 0.1)
            self.assertLess(example.residual, 0.01 * alone)
            self.assertIn("Holds: 1/16", panel.lines)

            # Releasing the button leaves the hold at a marker.
            self.assertTrue(mouse.release(pointer))
            self.assertEqual((holds.count, holds.active, len(tool.pins)), (1, None, 1))
            self.assertEqual(gate(example), expected_gate(example, True))

            # A second grab that Esc cancels leaves the first hold and its marker.
            q = example.state_0.particle_q.numpy().astype(np.float64)
            self.assertTrue(mouse.press(mouse.pixel(centre_of_mass(example, q))))
            self.assertEqual((holds.count, holds.active), (2, 1))
            self.assertTrue(mouse.key(ESCAPE))
            self.assertEqual((holds.count, holds.active, len(tool.pins)), (1, None, 1))
            self.assertEqual(gate(example), expected_gate(example, True))

            # The middle button still belongs to the camera: no event is consumed, a drag over the marker
            # leaves the hold, and a click on the marker releases it.
            marker = mouse.pixel(tool.pins[0])
            self.assertIsNone(mouse.press(marker, MIDDLE))
            self.assertIsNone(mouse.drag(marker + (30.0, 0.0), MIDDLE))
            self.assertIsNone(mouse.release(marker + (30.0, 0.0), MIDDLE))
            self.assertEqual((holds.count, len(tool.pins)), (1, 1))
            self.assertIsNone(mouse.press(marker + (2.0, -2.0), MIDDLE))
            self.assertIsNone(mouse.release(marker + (2.0, -2.0), MIDDLE))
            self.assertEqual((holds.count, len(tool.pins)), (0, 0))
            self.assertEqual(gate(example), expected_gate(example, False))
            self.assertFalse(holds.enabled.numpy().any())

            # The released body falls and comes to rest on the floor.
            for _ in range(REST_FRAMES):
                example.step()
            q, qd, determinants = measures(example)
            self.assertTrue(np.isfinite(q).all() and np.isfinite(qd).all())
            self.assertLess(float(np.linalg.norm(qd, axis=1).max()), example_module.REST_SPEED)
            self.assertLess(abs(float(q[:, 2].min())), example_module.FLOOR_TOLERANCE)
            self.assertGreater(float(determinants.min()), 0.3)
            if example.neural:
                self.assertEqual(example.solver.contact_overflow(), (0, 0))

            # Nothing was built or recorded anew, and the arrays that the recorded frame reads are where they were.
            self.assertIs(example.graph, graph)
            self.assertIs(example.solver, stepper)
            self.assertEqual(pointers(holds), before)

    @unittest.skipUnless(ON_CUDA, "300 frames of the float32 network are too many for the CPU; see the catch.")
    def test_the_neural_solver_carries_and_releases_the_body(self):
        self.check_sequence("neural")

    def test_the_reference_solver_carries_and_releases_the_body(self):
        self.check_sequence("cg")

    def test_a_hold_catches_the_falling_body_with_the_neural_solver_on_any_device(self):
        with grabbing_example() as (example, mouse):
            holds = example.holds
            q = example.state_0.particle_q.numpy().astype(np.float64)
            self.assertTrue(mouse.press(mouse.pixel(centre_of_mass(example, q))))
            hit = example.screen_pick.target.copy()
            self.assertEqual(gate(example), 0)
            for _ in range(CATCH_FRAMES):
                example.step()
            # Free, the centre of mass falls 13.5 mm in three frames, measured on cuda:0. Held, the grip is
            # 1.33 mm below the grabbed point and 0.14 mm beside it after three frames, on the CPU and on cuda:0.
            grip = holds.grip_position(example.state_0.particle_q, 0)
            self.assertLess(float(np.linalg.norm(grip[:2] - hit[:2])), 5.0e-4)
            self.assertTrue(0.0008 < hit[2] - grip[2] < 0.0025)
            np.testing.assert_allclose(holds.driven.numpy()[0], hit, atol=1.0e-6)
            self.assertTrue(mouse.key(ESCAPE))
            self.assertEqual((holds.count, gate(example)), (0, 1))


class TestIdleHolds(unittest.TestCase):
    def test_without_a_hold_the_neural_steps_keep_the_bits_of_a_solver_without_the_hold_term(self):
        frames = 60 if ON_CUDA else 2
        solver_class = example_module.SolverNeuralSoftOptimizer
        with mock.patch.object(example_module, "SolverNeuralSoftOptimizer", wraps=solver_class) as built:
            with grabbing_example() as (example, mouse):
                arguments = dict(built.call_args.kwargs)
                self.assertEqual(len(arguments.pop("gradient_terms")), 1)
                self.assertIs(arguments["balance_momentum"], True)
                # The same solver without the term of the holds, stepped eagerly beside the example.
                reference = solver_class(*built.call_args.args, **arguments)
                state = example.model.state()
                # A grab that Esc cancels before a frame leaves nothing behind.
                q = example.state_0.particle_q.numpy().astype(np.float64)
                self.assertTrue(mouse.press(mouse.pixel(centre_of_mass(example, q))))
                self.assertEqual(gate(example), 0)
                self.assertTrue(mouse.key(ESCAPE))
                self.assertEqual(gate(example), 1)
                for frame in range(frames):
                    example.step()
                    for _ in range(example.substeps):
                        reference.step(state, state, None, None, example.sim_dt)
                    np.testing.assert_array_equal(
                        example.state_0.particle_q.numpy().view(np.uint32),
                        state.particle_q.numpy().view(np.uint32),
                        err_msg=f"positions, frame {frame}",
                    )
                    np.testing.assert_array_equal(
                        example.state_0.particle_qd.numpy().view(np.uint32),
                        state.particle_qd.numpy().view(np.uint32),
                        err_msg=f"velocities, frame {frame}",
                    )
                self.assertEqual(example.solver.residual(), reference.residual())


class TestClearanceAtThePress(unittest.TestCase):
    def test_a_request_goes_down_by_the_clearance_that_the_falling_body_has_when_it_is_grabbed(self):
        with grabbing_example("--solver", "cg") as (example, mouse):
            tool, holds = example.screen_pick, example.holds
            for _ in range(FALL_FRAMES):
                example.step()
            q = example.state_0.particle_q.numpy().astype(np.float64)
            # Dropped from 0.2 m, the body has fallen for six frames.
            clearance = float(q[:, 2].min())
            self.assertTrue(0.13 < clearance < 0.17)
            pixel = mouse.pixel(centre_of_mass(example, q))
            self.assertTrue(mouse.press(pixel))
            hit = tool.target.copy()
            self.assertTrue(mouse.drag((pixel[0], 2.0)))
            self.assertLess(tool.target[2], -0.1)
            kept = np.array([tool.target[0], tool.target[1], hit[2] - clearance])
            np.testing.assert_allclose(holds.requested.numpy()[0], kept, atol=1.0e-6)
            # The clearance is the one of the press: the body falls on and the request stays.
            example.step()
            self.assertLess(float(example.state_0.particle_q.numpy()[:, 2].min()), clearance - 0.005)
            np.testing.assert_allclose(holds.requested.numpy()[0], kept, atol=1.0e-6)
            self.assertEqual((holds.count, example.released_holds), (1, 0))


class TestOverloadedHolds(unittest.TestCase):
    """A hold lets go when the body has drawn its target more than ``HOLD_SLIP`` from its request.

    With the reference solver on any device. The body is not stepped into an overload here, which takes a thin
    part and tens of frames of the neural solver: it is put 0.1 m to the right between two frames, as a whole. The
    force limit then draws the target of every hold to 14.7 mm from its grip in the next substep, 0.085 m from a
    request that was at the grip, and towards a request that is further to the right.
    """

    ASIDE = 0.1  # [m]

    def pixels(self, example, mouse):
        """Return three window pixels on the belly, 40 pixels apart, and the unit vector to the right of the camera."""
        q = example.state_0.particle_q.numpy().astype(np.float64)
        pixel = mouse.pixel(centre_of_mass(example, q))
        return (pixel, pixel + (0.0, 40.0), pixel - (0.0, 40.0)), example.viewer.camera.frame()[1]

    def test_a_grab_in_progress_lets_go(self):
        with grabbing_example("--solver", "cg") as (example, mouse):
            tool, holds = example.screen_pick, example.holds
            self.assertEqual(example_module.HOLD_SLIP, 0.05)
            (pixel, _, _), right = self.pixels(example, mouse)
            self.assertTrue(mouse.press(pixel))
            hit = tool.target.copy()
            # The pointer stays. The hold carries the falling body, and its target stays at the request.
            example.step()
            np.testing.assert_allclose(holds.driven.numpy()[0], hit, atol=1.0e-6)
            # Put 0.04 m aside, the body draws the target 0.025 m from the request: the hold keeps it.
            put_aside(example, 0.04 * right)
            example.step()
            drawn = float(np.linalg.norm(holds.driven.numpy()[0] - holds.requested.numpy()[0]))
            self.assertTrue(0.015 < drawn < 0.03)
            self.assertEqual((holds.count, tool.active, example.released_holds), (1, True, 0))
            # Put 0.1 m further, it draws the target more than 0.05 m from the request, and the hold lets go.
            put_aside(example, self.ASIDE * right)
            example.step()
            self.assertEqual((holds.count, holds.active, tool.active, len(tool.pins)), (0, None, False, 0))
            self.assertEqual(example.released_holds, 1)
            self.assertFalse(holds.enabled.numpy().any())
            panel = Panel()
            example.gui(panel)
            self.assertIn("Holds: 0/16", panel.lines)
            self.assertIn("Holds that let go: 1. The body drew each more than 5 cm from its request.", panel.lines)
            # The button is still down: its drag and its release find no grab and are left to the viewer.
            self.assertIsNone(mouse.drag(pixel + (10.0, 0.0)))
            self.assertIsNone(mouse.release(pixel + (10.0, 0.0)))
            self.assertEqual((holds.count, len(tool.pins)), (0, 0))

    def test_a_move_of_the_request_counts_until_the_target_has_arrived(self):
        with grabbing_example("--solver", "cg") as (example, mouse):
            tool, holds = example.screen_pick, example.holds
            (pixel, _, _), right = self.pixels(example, mouse)
            self.assertTrue(mouse.press(pixel))
            # The request goes 0.06 m to the right. After a frame the target is more than HOLD_SLIP from it and
            # on its way there: the body has not drawn it, and the hold stays.
            self.assertTrue(mouse.drag(mouse.pixel(tool.target + 0.06 * right)))
            example.step()
            ahead = float(np.linalg.norm(holds.driven.numpy()[0] - holds.requested.numpy()[0]))
            self.assertTrue(example_module.HOLD_SLIP < ahead < 0.06)
            self.assertEqual((holds.count, tool.active, example.released_holds), (1, True, 0))
            for _ in range(11):
                example.step()
            np.testing.assert_allclose(holds.driven.numpy()[0], holds.requested.numpy()[0], atol=1.0e-6)
            self.assertEqual((holds.count, tool.active, example.released_holds), (1, True, 0))
            # The target has arrived, and the 0.06 m count no longer: the body draws it 0.085 m back, less than
            # 0.06 m and HOLD_SLIP together, and the hold lets go.
            put_aside(example, -self.ASIDE * right)
            example.step()
            self.assertEqual((holds.count, tool.active, example.released_holds), (0, False, 1))

    def test_a_new_grab_does_not_count_the_moves_of_the_grab_that_had_its_slot(self):
        with grabbing_example("--solver", "cg") as (example, mouse):
            tool, holds = example.screen_pick, example.holds
            (pixel, _, _), right = self.pixels(example, mouse)
            # A grab is asked 0.3 m to the right and cancelled before a frame.
            self.assertTrue(mouse.press(pixel))
            self.assertTrue(mouse.drag(mouse.pixel(tool.target + 0.3 * right)))
            self.assertTrue(mouse.key(ESCAPE))
            # The next grab takes its slot and stays where it is pressed: the body draws its target 0.085 m in
            # the first frame, and the hold lets go.
            self.assertTrue(mouse.press(pixel))
            self.assertEqual(holds.active, 0)
            put_aside(example, self.ASIDE * right)
            example.step()
            self.assertEqual((holds.count, tool.active, example.released_holds), (0, False, 1))

    def test_of_three_holds_the_two_overloaded_let_go_and_the_third_keeps_its_marker(self):
        with grabbing_example("--solver", "cg") as (example, mouse):
            tool, holds = example.screen_pick, example.holds
            (first, second, third), right = self.pixels(example, mouse)
            # The first and the third hold stay where they were pressed; the second is asked 0.3 m to the right.
            self.assertTrue(mouse.press(first))
            self.assertTrue(mouse.release(first))
            self.assertTrue(mouse.press(second))
            ahead = mouse.pixel(tool.target + 0.3 * right)
            self.assertTrue(mouse.drag(ahead))
            self.assertTrue(mouse.release(ahead))
            self.assertTrue(mouse.press(third))
            self.assertTrue(mouse.release(third))
            self.assertEqual((holds.count, len(tool.pins)), (3, 3))
            request = holds.requested.numpy()[1].copy()
            np.testing.assert_allclose(tool.pins[1], request, atol=1.0e-6)
            self.assertGreater(float(np.linalg.norm(request - holds.driven.numpy()[1])), 0.29)
            # The body draws the targets of the first and the third hold away from their requests, and the target
            # of the second towards its request.
            put_aside(example, self.ASIDE * right)
            example.step()
            self.assertEqual((holds.count, len(tool.pins), example.released_holds), (1, 1, 2))
            # The second hold is left. It took the first slot with its request, its target and its marker.
            np.testing.assert_array_equal(holds.requested.numpy()[0], request)
            np.testing.assert_allclose(tool.pins[0], request, atol=1.0e-6)
            self.assertTrue(0.18 < float(np.linalg.norm(request - holds.driven.numpy()[0])) < 0.23)
            enabled = holds.enabled.numpy().reshape(holds.capacity, holds.samples_per_grip).any(axis=1)
            self.assertEqual(enabled.tolist(), [True] + [False] * (holds.capacity - 1))
            # It keeps the bound it came with: its target is far from the request and on its way there.
            for _ in range(3):
                example.step()
            self.assertEqual((holds.count, len(tool.pins), example.released_holds), (1, 1, 2))

    def test_the_last_hold_takes_the_slot_and_the_marker_place_of_a_hold_that_lets_go(self):
        with grabbing_example("--solver", "cg") as (example, mouse):
            tool, holds = example.screen_pick, example.holds
            (first, second, third), right = self.pixels(example, mouse)
            # The first hold stays where it was pressed; the other two are asked 0.3 m to the right.
            self.assertTrue(mouse.press(first))
            self.assertTrue(mouse.release(first))
            for pixel in (second, third):
                self.assertTrue(mouse.press(pixel))
                ahead = mouse.pixel(tool.target + 0.3 * right)
                self.assertTrue(mouse.drag(ahead))
                self.assertTrue(mouse.release(ahead))
            requests = holds.requested.numpy()[:3].copy()
            self.assertGreater(float(np.linalg.norm(requests[1] - requests[2])), 0.01)
            put_aside(example, self.ASIDE * right)
            example.step()
            self.assertEqual((holds.count, len(tool.pins), example.released_holds), (2, 2, 1))
            # MaterialHolds moved the third hold into the first slot, and its marker went with it.
            np.testing.assert_array_equal(holds.requested.numpy()[:2], requests[[2, 1]])
            np.testing.assert_allclose(tool.pins, requests[[2, 1]], atol=1.0e-6)

    def test_a_finished_hold_lets_go_after_the_grab_in_progress_has_ended(self):
        with grabbing_example("--solver", "cg") as (example, mouse):
            tool, holds = example.screen_pick, example.holds
            (first, second, _), right = self.pixels(example, mouse)
            self.assertTrue(mouse.press(first))
            self.assertTrue(mouse.release(first))
            self.assertTrue(mouse.press(second))
            ahead = mouse.pixel(tool.target + 0.3 * right)
            self.assertTrue(mouse.drag(ahead))
            request = holds.requested.numpy()[1].copy()
            # The first hold is overloaded, the grab is not. A finished hold is not removed during a grab.
            put_aside(example, self.ASIDE * right)
            example.step()
            self.assertEqual((holds.count, tool.active, len(tool.pins), example.released_holds), (2, True, 1, 0))
            self.assertGreater(float(np.linalg.norm(holds.driven.numpy()[0] - holds.requested.numpy()[0])), 0.06)
            # The button goes up, and the first hold lets go after the next frame.
            self.assertTrue(mouse.release(ahead))
            self.assertEqual((holds.count, len(tool.pins), example.released_holds), (2, 2, 0))
            example.step()
            self.assertEqual((holds.count, len(tool.pins), example.released_holds), (1, 1, 1))
            np.testing.assert_array_equal(holds.requested.numpy()[0], request)
            np.testing.assert_allclose(tool.pins[0], request, atol=1.0e-6)


@unittest.skipUnless(ON_CUDA, "300 frames of the neural solver per grab.")
class TestGrabsOfTheFallingBody(unittest.TestCase):
    """A thin part of the body is pressed in its first frame and the pointer stays there, with the neural solver.

    A foot cannot carry the body. Before a hold could let go, the body left with the target of such a hold, 2.2
    to 3.6 m from the request within 300 frames in five of six runs, with a tetrahedron below det F 0.1 in 93
    to 99 % of the frames. Now the hold let go after frame 19 or 20 in eight runs, with a tetrahedron below 0.1
    in 15 to 18 frames, and the body came to rest with det F 0.65. An arm carries the body: the hold stayed in
    ten runs, its target at the request, with a tetrahedron below 0.1 in 18 to 36 frames, and at the end the
    centre of mass was 0.52 m below the grabbed point.
    """

    def check_press(self, part, flat_frames, lets_go):
        """Press ``part`` and hold for ``HELD_FRAMES`` frames.

        Every frame is finite without an inverted tetrahedron, no surface pair is dropped, the target of the
        hold is never further than ``HOLD_SLIP`` from the request, which stays at the grabbed point, a
        tetrahedron is below det F 0.1 in no more than ``flat_frames`` frames, and the hold lets go or stays as
        ``lets_go`` says. Returns the frame after which the hold let go or None, the grabbed point [m], and of
        the last frame the centre of mass [m], the positions [m], the velocities [m/s] and det F per tetrahedron.
        """
        with grabbing_example() as (example, mouse):
            tool, holds = example.screen_pick, example.holds
            q = example.state_0.particle_q.numpy().astype(np.float64)
            hit = grab(self, example, mouse, q, parts(example)[part])
            self.assertGreater(int(holds.enabled.numpy().sum()), 16)
            flat, let_go = 0, None
            for frame in range(1, HELD_FRAMES + 1):
                example.step()
                q, qd, determinants = measures(example)
                self.assertTrue(np.isfinite(q).all() and np.isfinite(qd).all())
                self.assertGreater(float(determinants.min()), 0.0)
                flat += int(determinants.min() < 0.1)
                if holds.count:
                    np.testing.assert_allclose(holds.requested.numpy()[0], hit, atol=1.0e-6)
                    drawn = float(np.linalg.norm(holds.driven.numpy()[0] - holds.requested.numpy()[0]))
                    self.assertLessEqual(drawn, example_module.HOLD_SLIP)
                elif let_go is None:
                    let_go = frame
            self.assertLessEqual(flat, flat_frames)
            self.assertEqual(example.solver.contact_overflow(), (0, 0))
            self.assertEqual(
                (holds.count, tool.active, example.released_holds), (0, False, 1) if lets_go else (1, True, 0)
            )
            self.assertEqual(gate(example), 1 if lets_go else 0)
            return let_go, hit, centre_of_mass(example, q), q, qd, determinants

    def test_a_hold_on_a_foot_lets_go_and_the_body_comes_to_rest(self):
        let_go, _, _, q, qd, determinants = self.check_press("foot", flat_frames=30, lets_go=True)
        self.assertLessEqual(let_go, 30)
        self.assertLess(abs(float(q[:, 2].min())), example_module.FLOOR_TOLERANCE)
        self.assertGreater(float(determinants.min()), 0.3)
        self.assertLess(float(np.linalg.norm(qd, axis=1).max()), example_module.REST_SPEED)

    def test_a_hold_on_an_arm_carries_the_body(self):
        _, hit, centre, _, _, determinants = self.check_press("arm", flat_frames=60, lets_go=False)
        # The body hangs from its arm: its centre of mass was 0.52 m below the grabbed point, with det F 0.36.
        self.assertTrue(0.45 < hit[2] - centre[2] < 0.6)
        self.assertGreater(float(determinants.min()), 0.2)


@unittest.skipUnless(ON_CUDA, "The body has to lie at rest first: 180 frames, and 300 to 420 more per request.")
class TestUnreachableRequests(unittest.TestCase):
    """Requests that the lying body cannot follow, at the default budget of either solver.

    Every frame has to be finite, and after the release the body has to lie at rest again in its shape. Six
    requests on the head and on the belly are mouse gestures in the plane through the grabbed point that faces
    the camera, 12 degrees from the vertical: the centre of mass stays within a metre of where it lay, every
    tetrahedron keeps a positive volume and no hold lets go.

    Two more requests ask positive volumes of the neural solver only; the reference solver has no guard against
    inversion. The head is dragged 2 m across the body, which turns to trail behind it under a patch that does
    not turn. The reference solver inverted tetrahedra in 333 of the 420 frames, with det F down to -0.83, and
    kept its hold. The neural solver had a tetrahedron below det F 0.1 in 220 to 246 of them; its body went on
    after the target had arrived, and the hold let go after frame 279 to 305 in three runs. Then a second hold
    is pushed through the body past the first, seen from above. The reference solver inverted tetrahedra in 107
    of the 120 frames, with det F down to -0.52. The smallest det F of the neural solver was 3e-5, and its first
    hold let go when the button went up.
    """

    def check_requests(self, solver):
        with grabbing_example("--solver", solver) as (example, mouse):
            tool, holds = example.screen_pick, example.holds
            for _ in range(LYING_FRAMES):
                example.step()
            rest = example.model.state()
            rest.assign(example.state_0)
            q, qd, determinants = measures(example)
            self.assertLess(float(np.linalg.norm(qd, axis=1).max()), 0.01)
            self.assertGreater(float(determinants.min()), 0.6)
            origin = centre_of_mass(example, q)
            _, right, up = example.viewer.camera.frame()
            # Where the pointer aims: at the highest vertex of the head and at the highest vertex of the lying body.
            shape = example.model.particle_q.numpy().astype(np.float64)
            head = np.flatnonzero(shape[:, 2] > shape[:, 2].min() + 0.85 * np.ptp(shape[:, 2]))
            vertices = {"head": head[np.argmax(q[head, 2])], "belly": np.argmax(q[:, 2])}
            places = {place: aim(example, q, vertex) for place, vertex in vertices.items()}
            self.assertGreater(float(np.linalg.norm(places["head"] - places["belly"])), 0.2)
            # A request is a list of moves: the offset [m] of the pointer from the grabbed point, and the frames
            # for which it stays there.
            requests = {
                "0.6 m down through the floor": [(-0.6 * up, 120)],
                "a jump of 0.3 m up, then 0.3 m sideways": [(0.3 * up, 120), (0.3 * up + 0.3 * right, 60)],
                "0.6 m down and then 0.3 m along the floor": [(-0.6 * up, 60), (-0.6 * up + 0.3 * right, 60)],
            }

            def check_frames(frames, positive=True, within=1.0):
                """Step ``frames`` frames: each is finite, ``within`` [m] of the start and, with ``positive``, not inverted."""
                for _ in range(frames):
                    example.step()
                    q, qd, determinants = measures(example)
                    self.assertTrue(np.isfinite(q).all() and np.isfinite(qd).all())
                    self.assertLess(float(np.linalg.norm(centre_of_mass(example, q) - origin)), within)
                    if positive:
                        self.assertGreater(float(determinants.min()), 0.0)

            def check_rest(positive=True, within=1.0):
                """Release every hold: ``RELEASE_FRAMES`` later the body lies on the floor in its shape, at rest.

                The surface of the neural solver has dropped no pair since the last release.
                """
                example.clear_holds()
                self.assertEqual(gate(example), expected_gate(example, False))
                check_frames(RELEASE_FRAMES, positive, within)
                if example.neural:
                    self.assertEqual(example.solver.contact_overflow(), (0, 0))
                q, qd, determinants = measures(example)
                self.assertLess(abs(float(q[:, 2].min())), example_module.FLOOR_TOLERANCE)
                self.assertGreater(float(determinants.min()), 0.3)
                # Rest is asked of the body as a whole: 2 mJ is its kinetic energy at 23 mm/s. The fastest vertex
                # is not asked to rest. With the neural solver the highest vertex of the lying belly, once it is
                # disturbed, keeps moving at up to 0.2 m/s with 0.4 mJ, also after a kick without any hold.
                self.assertLess(kinetic_energy(example, qd), 2.0e-3)

            def restore():
                example.clear_holds()
                example.state_0.assign(rest)
                if not example.neural:
                    example.state_1.assign(rest)
                example.solver.reset(example.state_0)

            for place, point in places.items():
                for name, moves in requests.items():
                    with self.subTest(place=place, request=name):
                        restore()
                        self.assertTrue(mouse.press(mouse.pixel(point)))
                        hit = tool.target.copy()
                        np.testing.assert_allclose(hit, point, atol=1.0e-4)
                        for offset, frames in moves:
                            self.assertTrue(mouse.drag(mouse.pixel(hit + offset)))
                            np.testing.assert_allclose(tool.target, hit + offset, atol=1.0e-6)
                            # The lying body touches the floor, so the request is kept at the height of the press.
                            self.assertGreaterEqual(float(holds.requested.numpy()[0][2]), hit[2] - 1.0e-6)
                            self.assertEqual(gate(example), expected_gate(example, True))
                            check_frames(frames)
                        self.assertTrue(mouse.release(mouse.pixel(hit + moves[-1][0])))
                        # The body followed or stayed: it did not draw the target away, and no hold let go.
                        self.assertEqual(example.released_holds, 0)
                        check_rest()

            # The head is dragged 2 m to the right of the camera, along the floor, and the pointer stays there. The
            # body turns to trail behind its head, and the patch of the hold does not turn with it: see the
            # docstring of the class.
            with self.subTest(request="the head dragged 2 m along the floor"):
                restore()
                released = example.released_holds
                self.assertTrue(mouse.press(mouse.pixel(places["head"])))
                hit = tool.target.copy()
                self.assertTrue(mouse.drag(mouse.pixel(hit + LONG_DRAG * right)))
                np.testing.assert_allclose(holds.requested.numpy()[0], hit + LONG_DRAG * right, atol=1.0e-5)
                closest = LONG_DRAG
                for _ in range(LONG_DRAG_FRAMES):
                    check_frames(1, positive=example.neural, within=LONG_DRAG + 0.5)
                    if holds.count:
                        # The body draws the target back from where it had come to by no more than HOLD_SLIP.
                        drawn = float(np.linalg.norm(holds.driven.numpy()[0] - holds.requested.numpy()[0]))
                        self.assertLessEqual(drawn, closest + example_module.HOLD_SLIP + 1.0e-6)
                        closest = min(closest, drawn)
                # The target arrived at the request and the body followed it.
                self.assertLess(closest, 1.0e-5)
                moved, _, _ = measures(example)
                self.assertGreater(float(np.linalg.norm(centre_of_mass(example, moved) - origin)), LONG_DRAG - 0.5)
                left = (holds.count, tool.active, example.released_holds - released)
                if example.neural:
                    # The twisted body goes on after the target has arrived and draws it along: the grab has
                    # ended by itself, or the target is within HOLD_SLIP of the request.
                    self.assertIn(left, ((1, True, 0), (0, False, 1)))
                else:
                    self.assertEqual(left, (1, True, 0))
                    np.testing.assert_allclose(holds.driven.numpy()[0], hit + LONG_DRAG * right, atol=1.0e-5)
                check_rest(positive=example.neural, within=LONG_DRAG + 0.5)

            # Two holds: the head stays where it was pressed, and the belly is pushed 0.6 m towards and past it
            # along the floor. Without the force limit the neural solver's body flew off at 130 m/s. With it the
            # neural solver keeps every tetrahedron positive. The reference solver has no guard against
            # inversion, and it is not asked for positive volumes here: see the docstring of the class.
            with self.subTest(request="the belly pushed 0.6 m past the held head"):
                restore()
                released = example.released_holds
                # Seen from straight above, the plane in which a drag moves the request is the floor plane.
                example.viewer.set_camera(pos=(origin[0], origin[1], 3.0), pitch=-89.9, yaw=90.0)
                head = aim(example, q, vertices["head"])
                self.assertTrue(mouse.press(mouse.pixel(head)))
                self.assertTrue(mouse.release(mouse.pixel(head)))
                self.assertTrue(mouse.press(mouse.pixel(aim(example, q, vertices["belly"]))))
                hit = tool.target.copy()
                past = head - hit
                past[2] = 0.0
                past *= 0.6 / np.linalg.norm(past)
                self.assertTrue(mouse.drag(mouse.pixel(hit + past)))
                np.testing.assert_allclose(holds.requested.numpy()[1], hit + past, atol=2.0e-3)
                self.assertEqual((holds.count, gate(example)), (2, expected_gate(example, True)))
                check_frames(120, positive=example.neural)
                # With the neural solver the pushed body draws the target of the hold on the head more than
                # HOLD_SLIP from its marker, and that hold lets go once the button is up. With the reference
                # solver the forces stay below the limit, no target is drawn and both holds stay.
                self.assertEqual((holds.count, example.released_holds - released), (2, 0))
                self.assertTrue(mouse.release(mouse.pixel(hit + past)))
                check_frames(1, positive=example.neural)
                left = (1, 1, 1) if example.neural else (2, 2, 0)
                self.assertEqual((holds.count, len(tool.pins), example.released_holds - released), left)
                check_rest(positive=example.neural)

    def test_the_neural_solver_survives_requests_that_the_body_cannot_follow(self):
        self.check_requests("neural")

    def test_the_reference_solver_survives_requests_that_the_body_cannot_follow(self):
        self.check_requests("cg")


class TestHoldForceLimit(unittest.TestCase):
    """``MaterialHolds.maximum_force`` keeps the driven target within ``maximum_force / stiffness`` of the grip."""

    STIFFNESS = 20.0  # [N/m]
    SPEED = 0.5  # [m/s]
    DT = 0.01  # [s]

    def grabbed_tetrahedron(self, **arguments):
        """Return holds on one tetrahedron with a grip at a point of its free face, the positions and the point."""
        positions = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]], dtype=np.float32)
        q = wp.array(positions, dtype=wp.vec3, device=DEVICE)
        holds = MaterialHolds(
            DEVICE, capacity=2, stiffness=self.STIFFNESS, damping=0.0, radius=2.0, maximum_speed=self.SPEED, **arguments
        )
        holds.set_tet_surface([[0, 1, 2, 3]], [[1, 2, 3]])
        barycentric = np.array([0.2, 0.3, 0.5], dtype=np.float32)
        point = barycentric @ positions[[1, 2, 3]]
        self.assertTrue(holds.begin_surface(0, barycentric, point, q))
        # One triangle gives one anchor, at the grabbed point: the grip is that point of the tetrahedron.
        self.assertEqual(int(holds.enabled.numpy().sum()), 1)
        return holds, q, point.astype(np.float64)

    def test_without_a_limit_the_target_advances_at_the_speed_limit_with_or_without_positions(self):
        direction = np.array([0.6, 0.0, 0.8])
        driven = []
        for give_positions in (False, True):
            holds, q, point = self.grabbed_tetrahedron()
            self.assertEqual(holds.maximum_force, math.inf)
            holds.move(point + direction)
            for _ in range(40):
                if give_positions:
                    holds.advance_targets(self.DT, q)
                else:
                    holds.advance_targets(self.DT)
            driven.append(holds.driven.numpy().copy())
            np.testing.assert_allclose(driven[-1][0], point + 40 * self.SPEED * self.DT * direction, atol=2.0e-6)
        np.testing.assert_array_equal(driven[0], driven[1])

    def test_the_target_stops_at_the_reach_of_a_body_that_does_not_follow_and_goes_on_when_it_does(self):
        force = 1.0  # [N]
        reach = force / self.STIFFNESS
        holds, q, point = self.grabbed_tetrahedron(maximum_force=force)
        self.assertEqual(holds.maximum_force, force)
        direction = np.array([0.6, 0.0, 0.8])
        request = point + 0.5 * direction
        holds.move(request)
        # Five substeps bring the target to 0.025 m, half the reach; the limit has not acted yet.
        for _ in range(5):
            holds.advance_targets(self.DT, q)
        np.testing.assert_allclose(holds.driven.numpy()[0], point + 0.025 * direction, atol=1.0e-6)
        # The body stays, so the target stops at the reach, on the way to the request, and the request is kept.
        for _ in range(40):
            holds.advance_targets(self.DT, q)
        np.testing.assert_allclose(holds.driven.numpy()[0], point + reach * direction, atol=1.0e-6)
        np.testing.assert_allclose(holds.requested.numpy()[0], request, atol=1.0e-6)
        self.assertFalse(holds.driven.numpy()[1].any())

        # The springs then pull with the limit: the forces at rest sum to maximum_force along the direction.
        forces = wp.zeros_like(q)
        holds.add_forces(q, wp.zeros_like(q), forces, self.DT)
        np.testing.assert_allclose(forces.numpy().astype(np.float64).sum(axis=0), force * direction, atol=1.0e-5)
        energy = wp.zeros(1, dtype=wp.float64, device=DEVICE)
        gradient = wp.zeros_like(q)
        holds.add_energy_gradient(q, energy, gradient)
        np.testing.assert_allclose(gradient.numpy().astype(np.float64).sum(axis=0), -force * direction, atol=1.0e-5)
        self.assertAlmostEqual(float(energy.numpy()[0]), 0.5 * self.STIFFNESS * reach**2, delta=1.0e-7)

        # The body gives way by 0.04 m: the target goes on at the speed limit.
        positions = q.numpy().copy()
        q.assign(positions + (0.04 * direction).astype(np.float32))
        holds.advance_targets(self.DT, q)
        np.testing.assert_allclose(
            holds.driven.numpy()[0], point + (reach + self.SPEED * self.DT) * direction, atol=1.0e-6
        )
        # With the body 0.03 m short of the request, the target arrives there.
        q.assign(positions + (0.47 * direction).astype(np.float32))
        for _ in range(100):
            holds.advance_targets(self.DT, q)
        np.testing.assert_allclose(holds.driven.numpy()[0], request, atol=1.0e-6)

        # A body that is pulled away draws the target after it, to the reach.
        q.assign(positions + (0.47 * direction + (0.0, 0.3, 0.0)).astype(np.float32))
        holds.advance_targets(self.DT, q)
        grip = point + 0.47 * direction + (0.0, 0.3, 0.0)
        offset = holds.driven.numpy()[0] - grip
        self.assertAlmostEqual(float(np.linalg.norm(offset)), reach, delta=1.0e-6)
        np.testing.assert_allclose(offset / reach, (request - grip) / np.linalg.norm(request - grip), atol=1.0e-4)

        # A removed grip is not limited: with the body far away its slot only advances towards its request.
        holds.finish()
        self.assertTrue(holds.remove(0))
        left = holds.driven.numpy()[0].astype(np.float64)
        q.assign(positions)
        holds.advance_targets(self.DT, q)
        towards = (request - left) / np.linalg.norm(request - left)
        np.testing.assert_allclose(holds.driven.numpy()[0], left + self.SPEED * self.DT * towards, atol=1.0e-6)

    def test_a_limit_needs_positions_and_valid_arguments(self):
        holds, q, _ = self.grabbed_tetrahedron(maximum_force=1.0)
        with self.assertRaisesRegex(ValueError, "requires the positions"):
            holds.advance_targets(self.DT)
        for force in (0.0, -1.0, math.nan):
            with self.subTest(force=force), self.assertRaisesRegex(ValueError, "force limit must be positive"):
                MaterialHolds(DEVICE, maximum_force=force)
        with self.assertRaisesRegex(ValueError, "requires a positive stiffness"):
            MaterialHolds(DEVICE, stiffness=0.0, maximum_force=1.0)
        self.assertEqual(MaterialHolds(DEVICE, stiffness=0.0).maximum_force, math.inf)

    def test_the_grip_of_the_limit_is_the_area_weighted_grip_of_a_patch_on_the_body(self):
        with grabbing_example("--solver", "cg") as (example, mouse):
            holds = example.holds
            q = example.state_0.particle_q
            positions = q.numpy().astype(np.float64)
            self.assertTrue(mouse.press(mouse.pixel(centre_of_mass(example, positions))))
            hit = example.screen_pick.target.copy()
            enabled = holds.enabled.numpy()[:64] != 0
            self.assertGreater(int(enabled.sum()), 16)
            # At the press the grip is the grabbed point: the offsets are taken from it.
            np.testing.assert_allclose(holds.grip_position(q, 0), hit, atol=1.0e-6)
            # Stretched to twice its size about the grabbed point, the body takes every anchor twice as far from
            # that point, so the anchors no longer agree on where the grip is: it is their mean weighted by area.
            stretched = wp.array(hit + 2.0 * (positions - hit), dtype=wp.vec3, device=q.device)
            fractions = holds.fractions.numpy()[:64][enabled].astype(np.float64)
            offsets = holds.offsets.numpy()[:64][enabled].astype(np.float64)
            grip = hit + fractions @ offsets / fractions.sum()
            # The plain mean of the anchors is elsewhere, by far more than the tolerances below.
            self.assertGreater(float(np.linalg.norm(grip - hit - offsets.mean(axis=0))), 1.0e-4)
            np.testing.assert_allclose(holds.grip_position(stretched, 0), grip, atol=2.0e-6)
            direction = np.array([0.0, 0.6, 0.8])
            holds.move(grip + direction)
            # No frame is stepped, so the body stays and the target stops at the reach of the grip.
            for _ in range(120):
                holds.advance_targets(example.sim_dt, stretched)
            reach = holds.maximum_force / holds.stiffness
            self.assertAlmostEqual(reach, 0.01474, delta=1.0e-5)
            np.testing.assert_allclose(holds.driven.numpy()[0], grip + reach * direction, atol=2.0e-6)


if __name__ == "__main__":
    unittest.main()
