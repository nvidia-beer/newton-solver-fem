# SPDX-License-Identifier: Apache-2.0
"""Exercise example discovery and shell forwarding without simulation imports."""

import contextlib
import io
import json
import os
import pty
import runpy
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch


class TestExampleLauncher(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.directory = Path(self.temporary.name)
        self.checkout = self.directory / "checkout with spaces"
        self.checkout.mkdir()
        self.root = Path(__file__).resolve().parents[1]
        self.package = "launcher_fixture"
        self.examples = self.checkout / "src" / self.package / "examples"
        self.examples.mkdir(parents=True)
        for directory in (self.examples, self.examples.parent):
            (directory / "__init__.py").write_text("")
        self.launcher = self.examples / "__main__.py"
        shutil.copyfile(self.root / "src/newton_solver_fem/examples/__main__.py", self.launcher)
        (self.checkout / "pyproject.toml").write_text('[project]\nname = "launcher-fixture"\n')
        shutil.copyfile(self.root / "run.sh", self.checkout / "run.sh")
        shutil.copytree(self.root / "docker", self.checkout / "docker")
        # beta runs in the terminal and names two extras; alpha and gamma open a viewer and name none.
        for name, headless in (("alpha", False), ("beta", True), ("gamma", False)):
            (self.examples / f"example_{name}.py").write_text(
                f'"""Example {name}."""\nHEADLESS = {headless}\n'
                + ('EXTRAS = ("train", "more")\n' if headless else "")
                + 'raise RuntimeError("must not import while listing")\n'
                'if __name__ == "__main__":\n    pass\n'
            )
        self.environment = os.environ.copy()
        self.environment["PYTHONPATH"] = str(self.checkout / "src")
        self.environment.pop("DISPLAY", None)
        self.environment.pop("SOLVER_IMAGE", None)
        self.commands = self.directory / "commands"
        self.commands.mkdir()
        self.environment["PATH"] = str(self.commands) + os.pathsep + self.environment["PATH"]
        for command in ("uv", "docker"):
            path = self.commands / command
            path.write_text("#!/usr/bin/env python3\nimport json, sys\nprint(json.dumps(sys.argv[1:]))\n")
            path.chmod(0o755)

    def invoke(self, *arguments, check=True):
        return subprocess.run(
            [sys.executable, str(self.launcher), *arguments],
            cwd=self.directory,
            env=self.environment,
            capture_output=True,
            text=True,
            check=check,
        )

    def test_real_listing_names_the_bundled_examples(self):
        result = subprocess.run(
            ["bash", str(self.root / "run.sh"), "--list"], capture_output=True, text=True, check=True
        )
        self.assertEqual(
            [line.split(")", 1)[1].split()[0] for line in result.stdout.splitlines()],
            [
                "diffsim_bear",
                "linear_fem",
                "soft_baymax_cg",
                "soft_baymax_neural",
                "tensor_core_mlp",
                "train_neural_soft_optimizer",
            ],
        )

    def test_removed_examples_are_rejected_before_loading_simulation(self):
        functions = runpy.run_path(str(self.root / "src/newton_solver_fem/examples/__main__.py"))
        removed = ("pad", "baymax", "learned_fem_pad", "learned_fem_baymax", "linear_fem_baymax_cut")
        for name in (*removed, "neural_soft_optimizer"):
            with self.subTest(name=name), contextlib.redirect_stderr(io.StringIO()), patch("runpy.run_module") as run:
                with self.assertRaises(SystemExit) as error:
                    functions["main"]([name])
                self.assertEqual(error.exception.code, 2)
                run.assert_not_called()

    def test_bundled_examples_take_the_answers_of_the_menu_and_are_asked_nothing_when_named(self):
        functions = runpy.run_path(str(self.root / "src/newton_solver_fem/examples/__main__.py"))
        # What the answers "y, n" and "n, n" to self-collision and cutting tools give: self-collision is the
        # default of soft_baymax_neural alone.
        answers = {
            "soft_baymax_cg": (["--self-collision", "--cutter_mode", "none"], ["--cutter_mode", "none"]),
            "soft_baymax_neural": (["--cutter_mode", "none"], ["--no-self-collision", "--cutter_mode", "none"]),
        }
        for name, (_, _, module) in functions["discover"]().items():
            yes_no, no_no = answers.get(name, ([], []))
            for arguments, typed, expected in (
                ([], name + "\n\n\n", []),
                ([], name + "\ny\nn\n", yes_no),
                ([], name + "\nn\nn\n", no_no),
                ([name], "y\nn\n", []),
            ):
                stdin = io.StringIO(typed)
                stdin.isatty = lambda: True
                with (
                    self.subTest(name=name, arguments=arguments, typed=typed),
                    patch.object(sys, "stdin", stdin),
                    patch.object(sys, "argv", ["launcher"]),
                    contextlib.redirect_stderr(io.StringIO()),
                    patch("runpy.run_module") as run,
                ):
                    functions["main"](arguments)
                    run.assert_called_once_with(f"newton_solver_fem.examples.{module}", run_name="__main__")
                    self.assertEqual(sys.argv[1:], expected)

    def test_discovery_remains_dynamic_without_importing_examples(self):
        functions = runpy.run_path(str(self.launcher))
        self.assertEqual(
            functions["discover"](),
            {
                "alpha": ("Example alpha.", False, "example_alpha"),
                "beta": ("Example beta.", True, "example_beta"),
                "gamma": ("Example gamma.", False, "example_gamma"),
            },
        )
        (self.examples / "example_added.py").write_text(
            '"""Discovered later."""\nif __name__ == "__main__":\n    raise RuntimeError("not imported")\n'
        )
        self.assertIn("added", self.invoke("--list").stdout)

    def test_interactive_selection_dispatches_directly(self):
        functions = runpy.run_path(str(self.launcher))
        stdin = io.StringIO("3\n")
        stdin.isatty = lambda: True
        output = io.StringIO()
        with (
            patch.object(sys, "stdin", stdin),
            patch.object(sys, "argv", ["launcher"]),
            contextlib.redirect_stderr(output),
            patch("runpy.run_module") as run,
        ):
            functions["main"]([])
            run.assert_called_once_with("launcher_fixture.examples.example_gamma", run_name="__main__")
            self.assertEqual(sys.argv, ["launcher_fixture.examples.example_gamma"])
        self.assertIn("Select example (1-3", output.getvalue())
        self.assertEqual(output.getvalue().count("Select "), 1)

    def launch(self, main, arguments, typed):
        """Run the launcher with ``typed`` on its terminal; return (lines printed, prompts, arguments of the example).

        The arguments are ``None`` when no example was started; a launcher that leaves does so with exit code 0.
        """
        stdin, printed, prompts = io.StringIO(typed), io.StringIO(), io.StringIO()
        stdin.isatty = lambda: True
        with (
            patch.object(sys, "stdin", stdin),
            patch.object(sys, "argv", ["launcher"]),
            contextlib.redirect_stdout(printed),
            contextlib.redirect_stderr(prompts),
            patch("runpy.run_module") as run,
        ):
            try:
                main(arguments)
            except SystemExit as error:
                self.assertEqual(error.code, 0)
            started = sys.argv[1:] if run.called else None
        return printed.getvalue().splitlines(), prompts.getvalue(), started

    def test_the_menu_asks_the_questions_of_the_chosen_example_and_forwards_the_answers(self):
        # The third example of the menu lies in a subfolder and has two questions.
        (self.examples / "group").mkdir()
        (self.examples / "group/example_delta.py").write_text(
            '"""Example delta."""\n'
            'MENU_QUESTIONS = (("With extra", ["--extra"], []), ("With tools", [], ["--tools", "none"]))\n'
            'if __name__ == "__main__":\n    pass\n'
        )
        main = runpy.run_path(str(self.launcher))["main"]
        cases = (
            ("y\nn\n", ["--extra", "--tools", "none"]),
            ("\n\n", []),
            ("n\ny\n", []),
            ("Y\nNo\n", ["--extra", "--tools", "none"]),
            # An answer that is neither yes nor no is asked again, as often as it takes.
            ("maybe\nn\n1\nn\n", ["--tools", "none"]),
            ("x\nx\ny\n\n", ["--extra"]),
            # q and the end of the input quit: the example is not started.
            ("q\ny\ny\n", None),
            ("y\nQ\ny\n", None),
            ("y\n", None),
        )
        for answers, expected in cases:
            with self.subTest(answers=answers):
                printed, prompts, started = self.launch(main, [], "3\n" + answers)
                self.assertEqual((printed, started), ([], expected))
                if expected is not None:
                    self.assertIn("With extra (y/N): ", prompts)
                    self.assertIn("With tools (Y/n): ", prompts)
        # An example given by its name or by its number is asked nothing.
        for name in ("delta", "3"):
            with self.subTest(name=name):
                started = self.launch(main, [name, "--viewer", "null"], "y\nn\n")
                self.assertEqual(started, ([], "", ["--viewer", "null"]))
        # The selector of the shell launchers asks the questions too and prints the arguments of the answers after
        # the name, the mode and the line of the extras, which is empty for an example that names none. It asks a
        # named example nothing, and prints nothing when q leaves a question.
        selections = (
            (["--select"], "3\ny\nn\n", ["delta", "viewer", "", "--extra", "--tools", "none"]),
            (["--select"], "3\nq\n", []),
        )
        for arguments, typed, selection in selections:
            with self.subTest(arguments=arguments, typed=typed):
                self.assertEqual(self.launch(main, arguments, typed)[::2], (selection, None))
        self.assertEqual(self.launch(main, ["--select", "delta"], "y\nn\n"), (["delta", "viewer", ""], "", None))
        with open(self.examples / "group/example_delta.py", "a") as file:
            file.write('EXTRAS = ("train", "more")\n')
        selection = ["delta", "viewer", "train more", "--extra", "--tools", "none"]
        self.assertEqual(self.launch(main, ["--select"], "3\ny\nn\n")[::2], (selection, None))

    def test_named_and_numeric_examples_forward_arguments_exactly(self):
        functions = runpy.run_path(str(self.launcher))
        for name in ("alpha", "1"):
            with self.subTest(name=name), patch.object(sys, "argv", ["launcher"]), patch("runpy.run_module") as run:
                functions["main"]([name, "--viewer", "null", "--output", "path with spaces.usd"])
                run.assert_called_once_with("launcher_fixture.examples.example_alpha", run_name="__main__")
                self.assertEqual(sys.argv[1:], ["--viewer", "null", "--output", "path with spaces.usd"])

    def test_help_and_invalid_selection_do_not_start_simulation(self):
        result = self.invoke("--help")
        self.assertIn("Use EXAMPLE --help for options.", result.stdout)
        for arguments, message in (([], "Select an example"), (["unknown"], "Unknown example")):
            result = self.invoke(*arguments, check=False)
            self.assertEqual(result.returncode, 2)
            self.assertIn(message, result.stderr)

    def test_docker_selector_preserves_terminal_mode_and_arguments(self):
        self.assertEqual(self.invoke("--select", "beta").stdout, "beta\nheadless\ntrain more\n")
        self.assertEqual(self.invoke("--select", "alpha").stdout, "alpha\nviewer\n\n")
        result = subprocess.run(
            ["bash", str(self.checkout / "docker/run.sh"), "--cpu", "beta", "--num-frames", "2"],
            cwd=self.directory,
            env=self.environment,
            capture_output=True,
            text=True,
            check=True,
        )
        argv = json.loads(result.stdout)
        self.assertNotIn("--hostname", argv)
        self.assertNotIn("--viewer", argv)
        image = argv.index("launcher-fixture:local")
        self.assertEqual(
            argv[image + 1 :],
            ["python", "-m", "launcher_fixture.examples", "beta", "--device", "cpu", "--num-frames", "2"],
        )

    def test_root_wrapper_keeps_arguments_and_locates_spaced_checkout(self):
        result = subprocess.run(
            ["bash", str(self.checkout / "run.sh"), "alpha", "--output", "two words.usd"],
            cwd=self.directory,
            env=self.environment,
            capture_output=True,
            text=True,
            check=True,
        )
        self.assertEqual(
            json.loads(result.stdout),
            [
                "run",
                "--project",
                str(self.checkout),
                "--locked",
                "--extra",
                "examples",
                "python",
                "-m",
                "launcher_fixture.examples",
                "alpha",
                "--output",
                "two words.usd",
            ],
        )

    def test_root_wrapper_installs_the_training_extra_only_for_a_run_that_trains(self):
        for arguments, extras in (
            (["--train-steps", "5"], ["examples", "train"]),
            (["--train-steps=5"], ["examples", "train"]),
            (["--train-iters", "5"], ["examples"]),
            (["--weights", "--train-steps.npz"], ["examples"]),
        ):
            with self.subTest(arguments=arguments):
                result = subprocess.run(
                    ["bash", str(self.checkout / "run.sh"), "alpha", *arguments],
                    cwd=self.directory,
                    env=self.environment,
                    capture_output=True,
                    text=True,
                    check=True,
                )
                argv = json.loads(result.stdout)
                self.assertEqual([argv[i + 1] for i, value in enumerate(argv) if value == "--extra"], extras)

    def test_root_wrapper_installs_the_metal_extra_when_the_backend_is_requested(self):
        for arguments, extras in (
            (["--network", "metal"], ["examples", "metal"]),
            (["--network=metal"], ["examples", "metal"]),
            (["--metal-physics"], ["examples", "metal"]),
            (["--metal-physics", "--network", "metal"], ["examples", "metal"]),
            (["--network", "float32"], ["examples"]),
            (["--weights", "metal.npz"], ["examples"]),
        ):
            with self.subTest(arguments=arguments):
                status, installed, started, _ = self.root_wrapper("alpha", *arguments)
                self.assertEqual((status, installed, started), (0, extras, ["alpha", *arguments]))

    def root_wrapper(self, *arguments, typed=None):
        """Run the copy of run.sh, with ``typed`` on its terminal if given; return (status, extras, example, stderr).

        The extras are those that uv is asked for, and the example is what follows ``python -m PACKAGE.examples``:
        its name and its arguments. Both are ``None`` when uv was not called.
        """
        stdin = subprocess.DEVNULL
        if typed is not None:
            # The menu needs a terminal: the keys wait in a pseudo-terminal that is the standard input of the script.
            keyboard, stdin = pty.openpty()
            self.addCleanup(os.close, keyboard)
            self.addCleanup(os.close, stdin)
            os.write(keyboard, typed.encode())
        result = subprocess.run(
            ["bash", str(self.checkout / "run.sh"), *arguments],
            cwd=self.directory,
            env=self.environment,
            stdin=stdin,
            capture_output=True,
            text=True,
        )
        if not result.stdout:
            return result.returncode, None, None, result.stderr
        argv = json.loads(result.stdout)
        python = argv.index("python")
        self.assertEqual(argv[4:python:2], ["--extra"] * ((python - 4) // 2))
        return result.returncode, argv[5:python:2], argv[python + 3 :], result.stderr

    def test_root_wrapper_installs_the_extras_of_the_example_that_is_named_or_chosen_in_the_menu(self):
        (self.examples / "example_delta.py").write_text(
            '"""Example delta."""\nEXTRAS = ("more",)\n'
            'MENU_QUESTIONS = (("With extra", ["--extra", "two words"], []), ("With tools", [], ["--train-steps=5"]))\n'
            'if __name__ == "__main__":\n    pass\n'
        )
        for arguments, typed, extras, example in (
            # Named, by its name or its number: the arguments are passed on as they are.
            (["alpha", "--extra", "more"], None, ["examples"], ["alpha", "--extra", "more"]),
            (
                ["beta", "--output", "two words.npz"],
                None,
                ["examples", "train", "more"],
                ["beta", "--output", "two words.npz"],
            ),
            (["2"], None, ["examples", "train", "more"], ["2"]),
            (["delta"], "y\ny\n", ["examples", "more"], ["delta"]),
            # Chosen in the menu: the name and the arguments of the answers are passed on.
            ([], "1\n", ["examples"], ["alpha"]),
            ([], "beta\n", ["examples", "train", "more"], ["beta"]),
            ([], "delta\ny\ny\n", ["examples", "more"], ["delta", "--extra", "two words"]),
            # An answer can name --train-steps as the command line can.
            ([], "3\n\nn\n", ["examples", "more", "train"], ["delta", "--train-steps=5"]),
        ):
            with self.subTest(arguments=arguments, typed=typed):
                status, installed, started, _ = self.root_wrapper(*arguments, typed=typed)
                self.assertEqual((status, installed, started), (0, extras, example))

    def test_root_wrapper_installs_nothing_when_the_menu_is_left_or_the_launcher_refuses(self):
        (self.examples / "example_delta.py").write_text(
            '"""Example delta."""\nMENU_QUESTIONS = (("With extra", ["--extra"], []),)\n'
            'if __name__ == "__main__":\n    pass\n'
        )
        for arguments, typed, status, message in (
            ([], "q\n", 0, "Select example (1-4"),
            ([], "delta\nq\n", 0, "With extra (y/N): "),
            # The launcher's own exit status for an example it does not know and for a menu without a terminal.
            (["unknown", "--train-steps", "5"], None, 2, "Unknown example 'unknown'"),
            ([], None, 2, "Select an example by name, or run in a terminal for the menu."),
        ):
            with self.subTest(arguments=arguments, typed=typed):
                ended, installed, started, stderr = self.root_wrapper(*arguments, typed=typed)
                self.assertEqual((ended, installed, started), (status, None, None))
                self.assertIn(message, stderr)


if __name__ == "__main__":
    unittest.main()
