"""Discover and run bundled examples without importing simulation code for menus."""

import argparse
import ast
import runpy
import sys
from pathlib import Path


def discover():
    """Return stable (description, headless, module) entries for public tooling."""
    examples = {}
    root = Path(__file__).parent
    for path in sorted(root.rglob("example_*.py")):
        relative = path.relative_to(root).with_suffix("")
        if any(not part.isidentifier() or part.startswith("_") for part in relative.parts[:-1]):
            continue
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        if not any(
            isinstance(node, ast.If) and ast.unparse(node.test) in ("__name__ == '__main__'", "'__main__' == __name__")
            for node in tree.body
        ):
            continue
        name = path.stem.removeprefix("example_")
        if not name.isidentifier():
            continue
        module = ".".join(relative.parts)
        if name in examples:
            raise ValueError(f"Duplicate example name {name!r}: {examples[name][2]} and {module}")
        description = (ast.get_docstring(tree) or name).splitlines()[0]
        headless = any(
            isinstance(node, ast.Assign)
            and any(isinstance(target, ast.Name) and target.id == "HEADLESS" for target in node.targets)
            and isinstance(node.value, ast.Constant)
            and node.value.value is True
            for node in tree.body
        )
        examples[name] = (description, headless, module)
    return dict(sorted(examples.items()))


def show(examples, *, file):
    width = max(map(len, examples), default=0)
    for index, (name, (description, _, _)) in enumerate(examples.items(), 1):
        print(f"{index:2}) {name:<{width}}  {description}", file=file)


def ask(prompt):
    """Print ``prompt`` and return the line typed after it, stripped; ``q`` or the end of the input quits."""
    print(prompt, end="", file=sys.stderr, flush=True)
    line = sys.stdin.readline()
    if not line or line.strip().lower() == "q":
        raise SystemExit(0)
    return line.strip()


def choose(examples):
    show(examples, file=sys.stderr)
    names = list(examples)
    while True:
        choice = ask(f"Select example (1-{len(names)}, name, Enter for 1, q to quit): ") or "1"
        if choice in examples:
            return choice
        if choice.isdigit() and 1 <= int(choice) <= len(names):
            return names[int(choice) - 1]
        print("Invalid selection.", file=sys.stderr)


def literal(module, name):
    """Return the literal tuple that the example ``module`` assigns to ``name``, empty if none, without importing it."""
    path = Path(__file__).parent.joinpath(*module.split(".")).with_suffix(".py")
    value = ()
    for node in ast.parse(path.read_text(encoding="utf-8")).body:
        if isinstance(node, ast.Assign) and any(getattr(target, "id", None) == name for target in node.targets):
            value = ast.literal_eval(node.value)
    return value


def menu_arguments(module):
    """Ask the yes/no questions an example lists in ``MENU_QUESTIONS`` and return the arguments of the answers.

    ``MENU_QUESTIONS`` is a literal tuple of ``(question, arguments if yes, arguments if no)``. Enter takes the
    answer without arguments, which is the example's default. A question is asked again until the answer begins
    with y or n.
    """
    arguments = []
    for question, if_yes, if_no in literal(module, "MENU_QUESTIONS"):
        default = "n" if if_yes else "y"
        answer = ""
        while answer not in ("y", "n"):
            answer = (ask(f"{question} ({'Y/n' if default == 'y' else 'y/N'}): ").lower() or default)[:1]
        arguments += if_yes if answer == "y" else if_no
    return arguments


def main(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__,
        epilog="Use EXAMPLE --help for options.",
    )
    parser.add_argument("--list", action="store_true", help="List discovered examples and exit.")
    parser.add_argument("--select", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("example", nargs="?", help="Example name; omit to choose interactively.")
    parser.add_argument("arguments", nargs=argparse.REMAINDER, help="Arguments passed to the chosen example.")
    args = parser.parse_args(argv)
    try:
        examples = discover()
    except ValueError as error:
        parser.error(str(error))
    if not examples:
        parser.error("No runnable example_*.py files found.")
    if args.list:
        show(examples, file=sys.stdout)
        return
    if args.example is None and not sys.stdin.isatty():
        show(examples, file=sys.stderr)
        parser.error("Select an example by name, or run in a terminal for the menu.")
    chosen_in_menu = args.example is None
    name = choose(examples) if chosen_in_menu else args.example
    if name.isdigit() and 1 <= int(name) <= len(examples):
        name = list(examples)[int(name) - 1]
    if name not in examples:
        parser.error(f"Unknown example {name!r}. Choose: {', '.join(examples)}")
    _, headless, module = examples[name]
    asked = menu_arguments(module) if chosen_in_menu else []
    if args.select:
        # The shell launchers use this before installing anything, opening a container or requiring a display:
        # one line each for the name, the mode, the extras of pyproject.toml that the example names in ``EXTRAS``
        # beyond "examples" (separated by blanks) and every argument of the answers.
        print(name, "headless" if headless else "viewer", " ".join(literal(module, "EXTRAS")), *asked, sep="\n")
        return
    package = __package__ or Path(__file__).parent.parent.name + ".examples"
    module = f"{package}.{module}"
    sys.argv = [module, *asked, *args.arguments]
    runpy.run_module(module, run_name="__main__")


if __name__ == "__main__":
    main()
