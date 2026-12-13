# SPDX-License-Identifier: Apache-2.0
"""Kernels hold array elements by value where the element can change.

In a Warp function ``a, b = x[i], x[j]`` binds each name to the array element itself; a plain ``a = x[i]``
loads its value. A name bound by a tuple assignment therefore

* reads a later store to the element, and
* cannot be bound a second time: Warp 1.20 unrolls a static loop with ``continue`` and then refuses to
  compile the second binding, and after an ``if`` with a binding in either branch the CPU reads the element
  of the wrong branch.

The scan reads the source text of the package; the kernel below shows the value semantics the plain form
relies on.
"""

import ast
import importlib.resources
import os
import re
import unittest
from pathlib import Path

import numpy as np
import warp as wp

import newton_solver_fem

_PACKAGE = Path(importlib.resources.files(newton_solver_fem)).resolve()
_VALUE_ARGUMENT = re.compile(r"(wp\.)?(vec|mat|quat|transform|spatial|int|uint|float|bool)")


def _array(node):
    """The text of the array (or member array) that a subscript reads, and the name it starts from."""
    while isinstance(node, ast.Subscript):
        node = node.value
    root = node
    while isinstance(root, (ast.Attribute, ast.Subscript)):
        root = root.value
    return (ast.unparse(node), root.id) if isinstance(root, ast.Name) else (None, None)


def _warp_functions(tree):
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef):
            decorators = [ast.unparse(item) for item in node.decorator_list]
            if any(item.startswith(("wp.kernel", "wp.func")) and "func_native" not in item for item in decorators):
                yield node


def _statement_lines(function):
    """id(expression node) -> first line of the statement that owns it."""
    lines = {}

    def visit(statement):
        for _, value in ast.iter_fields(statement):
            for child in value if isinstance(value, list) else [value]:
                if isinstance(child, ast.stmt):
                    visit(child)
                elif isinstance(child, ast.AST):
                    for node in ast.walk(child):
                        lines[id(node)] = statement.lineno

    for statement in function.body:
        visit(statement)
    return lines


def _assigned(function):
    """How often each plain name is assigned in the function."""
    counts = {}

    def add(target):
        if isinstance(target, ast.Name):
            counts[target.id] = counts.get(target.id, 0) + 1
        elif isinstance(target, (ast.Tuple, ast.List)):
            for item in target.elts:
                add(item)

    for node in ast.walk(function):
        if isinstance(node, ast.Assign):
            for target in node.targets:
                add(target)
        elif isinstance(node, (ast.AugAssign, ast.AnnAssign, ast.NamedExpr, ast.For)):
            add(node.target)
    return counts


def _stores(node):
    """The arrays a statement stores to: the subscript targets of an assignment."""
    targets = []
    if isinstance(node, ast.Assign):
        targets = [item for target in node.targets for item in getattr(target, "elts", [target])]
    elif isinstance(node, ast.AugAssign):
        targets = [node.target]
    return [_array(target)[0] for target in targets if isinstance(target, ast.Subscript)]


def tuple_binding_hazards(source, filename="<source>"):
    """Tuple-bound array elements of Warp functions that are assigned twice or written while still read."""
    found = []
    for function in _warp_functions(ast.parse(source, filename=filename)):
        arguments = {item.arg: ast.unparse(item.annotation) if item.annotation else "" for item in function.args.args}
        lines, assigned = _statement_lines(function), _assigned(function)
        loops = [node for node in ast.walk(function) if isinstance(node, (ast.For, ast.While))]
        for binding in ast.walk(function):
            if not (isinstance(binding, ast.Assign) and len(binding.targets) == 1):
                continue
            target, value = binding.targets[0], binding.value
            if not (isinstance(target, ast.Tuple) and isinstance(value, ast.Tuple)):
                continue
            for name, element in zip(target.elts, value.elts, strict=False):
                if not (isinstance(name, ast.Name) and isinstance(element, ast.Subscript)):
                    continue
                array, root = _array(element)
                if root not in arguments:
                    continue  # a component of a local vector or matrix is a value
                if array == root and _VALUE_ARGUMENT.match(arguments[root]):
                    continue  # so is a component of a vector or matrix argument
                where = f"{filename}:{binding.lineno}: {function.name}: {name.id} = {ast.unparse(element)}"
                if assigned[name.id] > 1:
                    found.append(f"{where}; {name.id} is assigned {assigned[name.id]} times")
                reads = [
                    lines[id(node)]
                    for node in ast.walk(function)
                    if isinstance(node, ast.Name) and node.id == name.id and isinstance(node.ctx, ast.Load)
                ]
                last = max(reads, default=binding.lineno)
                # A read above the binding inside a loop comes from the iteration before: the whole loop counts.
                carried = [
                    loop
                    for loop in loops
                    if loop.lineno <= binding.lineno <= loop.end_lineno
                    and any(loop.lineno <= line < binding.lineno for line in reads)
                ]
                for node in ast.walk(function):
                    # A statement counts by its first line, an expression by the statement that owns it.
                    line = lines.get(id(node), getattr(node, "lineno", None))
                    if line is None or node is binding:
                        continue
                    if not (
                        binding.lineno < line < last or any(loop.lineno <= line <= loop.end_lineno for loop in carried)
                    ):
                        continue
                    if array in _stores(node):
                        found.append(f"{where}; {array} is stored to at line {line}, {name.id} is read until {last}")
                    if isinstance(node, ast.Call):
                        callee = ast.unparse(node.func)
                        if callee.startswith("wp.") and not callee.startswith(("wp.atomic_", "wp.tile_")):
                            continue  # built-ins that only read their arguments
                        given = [ast.unparse(item) for item in node.args] + [
                            ast.unparse(item.value) for item in node.keywords
                        ]
                        if array in given or root in given:
                            found.append(
                                f"{where}; {callee} receives {root} at line {line}, {name.id} is read until {last}"
                            )
    return found


@wp.struct
class _Held:
    counts: wp.array2d[int]


@wp.kernel(enable_backward=False)
def _plain_assignments_then_stores(held: _Held, x: wp.array[float], out: wp.array[float], kept: wp.array[int]):
    a = x[0]
    b = x[1]
    count = held.counts[0, 1]
    x[0] = 100.0
    x[1] = 200.0
    held.counts[0, 1] = count + 5
    out[0] = a
    out[1] = b
    kept[0] = count


class TupleBindingTests(unittest.TestCase):
    def test_the_scan_sees_each_hazard_and_no_other(self):
        head = (
            "import warp as wp\n\n\n@wp.kernel\ndef k(x: wp.array[float], s: Held, v: wp.vec3, out: wp.array[float]):\n"
        )
        clean = (
            # bound once, the array is not written before the last read
            "    a, b = x[0], x[1]\n    out[0] = a + b\n    x[0] = 1.0\n",
            # the statement of the last read may store: it reads first
            "    a, b = x[0], x[1]\n    x[0] = a + b\n",
            # components of a vector argument and of a local vector are values
            "    a, b = v[0], v[1]\n    a = a + b\n    out[0] = a\n",
            "    w = wp.vec2(1.0, 2.0)\n    a, b = w[0], w[1]\n    a, b = w[1], w[0]\n    out[0] = a + b\n",
            # plain assignments load values
            "    a = x[0]\n    b = x[1]\n    x[0] = 2.0\n    out[0] = a + b\n",
            # in a loop the binding precedes the reads and the store follows them
            "    for i in range(out.shape[0]):\n        a, b = x[i], x[i + 1]\n        out[i] = a + b\n        x[i] = 0.0\n",
        )
        hazards = {
            "    a, b = x[0], x[1]\n    x[0] = 1.0\n    out[0] = a + b\n": "x is stored to at line 7",
            "    a, b = x[0], x[1]\n    x[1] += 1.0\n    out[0] = a + b\n": "x is stored to at line 7",
            "    a, b = x[0], x[1]\n    wp.atomic_add(x, 0, 1.0)\n    out[0] = a + b\n": "wp.atomic_add receives x",
            "    a, b = s.count[0], s.size[0, 1]\n    s.count[0] = 3\n    out[0] = float(a + b)\n": "s.count is stored to",
            "    a, b = s.count[0], s.size[0, 1]\n    helper(s, 1)\n    out[0] = float(a + b)\n": "helper receives s",
            "    if v[0] > 0.0:\n        a, b = x[0], x[1]\n    else:\n        a, b = x[2], x[3]\n    out[0] = a + b\n": (
                "a is assigned 2 times"
            ),
            "    a, b = x[0], x[1]\n    a = a + 1.0\n    out[0] = a + b\n": "a is assigned 2 times",
            "    for i in range(4):\n        out[i] = a\n        a, b = x[i], x[i + 1]\n        x[i + 1] = b\n": (
                "x is stored to at line 9"
            ),
        }
        for body in clean:
            with self.subTest(clean=body):
                self.assertEqual(tuple_binding_hazards(head + body), [])
        for body, expected in hazards.items():
            with self.subTest(hazard=body):
                found = tuple_binding_hazards(head + body)
                self.assertTrue(found and all("<source>:" in item for item in found), found)
                self.assertTrue(any(expected in item for item in found), found)

    def test_no_warp_function_of_the_package_holds_a_changing_array_element_by_tuple_assignment(self):
        files = sorted(_PACKAGE.rglob("*.py"))
        self.assertGreater(len(files), 50)
        found, functions = [], 0
        for path in files:
            source = path.read_text(encoding="utf-8")
            functions += sum(1 for _ in _warp_functions(ast.parse(source, filename=str(path))))
            found += tuple_binding_hazards(source, str(path.relative_to(_PACKAGE)))
        self.assertGreater(functions, 300)
        self.assertEqual(found, [], "split these tuple assignments into one plain assignment per name")

    def test_plain_assignments_keep_the_values_read_before_a_store(self):
        device = os.environ.get("NEWTON_TEST_DEVICE", "cpu")
        held = _Held()
        held.counts = wp.array(np.array([[1, 7], [3, 4]], dtype=np.int32), dtype=int, device=device)
        x = wp.array(np.array([1.0, 2.0], dtype=np.float32), dtype=float, device=device)
        out = wp.zeros(2, dtype=float, device=device)
        kept = wp.zeros(1, dtype=int, device=device)
        wp.launch(_plain_assignments_then_stores, 1, [held, x, out, kept], device=device)
        np.testing.assert_array_equal(out.numpy(), [1.0, 2.0])
        np.testing.assert_array_equal(kept.numpy(), [7])
        np.testing.assert_array_equal(x.numpy(), [100.0, 200.0])
        np.testing.assert_array_equal(held.counts.numpy(), [[1, 12], [3, 4]])


if __name__ == "__main__":
    unittest.main()
