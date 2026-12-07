"""No ComfyUI module is stood in for (skills/comfyui-pack, Tests): no test puts a module of its own into sys.modules
under a name ComfyUI's checkout holds, or builds a module object with such a name. A condition is set by replacing one
function or attribute of the real module (monkeypatch.setattr), never a module. A third-party module (a GPU library, an
optional codec) may be stood in for.

Every .py file of the test kinds is parsed with ast, never imported. ComfyUI's module names are read from its
checkout: the top-level modules and packages beside comfy/. sys.modules is written only under a literal name, so the
check can read it.

    PYTHONPATH="$COMFYUI_DIR" python -m pytest tests/unit/test_comfyui_stand_ins.py
"""

import ast
import os

PACK = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
TESTS = os.path.join(PACK, "tests")
SCOPE = ("unit", "execution")


def comfyui_names():
    """The top-level module and package names of the ComfyUI checkout this process imports."""
    import comfy

    # comfy/ has no __init__.py: a namespace package, located by its __path__
    root = os.path.dirname(os.path.abspath(next(iter(comfy.__path__))))
    names = set()
    for entry in os.listdir(root):
        path = os.path.join(root, entry)
        if entry.endswith(".py"):
            names.add(entry[:-3])
        # a package, with an __init__.py or without one (comfy, comfy_api, comfy_execution and comfy_extras have none)
        elif entry.isidentifier() and os.path.isdir(path) and any(f.endswith(".py") for f in os.listdir(path)):
            names.add(entry)
    return names


def _is_sys_modules(node):
    return isinstance(node, ast.Attribute) and node.attr == "modules" and isinstance(node.value, ast.Name) \
        and node.value.id == "sys"


def _literal(node):
    return node.value if isinstance(node, ast.Constant) and isinstance(node.value, str) else None


def _string_names(scope, outer):
    """The names a scope (the module, a function) reads as a string: each it binds exactly once (an assignment, a loop
    target, a parameter and a nested function's bindings all count), that once to a string literal; and the outer
    scope's, for the names it does not bind."""
    bindings, literals = {}, {}
    for node in ast.walk(scope):
        if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store):
            bindings[node.id] = bindings.get(node.id, 0) + 1
        elif isinstance(node, ast.arg):
            bindings[node.arg] = bindings.get(node.arg, 0) + 1
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name) \
                and _literal(node.value) is not None:
            literals[node.targets[0].id] = _literal(node.value)
    resolved = {name: value for name, value in literals.items() if bindings.get(name) == 1}
    return {**{name: value for name, value in outer.items() if name not in bindings}, **resolved}


def stand_ins(source, names):
    """(line, what) for each module a source puts into sys.modules, or makes, under a ComfyUI name; and for each
    write to sys.modules whose name cannot be read: neither a literal nor a name its scope binds once to a literal."""
    found = []

    def key_of(node, strings):
        key = _literal(node)
        return strings.get(node.id) if key is None and isinstance(node, ast.Name) else key

    def check(line, key_node, how, strings):
        key = key_of(key_node, strings)
        if key is None:
            found.append((line, f"{how} with a name that is not a literal"))
        elif key.split(".")[0] in names:
            found.append((line, f"{how} {key!r}, a ComfyUI module"))

    def visit(node, strings):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda)):
            strings = _string_names(node, strings)
        if isinstance(node, (ast.Assign, ast.AugAssign, ast.AnnAssign)):
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            for target in targets:
                if isinstance(target, ast.Subscript) and _is_sys_modules(target.value):
                    check(node.lineno, target.slice, "sys.modules[...] =", strings)
        elif isinstance(node, ast.Call):
            func, args = node.func, node.args
            if isinstance(func, ast.Attribute) and func.attr == "setitem" and len(args) >= 2 and _is_sys_modules(args[0]):
                check(node.lineno, args[1], "setitem(sys.modules, ...)", strings)
            elif isinstance(func, ast.Attribute) and func.attr in ("setdefault", "__setitem__") and _is_sys_modules(func.value) and args:
                check(node.lineno, args[0], f"sys.modules.{func.attr}", strings)
            elif isinstance(func, ast.Attribute) and func.attr == "update" and _is_sys_modules(func.value):
                for arg in args:
                    for key in (arg.keys if isinstance(arg, ast.Dict) else [arg]):
                        check(node.lineno, key, "sys.modules.update", strings)
            elif (isinstance(func, ast.Attribute) and func.attr == "ModuleType" or isinstance(func, ast.Name)
                  and func.id == "ModuleType") and args:
                key = key_of(args[0], strings)
                if key is not None and key.split(".")[0] in names:
                    found.append((node.lineno, f"ModuleType({key!r}), a ComfyUI module"))
        for child in ast.iter_child_nodes(node):
            visit(child, strings)

    tree = ast.parse(source)
    visit(tree, _string_names(tree, {}))
    return sorted(found)


def _files():
    for kind in SCOPE:
        for dirpath, dirnames, filenames in os.walk(os.path.join(TESTS, kind)):
            dirnames[:] = [d for d in dirnames if d != "__pycache__"]
            yield from (os.path.join(dirpath, f) for f in sorted(filenames) if f.endswith(".py"))


def test_no_test_stands_in_for_a_comfyui_module():
    names = comfyui_names()
    found = []
    for path in _files():
        with open(path, encoding="utf-8") as f:
            source = f.read()
        found += [f"{os.path.relpath(path, PACK)}:{line}: {what}" for line, what in stand_ins(source, names)]
    assert not found, "a ComfyUI module stood in for; replace one function of the real module instead:\n" + "\n".join(found)


def test_the_check_finds_every_way_a_module_is_put_in_place():
    source = "\n".join((
        'sys.modules["comfy.utils"] = fake',
        'monkeypatch.setitem(sys.modules, "folder_paths", fake)',
        'sys.modules.setdefault("nodes", fake)',
        'sys.modules.update({"comfy_execution.graph": fake})',
        'm = types.ModuleType("node_helpers")',
        'for name in ("a", "b"): sys.modules[name] = fake',
        'sys.modules["pynvml"] = fake',
        'pack = "/custom_nodes/some_x_pack"',
        'monkeypatch.setitem(sys.modules, pack, fake)',
        'core = "comfy.ops"',
        'sys.modules[core] = fake',
        'monkeypatch.setattr(comfy.model_management, "get_free_memory", lambda *a: 0)',
    ))
    names = {"comfy", "folder_paths", "nodes", "comfy_execution", "node_helpers"}
    # 7: a third-party module; 9: a name bound once to a literal that is not ComfyUI's; 12: one function replaced
    assert [line for line, _ in stand_ins(source, names)] == [1, 2, 3, 4, 5, 6, 11]


def test_the_names_come_from_the_comfyui_checkout():
    assert {"comfy", "comfy_execution", "comfy_api", "comfy_extras", "folder_paths", "nodes", "node_helpers",
            "execution", "server"} <= comfyui_names()
