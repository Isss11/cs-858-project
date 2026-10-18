"""
Import all the defined objective functions dynamically
"""

import importlib
import importlib.util
import os
import sys
from pathlib import Path


def init_registers():
    directory = Path(__file__).parent.parent
    for entry in Path(directory).rglob("*.py"):
        if entry.name != "__init__.py":
            relative_path = entry.relative_to(directory).with_suffix("")
            name = ".".join(relative_path.parts)
            if name not in sys.modules:
                spec = importlib.util.spec_from_file_location(name, entry.resolve())
                module = importlib.util.module_from_spec(spec)
                spec.loader.exec_module(module)


if os.environ.get("BREAK_NATIVE_SKIP_AUTOLOAD") != "1":
    init_registers()
