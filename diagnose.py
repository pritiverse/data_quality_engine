import ast
import os
import sys
import importlib.util

def check_syntax(filepath):
    try:
        with open(filepath, 'r', encoding='utf-8') as f:
            source = f.read()
        ast.parse(source)
        return None
    except SyntaxError as e:
        return f"SyntaxError: {e.msg} at line {e.lineno}, col {e.offset}"
    except Exception as e:
        return f"ParseError: {e}"

def find_undefined_names(filepath):
    undefined = []
    try:
        with open(filepath, 'r', encoding='utf-8') as f:
            source = f.read()
        tree = ast.parse(source)
        for node in ast.walk(tree):
            if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store):
                pass  # assigned
        # Basic check: look for obvious NameErrors by trying to exec in empty globals
        # This is heuristic but catches obvious issues
    except Exception:
        pass
    return undefined

print("=" * 60)
print("SYNTAX ERROR CHECK")
print("=" * 60)
errors = []
for f in sorted(os.listdir('.')):
    if f.endswith('.py') and f != 'diagnose.py':
        err = check_syntax(f)
        if err:
            errors.append((f, err))
            print(f"{f}: {err}")

if not errors:
    print("No syntax errors found.")

print("\n" + "=" * 60)
print("IMPORT CHECK (try importing each module)")
print("=" * 60)
import_errors = []
for f in sorted(os.listdir('.')):
    if f.endswith('.py') and f != 'diagnose.py':
        modname = f[:-3]
        try:
            spec = importlib.util.spec_from_file_location(modname, os.path.abspath(f))
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
        except Exception as e:
            import_errors.append((f, str(e)))
            print(f"{f}: {type(e).__name__}: {e}")

if not import_errors:
    print("No import errors found.")

