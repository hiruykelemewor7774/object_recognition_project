# Development tools (optional)

These files make the project easier to run, test and maintain. They do not change how the project works.

| File | Purpose |
|---|---|
| `.vscode/launch.json` | In VS Code open **Run and Debug** (Ctrl+Shift+D), pick a configuration and press the green button: full run, fast run, self-test, validation, slides, dashboard |
| `.vscode/settings.json`, `.vscode/extensions.json` | Uses your `venv`, enables pytest in the Testing panel, recommends the Python, Jupyter and Ruff extensions |
| `tests/test_units.py` | 13 fast unit tests with synthetic images (no dataset, no TensorFlow): `pytest -q` |
| `pyproject.toml` | Project metadata, pytest and Ruff settings |
| `.github/workflows/ci.yml` | If you upload the project to GitHub, lint and unit tests run automatically |
| `.gitignore` | Keeps generated files (outputs, models, data copy) out of version control |

## Commands
```
pip install pytest ruff          # one time
pytest -q                        # unit tests (seconds)
ruff check .                     # style check
```