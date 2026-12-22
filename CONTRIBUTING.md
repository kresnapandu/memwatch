# Contributing to memwatch

Thanks for your interest! Here's how to get set up and contribute.

## Setup

```bash
git clone https://github.com/kresnapandu/memwatch.git
cd memwatch
pip install -e ".[dev]"
```

## Running Tests

```bash
pytest tests/ -v
# With coverage
pytest tests/ -v --cov=memwatch --cov-report=term-missing
```

## Code Style

We use `ruff` for linting:

```bash
ruff check memwatch/
ruff format memwatch/
```

## Pull Request Guidelines

- Branch from `main`, name it `feat/your-feature` or `fix/your-fix`
- All tests must pass
- Add tests for new features
- Update README if you add a public API
- Keep dependencies at zero for the core — optional extras only

## Adding a New Memory Category

1. Add the enum value to `MemoryCategory` in `ttl_config.py`
2. Add a `CategoryTTL` entry to `DEFAULT_TTL_CONFIG` with realistic half-life
3. Add a test to `tests/test_ttl.py`
4. Update the TTL table in `README.md`

## Adding a New Integration

1. Create `memwatch/integrations/your_adapter.py`
2. Export from `memwatch/integrations/__init__.py`
3. Add tests to `tests/test_integrations.py`
4. Add a usage example to `examples/`
5. Document in `README.md`

## Reporting Issues

Use GitHub Issues. Include: Python version, memwatch version, minimal reproduction script.
