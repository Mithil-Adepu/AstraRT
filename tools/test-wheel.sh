set -eu
export PYTHONPATH=python:build/release
python bench/fixtures.py build/fixtures
python -c 'from astrart_export.model import GPT; from astrart_export.gpt import export_gpt; export_gpt(GPT().eval(),"build/fixtures/gpt.npz")'
unset PYTHONPATH
python -m venv build/wheel-test
build/wheel-test/bin/python -m pip install --disable-pip-version-check dist/*.whl
build/wheel-test/bin/python -I tests/wheel_smoke.py build/fixtures
build/wheel-test/bin/astrart-generate "Astra" --tokens 4 --checkpoint build/fixtures/gpt.npz
build/wheel-test/bin/astrart-eval build/fixtures/gpt.npz README.md >build/precision-smoke.json
