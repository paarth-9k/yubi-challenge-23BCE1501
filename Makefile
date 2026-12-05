.PHONY: run run-local test test-local bench verify serve lock check-pins check-layout check-words clean-room

run:
	docker build -t yubi-bonds .
	docker run --rm -v $$(pwd)/out:/out yubi-bonds

run-local:
	.venv/bin/yubi-bonds demo --out out

test:
	docker build --target test -t yubi-bonds-test .
	docker run --rm yubi-bonds-test

test-local:
	.venv/bin/pytest -q

bench:
	.venv/bin/yubi-bonds bench --profile full

verify:
	.venv/bin/yubi-bonds verify --n 2000 --seed 7

serve:
	.venv/bin/yubi-bonds serve --port 8000

lock:
	uv pip compile pyproject.toml --python-version 3.12 --universal --generate-hashes -o requirements.lock
	uv pip compile pyproject.toml --extra dev --python-version 3.12 --universal --generate-hashes -o requirements-dev.lock

check-pins:
	python -c "import re, sys; \
	df = open('Dockerfile').read(); \
	assert ('@sha256:' in df or re.search(r'python:3\.12\.\d+-slim-bookworm', df)), 'Dockerfile base not pinned'; \
	[sys.exit(f'Unpinned line in {f}: {l}') for f in ('requirements.lock','requirements-dev.lock') for l in open(f) if l.strip() and not l.startswith(('#',' ','\t','-')) and '==' not in l]; \
	print('check-pins OK')"

check-layout:
	python -c "import os, sys; req = ['README.md','SUBMISSION.md','Dockerfile','src','tests']; missing = [r for r in req if not os.path.exists(r)]; sys.exit(f'Missing: {missing}') if missing else print('check-layout OK')"

check-words:
	python -c "import sys; w = len(open('SUBMISSION.md', encoding='utf-8').read().split()); print(f'SUBMISSION.md word count: {w}'); sys.exit(f'Too many words: {w} > 780') if w > 780 else print('check-words OK')"

clean-room:
	@set -e; \
	TMP=$$(mktemp -d); \
	git clone --depth 1 . "$$TMP/repo"; \
	cd "$$TMP/repo" && time make run; \
	rm -rf "$$TMP"
