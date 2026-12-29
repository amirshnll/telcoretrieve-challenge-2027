set -euo pipefail
umask 077
cd "$(dirname "$0")"
source ../.venv/bin/activate
export HF_HUB_OFFLINE=1 ANONYMIZED_TELEMETRY=False TOKENIZERS_PARALLELISM=false
export MPLBACKEND=Agg TRANSFORMERS_VERBOSITY=error PYTHONHASHSEED=1234
python -m flake8 tests telco
ruff check tests telco
mypy tests telco
python -m pytest -q
python -u -m telco.runner "$@"
