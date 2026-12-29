set -euo pipefail
cd "$(dirname "$0")"
app=$PWD
cd ..
if [ ! -d reference ]; then
    git clone https://github.com/Znbne/telco-retrieve.git reference
fi
git -C reference checkout --detach b1ff47a765018da2a70111c2dc134c9d40ec08db
if [ ! -d .venv ]; then uv venv --python 3.11 .venv; fi
source .venv/bin/activate
if [ "${1:-cuda}" = cuda ]; then
    uv pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cu126
    uv pip install -r "$app/accelerator.txt" --index-url https://download.pytorch.org/whl/cu126
else
    python -c 'import torch; assert torch.version.hip'
fi
uv pip install -r "$app/requirements.txt" -e 'reference[local-embed]'
uv pip check
python -c 'from open_telco_rag.challenge.tokens import count_tokens; assert count_tokens("3GPP") == 3'
mkdir -p data
if [ ! -e data/db ]; then
source .venv/bin/activate
export HF_HUB_DISABLE_XET=1 HF_HUB_DOWNLOAD_TIMEOUT=180 HF_HUB_DISABLE_PROGRESS_BARS=1
hf download farbodtavakkoli/OTel-Embedding-600M --revision f7755f8465599e0867a91a9c2d75a53d4f030ac8 --local-dir data/embed --include '*.json' '*.safetensors'
hf download farbodtavakkoli/OTel-Reranker-0.6B --revision df2d1fb24a29cc805d0c6eadaa8d2e075474be29 --local-dir data/rank --include '*.json' '*.safetensors' '*.jinja'
hf download GSMA/telco-retrieve-chunks --repo-type dataset --revision 2ec07608ee2a77a59a3f5995ca3c10e9cba4c976 --local-dir data --include 'telcoretrievechallenge/fixed-grid/text_baseline/otel-0.6b/db/*'
cd data
ln -sfn telcoretrievechallenge/fixed-grid/text_baseline/otel-0.6b/db db

cd ..
(cd data && sha256sum -c "$app/assets.sha256")
fi
source .venv/bin/activate
export HF_HUB_DISABLE_XET=1 HF_HUB_DOWNLOAD_TIMEOUT=180 HF_HUB_DISABLE_PROGRESS_BARS=1
hf download google/gemma-3n-E4B-it --revision c1221e9c62e34a43ab7ffacd1be0ea71f126ef10 --local-dir data/gemma --include '*.json' '*.safetensors' '*.model' '*.jinja'
cd data
sha256sum gemma/*.safetensors > ../gemma.sha256
