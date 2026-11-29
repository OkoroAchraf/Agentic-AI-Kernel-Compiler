#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
pip install -q pytest   # use Colab's preinstalled torch + triton
apt-get -qq update && apt-get -qq install -y libz3-dev libgmp-dev m4 >/dev/null
command -v cargo >/dev/null || [ -x "$HOME/.cargo/bin/cargo" ] || \
  curl -sSf https://sh.rustup.rs | sh -s -- -y --profile minimal
export PATH="$HOME/.cargo/bin:$PATH"
[ -d /content/volta ] || git clone https://github.com/willtunnels/volta /content/volta
cd /content/volta
# Pinned upstream commit + our Triton patch (patches/volta-triton.patch): float
# bit-pattern constants, exp(-inf)=0 for masked lanes, benign same-value stores.
git reset -q --hard c09155917ae45137c5535f4649982b8e51947e28
git apply "$ROOT/patches/volta-triton.patch"
cargo build --release -p volta_cli
