#!/usr/bin/env bash
set -euo pipefail
target="$HOME/.local/share/mmd-q-ssd-20261221/omdet-native-20261222a/official-hf"
mkdir -p "$target"
cd "$target"
rev=0baefcd002897ce30b1f5e840591fe0e7b99d3fb
base="https://huggingface.co/omlab/omdet-turbo-swin-tiny-hf/resolve/$rev"
for f in config.json merges.txt preprocessor_config.json special_tokens_map.json tokenizer_config.json vocab.json; do
    [[ -s "$f" ]] || { curl -fsSL --max-time 90 --retry 1 "$base/$f" -o "$f.part"; mv -n "$f.part" "$f"; }
done
f=model.safetensors
if [[ ! -f "$f" ]]; then
    [[ ! -f "$f.part" || $(stat -c%s "$f.part") -ne 461822656 ]] && curl -fsSL --retry 2 --max-time 1800 -C - "$base/$f" -o "$f.part"
    echo '439d1575d7e237ad565ed6969ea2a2dfcedf2086155e9ca3ac96cd6180a48cfd  model.safetensors.part' | sha256sum -c -
    mv -n "$f.part" "$f"
fi
echo '439d1575d7e237ad565ed6969ea2a2dfcedf2086155e9ca3ac96cd6180a48cfd  model.safetensors' | sha256sum -c -
