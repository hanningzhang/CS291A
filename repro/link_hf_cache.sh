#!/bin/bash
# Expose a local model copy as an HF cache snapshot (models--<org>--<name>/snapshots/<rev>/), so offline
# from_pretrained(repo, revision=rev) finds it without a second download.
# usage: link_hf_cache.sh <repo id> <revision> <local dir>
set -e
W=/lustre/fsw/portfolios/nvr/projects/nvr_elm_llm/users/hcai/workspace/hanning/cs291a_work
repo=$1; rev=$2; src=$3
d=$W/cache/hf/hub/models--${repo//\//--}
mkdir -p $d/snapshots/$rev $d/refs
echo -n $rev > $d/refs/main
for f in $(cd $src && find . -type f -not -path './.cache/*' | sed 's|^\./||'); do
  mkdir -p "$d/snapshots/$rev/$(dirname $f)"
  ln -sfn "$src/$f" "$d/snapshots/$rev/$f"
done
echo "linked $repo@$rev -> $src ($(ls $d/snapshots/$rev | wc -l) entries)"
