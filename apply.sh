#!/bin/bash
# 给引擎包的隔离副本打补丁 / 恢复。补丁按内容匹配，对不上就整体恢复原样并以非零退出。
# 用法: apply.sh <site-packages目录> <补丁编号...> | all | none
#   编号可写 01 或完整文件名；none 恢复原样。每次调用都先恢复再按给定顺序重打，所以是幂等的。
# 目录约定: <site-packages>/vllm 是工作副本，与它同级的 orig/vllm 是原件，patches/ 与本脚本同目录。
SP=$1; shift
HERE=$(cd "$(dirname "$0")" && pwd); P=$HERE/patches
LAB=$(dirname "$SP"); ORIG=$LAB/orig; STATE=$LAB/.applied
[ -d "$SP/vllm" ] && [ -d "$ORIG/vllm" ] || { echo "找不到 $SP/vllm 或 $ORIG/vllm"; exit 1; }
ALL=$(cd "$P" && ls *.patch | sed 's/\.patch$//')

restore() {
  for f in $(grep -h '^+++ b/' "$P"/*.patch | cut -c7- | sort -u); do
    cp "$ORIG/$f" "$SP/$f" || return 1
    rm -f "$SP/$f.orig" "$SP/$f.rej"
  done
  rm -f "$STATE"
}
restore || { echo "恢复原样失败"; exit 1; }
[ "${1:-}" = none ] && { echo "已恢复原样"; exit 0; }
IDS=$ALL; [ "${1:-all}" != all ] && IDS="$*"
for id in $IDS; do
  f=$P/$id.patch; [ -f "$f" ] || f=$(ls $P/$id-*.patch 2>/dev/null | head -1)
  [ -f "$f" ] || { echo "没有补丁 $id"; exit 1; }
  if ! patch -p1 -s -i "$f" -d "$SP"; then
    echo "补丁 $(basename "$f") 应用失败：内容与 v1.6.1 对不上，已恢复原样"; restore; exit 1
  fi
  echo "$(basename "$f" .patch)" >> "$STATE"
  # 自检规则写在补丁头部的「# CHECK: 文件::字面串」行里（固定字符串匹配）
  grep '^# CHECK: ' "$f" | cut -c10- | while IFS= read -r rule; do
    file=${rule%%::*}; pat=${rule#*::}
    grep -qF -- "$pat" "$SP/$file" || { echo "补丁 $id 自检失败：$file 里找不到字面串「$pat」"; exit 1; }
  done || { restore; exit 1; }
done
echo "已应用: $(tr '\n' ' ' < "$STATE")"
