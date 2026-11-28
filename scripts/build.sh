#!/usr/bin/env bash
# 사용: scripts/build.sh   →  build/ai-model-bible.pdf, .epub  (build/ 는 BuildSpace symlink)
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"; cd "$ROOT"
[ -d /Volumes/BuildSpace ] || { echo "BuildSpace 미마운트 — 빌드 중단"; exit 1; }
[ -L build ] || buildspace link --scan "$ROOT" >/dev/null 2>&1 || true
[ -L build ] || ln -s "${BUILDSPACE:-/Volumes/BuildSpace}/out${ROOT}/build" build
mkdir -p "$(readlink build)"
TMP=build/src.md; : > "$TMP"
PARTS="$ROOT/parts.tsv"
for ch in chapters/00-front $(ls -d chapters/[0-9][0-9]-* | grep -v '^chapters/00-' | sort); do
  [ -f "$ch/index.md" ] || continue
  num=$(basename "$ch" | cut -c1-2)
  part=$(awk -F'\t' -v n="$num" '$1==n{print $2" "$3}' "$PARTS")
  if [ -n "$part" ]; then
    printf '\n```{=typst}\n#pagebreak(to: "odd")\n#align(center + horizon)[#text(30pt, weight: 800, fill: rgb("#1E3A8A"))[%s]]\n#pagebreak()\n```\n\n' "$part" >> "$TMP"
  fi
  # 이미지 경로를 절대 경로로
  sed -E "s#\]\((figures/[^)]+)\)#](${ROOT}/${ch}/\1)#g" "$ch/index.md" >> "$TMP"; printf '\n\n' >> "$TMP"
done
COVER_TYP=$(printf '#page(margin: 0pt, numbering: none, footer: none)[#image("%s/cover/cover.svg", width: 100%%, height: 100%%)]' "$ROOT")
pandoc "$TMP" -f markdown -o build/ai-model-bible.pdf --pdf-engine=typst --pdf-engine-opt=--root=/ \
  -V toc-title="차례" --toc --toc-depth=1 \
  -H templates/book.typ -B <(echo "$COVER_TYP")
rsvg-convert -w 1600 cover/cover.svg > build/cover.png
pandoc "$TMP" -o build/ai-model-bible.epub --toc --toc-depth=2 --epub-cover-image=build/cover.png \
  -M title="AI 모델 학습 바이블" -M author="neuralfoundry-coder" -M lang=ko-KR --resource-path="$ROOT" -f markdown-raw_attribute 2>/dev/null || pandoc "$TMP" -o build/ai-model-bible.epub --toc --toc-depth=2 --epub-cover-image=build/cover.png -M title="AI 모델 학습 바이블" -M lang=ko-KR
echo "완료: $(readlink build)/ai-model-bible.{pdf,epub}"
