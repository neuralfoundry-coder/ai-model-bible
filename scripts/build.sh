#!/usr/bin/env bash
# 사용: scripts/build.sh   →  build/ai-model-bible.pdf, .epub  (build/ 는 BuildSpace symlink)
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"; cd "$ROOT"
[ -d /Volumes/BuildSpace ] || { echo "BuildSpace 미마운트 — 빌드 중단"; exit 1; }
[ -L build ] || buildspace link --scan "$ROOT" >/dev/null 2>&1 || true
[ -L build ] || ln -s "${BUILDSPACE:-/Volumes/BuildSpace}/out${ROOT}/build" build
mkdir -p "$(readlink build)"
TMP=build/src.md; : > "$TMP"
for ch in $(python3 -c "import re;print(' '.join(re.findall(r'^\s*-\s*(chapters/\S+)', open('book.yml').read(), re.M)))"); do
  # 이미지 경로를 절대 경로로
  sed -E "s#\]\((figures/[^)]+)\)#](${ROOT}/${ch}/\1)#g" "$ch/index.md" >> "$TMP"; printf '\n\n' >> "$TMP"
done
COVER_TYP=$(printf '#page(margin: 0pt, numbering: none, footer: none)[#image("%s/cover/cover.svg", width: 100%%, height: 100%%)]' "$ROOT")
pandoc "$TMP" -f markdown -o build/ai-model-bible.pdf --pdf-engine=typst --pdf-engine-opt=--root=/ \
  -V toc-title="차례" --toc --toc-depth=1 \
  -H templates/book.typ -B <(echo "$COVER_TYP")
rsvg-convert -w 1600 cover/cover.svg > build/cover.png
pandoc "$TMP" -o build/ai-model-bible.epub --toc --toc-depth=2 --epub-cover-image=build/cover.png \
  -M title="AI 모델 학습 바이블" -M author="neuralfoundry-coder" -M lang=ko-KR --resource-path="$ROOT"
echo "완료: $(readlink build)/ai-model-bible.{pdf,epub}"
