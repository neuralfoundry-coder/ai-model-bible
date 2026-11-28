"""부록 C 용어집 표에서 색인 표제어 목록(terms.tsv: 순번 묶음 표제어 영어)을 만든다."""
import re, sys
src = open(sys.argv[1], encoding="utf-8").read().splitlines()
group, out, n = None, [], 0
for line in src:
    m = re.match(r"^## (.+)$", line)
    if m:
        g = m.group(1).strip()
        group = g if (len(g) == 1 or g == "A–Z") else None
        continue
    if group and line.startswith("| ") and not line.startswith("| 한국어") and not line.startswith("|---"):
        cells = [c.strip() for c in line.strip().strip("|").split("|")]
        if len(cells) >= 2 and cells[0]:
            n += 1
            en = cells[1] if cells[1] != cells[0] else ""
            out.append(f"{n}\t{group}\t{cells[0]}\t{en}")
open(sys.argv[2], "w", encoding="utf-8").write("\n".join(out) + "\n")
print(len(out), "terms")
