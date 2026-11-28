// AI 모델 학습 바이블 — Typst 조판 템플릿 (pandoc -V template=... 로 import)
// 판형 182×257mm(B5 변형), 본문 Pretendard 10.5pt / 행간 170%

#let ink = rgb("#1E293B")      // 본문
#let navy = rgb("#1E3A8A")     // 제목
#let blue = rgb("#2563EB")     // 강조·링크
#let violet = rgb("#7C3AED")   // 포인트
#let muted = rgb("#64748B")    // 보조 텍스트
#let line-c = rgb("#E2E8F0")   // 선
#let paper-tint = rgb("#F8FAFC")

#let to-str(c) = {
  if type(c) == str { c }
  else if c.has("text") { c.text }
  else if c.has("children") { c.children.map(to-str).join("") }
  else if c.has("body") { to-str(c.body) }
  else if c == [ ] { " " } else { "" }
}

// "37장. 제목" / "부록 C. 제목" → (번호, 제목)
#let split-title(body) = {
  let s = to-str(body)
  let m = s.match(regex("^(\d+장|부록 [A-Z])\.\s*(.*)$"))
  if m != none { (m.captures.at(0), m.captures.at(1)) } else { (none, s) }
}

// ── 부 표제지 ───────────────────────────────────────
#let partpage(label, title) = {
  pagebreak(to: "odd", weak: true)
  page(header: none, footer: none, margin: 0pt, fill: navy)[
    #place(top + left, dx: 0pt, dy: 0pt, rect(width: 100%, height: 100%, fill: gradient.linear(navy, rgb("#312E81"), angle: 60deg)))
    #place(top + right, dx: -18mm, dy: 22mm, text(140pt, weight: 900, fill: white.transparentize(90%), if label.starts-with("제") { label.replace("제", "").replace("부", "") } else { "A–E" }))
    #place(left + horizon, dx: 22mm, block(width: 130mm)[
      #text(13pt, weight: 600, fill: rgb("#C4B5FD"), tracking: 0.2em, label)
      #v(4mm)
      #line(length: 24mm, stroke: 2.5pt + rgb("#A78BFA"))
      #v(6mm)
      #text(28pt, weight: 800, fill: white, hyphenate: false, title)
    ])
    #place(bottom + left, dx: 22mm, dy: -18mm, text(8.5pt, fill: white.transparentize(40%), tracking: 0.1em, "AI 모델 학습 바이블"))
  ]
  pagebreak(to: "odd", weak: true)
}

// ── 찾아보기 ─────────────────────────────────────────
#let book-index() = {
  pagebreak(to: "odd", weak: true)
  heading(level: 1, outlined: true, "찾아보기")
  text(9pt, fill: muted)[본문(1~76장)에서 부록 C 용어집의 표제어가 각 장에 처음 나오는 쪽을 모았습니다. 쪽 번호를 누르면 해당 위치로 이동합니다. 쪽이 많은 용어는 앞의 14곳만 실었습니다.]
  v(4mm)
  context {
    let marks = query(<idx>)
    let entries = (:)
    for m in marks {
      let v = m.value
      let key = str(v.n)
      let pg = counter(page).at(m.location()).first()
      if key in entries {
        let e = entries.at(key)
        if e.pages.last().at(0) != pg { e.pages.push((pg, m.location())) }
        entries.insert(key, e)
      } else {
        entries.insert(key, (n: v.n, g: v.g, k: v.k, e: v.e, pages: ((pg, m.location()),)))
      }
    }
    let list = entries.values().sorted(key: e => e.n)
    set par(justify: false, leading: 0.55em, spacing: 0.5em, hanging-indent: 1.2em)
    set text(8.6pt)
    columns(2, gutter: 7mm, {
      let cur = none
      for e in list {
        if e.g != cur {
          cur = e.g
          v(3mm, weak: true)
          block(above: 4mm, below: 2mm, sticky: true,
            box(fill: navy, inset: (x: 6pt, y: 3pt), radius: 3pt, text(9.5pt, weight: 800, fill: white, e.g)))
        }
        par[#text(weight: 600, fill: ink, e.k)#if e.e != "" [ #text(7.6pt, fill: muted, e.e)] #h(0.6em)#text(fill: blue, { let ps = e.pages.slice(0, calc.min(14, e.pages.len())).map(p => link(p.at(1), str(p.at(0)))).join(", "); if e.pages.len() > 14 [#ps 외] else [#ps] })]
      }
    })
  }
}

#let conf(title: none, subtitle: none, authors: (), keywords: (), date: none,
  abstract-title: none, abstract: none, thanks: none, cols: 1, margin: none, paper: none,
  lang: "ko", region: "KR", font: none, fontsize: none, mathfont: none, codefont: none,
  linestretch: 1, sectionnumbering: none, linkcolor: none, citecolor: none, filecolor: none,
  pagenumbering: "1", doc) = {

  set document(title: "AI 모델 학습 바이블", author: "neuralfoundry-coder")
  set page(width: 182mm, height: 257mm,
    margin: (inside: 23mm, outside: 19mm, top: 24mm, bottom: 22mm),
    header: context {
      let p = here().page()
      // 장이 시작되는 쪽에는 머리말을 넣지 않는다
      if query(heading.where(level: 1)).any(h => h.location().page() == p) { return }
      let prev = query(heading.where(level: 1).before(here()))
      if prev.len() == 0 { return }
      let (num, t) = split-title(prev.last().body)
      set text(7.8pt, fill: muted)
      if calc.even(p) {
        [#text(weight: 700, fill: navy, "AI 모델 학습 바이블") #h(1fr)]
      } else {
        [#h(1fr) #if num != none [#text(weight: 700, fill: violet, num) #h(0.4em)] #t]
      }
      v(-2.2mm); line(length: 100%, stroke: 0.4pt + line-c)
    },
    footer: context {
      let p = here().page()
      set text(8pt, weight: 600, fill: muted)
      if calc.even(p) [#counter(page).display() #h(1fr)] else [#h(1fr) #counter(page).display()]
    })

  set text(font: ("Pretendard", "Apple Color Emoji"), size: 10.3pt, lang: "ko", region: "KR",
    fill: ink, weight: 400, hyphenate: false)
  set par(leading: 1.05em, justify: true, spacing: 1.45em, linebreaks: "optimized")
  show strong: set text(weight: 700, fill: rgb("#0F172A"))
  show link: set text(fill: blue)
  show math.equation: set text(font: ("New Computer Modern Math",))

  // 코드
  show raw: set text(font: ("Menlo", "Pretendard"), size: 8.4pt)
  show raw.where(block: false): it => box(fill: rgb("#F1F5F9"), inset: (x: 2.5pt, y: 0pt), outset: (y: 2.5pt), radius: 2pt, text(fill: rgb("#BE185D"), it))
  show raw.where(block: true): it => block(fill: rgb("#F8FAFC"), stroke: (left: 2.5pt + blue, rest: 0.5pt + line-c),
    inset: (x: 11pt, y: 9pt), radius: 4pt, width: 100%, breakable: true, {
      set par(leading: 0.62em, justify: false)
      it
    })

  // 제목
  show heading: set text(hyphenate: false)
  show heading.where(level: 1): it => {
    pagebreak(to: "odd", weak: true)
    let (num, t) = split-title(it.body)
    v(18mm)
    if num != none {
      block(below: 5mm, {
        box(fill: violet, inset: (x: 7pt, y: 4pt), radius: 3pt, text(10pt, weight: 800, fill: white, tracking: 0.08em, num))
      })
    }
    block(below: 4mm, text(24pt, weight: 800, fill: navy, t))
    line(length: 100%, stroke: 0.6pt + line-c)
    place(dy: -0.9pt, line(length: 28mm, stroke: 2.4pt + violet))
    v(10mm)
  }
  show heading.where(level: 2): it => block(above: 9mm, below: 4.5mm, sticky: true, {
    grid(columns: (3.2pt, 1fr), column-gutter: 7pt,
      rect(width: 3.2pt, height: 1.15em, fill: blue, radius: 1pt),
      text(14pt, weight: 800, fill: navy, it.body))
  })
  show heading.where(level: 3): it => block(above: 6.5mm, below: 3mm, sticky: true,
    text(11.5pt, weight: 700, fill: rgb("#1D4ED8"), it.body))
  show heading.where(level: 4): it => block(above: 5mm, below: 2.5mm, sticky: true,
    text(10.5pt, weight: 700, fill: ink, it.body))

  // 인용 상자 (한 줄 요약·비유·안전 박스)
  show quote: it => block(fill: rgb("#F5F3FF"), inset: (x: 13pt, y: 11pt), radius: 5pt,
    stroke: (left: 3pt + violet), width: 100%, breakable: true, {
      set par(spacing: 0.9em)
      it.body
    })

  // 그림
  set figure(placement: auto, numbering: none, gap: 3mm)
  show figure: it => block(above: 6mm, below: 6mm, breakable: false, width: 100%, align(center, it))
  show figure.caption: it => block(width: 92%, {
    set text(8.6pt, fill: rgb("#475569"))
    set par(justify: false, leading: 0.7em)
    it.body
  })

  // 표
  set table(stroke: (x, y) => (bottom: 0.5pt + line-c, top: if y == 0 { 1.2pt + navy } else { none }),
    inset: (x: 6pt, y: 5pt),
    fill: (x, y) => if y == 0 { rgb("#EEF2FF") } else if calc.even(y) { paper-tint } else { none })
  show table: set text(8.8pt)
  show table: set par(justify: false, leading: 0.65em)
  show table.cell.where(y: 0): set text(weight: 700, fill: navy)

  // 목록·각주
  set list(indent: 0.6em, body-indent: 0.6em, spacing: 0.9em, marker: (text(fill: blue, "●", size: 0.55em, baseline: -0.25em), text(fill: muted, "–")))
  set enum(indent: 0.4em, body-indent: 0.6em, spacing: 0.9em)
  set footnote.entry(separator: line(length: 25%, stroke: 0.5pt + line-c))
  show footnote.entry: set text(8pt)

  // 차례
  set outline(title: "차례", indent: auto, depth: 1)
  show outline.entry.where(level: 1): it => {
    let (num, t) = split-title(it.element.body)
    set text(9.6pt)
    block(above: 0.9em, link(it.element.location(), grid(columns: (13mm, 1fr, auto), column-gutter: 2mm,
      text(weight: 700, fill: violet, if num != none { num } else { "" }),
      [#text(fill: ink, t) #box(width: 1fr, repeat(text(fill: line-c, " · ")))],
      text(weight: 600, fill: muted, it.page()))))
  }

  doc
}
