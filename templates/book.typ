#set document(title: "AI 모델 학습 바이블", author: "neuralfoundry-coder")
#set figure(placement: auto, numbering: none)
// pandoc --pdf-engine=typst 에 header-includes 로 주입되는 조판 규칙
#set page(width: 182mm, height: 257mm, margin: (inside: 22mm, outside: 18mm, top: 20mm, bottom: 22mm),
  numbering: "1", footer: context [#set text(8pt, fill: rgb("#64748B")); #h(1fr) #counter(page).display() #h(1fr)])
#set text(font: ("Pretendard", "Apple Color Emoji"), size: 10.5pt, lang: "ko", fill: rgb("#0F172A"))
#set par(leading: 0.95em, justify: true, spacing: 1.3em)
#show raw: set text(font: ("Menlo", "Pretendard"), size: 8.6pt)
#show raw.where(block: true): it => block(fill: rgb("#F1F5F9"), inset: 10pt, radius: 6pt, width: 100%, it)
#show heading.where(level: 1): it => { pagebreak(weak: true); v(30mm); text(22pt, weight: 800, fill: rgb("#1E3A8A"), it.body); v(2mm); line(length: 30%, stroke: 3pt + rgb("#7C3AED")); v(10mm) }
#show heading.where(level: 2): it => { v(6mm); text(14pt, weight: 700, fill: rgb("#1D4ED8"), it.body); v(2mm) }
#show heading.where(level: 3): set text(11.5pt, weight: 700)
#show quote: it => block(fill: rgb("#EEF2FF"), inset: 10pt, radius: 6pt, stroke: (left: 3pt + rgb("#6366F1")), width: 100%, it.body)
#show figure.caption: set text(8.8pt, fill: rgb("#475569"))
#show link: set text(fill: rgb("#2563EB"))
#set table(stroke: 0.5pt + rgb("#CBD5E1"), inset: 6pt)
#show table: set text(9pt)
