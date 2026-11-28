# 부록 E 참고문헌 사실 검수 (자동 대조 + 수동 검토)

스크립트: scratchpad/refcheck/ (check.py, pass2.py~pass5.py, titles.tsv), 실행: /Volumes/BuildSpace/venvs/aibook/bin/python -I
대상: `- [키]` 항목 662개.

## 자동 대조 통계

| 단계 | 방법 | 대상 | 일치 | 불일치 | 미발견 |
|---|---|---|---|---|---|
| 1 | arXiv API id_list(40개 묶음), 제목 단어 겹침≥0.6 + 첫 저자 | arXiv 번호 있는 156 | 148 | 8 | 0 |
| 1 | Crossref query.bibliographic(줄 전체) | 번호 없는 506 | 180 | - | 326(429 오류 82 포함) |
| 2 | arXiv ti: 검색 → Crossref 제목 검색 | 326 | 178 | 36(연도 차이) | 112 |
| 3 | arXiv au:+ti: 검색 | 112 | 11 | - | 101 |
| 4~5 | 정식 전체 제목으로 arXiv/Crossref/OpenAlex 정확 일치, USENIX 페이지 | 52(논문) | 52 | 0 | 0 |
| 잔여 | API 색인 대상 아님(단행본·블로그·기업 문서·법령·표준) | 49 | 수동 확인 | | |

최종: API로 실재 확인 605 (148 + 180 + 178 + 36 + 11 + 52), arXiv 번호 오류 1건, API로 확인 불가인 비논문 문헌 49건(아래 목록. 모두 실재하는 단행본·공식 문서로 판단해 유지). 삭제 0.

## 불일치 처리 내역

| 장 | 위치 | 원래 서술 | 판정 | 수정 후 | 근거 |
|---|---|---|---|---|---|
| 부록E | E.12 | [Mitchell 2021] Why AI is Harder Than We Think. arXiv:2104.12803 | 수정 (번호 2104.12803은 물리 논문 "Double copy structure of parity-violating CFT correlators") | arXiv:2104.12871 | https://arxiv.org/abs/2104.12871 |
| 부록E | E.8 | [Kakao 2025] Kakao Corp. | 수정(저자 표기) | Kanana LLM Team (Kakao) | https://arxiv.org/abs/2502.18934 |
| 부록E | E.4/E.5/E.7/E.8/E.10 | Howard 2017, Wu 2016, Beltagy 2020, Sanh 2019, Abdin 2024, Burns 2023, Ganguli 2022 (arXiv 불일치 판정) | 정확 | 본문이 부제를 줄여 적어 단어 겹침 점수가 낮았을 뿐. 번호·첫 저자·연도는 일치 | arXiv API |
| 부록E | 여러 절 | 연도 차이 36건 | 정확(유지) | ① 실제로는 같은 논문 15건: 키는 학회 연도, arXiv 공개는 그 전해(Baydin, Li 2018, Zhang 2017, Prokhorenkova, Pascanu, Rajbhandari, Huang 2019, Jacob, Lam, Langosco, Carlini 2019/2021, McMahan, Koh, Rolnick). ② Romera-Paredes 2024는 Nature 온라인 공개가 2023.12. ③ 나머지 20건은 검색이 엉뚱한 논문에 걸린 것(Koller, Turing, Widrow, Blei 2003, Hoffman, Haarnoja, Ng 2000, Cybenko, Goodfellow 2014, Radford 2019, Broder, Gage, Templeton 등). 원 항목의 서지 정보는 정확 | arXiv/Crossref |
| 부록E | 일러두기 | "연도는 원칙적으로 최초 공개(arXiv) 연도" | 보고만 | ①의 15건은 키 연도가 학회 연도라 이 원칙과 어긋남. 키를 바꾸면 본문 인용도 바뀌어야 하므로 담당 범위 밖이라 그대로 둠. 편집자가 판단 필요 | - |

## API로 확인하지 못한 비논문 문헌 49건 (단행본·블로그·공식 문서, 유지)
Bishop 2006/2023, Cover 2006, Goodfellow 2016, Hastie 2009, MacKay 2003, Minsky 1969, Pearl 1988, Prince 2023, Russell 2020/2019, Strang 2019, Zhang 2023, Rasmussen 2006, Bellman 1957, Hebb 1949, Bostrom 2014, Shostack 2014, Nesterov 1983, Linnainmaa 1970, Werbos 1974, Krizhevsky 2009, Tieleman 2012, Jordan 2024, Karpathy 2015/2022, Elhage 2021/2022, Lindsey 2025, nostalgebraist 2020, Radford 2018, Gao 2021, Kamradt 2023, Taori 2023, Krakovna 2020, Willison 2023, OpenAI 2024c/2023b, Anthropic 2023/2024/2024b/2024c/2025, GoogleDeepMind 2024, Shavit 2023, OWASP 2024, MITRE 2023, NIST 2024, ISO 2023, 대한민국 2025
