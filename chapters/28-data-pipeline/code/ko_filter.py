"""28장 변형 실험: 한국어 휴리스틱 품질 지표와 개인정보(PII) 마스킹 (순수 파이썬, 즉시).

합성 문서 5개(직접 지어낸 예시, 실제 인물·연락처 아님)에 지표를 계산하고 규칙으로 통과/탈락을 정한다.
지표: 한글 음절 비율, 자모 단독 문자 비율, 중복 줄 비율, 구두점으로 끝나는 줄 비율, 어절 수
PII: 휴대전화·이메일·주민등록번호 '형식'을 정규식으로 찾아 자리표시자로 바꾼다(방어용 예시).
"""
import re

DOCS = {
 "설명문": "데이터 정제는 언어 모델 학습의 첫 단계다.\n웹 문서에서 본문만 남기고 광고와 메뉴를 걷어 낸다.\n"
          "그다음 중복 문서를 지우고 품질 점수가 낮은 문서를 거른다.\n이 과정을 거치면 양은 줄지만 모델은 더 잘 배운다.",
 "메뉴": "홈\n로그인\n회원가입\n고객센터\n이용약관\n개인정보처리방침\n사이트맵",
 "댓글": "ㅋㅋㅋㅋㅋㅋ 진짜 웃기네\nㅠㅠㅠ 나만 그런가\nㅋㅋㅋ 인정\nㅎㅎ",
 "스팸": "무료 쿠폰 받기 클릭!\n무료 쿠폰 받기 클릭!\n무료 쿠폰 받기 클릭!\n지금 바로 가입하세요!\n무료 쿠폰 받기 클릭!",
 "연락처": "행사 문의는 담당자에게 연락 바랍니다.\n전화 010-1234-5678, 메일 sample.user@example.com 으로 보내 주세요.\n"
          "신청서에는 주민등록번호 900101-1234567 같은 정보를 쓰지 마세요.\n자세한 내용은 공지사항을 참고하세요.",
}

def metrics(t):
    chars = [c for c in t if not c.isspace()]
    lines = [l.strip() for l in t.split("\n") if l.strip()]
    hangul = sum(0xAC00 <= ord(c) <= 0xD7A3 for c in chars) / len(chars)
    jamo = sum(0x3131 <= ord(c) <= 0x318E for c in chars) / len(chars)
    dup = 1 - len(set(lines)) / len(lines)
    punct = sum(l[-1] in ".!?。" for l in lines) / len(lines)
    return dict(어절=len(t.split()), 한글=hangul, 자모=jamo, 중복줄=dup, 구두점줄=punct)

RULES = [("어절 < 15", lambda m: m["어절"] < 15), ("한글 < 0.5", lambda m: m["한글"] < 0.5),
         ("자모 > 0.1", lambda m: m["자모"] > 0.1), ("중복줄 > 0.3", lambda m: m["중복줄"] > 0.3),
         ("구두점줄 < 0.5", lambda m: m["구두점줄"] < 0.5)]

print(f"{'문서':6s} {'어절':>4s} {'한글':>5s} {'자모':>5s} {'중복줄':>6s} {'구두점줄':>7s}  판정")
for name, t in DOCS.items():
    m = metrics(t); hit = [r for r, f in RULES if f(m)]
    print(f"{name:6s} {m['어절']:4d} {m['한글']:5.2f} {m['자모']:5.2f} {m['중복줄']:6.2f} {m['구두점줄']:7.2f}  "
          + ("통과" if not hit else "탈락: " + ", ".join(hit)))

PII = [("<PHONE>", re.compile(r"01[016789]-?\d{3,4}-?\d{4}")),
       ("<EMAIL>", re.compile(r"[\w.+-]+@[\w-]+\.[\w.]+")),
       ("<RRN>", re.compile(r"\d{6}-?[1-4]\d{6}"))]
t = DOCS["연락처"]
for tag, p in PII:
    t, n = p.subn(tag, t); print(f"{tag:8s} {n}건 치환")
print(t)
