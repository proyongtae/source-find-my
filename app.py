# app.py
import io
import re
import math
import tldextract
import numpy as np
import pandas as pd
import streamlit as st

from urllib.parse import urlparse
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# ---------------------------
# 기본 UI 설정
# ---------------------------
st.set_page_config(page_title="자료 소스 탐색기", page_icon="🔎", layout="wide")
st.title("🔎 자료 소스 탐색기 (SourceFinder)")
st.caption("업로드한 데이터(CSV/XLSX)만을 1차 근거로, 연관성 점수(0~1) 기반 상위 소스를 정렬합니다.")

# ---------------------------
# 유틸: URL 컬럼 자동 감지 + 정규화
# ---------------------------
URL_CANDIDATE_PATTERNS = [
    r"^url$", r"^url주소$", r"^주소$", r"^link$", r"^링크$", r"^홈페이지$",
    r"^website$", r"^site$", r"^web ?url$", r"^페이지$"
]

NOTE_CANDIDATE_PATTERNS = [
    r"^메모$", r"^간략메모$", r"^notes?$", r"^설명$", r"^비고$", r"^tags?$", r"^키워드$"
]

CATEGORY_CANDIDATE_PATTERNS = [
    r"^카테고리$", r"^분류$", r"^category$"
]

SITENAME_CANDIDATE_PATTERNS = [
    r"^사이트명$", r"^site ?name$", r"^이름$", r"^name$"
]

def find_first_col(df: pd.DataFrame, patterns):
    cols = list(df.columns)
    for p in patterns:
        rcp = re.compile(p, re.IGNORECASE)
        for c in cols:
            if rcp.match(str(c).strip()):
                return c
    return None

def extract_domain(url: str) -> str:
    if not isinstance(url, str) or not url.strip():
        return ""
    url = url.strip()
    if not re.match(r"^https?://", url):
        url = "http://" + url
    try:
        ext = tldextract.extract(url)
        domain = ".".join(part for part in [ext.domain, ext.suffix] if part)
        return domain.lower()
    except Exception:
        try:
            parsed = urlparse(url)
            return (parsed.netloc or "").lower()
        except Exception:
            return ""

# ---------------------------
# 텍스트 전처리 & 질의 정규화
# ---------------------------
def normalize_text(s: str) -> str:
    if not isinstance(s, str):
        return ""
    s = s.strip()
    s = re.sub(r"\s+", " ", s)
    return s

# 직매칭 가중치용 키워드 사전(필요시 추가)
KEYWORD_BOOSTERS = {
    "dart": {"aliases": ["dart", "전자공시", "공시"], "boost": 0.15},
    "kosis": {"aliases": ["kosis", "국가통계포털", "통계청", "통계"], "boost": 0.15},
    "data.go.kr": {"aliases": ["data.go.kr", "공공데이터포털", "공공데이터"], "boost": 0.12},
    "ecos": {"aliases": ["ecos", "한국은행", "한은", "경제통계"], "boost": 0.10},
    "consumption": {"aliases": ["소비", "가계", "지출", "카드", "신용카드", "온라인쇼핑", "소매"], "boost": 0.06}
}

CATEGORY_BOOST = {
    "데이터포털": 0.05,
    "금융/공시": 0.05,
    "정부/공공": 0.04
}

def compute_boosts(query_norm: str, row, url_col, sitename_col, category_col, memo_col):
    q = query_norm
    text_for_match = " ".join([
        str(row.get(sitename_col, "")),
        str(row.get(url_col, "")),
        str(row.get(category_col, "")),
        str(row.get(memo_col, ""))
    ]).lower()

    # 키워드/도메인 직매칭 부스트
    boost = 0.0
    for key, cfg in KEYWORD_BOOSTERS.items():
        if any(alias.lower() in q for alias in cfg["aliases"]) and \
           any(alias.lower() in text_for_match for alias in cfg["aliases"]):
            boost += cfg["boost"]

    # 카테고리 부스트
    cat_val = str(row.get(category_col, "")).strip()
    for k, b in CATEGORY_BOOST.items():
        if k in cat_val:
            boost += b
            break

    # 국내 도메인 부스트
    url_val = str(row.get(url_col, "")).strip()
    domain = extract_domain(url_val)
    if domain.endswith(".kr") or domain.endswith(".go.kr"):
        boost += 0.03

    # 소폭 캡핑
    return min(boost, 0.35)

# ---------------------------
# TF-IDF 기반 기본 점수
# ---------------------------
def tfidf_scores(query: str, docs: list[str]) -> np.ndarray:
    # char_wb 3~5gram은 한국어/영문 혼합 데이터에서 안정적
    vect = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5))
    X = vect.fit_transform(docs + [query])
    sims = cosine_similarity(X[-1], X[:-1]).flatten()
    # NaN/inf 방지
    sims = np.nan_to_num(sims, nan=0.0, posinf=1.0, neginf=0.0)
    return sims

# ---------------------------
# 데이터 적재 및 표준화
# ---------------------------
def load_dataframe(uploaded_files) -> pd.DataFrame:
    frames = []
    for uf in uploaded_files:
        if uf.name.lower().endswith(".csv"):
            frames.append(pd.read_csv(uf))
        elif uf.name.lower().endswith((".xls", ".xlsx")):
            frames.append(pd.read_excel(uf))
        else:
            st.warning(f"지원하지 않는 형식: {uf.name}")
    if not frames:
        return pd.DataFrame()
    df = pd.concat(frames, ignore_index=True)
    return df

def standardize_df(df: pd.DataFrame) -> pd.DataFrame:
    # 필수 후보 컬럼 탐지
    url_col = find_first_col(df, URL_CANDIDATE_PATTERNS)
    note_col = find_first_col(df, NOTE_CANDIDATE_PATTERNS) or "메모"
    cat_col  = find_first_col(df, CATEGORY_CANDIDATE_PATTERNS) or "카테고리"
    name_col = find_first_col(df, SITENAME_CANDIDATE_PATTERNS) or "사이트명"

    # 없으면 생성
    if url_col is None:
        url_col = "URL"
        df[url_col] = ""

    if note_col not in df.columns:
        df[note_col] = ""

    if cat_col not in df.columns:
        df[cat_col] = ""

    if name_col not in df.columns:
        df[name_col] = ""

    # 정규화
    for c in [url_col, note_col, cat_col, name_col]:
        df[c] = df[c].map(normalize_text)

    # 도메인 컬럼 생성
    df["_domain"] = df[url_col].map(extract_domain)

    # 텍스트 코퍼스 생성(검색용)
    df["_corpus"] = (
        df[name_col].fillna("") + " "
        + df[cat_col].fillna("") + " "
        + df[note_col].fillna("") + " "
        + df[url_col].fillna("")
    ).map(normalize_text)

    return df, url_col, name_col, cat_col, note_col

# ---------------------------
# 순위화 로직
# ---------------------------
def rank_sources(df: pd.DataFrame, query: str, top_n: int,
                 dedup_domain: bool, boost_domestic: bool) -> pd.DataFrame:
    if df.empty or not query.strip():
        return pd.DataFrame()

    df, url_col, name_col, cat_col, note_col = standardize_df(df)

    # 기본 유사도
    docs = df["_corpus"].tolist()
    base = tfidf_scores(query, docs)  # 0~1 범위 아님 -> 정규화
    # 0~1 스케일로 간단 정규화
    if base.max() > 0:
        base_norm = (base - base.min()) / (base.max() - base.min())
    else:
        base_norm = base

    # 부스트 계산
    q_norm = normalize_text(query).lower()
    boosts = []
    for _, row in df.iterrows():
        b = compute_boosts(q_norm, row, url_col, name_col, cat_col, note_col)
        if boost_domestic:
            url_val = str(row[url_col]).strip()
            domain = extract_domain(url_val)
            if domain.endswith(".kr") or domain.endswith(".go.kr"):
                b += 0.02
        boosts.append(b)
    boosts = np.array(boosts)

    final = np.clip(0.80 * base_norm + boosts, 0.0, 1.0)

    out = df.copy()
    out["연관성"] = np.round(final, 2)

    # 도메인 중복 제거(최고 점수만 유지)
    if dedup_domain:
        out = out.sort_values("연관성", ascending=False)
        out = out.groupby("_domain", dropna=False, as_index=False).head(1)

    # 최종 정렬 및 컬럼 구성
    out = out.sort_values("연관성", ascending=False)

    # URL 미확인 처리(단, URL 후보 컬럼을 철저히 탐지했으므로 마지막 보루로만 사용)
    show_url = out[url_col].replace("", "URL 미확인")

    # 사이트명 클릭 가능한 마크다운 생성
    def linkify(name, url):
        if isinstance(url, str) and url and url != "URL 미확인":
            return f"[{name}]({url})"
        return f"{name} (URL 미확인)"

    out_display = pd.DataFrame({
        "순위": range(1, len(out) + 1),
        "카테고리": out[cat_col],
        "사이트명": [linkify(n, u) for n, u in zip(out[name_col], out[url_col])],
        "URL": show_url,
        "연관성": out["연관성"],
        "한줄 근거": out[note_col].replace("", "-")
    })

    return out_display.head(top_n)

# ---------------------------
# 사이드바 & 입력
# ---------------------------
with st.sidebar:
    st.subheader("설정")
    uploaded = st.file_uploader(
        "데이터 파일 업로드(CSV/XLSX, 복수 선택 가능)", accept_multiple_files=True,
        type=["csv", "xls", "xlsx"]
    )
    top_n = st.slider("표시 개수 (Top N)", 5, 30, 10, 1)
    dedup = st.checkbox("도메인 중복 1회만 노출", value=True)
    boost_kr = st.checkbox("국내(.kr/.go.kr) 가중치 부여", value=True)

    st.markdown("---")
    st.caption("💡 URL/주소/link/링크/홈페이지 등 열 이름은 자동 인식합니다.")
    st.caption("💡 결과 표의 **사이트명**은 클릭 가능한 링크입니다.")

# (옵션) 샘플 데이터 안내
if not uploaded:
    st.info("좌측에서 CSV/XLSX를 업로드하세요. (없으면 아래 샘플 데이터를 사용해 체험할 수 있어요)")
    sample = pd.DataFrame({
        "카테고리": ["데이터포털","데이터포털","금융/공시","데이터포털","데이터포털","뉴스레터"],
        "사이트명": ["KOSIS 국가통계포털","공공데이터포털","DART 전자공시","한국은행 ECOS","e-나라지표","어피티"],
        "URL주소": ["https://kosis.kr","https://www.data.go.kr","https://dart.fss.or.kr","https://ecos.bok.or.kr","https://www.index.go.kr","https://uppity.co.kr"],
        "간략메모": [
            "국내 공공 통계 종합(소비/산업/경제 지표)",
            "정부/지자체 개방 데이터(카드소비, 유통/산업 등)",
            "기업 공시자료 분석으로 산업/소비 흐름 파악",
            "소비자물가/지출 등 경제통계",
            "가계지출/소비지표 등",
            "경제 뉴스 기반 소비 맥락 해석"
        ]
    })
    working_df = sample
else:
    working_df = load_dataframe(uploaded)

# 메인 검색 UI
query = st.text_input("검색 키워드(예: 국내 공공 데이터로 소비 트렌드):", value="")
run = st.button("검색 실행", type="primary")

if run:
    results = rank_sources(working_df, query, top_n, dedup, boost_kr)
    if results.empty:
        st.warning("결과가 없습니다. 데이터/키워드를 확인하세요.")
    else:
        # 마크다운 표로 렌더(링크 클릭 가능)
        def df_to_markdown(df: pd.DataFrame) -> str:
            # 머리글
            headers = df.columns.tolist()
            md = "| " + " | ".join(headers) + " |\n"
            md += "|" + "|".join(["---:" if h=="순위" or h=="연관성" else "---" for h in headers]) + "|\n"
            for _, r in df.iterrows():
                row = [str(r[h]) for h in headers]
                md += "| " + " | ".join(row) + " |\n"
            return md

        st.markdown("### 🔗 연관 자료 소스")
        st.markdown(df_to_markdown(results), unsafe_allow_html=True)

        # CSV 다운로드
        csv_buf = io.StringIO()
        # 링크 마크다운 대신 원본 텍스트도 같이 저장하고 싶다면 결과 재구성 필요
        results.to_csv(csv_buf, index=False)
        st.download_button("CSV로 다운로드", data=csv_buf.getvalue(),
                           file_name="search_results.csv", mime="text/csv")

        st.markdown("---")
        st.markdown("#### 추가 탐색 팁")
        st.write("• 공공데이터포털에서 ‘소비/카드/온라인쇼핑’ 키워드로 세부 데이터 검색")
        st.write("• KOSIS에서 ‘가계지출·소비자물가’ 시계열 지표 확인")
        st.write("• DART/ECOS는 산업·소비 흐름을 해석하는 보조 지표로 병행")
else:
    st.stop()
