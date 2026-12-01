# FinShield AI — 개인화 AI 금융 비서 & 보험 약관·법령 RAG 플랫폼

서강대학교 K-MOOC **「RAG를 이용한 나만의 AI 금융 비서, 보험 설계사 만들기」** 6주 커리큘럼을 기반으로 학습·실습한 내용을 **프로덕션 수준의 금융·보험 특화 RAG 서비스**로 체계화·고도화하는 프로젝트입니다.

---

## 프로젝트 목표 및 차별화 포인트

단순 실습 노트북 재현을 넘어, 실제 금융·보험 도메인에서 요구되는 **신뢰성·보안성·확장성**을 엔지니어링 관점에서 구현합니다.

1. **AI-Ready ETL & 문서 정제 파이프라인**: 정적 고객 프로파일 + 동적 거래/청구 CSV + 실제 법령·보험 약관 PDF를 스키마 검증(`Pydantic`)과 메타데이터 태깅을 거쳐 AI-Ready JSON/Markdown으로 변환
2. **금융 보안·PII 비식별화 가드레일**: LLM 전송 전 직접 식별자 제거, 이메일·전화번호 마스킹, 연령·잔고 구간화(Generalization) 자동 검증
3. **Hybrid Multi-Collection RAG + 출처 인용(Citation)**: Dense Vector(FAISS / ChromaDB) + BM25 키워드 검색(RRF 결합) + Query Expansion + Re-ranking + 법령 조항/약관 페이지 근거 명시
4. **Multi-Provider LLM Router & Persona Agent**: `.env` 설정으로 `Google Gemini` / `OpenRouter(Open LLM)` / `OpenAI` 전환, 대화 메모리, 3종 페르소나(금융비서·법률전문가·소비자상담사), 실시간 주가 조회(`yfinance`) 연동
5. **정량 RAG 벤치마크 평가**: 청킹 크기(300/500/1000), 검색 방식(Naive vs Hybrid), 벡터 DB(FAISS vs ChromaDB), LLM 모델 간 품질·지연시간 정량 비교
6. **서비스 분리 아키텍처**: `FastAPI` REST API 백엔드 + `Streamlit` 대시보드 프론트엔드

---

## 디렉토리 구조

```text
├── docs/study_notes/          # 1~6주차 핵심 이론 정리 및 용어 해설
├── labs/                      # 주차별 핵심 실습 재현 및 실험 코드
│   ├── week02_ai_ready_data/
│   ├── week03_faiss_rag/
│   ├── week04_pii_open_llm/
│   ├── week05_chroma_langchain/
│   └── week06_gemini_law_rag/
├── src/finshield/             # 프로덕션 RAG 코어 패키지
│   ├── config.py              # 환경 설정 (Multi-LLM / Embedding)
│   ├── security/              # PII 탐지·마스킹·비식별화 가드레일
│   ├── ingestion/             # CSV/PDF 로더, 전처리, AI-Ready 변환
│   ├── retrieval/             # FAISS/Chroma, BM25 Hybrid, Reranker
│   ├── llm/                   # Gemini / OpenRouter / OpenAI 통합 라우터
│   ├── agent/                 # 대화 메모리, 페르소나, 실시간 금융 Tools
│   ├── evaluation/            # RAG 정량 평가 및 벤치마크 리포트
│   └── api/                   # FastAPI 백엔드
├── app/                       # Streamlit 멀티페이지 UI
├── data/                      # 데이터셋 폴더 (원본 대용량/저작권 파일은 Git 제외)
└── tests/                     # Pytest 단위/통합 테스트
```

---

## 주차별 학습 & 개발 로드맵

- [x] **Phase 0**: 프로젝트 구조화, `.venv`, Git 저장소 및 보안/저작권 `.gitignore` 세팅
- [x] **Week 1**: RAG 개요, 파이프라인(청킹·임베딩·벡터 DB·하이브리드 검색·리랭킹), 프레임워크 이론 정리 → [학습 노트 & ADR-001](docs/study_notes/week01_rag_fundamentals.md)
- [x] **Week 2**: AI-Ready 데이터 변환 실습 + `finshield.ingestion` ETL 모듈(품질 감사·관계성 탐지·JSON-LD/Markdown) 구현 → [학습 노트](docs/study_notes/week02_ai_ready_data.md) · [실습 코드](labs/week02_ai_ready_data/run_lab.py)
- [x] **Week 3**: LLM API 구조 & FAISS 벡터 검색 RAG 실습 + 멀티 프로바이더 라우터·캐싱·Cosine FAISS 영구 저장소 구현 → [학습 노트](docs/study_notes/week03_llm_api_and_faiss_rag.md) · [실습 코드](labs/week03_faiss_rag/run_lab.py)
- [ ] **Week 4**: 금융 PII 비식별화 + 오픈소스 LLM 벤치마크 + `finshield.security` 가드레일 구현
- [ ] **Week 5**: ChromaDB + LangChain(LCEL) + 대화 메모리 + 실시간 금융 Tools 통합
- [ ] **Week 6**: 실제 법령·보험 약관 PDF RAG + 페르소나 프롬프팅 + FastAPI/Streamlit 서비스 완성
- [ ] **Phase 7**: Hybrid Search/Reranking 고도화, 정량 벤치마크 리포트 및 포트폴리오 문서 완성

---

## 로컬 실행 가이드

```bash
# 1. 가상환경 활성화 (Windows PowerShell)
.\.venv\Scripts\Activate.ps1

# 2. 환경 변수 설정
copy .env.example .env
# .env 파일에 GOOGLE_API_KEY (또는 OPENROUTER_API_KEY / OPENAI_API_KEY) 입력

# 3. 테스트 실행
pytest
```
