# Week 3: LLM API 아키텍처, 비용 최적화 전략 & FAISS 기반 첫 End-to-End RAG

> **학습 범위**: 3-1 ~ 3-4차시 (`03. 로컬 GPT`) + 3주차 주요 용어 해설집 + 실습강의 2 (`3-5차시`)
> **포트폴리오 연계**: `src/finshield/llm/` 멀티 프로바이더 라우터·캐시 + `src/finshield/retrieval/faiss_store.py` (Cosine Similarity FAISS 영구 인덱스) + `labs/week03_faiss_rag/run_lab.py`

---

## 1. ChatGPT(제품) vs LLM API(개발 도구) — 왜 RAG에는 API가 필수인가?

- **핵심 비유**: ChatGPT는 누구나 바로 운전할 수 있는 **완성된 자동차(Product)**, GPT/Gemini API는 개발자가 원하는 서비스에 장착하는 **강력한 엔진(Tool)**.
- **ChatGPT(웹 채팅)의 RAG 부적합 이유**:
  1. **통제 불가능한 시스템 프롬프트**: OpenAI가 사전 최적화한 숨은 시스템 프롬프트와 대화 관리 로직 위에서 동작하므로, 외부 검색 문서와 충돌하거나 자체 지식으로 답할 위험이 큼.
  2. **블랙박스 구조**: *"제공된 문서에만 근거해 답하라"*는 제약을 엄밀히 강제하거나 입출력 파이프라인을 투명하게 추적·자동화할 수 없음.
- **API의 핵심 제어 변수**:
  - `system_prompt`: 역할·제약·출처 인용 규칙 직접 설계
  - `temperature`: 답변의 결정성(0.0~0.3: 사실 기반 금융/법률 RAG) vs 창의성(0.7+: 브레인스토밍) 제어
  - `max_tokens` / `penalty`: 출력 길이와 반복 제어

---

## 2. LLM 아키텍처 진화와 모델 선택 기준

| 모델 세대 | 핵심 아키텍처 | 모달리티 | 컨텍스트 윈도우 | 강점 및 적합 용도 |
| :--- | :--- | :--- | :--- | :--- |
| **GPT-3.5** | 표준 Transformer (~175B) | 텍스트 전용 | 최대 16K | 빠른 속도, 저비용 단순 작업 (현재는 경량 최신 모델로 대체) |
| **GPT-4** | **MoE** (Mixture of Experts) | 텍스트 + 이미지 | 최대 128K (~300p) | 복잡한 논리 추론, 재무지표 수치 인용 및 리스크 분석 |
| **GPT-4o** | 통합 Omni 모델 (End-to-End) | 텍스트 + 이미지 + 음성 | 128K | GPT-4 Turbo 대비 2배 빠름·50% 저렴, 실시간 음성(320ms) |
| **GPT-4o-mini / Gemini 2.5 Flash** | 경량 고효율 모델 | 멀티모달 | 128K ~ **1M** | 압도적 가성비·낮은 지연시간 → **대량 RAG·실시간 금융 챗봇 기본 모델** |

- **금융 보고서 분석 실전 차이**:
  - 경량 구형 모델(`GPT-3.5`)은 *"매출과 영업이익이 증가했지만 시장 리스크가 있다"*는 원론적 요약에 그치는 반면,
  - 고성능 모델(`GPT-4/4o`, `Gemini 2.5 Flash/Pro`)은 *"YoY 매출 +15%, 부채비율 85%(업계 평균 상회) → 금리 인상 시 이자 부담 리스크, 유동비율 1.8 vs 재고회전율 병행 점검 필요"*처럼 **구체적 수치 인용 + 지표 간 인과 추론**을 수행.

---

## 3. 실무 API 운영 & 비용 최적화 4대 전략

1. **토큰 경제학 이해**: 출력(Output) 토큰이 입력(Input) 토큰보다 3~4배 비쌈 (자동회귀 생성에 더 많은 연산 자원 소요).
2. **모델 라우팅(Model Routing)**: 질문 난이도를 분류해 단순 질의·요약은 경량 모델(`gemini-2.5-flash` / `gpt-4o-mini`), 복합 약관 비교·법률 추론은 고성능 모델(`gemini-2.5-pro` / `gpt-4o`)로 자동 분배.
3. **캐싱(Caching)**: 반복되는 동일 질문의 응답·임베딩 결과를 로컬/디스크에 저장해 불필요한 API 호출 및 지연시간 제거.
4. **Rate Limit(RPM/TPM) & 배치 처리**: 대량 문서 임베딩 시 `batch_size` 단위로 분할 호출하고, 계정 등급별 분당 요청 수(RPM)·분당 토큰 수(TPM) 제한에 맞춰 재시도/백오프 전략 적용.
5. **보안·프라이버시**: API 키는 반드시 `.env` + `.gitignore`로 관리하고, 민감 금융 정보는 전송 전 익명화/마스킹 및 공급자 데이터 정책(`Zero Retention`) 확인 필수.

---

## 4. 실습강의 2 (`3-5차시`) FAISS 기반 End-to-End RAG 파이프라인

### 전체 데이터 흐름
```text
customers_real.csv (41,188건) + events_real.csv (41,188건)
  → customer_id 기준 Left Merge
  → AI-Ready 텍스트 문서 변환 ([Customer Profile] / [Interaction] / [Outcome])
  → Chunking + Overlap (chunk_size=500, overlap=50)
  → Batch Embedding (문서 배치 임베딩 + 질의 단일 임베딩)
  → FAISS 벡터 인덱스 구축 & Top-K 검색
  → 검색 Context + 질의 프롬프트 구성 → LLM 사실 기반 답변 생성
```

### FinShield AI 포트폴리오 고도화 포인트
수업 노트북(`OpenAI text-embedding-3-small + GPT-4o + FAISS IndexFlatL2`)을 다음처럼 실무 수준으로 확장했습니다.
- **멀티 프로바이더 LLM & 임베딩 라우터 (`src/finshield/llm/providers.py`)**: `.env` 설정만으로 `Google Gemini` / `OpenRouter` / `OpenAI` 전환 가능 + 모델 라우팅(`simple`/`complex`) + 디스크/메모리 응답 캐시 내장
- **Cosine Similarity FAISS 스토어 (`src/finshield/retrieval/faiss_store.py`)**:
  - 벡터 L2 정규화 + `faiss.IndexFlatIP` 를 적용해 유클리드 거리 대신 **정확한 코사인 유사도 점수(`0.0 ~ 1.0`)** 반환
  - 인덱스(`index.faiss`) + 메타데이터(`metadata.json`) **디스크 영구 저장/재로드** 지원 → 재실행 시 중복 임베딩 비용 0원
- **계층적 샘플링(Stratified Sampling) 옵션**: 41,188건 전체를 한 번에 무료 API로 호출할 때 발생하는 Rate Limit 병목을 방지하면서, 예금 가입(`yes`/`no`) 분포를 균형 있게 반영한 실험과 전체 인덱싱을 CLI 옵션으로 전환 가능

---

## 5. 핵심 개념 셀프 체크

1. **ChatGPT 웹 서비스 구독과 LLM API의 결정적 차이는 무엇이며, 왜 RAG 시스템 구축에는 API가 필수인가?**
   - ChatGPT는 일반 사용자를 위해 숨은 시스템 프롬프트·대화 관리·안전 필터가 고정된 **완성형 제품**인 반면, API는 개발자가 시스템 프롬프트·`temperature`·출력 형식을 직접 제어하는 **모델 엔진**입니다.
   - RAG에서는 *"오직 검색된 외부 문서(Context)에만 근거해 답하고 출처를 명시하라"*는 제약을 코드로 강제하고, 벡터 DB 검색 결과를 자동으로 프롬프트에 주입해야 하므로 API 호출 구조가 필수입니다.

2. **LLM API에서 입력(Input) 토큰보다 출력(Output) 토큰 단가가 3~4배 더 비싼 이유는?**
   - 입력 프롬프트는 Transformer 연산에서 한 번에 **병렬(Prefill)** 로 처리할 수 있지만, 출력 토큰은 이전 토큰을 바탕으로 다음 토큰을 하나씩 순차적으로 생성하는 **자기회귀(Autoregressive Decoding)** 과정이 필요해 메모리 대역폭과 GPU 연산 자원을 훨씬 많이 소모하기 때문입니다.

3. **대규모 금융 RAG 서비스에서 API 비용과 레이턴시를 동시에 줄이기 위한 핵심 전략 3가지는?**
   - **① 모델 라우팅(Model Routing)**: 단순 사실 확인·요약은 빠르고 저렴한 경량 모델(`Flash`/`mini`)로, 복잡한 약관 비교·심층 추론만 고성능 모델로 분배합니다.
   - **② 캐싱(Caching)**: 자주 묻는 질문의 답변과 문서 임베딩 벡터를 저장·재사용해 중복 API 호출을 차단합니다.
   - **③ 배치 처리 & 프롬프트/청크 최적화**: 문서 임베딩을 배치 단위로 묶어 전송하고, 불필요한 장식이나 과다한 Top-K 컨텍스트를 줄여 입력 토큰을 절감합니다.

4. **FAISS에서 `IndexFlatL2` 대신 L2 정규화 + `IndexFlatIP`를 사용하는 이유는 무엇인가?**
   - `IndexFlatL2`는 벡터 간 유클리드 거리(작을수록 유사)를 계산하지만, 텍스트 임베딩 검색에서는 벡터의 크기보다 방향(각도)을 비교하는 **코사인 유사도(Cosine Similarity)** 가 표준입니다.
   - 모든 문서 벡터와 질의 벡터를 단위 길이(`||v|| = 1`)로 L2 정규화한 뒤 내적(`IndexFlatIP`)을 계산하면 수학적으로 코사인 유사도와 완전히 동일해지며, 직관적인 유사도 점수(`-1 ~ 1`, 높을수록 유사)를 임계값 필터링에 바로 활용할 수 있습니다.

5. **문서 임베딩(`embed_documents`)과 질의 임베딩(`embed_query`)을 별도 함수로 분리하는 이유는?**
   - 문서 임베딩은 수천~수만 개의 청크를 다루므로 토큰 제한(TPM)과 요청 한도(RPM)를 넘지 않도록 **배치(batch) 분할 처리**가 필요하며, Google Gemini 임베딩처럼 `retrieval_document` vs `retrieval_query` **비대칭 Task Type**을 구분해 검색 정확도를 높이는 모델에서도 두 호출을 명확히 분리해야 최적의 벡터 공간이 형성됩니다.
