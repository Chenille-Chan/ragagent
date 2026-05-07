import json
import os
import re
import shutil
import sys
from hashlib import md5

from openai import OpenAI
from langchain_chroma import Chroma
from langchain_text_splitters import MarkdownHeaderTextSplitter, RecursiveCharacterTextSplitter
from langchain_core.embeddings import Embeddings
from langchain_core.prompts import PromptTemplate
from langchain_openai import ChatOpenAI
from openai import APIStatusError

# 0. 控制台编码
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")


VECTOR_CANDIDATE_K = 10
LEXICAL_CANDIDATE_K = 10
PER_ROUND_SELECT_K = 4
MAX_CONTEXT_CHUNKS = 8
MAX_ROUNDS = 2

class OpenAICompatibleEmbeddings(Embeddings):
    def __init__(
        self,
        api_key: str,
        base_url: str,
        model: str,
        dimensions: int | None = None,
        batch_size: int = 5,
    ):
        self.client = OpenAI(api_key=api_key, base_url=base_url)
        self.model = model
        self.dimensions = dimensions
        self.batch_size = batch_size

    def _create_embedding(self, input_value):
        kwargs = {
            "model": self.model,
            "input": input_value,
            "encoding_format": "float",
        }
        if self.dimensions is not None:
            kwargs["dimensions"] = self.dimensions
        return self.client.embeddings.create(**kwargs)

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        cleaned_texts = [text if text.strip() else " " for text in texts]
        all_embeddings = []

        for i in range(0, len(cleaned_texts), self.batch_size):
            batch = cleaned_texts[i:i + self.batch_size]
            response = self._create_embedding(batch)
            all_embeddings.extend(item.embedding for item in response.data)

        return all_embeddings

    def embed_query(self, text: str) -> list[float]:
        response = self._create_embedding(text if text.strip() else " ")
        return response.data[0].embedding


# 1. 配置 API
LLM_API_KEY = os.getenv("OPENAI_API_KEY", "sk-fusqnjnxdowivxvrrvzysvzseabnibwmeqaqsohcdlnnxuyl")
LLM_BASE_URL = os.getenv("OPENAI_BASE_URL", "https://api.siliconflow.cn/v1")
LLM_MODEL = os.getenv("OPENAI_MODEL", "qwen/qwen3.5-9b")

EMBEDDING_API_KEY = os.getenv("DASHSCOPE_API_KEY", "sk-2aca1ab09cd04a3082ce319b9f866729")
EMBEDDING_BASE_URL = os.getenv("OPENAI_EMBEDDING_BASE_URL", "https://dashscope.aliyuncs.com/compatible-mode/v1")
EMBEDDING_MODEL = os.getenv("OPENAI_EMBEDDING_MODEL", "text-embedding-v3")
EMBEDDING_DIMENSIONS_ENV = os.getenv("OPENAI_EMBEDDING_DIMENSIONS")
EMBEDDING_DIMENSIONS = int(EMBEDDING_DIMENSIONS_ENV) if EMBEDDING_DIMENSIONS_ENV else 1024
EMBEDDING_BATCH_SIZE = int(os.getenv("OPENAI_EMBEDDING_BATCH_SIZE", "5"))

PERSIST_DIRECTORY = "./zhanmei_db_v3"

if not LLM_API_KEY:
    raise ValueError("请先设置环境变量 OPENAI_API_KEY，再运行脚本。")

if not EMBEDDING_API_KEY:
    raise ValueError("请先设置环境变量 ALI_KEY、OPENAI_EMBEDDING_API_KEY 或 OPENAI_API_KEY，再运行脚本。")

# 2. 从本地读取真实的 Markdown 文件
file_path = "data.md"
print(f"正在读取文件: {file_path} ...")

try:
    with open(file_path, "r", encoding="utf-8") as f:
        md_content = f.read()
except FileNotFoundError:
    print(f"错误: 找不到文件 {file_path}，请检查文件路径是否正确。")
    raise SystemExit(1)

if not md_content.strip():
    raise ValueError("data.md 内容为空，无法构建知识库。")


# 3. 文档切分策略
headers_to_split_on = [
    ("#", "Header 1"),
    ("##", "Header 2"),
    ("###", "Header 3"),
]
markdown_splitter = MarkdownHeaderTextSplitter(headers_to_split_on=headers_to_split_on)
md_header_splits = markdown_splitter.split_text(md_content)

text_splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
if md_header_splits:
    splits = text_splitter.split_documents(md_header_splits)
else:
    splits = text_splitter.create_documents([md_content])

if not splits:
    raise ValueError("文档切分结果为空，无法构建检索库。")

content_to_metadata = {}

for idx, doc in enumerate(splits):
    metadata = dict(doc.metadata or {})
    header_parts = [metadata.get("Header 1", ""), metadata.get("Header 2", ""), metadata.get("Header 3", "")]
    header_path = " / ".join(part for part in header_parts if part)
    normalized_content = re.sub(r"\s+", " ", doc.page_content.strip().lower())
    content_hash = md5(doc.page_content.strip().encode("utf-8")).hexdigest()[:8]
    metadata["chunk_index"] = idx
    metadata["chunk_id"] = f"chunk-{idx}-{content_hash}"
    metadata["header_path"] = header_path or "未命名分段"
    doc.metadata = metadata
    content_to_metadata[normalized_content] = {
        "chunk_id": metadata["chunk_id"],
        "chunk_index": metadata["chunk_index"],
        "header_path": metadata["header_path"],
    }

print(f"文件解析完成，共切分为 {len(splits)} 个文档块。")


# 4. 检索工具函数
def tokenize(text: str) -> list[str]:
    if not text:
        return []

    base_tokens = re.findall(
        r"\d+(?:[x\*×]\d+)+|[A-Za-z]+\d+[A-Za-z\d-]*|\d+(?:ms|gb|g|tb|w|fps|元)?|[A-Za-z]+|[\u4e00-\u9fff]{2,}",
        text.lower(),
    )
    extra_tokens = []

    for token in base_tokens:
        extra_tokens.append(token)
        if re.fullmatch(r"[a-z]+\d+[a-z\d-]*", token):
            letters = re.findall(r"[a-z]+", token)
            digits = re.findall(r"\d+", token)
            extra_tokens.extend(letters)
            extra_tokens.extend(digits)
        if re.fullmatch(r"\d+(?:[x\*×]\d+)+", token):
            extra_tokens.extend(re.split(r"[x\*×]", token))

    return extra_tokens


def normalize_text(text: str) -> str:
    return re.sub(r"\s+", " ", text.strip().lower())


def build_header_text(doc) -> str:
    return str(doc.metadata.get("header_path", ""))


def score_exact_matches(query_tokens: set[str], content_lower: str) -> float:
    bonus = 0.0
    for token in query_tokens:
        if len(token) < 2:
            continue
        if token in content_lower:
            if re.fullmatch(r"[a-z]+\d+[a-z\d-]*", token):
                bonus += 4.0
            elif re.fullmatch(r"\d+(?:ms|gb|g|tb|w|fps|元)?", token):
                bonus += 3.0
            elif re.fullmatch(r"\d+(?:[x\*×]\d+)+", token):
                bonus += 3.0
    return bonus


def retrieve_lexical_candidates(query_text: str, analysis: dict, retrieval_hints: list[str], top_k: int = LEXICAL_CANDIDATE_K) -> list[dict]:
    query_tokens = tokenize(query_text)
    query_token_set = set(query_tokens)
    query_text_lower = query_text.lower()
    focus_tokens = set(tokenize(" ".join(retrieval_hints)))
    intent_tokens = set(tokenize(f"{analysis.get('intent', '')} {analysis.get('answer_strategy', '')}"))
    scored_docs = []

    for doc in splits:
        content = doc.page_content
        content_lower = content.lower()
        header_text = build_header_text(doc).lower()
        doc_tokens = set(tokenize(f"{header_text} {content}"))

        overlap_score = len(query_token_set & doc_tokens)
        substring_score = sum(1 for token in query_token_set if len(token) >= 2 and token in content_lower)
        exact_match_bonus = score_exact_matches(query_token_set, content_lower)
        focus_bonus = sum(2.5 for token in focus_tokens if token and token in content_lower)
        intent_bonus = sum(1.2 for token in intent_tokens if token and (token in content_lower or token in header_text))
        header_bonus = sum(1.5 for token in query_token_set if token and token in header_text)
        whole_query_bonus = 8.0 if query_text_lower in content_lower else 0.0

        score = overlap_score + substring_score + exact_match_bonus + focus_bonus + intent_bonus + header_bonus + whole_query_bonus
        if score <= 0:
            continue

        scored_docs.append(
            {
                "chunk_id": doc.metadata["chunk_id"],
                "chunk_index": doc.metadata["chunk_index"],
                "header_path": doc.metadata["header_path"],
                "content": content,
                "sources": {"lexical"},
                "lexical_score": round(float(score), 4),
                "vector_score": 0.0,
                "vector_rank": None,
                "final_score": 0.0,
            }
        )

    scored_docs.sort(key=lambda item: (item["lexical_score"], -item["chunk_index"]), reverse=True)
    return scored_docs[:top_k]


def extract_knowledge_base_profile(docs: list) -> dict:
    header_counter: dict[str, int] = {}
    token_counter: dict[str, int] = {}
    doc_frequency: dict[str, int] = {}
    numeric_counter: dict[str, int] = {}
    token_length_counter: dict[str, int] = {}

    generic_stop_terms = {
        "the", "and", "for", "with", "this", "that", "from", "are", "was", "you", "your",
        "以及", "或者", "但是", "如果", "可以", "当前", "一个", "两个", "一些", "进行", "相关",
        "信息", "内容", "说明", "产品", "配置", "目录", "知识库", "公司", "数据", "字段"
    }

    for doc in docs:
        header_path = str(doc.metadata.get("header_path", "")).strip()
        if header_path:
            for part in [part.strip() for part in header_path.split("/") if part.strip()]:
                header_counter[part] = header_counter.get(part, 0) + 1

        text = f"{header_path} {doc.page_content}"
        doc_tokens = []
        for token in tokenize(text):
            token = token.strip().lower()
            if len(token) < 2 or token in generic_stop_terms:
                continue
            if re.fullmatch(r"\d+", token):
                continue

            doc_tokens.append(token)
            token_counter[token] = token_counter.get(token, 0) + 1
            token_length_counter[str(len(token))] = token_length_counter.get(str(len(token)), 0) + 1

            if re.search(r"\d", token):
                numeric_counter[token] = numeric_counter.get(token, 0) + 1

        for token in set(doc_tokens):
            doc_frequency[token] = doc_frequency.get(token, 0) + 1

    max_doc_hits = max(1, len(docs))
    high_signal_terms = []
    for token, count in token_counter.items():
        coverage = doc_frequency.get(token, 0) / max_doc_hits
        if coverage > 0.8:
            continue
        if count < 2:
            continue
        high_signal_terms.append((token, count, coverage))

    top_headers = [term for term, _ in sorted(header_counter.items(), key=lambda item: (-item[1], item[0]))[:20]]
    top_numeric_terms = [term for term, _ in sorted(numeric_counter.items(), key=lambda item: (-item[1], item[0]))[:20]]
    top_keywords = [term for term, _, _ in sorted(high_signal_terms, key=lambda item: (-item[1], item[2], item[0]))[:50]]
    common_token_lengths = [length for length, _ in sorted(token_length_counter.items(), key=lambda item: (-item[1], int(item[0])))[:10]]

    return {
        "headers": top_headers,
        "high_frequency_terms": top_keywords,
        "numeric_terms": top_numeric_terms,
        "common_token_lengths": common_token_lengths,
        "document_count": len(docs),
    }


KNOWLEDGE_BASE_PROFILE = extract_knowledge_base_profile(splits)
KNOWLEDGE_BASE_PROFILE_TEXT = json.dumps(KNOWLEDGE_BASE_PROFILE, ensure_ascii=False, indent=2)
KNOWLEDGE_BASE_HINT_POOL = set(
    token
    for section in ("headers", "high_frequency_terms", "numeric_terms")
    for item in KNOWLEDGE_BASE_PROFILE.get(section, [])
    for token in tokenize(str(item))
    if len(token) >= 2
)


# 5. 构建 embedding / vector store
embedding_backend = "lexical"
vectorstore = None

try:
    embeddings = OpenAICompatibleEmbeddings(
        api_key=EMBEDDING_API_KEY,
        base_url=EMBEDDING_BASE_URL,
        model=EMBEDDING_MODEL,
        dimensions=EMBEDDING_DIMENSIONS,
        batch_size=EMBEDDING_BATCH_SIZE,
    )

    probe = embeddings.embed_query("测试")
    if not probe:
        raise ValueError("embedding 接口返回空向量")

    if os.path.exists(PERSIST_DIRECTORY):
        shutil.rmtree(PERSIST_DIRECTORY)
        print(f"已清空旧向量库: {PERSIST_DIRECTORY}")

    vectorstore = Chroma.from_documents(
        documents=splits,
        embedding=embeddings,
        persist_directory=PERSIST_DIRECTORY,
    )
    embedding_backend = "vector"
    print("已启用向量检索（RAG）。")
except Exception as e:
    print(f"embedding 不可用，已自动回退到本地关键词检索：{e}")


def retrieve_vector_candidates(query_text: str, top_k: int = VECTOR_CANDIDATE_K) -> list[dict]:
    if embedding_backend != "vector" or vectorstore is None:
        return []

    try:
        docs_with_scores = vectorstore.similarity_search_with_score(query_text, k=top_k)
    except Exception:
        return []

    candidates = []
    for rank, (doc, raw_score) in enumerate(docs_with_scores, start=1):
        normalized_content = normalize_text(doc.page_content)
        fallback_metadata = content_to_metadata.get(normalized_content, {})
        metadata = dict(doc.metadata or {})
        chunk_id = metadata.get("chunk_id") or fallback_metadata.get("chunk_id")
        chunk_index = metadata.get("chunk_index", fallback_metadata.get("chunk_index", 10**9))
        header_path = metadata.get("header_path") or fallback_metadata.get("header_path") or "未命名分段"

        if not chunk_id:
            content_hash = md5(doc.page_content.strip().encode("utf-8")).hexdigest()[:8]
            chunk_id = f"vector-{rank}-{content_hash}"

        vector_score = 1.0 / (1.0 + float(raw_score)) if raw_score is not None else 1.0 / rank
        candidates.append(
            {
                "chunk_id": chunk_id,
                "chunk_index": chunk_index,
                "header_path": header_path,
                "content": doc.page_content,
                "sources": {"vector"},
                "lexical_score": 0.0,
                "vector_score": round(vector_score, 6),
                "vector_rank": rank,
                "final_score": 0.0,
            }
        )
    return candidates


# 6. 定义 Prompt 模板
analysis_template = """你是 RAG 检索前的问题分析器。请先理解用户问题，并提炼出最适合用于知识库检索的关键信息。

请输出 JSON，字段如下：
- rewritten_question: 改写后的检索问题，适合直接送入检索器
- keywords: 关键词数组，包含型号、性能指标、预算、用途、配件等
- constraints: 约束数组，包含时延、分辨率、算力、价格区间等
- intent: 用户意图，如报价、选型、参数对比、兼容性咨询
- answer_strategy: 回答时应重点关注什么

要求：
1. 只输出合法 JSON，不要输出 markdown
2. 如果原问题信息不足，也要尽量提炼已有信息
3. 型号、数字、单位、时间要求必须保留

用户问题：
{question}
"""

analysis_prompt = PromptTemplate.from_template(analysis_template)

answer_template = """你是占美电子的客服助手，负责回答工控机型号、规格和价格问题。

【核心规则 - 必须严格遵守】
1. 价格必须使用上下文中的原始数字，禁止任何计算、乘除或单位转换
2. 上下文中的价格已经是人民币元，直接使用即可
3. 示例：如果上下文显示"2900元"，你必须回答"2900元"，绝对不能说"29000元"或其他数字

【问题分析】
用户原问题：
{question}

检索意图分析：
{analysis}

【回答指南】
- 优先基于上下文中的原始信息回答
- 说明报价为准系统价（不含内存和硬盘）
- 根据上下文中的升级加价规则计算配件价格
- 如果是选型问题，结合性能需求、时延、分辨率、用途给出最匹配方案
- 未知型号或上下文不足时，明确说明信息不足并提供联系方式
- 用中文回答，不使用表情符号

上下文：
{context}

回答："""

answer_prompt = PromptTemplate.from_template(answer_template)

review_template = """你是回答质量审查器。请判断当前回答是否已经足够回答用户最初的问题。

请输出 JSON，字段如下：
- sufficient: true 或 false，表示当前回答是否已经足够
- missing_info: 字符串数组，给人阅读，表示还缺哪些关键信息
- retrieval_hints: 字符串数组，给下一轮知识库检索使用，只能输出简短关键词或短语，禁止输出长句
- followup_query: 如果信息不足，请给出下一轮更适合检索知识库的查询语句；如果已足够则返回空字符串
- reason: 简要说明判断原因

要求：
1. 只输出合法 JSON，不要输出 markdown
2. 判断标准是：是否已经基于现有上下文充分回答了用户原问题
3. 如果当前回答只是泛泛而谈，没有明确型号、参数、价格或推荐依据，应判为 false
4. retrieval_hints 必须尽量贴合“知识库画像”中已经存在的标题词、型号词、配置词；优先输出知识库里大概率存在的词
5. 不要输出知识库中大概率不存在的理想化字段，如 CUDA核心数、Tensor Core 数量、YOLOv8n 实测 benchmark，除非它们已经出现在知识库画像或当前上下文里
6. retrieval_hints 每项尽量控制在 2 到 8 个字，适合检索；missing_info 可以自然语言描述

知识库画像：
{knowledge_base_profile}

用户原问题：
{question}

问题分析：
{analysis}

当前检索上下文：
{context}

当前回答：
{answer}
"""

review_prompt = PromptTemplate.from_template(review_template)

# 7. 构建 LLM
llm = ChatOpenAI(
    model=LLM_MODEL,
    temperature=0,
    base_url=LLM_BASE_URL,
    api_key=LLM_API_KEY,
)


def analyze_question(question: str) -> dict:
    analysis_input = analysis_prompt.format(question=question)

    try:
        response = llm.invoke(analysis_input)
        content = response.content.strip()
        analysis = json.loads(content)
    except Exception:
        analysis = {
            "rewritten_question": question,
            "keywords": tokenize(question),
            "constraints": [],
            "intent": "产品咨询",
            "answer_strategy": "优先根据用户原问题检索相关型号、参数和价格信息",
        }

    if not analysis.get("rewritten_question"):
        analysis["rewritten_question"] = question

    if not isinstance(analysis.get("keywords"), list):
        analysis["keywords"] = tokenize(question)

    if not isinstance(analysis.get("constraints"), list):
        analysis["constraints"] = []

    return analysis


def build_vector_query(question: str, analysis: dict, review: dict | None = None) -> str:
    """向量检索用短查询，保留语义纯度"""
    if review and review.get("followup_query"):
        # 后续轮：优先用 LLM 生成的追问检索语句
        return review["followup_query"]
    # 首轮：用 LLM 改写的检索问题，如果没有则用原问题
    return analysis.get("rewritten_question", "") or question


def build_lexical_query(question: str, analysis: dict, review: dict | None = None) -> str:
    """关键词检索用富文本，利用所有信号"""
    parts = [
        question,
        analysis.get("rewritten_question", ""),
    ]
    parts.extend(analysis.get("keywords", []))
    parts.extend(analysis.get("constraints", []))

    # 后续轮：加入追问检索语句
    if review and review.get("followup_query"):
        parts.append(review["followup_query"])

    return " ".join(str(part) for part in parts if part)


def extract_retrieval_hints_from_review(review: dict) -> list[str]:
    source_text = " ".join([
        " ".join(item for item in review.get("missing_info", []) if isinstance(item, str)),
        review.get("followup_query", "") if isinstance(review.get("followup_query"), str) else "",
    ])

    source_tokens = [token for token in tokenize(source_text) if token in KNOWLEDGE_BASE_HINT_POOL]

    token_freq = {}
    for token in source_tokens:
        token_freq[token] = token_freq.get(token, 0) + 1

    sorted_tokens = sorted(token_freq.items(), key=lambda x: (-x[1], x[0]))
    return [token for token, _ in sorted_tokens[:8]]


def extract_round_metadata(review: dict | None) -> tuple[list[str], list[str]]:
    """提取本轮检索的元数据（缺失信息和检索提示词）"""
    if not review:
        return [], []

    missing_info = review.get("missing_info", [])
    retrieval_hints = extract_retrieval_hints_from_review(review)
    return missing_info, retrieval_hints


def is_near_duplicate(content_a: str, content_b: str) -> bool:
    normalized_a = normalize_text(content_a)
    normalized_b = normalize_text(content_b)
    if normalized_a == normalized_b:
        return True

    tokens_a = set(tokenize(normalized_a))
    tokens_b = set(tokenize(normalized_b))
    if not tokens_a or not tokens_b:
        return False

    overlap = len(tokens_a & tokens_b) / max(1, min(len(tokens_a), len(tokens_b)))
    return overlap >= 0.8


def merge_hybrid_candidates(
    vector_candidates: list[dict],
    lexical_candidates: list[dict],
    analysis: dict,
    missing_info: list[str],
    retrieval_hints: list[str],
) -> list[dict]:
    merged: dict[str, dict] = {}
    focus_text = " ".join([
        analysis.get("intent", ""),
        *analysis.get("constraints", []),
        *missing_info,
        *retrieval_hints,
    ]).lower()

    for candidate in lexical_candidates + vector_candidates:
        chunk_id = candidate["chunk_id"]
        existing = merged.get(chunk_id)
        if existing is None:
            existing = {
                "chunk_id": candidate["chunk_id"],
                "chunk_index": candidate["chunk_index"],
                "header_path": candidate["header_path"],
                "content": candidate["content"],
                "sources": set(),
                "lexical_score": 0.0,
                "vector_score": 0.0,
                "vector_rank": None,
                "final_score": 0.0,
            }
            merged[chunk_id] = existing

        existing["sources"].update(candidate["sources"])
        existing["lexical_score"] = max(existing["lexical_score"], candidate["lexical_score"])
        existing["vector_score"] = max(existing["vector_score"], candidate["vector_score"])
        if candidate["vector_rank"] is not None:
            if existing["vector_rank"] is None or candidate["vector_rank"] < existing["vector_rank"]:
                existing["vector_rank"] = candidate["vector_rank"]

    for candidate in merged.values():
        content_lower = candidate["content"].lower()
        header_lower = candidate["header_path"].lower()
        focus_bonus = sum(1.0 for token in tokenize(focus_text) if token and (token in content_lower or token in header_lower))
        hybrid_bonus = 2.0 if len(candidate["sources"]) > 1 else 0.0
        header_bonus = 1.2 if header_lower != "未命名分段" and any(token in header_lower for token in tokenize(focus_text)) else 0.0
        candidate["final_score"] = round(candidate["lexical_score"] + candidate["vector_score"] * 12 + focus_bonus + hybrid_bonus + header_bonus, 4)
        candidate["sources"] = sorted(candidate["sources"])

    return sorted(merged.values(), key=lambda item: (item["final_score"], -item["chunk_index"]), reverse=True)


def select_chunks_for_round(candidates: list[dict], seen_chunk_ids: set[str], per_round_k: int = PER_ROUND_SELECT_K) -> tuple[list[dict], list[dict]]:
    filtered_candidates = []
    selected_chunks = []

    for candidate in candidates:
        candidate = dict(candidate)
        candidate["is_seen"] = candidate["chunk_id"] in seen_chunk_ids
        filtered_candidates.append(candidate)
        if candidate["is_seen"]:
            continue
        if any(is_near_duplicate(candidate["content"], selected["content"]) for selected in selected_chunks):
            continue
        selected_chunks.append(candidate)
        if len(selected_chunks) >= per_round_k:
            break

    return selected_chunks, filtered_candidates


def format_context(chunks: list[dict]) -> str:
    if not chunks:
        return "未检索到有效上下文。"

    formatted_parts = []
    for idx, chunk in enumerate(chunks[:MAX_CONTEXT_CHUNKS], start=1):
        source_text = "+".join(chunk.get("sources", [])) or "unknown"
        formatted_parts.append(
            f"[片段{idx} | {chunk['chunk_id']} | {source_text} | {chunk['header_path']}]\n{chunk['content']}"
        )
    return "\n\n".join(formatted_parts)


def print_candidate_list(title: str, candidates: list[dict], score_field: str) -> None:
    print(title)
    if not candidates:
        print("  (空)")
        return

    for idx, candidate in enumerate(candidates, start=1):
        score_value = candidate.get(score_field)
        print(
            f"  {idx}. {candidate['chunk_id']} | {candidate['header_path']} | "
            f"{score_field}={score_value} | sources={'+'.join(candidate.get('sources', []))}"
        )


def print_selected_chunks(title: str, chunks: list[dict]) -> None:
    print(title)
    if not chunks:
        print("  (空)")
        return

    for idx, chunk in enumerate(chunks, start=1):
        preview = re.sub(r"\s+", " ", chunk["content"]).strip()[:120]
        print(
            f"  {idx}. {chunk['chunk_id']} | final_score={chunk['final_score']} | "
            f"sources={'+'.join(chunk.get('sources', []))} | {chunk['header_path']}"
        )
        print(f"     预览: {preview}")


def review_answer(question: str, analysis: dict, context: str, answer: str) -> dict:
    review_input = review_prompt.format(
        knowledge_base_profile=KNOWLEDGE_BASE_PROFILE_TEXT,
        question=question,
        analysis=json.dumps(analysis, ensure_ascii=False, indent=2),
        context=context,
        answer=answer,
    )

    try:
        response = llm.invoke(review_input)
        content = response.content.strip()
        review = json.loads(content)
    except Exception:
        review = {
            "sufficient": True,
            "missing_info": [],
            "retrieval_hints": [],
            "followup_query": "",
            "reason": "审查阶段解析失败，默认接受当前回答",
        }

    if not isinstance(review.get("missing_info"), list):
        review["missing_info"] = []

    if not isinstance(review.get("retrieval_hints"), list):
        review["retrieval_hints"] = []

    if "followup_query" not in review:
        review["followup_query"] = ""

    review["missing_info"] = [item.strip() for item in review["missing_info"] if isinstance(item, str) and item.strip()]
    review["retrieval_hints"] = [item.strip() for item in review["retrieval_hints"] if isinstance(item, str) and item.strip()]
    review["followup_query"] = review["followup_query"].strip() if isinstance(review["followup_query"], str) else ""

    review["sufficient"] = bool(review.get("sufficient"))
    if review["sufficient"] and (review["missing_info"] or review["followup_query"]):
        review["sufficient"] = False
        review["reason"] = f"{review.get('reason', '')}；检测到仍存在缺失信息或追问检索语句，已自动改判为 false".strip("；")

    return review


def ask_question(question: str) -> str:
    analysis = analyze_question(question)
    print("知识库画像:")
    print(KNOWLEDGE_BASE_PROFILE_TEXT)
    print("问题分析结果:")
    print(json.dumps(analysis, ensure_ascii=False, indent=2))

    seen_chunk_ids: set[str] = set()
    accumulated_chunks: list[dict] = []
    best_answer = ""
    review = None

    for round_idx in range(1, MAX_ROUNDS + 1):
        missing_info, retrieval_hints = extract_round_metadata(review)

        # 分层构建查询
        vector_query = build_vector_query(question, analysis, review)
        lexical_query = build_lexical_query(question, analysis, review)

        print(f"\n=== 第{round_idx}轮检索与回答 ===")
        print("向量检索查询:")
        print(vector_query)
        print("关键词检索查询:")
        print(lexical_query)
        if retrieval_hints:
            print("本轮检索提示词:")
            print(retrieval_hints)

        vector_candidates = retrieve_vector_candidates(vector_query, top_k=VECTOR_CANDIDATE_K)
        lexical_candidates = retrieve_lexical_candidates(lexical_query, analysis, retrieval_hints, top_k=LEXICAL_CANDIDATE_K)
        merged_candidates = merge_hybrid_candidates(vector_candidates, lexical_candidates, analysis, missing_info, retrieval_hints)
        selected_chunks, filtered_candidates = select_chunks_for_round(merged_candidates, seen_chunk_ids, per_round_k=PER_ROUND_SELECT_K)

        print_candidate_list("向量候选:", vector_candidates, "vector_score")
        print_candidate_list("关键词候选:", lexical_candidates, "lexical_score")
        print_selected_chunks("混合重排后候选:", filtered_candidates[:8])
        print_selected_chunks("本轮新增片段:", selected_chunks)

        if not selected_chunks:
            print("本轮没有检索到新的有效片段，提前结束。")
            break

        for chunk in selected_chunks:
            seen_chunk_ids.add(chunk["chunk_id"])
            accumulated_chunks.append(chunk)

        context = format_context(accumulated_chunks)
        print("累计召回上下文:")
        print(context)

        final_prompt = answer_prompt.format(
            context=context,
            question=question,
            analysis=json.dumps(analysis, ensure_ascii=False, indent=2),
        )
        try:
            response = llm.invoke(final_prompt)
        except APIStatusError as e:
            print("API调用失败：", e)
            if getattr(e, "status_code", None) == 402:
                return "当前模型接口余额不足，请检查 API key 或中转平台余额。"
            raise
        best_answer = response.content

        print("候选回答:")
        print(best_answer)

        review = review_answer(question, analysis, context, best_answer)
        print("回答审查结果:")
        print(json.dumps(review, ensure_ascii=False, indent=2))

        if review.get("sufficient"):
            return best_answer

    return best_answer


# 8. 测试 Agent
print("\n=== 占美工控机智能客服已上线 ===")
questions = [
    # "GK9000十代i7的版本多少钱？",
    # "我想买GK3000，配上8G的4代内存和256G固态硬盘总共多少钱？",
    # "你们有带GPU的型号吗？推荐一个",
    # "GK3000有哪些常见配置可选？",
    # "GK3000支持升级到16G内存吗？",
    # "256G固态和512G固态价格差多少？",
    # "这几个型号里哪个性价比最高？",
    # "我做机器视觉检测，接8路工业相机，推荐哪个型号？",
    # "我需要跑YOLO模型做实时检测，应该选CPU方案还是GPU方案？",
    # "工厂产线使用，要求7x24小时稳定运行，推荐哪款工控机？",
    # "预算8000左右，想要i7 + 16G + 512G，有什么推荐？",
    # "GK3000和GK9000区别是什么？",
    # "支持Linux吗？能部署Ubuntu吗？",
    # "能不能装NVIDIA显卡？最大支持到什么级别？",
    # "这款工控机支持几路网口？能接多台海康相机吗？",
    # "现在我需要联动26个海康工业相机，1K的分辨率图像，做yolo目标检测，要求实时处理帧率能达到10帧，选哪个型号的工控机配置比较合理？",
    "我现在使用yolov8n进行模型推理，要求处理2048*2048的图片，耗时情况在20ms内，选什么型号的工控机性价比最高？"
]

for q in questions:
    print(f"\n[用户]: {q}")
    result = ask_question(q)
    print(f"[Agent]: {result}")
