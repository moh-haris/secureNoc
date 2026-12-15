import os
import json
import logging
import sys
import time
from dotenv import load_dotenv

# Load environment variables with override=True so changes to .env take effect immediately
for env_file in [
    os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".env")),
    os.path.abspath(os.path.join(os.path.dirname(__file__), ".env")),
    ".env",
]:
    if os.path.exists(env_file):
        load_dotenv(env_file, override=True)

# Add the project root to PYTHONPATH so we can import from src
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from types import ModuleType
sys.modules["langchain_community.chat_models"] = ModuleType("langchain_community.chat_models")
sys.modules["langchain_community.chat_models.vertexai"] = ModuleType("langchain_community.chat_models.vertexai")
sys.modules["langchain_community.chat_models.vertexai"].ChatVertexAI = None

try:
    from datasets import Dataset
    from ragas import evaluate
    from ragas.metrics import Faithfulness, AnswerRelevancy, ContextPrecision, ContextRecall
    from ragas.run_config import RunConfig
except ImportError:
    pass

from src.retrieval.hybrid_search import get_hybrid_retriever
from src.retrieval.vector_store import TelecomVectorStore
from src.llm.qa_engine import ProceduralQAEngine
from src.llm.router import SemanticRouter
from src.llm.topology import NetworkTopologyService
from src.llm.generator import get_llm_generator

logger = logging.getLogger("netrestore")
logging.basicConfig(level=logging.INFO)


# ---------------------------------------------------------------------------
# Groq Free Tier Constraints (as of Oct 2026):
#   - Output Tokens Per Minute (OTPM): 1,000
#   - Tokens Per Day (TPD):           200,000
#
# RAGAS internally decomposes answers & references into JSON lists of atomic
# statements.  A 400-token SOP answer produces ~20 statements whose JSON
# representation needs 600-900 output tokens.  With max_tokens >= 600 Groq
# pre-rejects the request (Used + Requested > 1000 OTPM).  With max_tokens
# <= 500 the JSON gets truncated -> IncompleteOutputException -> NaN scores.
#
# SOLUTION: Truncate all text so decomposition yields ~3-5 statements and the
# JSON output fits comfortably in ~350 tokens.  Set max_tokens=480 so two
# back-to-back requests (480+480=960) stay within the 1000 OTPM ceiling.
#
# Context Recall is the hardest metric — its JSON includes statement + verdict
# + reason for EVERY reference claim, so it needs ~40% more output tokens than
# Faithfulness.  Keeping the reference to ~250 chars (~3-4 claims) is critical.
# ---------------------------------------------------------------------------

MAX_ANSWER_CHARS = 450       # ~110 tokens -> ~3-5 atomic statements
MAX_REFERENCE_CHARS = 250    # ~60 tokens -> ~3-4 claims (Context Recall critical path)
MAX_CONTEXT_CHUNK_CHARS = 400  # keep each retrieved chunk compact
GROQ_MAX_TOKENS = 480        # safe: 480 + 480 = 960 < 1000 OTPM


def _strip_metadata_prefix(text: str) -> str:
    """Remove [Context: ...] and [Header] tags that inflate statement decomposition."""
    import re
    text = re.sub(r'\[Context:\s*[^\]]+\]\n?', '', text)
    text = re.sub(r'\[Header\]\n?', '', text)
    return text.strip()


def _truncate(text: str, limit: int) -> str:
    """Truncate text to *limit* characters on a sentence boundary when possible."""
    if len(text) <= limit:
        return text
    cut = text[:limit]
    # Try to break at the last sentence end
    for sep in [". ", ".\n", "\n"]:
        pos = cut.rfind(sep)
        if pos > limit // 2:
            return cut[:pos + 1]
    return cut + "..."


def run_evaluation():
    db_path = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "chroma_db"))
    eval_dataset_path = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "data", "eval_dataset.json"))
    
    if not os.path.exists(eval_dataset_path):
        logger.error(f"Eval dataset not found at {eval_dataset_path}")
        return
        
    with open(eval_dataset_path, "r") as f:
        dataset_records = json.load(f)
        
    groq_key = os.environ.get("GROQ_API_KEY", "")
    gemini_key = os.environ.get("GEMINI_API_KEY", "")
    masked_groq = f"{groq_key[:7]}...{groq_key[-4:]}" if len(groq_key) > 12 else "NOT_SET"
    masked_gemini = f"{gemini_key[:7]}...{gemini_key[-4:]}" if len(gemini_key) > 12 else "NOT_SET"
    logger.info(f"Generator Model: qwen/qwen3.8-27b on Groq (Key: {masked_groq})")
    logger.info(f"Judge Provider: {'Google Gemini API (Key: ' + masked_gemini + ')' if gemini_key else 'Groq Fallback'}")
    
    vs_manager = TelecomVectorStore(db_path=db_path)
    retriever = get_hybrid_retriever(vs_manager)
    router = SemanticRouter()
    topology_service = NetworkTopologyService()
    llm = get_llm_generator(api_key=os.environ.get("GROQ_API_KEY"))
    
    qa_engine = ProceduralQAEngine(
        retriever_pipeline=retriever,
        router=router,
        topology_service=topology_service,
        llm=llm
    )
    
    # Pre-index SOP texts from ingested nodes for ground truth reference lookups
    all_nodes = getattr(retriever.sparse_retriever, "nodes", [])
    sop_text_by_file = {}
    for node in all_nodes:
        fname = node.metadata.get("file_name") if hasattr(node, "metadata") else None
        if fname:
            sop_text_by_file.setdefault(fname, []).append(node.get_content())
    
    questions = []
    answers = []
    contexts = []
    references = []
    ground_truths = []
    
    hits_at_1 = 0
    hits_at_3 = 0
    hits_at_10 = 0
    total = min(int(os.environ.get("EVAL_SAMPLES", "3")), len(dataset_records))
    logger.info(f"Starting evaluation across {total} test samples...")
    logger.info(f"Truncation limits: answer={MAX_ANSWER_CHARS}ch, reference={MAX_REFERENCE_CHARS}ch, context_chunk={MAX_CONTEXT_CHUNK_CHARS}ch")
    logger.info(f"Judge max_tokens={GROQ_MAX_TOKENS} (OTPM-safe for Groq free tier)")
    
    for i, record in enumerate(dataset_records[:total], 1):
        query = record["question"]
        gt_doc = record["expected_document_name"]
        
        logger.info(f"\n[{i}/{total}] Evaluating query: {query[:80]}...")
        
        # Build reference ground truth text for Context Precision & Context Recall
        if gt_doc == "NONE":
            ref_text = "I cannot find the procedure for this in the provided Methods of Procedure."
        else:
            chunks = sop_text_by_file.get(gt_doc, [])
            full_sop = "\n\n".join(chunks) if chunks else f"Standard Operating Procedure for {gt_doc}"
            # Strip [Context: ...] and [Header] metadata tags — they inflate
            # the statement count without adding factual content
            full_sop = _strip_metadata_prefix(full_sop)
            # Truncate aggressively: ~250 chars -> ~3-4 atomic claims so
            # Context Recall's JSON output fits within 480 max_tokens
            ref_text = _truncate(full_sop, MAX_REFERENCE_CHARS)
            
        questions.append(query)
        references.append(ref_text)
        ground_truths.append(gt_doc)
        
        try:
            response = qa_engine.query_stateless(query)
            raw_answer = str(response)
            # Truncate the answer so Faithfulness decomposition fits in GROQ_MAX_TOKENS
            answers.append(_truncate(raw_answer, MAX_ANSWER_CHARS))
            
            # Check retrieval hits
            retrieved_filenames = [node.metadata.get("file_name", "") for node in response.source_nodes] if hasattr(response, 'source_nodes') else []
            
            if gt_doc == "NONE":
                if not retrieved_filenames or "cannot find the procedure" in raw_answer.lower() or "i'm a specialized network support assistant" in raw_answer.lower():
                    hits_at_1 += 1
                    hits_at_3 += 1
                    hits_at_10 += 1
                    logger.info(f"✅ HIT: Handled out-of-scope/unknown correctly")
                else:
                    logger.warning(f"❌ MISS: Expected out-of-scope, got {retrieved_filenames}")
            else:
                if gt_doc in retrieved_filenames[:1]:
                    hits_at_1 += 1
                if gt_doc in retrieved_filenames[:3]:
                    hits_at_3 += 1
                if gt_doc in retrieved_filenames[:10]:
                    hits_at_10 += 1
                    
                if gt_doc in retrieved_filenames[:10]:
                    logger.info(f"✅ HIT: Retrieved {gt_doc} (Rank: {retrieved_filenames.index(gt_doc)+1 if gt_doc in retrieved_filenames else 'N/A'})")
                else:
                    logger.warning(f"❌ MISS: Expected {gt_doc}, got {retrieved_filenames[:3]}")
                
            # Collect context texts for RAGAS — strip metadata tags and truncate each chunk
            node_texts = []
            if hasattr(response, 'source_nodes'):
                for node in response.source_nodes:
                    clean = _strip_metadata_prefix(node.get_content())
                    node_texts.append(_truncate(clean, MAX_CONTEXT_CHUNK_CHARS))
            
            # Append topology context if injected
            extracted_ip = qa_engine.router.extract_ip(query)
            topo_ctx = qa_engine.topology_service.get_topology_context(query, ip_address=extracted_ip)
            if topo_ctx:
                node_texts.append(_truncate("--- NETWORK TOPOLOGY CONTEXT ---\n" + topo_ctx, MAX_CONTEXT_CHUNK_CHARS))
                
            contexts.append(node_texts)
        except Exception as e:
            logger.error(f"Failed query: {e}")
            answers.append("Error")
            contexts.append([])

    logger.info(f"\n--- RETRIEVAL RECALL BENCHMARKS ---")
    logger.info(f"Recall@1:  {hits_at_1}/{total} ({(hits_at_1/total)*100:.1f}%)")
    logger.info(f"Recall@3:  {hits_at_3}/{total} ({(hits_at_3/total)*100:.1f}%)")
    logger.info(f"Recall@10: {hits_at_10}/{total} ({(hits_at_10/total)*100:.1f}%)")

    # Data dictionary compatible with both modern and legacy Ragas columns
    data_dict = {
        "question": questions,
        "user_input": questions,
        "answer": answers,
        "response": answers,
        "contexts": contexts,
        "retrieved_contexts": contexts,
        "reference": references,
        "ground_truth": references,
        "expected_document_name": ground_truths
    }
    
    try:
        eval_dataset = Dataset.from_dict(data_dict)
        logger.info("\nExecuting RAGAS 4-Metric Evaluation (Faithfulness, Answer Relevancy, Context Precision, Context Recall)...")
            
        from openai import OpenAI
        from ragas.llms import llm_factory
        from langchain_huggingface import HuggingFaceEmbeddings as LCHFEmbeddings
        from ragas.embeddings import LangchainEmbeddingsWrapper
        
        # Configure Judge LLM: Google Gemini (high rate limits, 1M TPM) or Groq fallback
        gemini_api_key = os.environ.get("GEMINI_API_KEY")
        if gemini_api_key:
            judge_model = os.environ.get("GEMINI_JUDGE_MODEL", "gemini-3.8-flash")
            logger.info(f"Configuring Ragas Judge LLM: {judge_model} via Google AI Studio API (1M token/min limit)")
            judge_client = OpenAI(
                api_key=gemini_api_key,
                base_url="https://generativelanguage.googleapis.com/v1beta/openai/"
            )
            # Gemini has 1M TPM limit, so 1024 allows full statement decomposition without cutoffs
            ragas_llm = llm_factory(model=judge_model, client=judge_client, max_tokens=1024)
            run_config = RunConfig(max_workers=2, max_retries=5, max_wait=60, timeout=120)
        else:
            judge_model = os.environ.get("GROQ_JUDGE_MODEL", "qwen/qwen3.8-27b")
            logger.info(f"Configuring Ragas Judge LLM: {judge_model} via Groq")
            groq_client = OpenAI(
                api_key=os.environ.get("GROQ_API_KEY"),
                base_url="https://api.groq.com/openai/v1"
            )
            ragas_llm = llm_factory(model=judge_model, client=groq_client, max_tokens=GROQ_MAX_TOKENS)
            run_config = RunConfig(max_workers=1, max_retries=15, max_wait=90, timeout=180)
        
        # Configure embeddings for Answer Relevancy
        lc_emb = LCHFEmbeddings(model_name="all-MiniLM-L6-v2")
        ragas_emb = LangchainEmbeddingsWrapper(lc_emb)
        
        metrics = [
            Faithfulness(),
            AnswerRelevancy(),
            ContextPrecision(),
            ContextRecall()
        ]
        
        result = evaluate(
            eval_dataset,
            metrics=metrics,
            llm=ragas_llm,
            embeddings=ragas_emb,
            run_config=run_config
        )
        
        # ---- Pretty-print the final report ----
        print("\n" + "=" * 64)
        print("       NETRESTORE — RAGAS EVALUATION REPORT")
        print("=" * 64)
        print(f"\n📊 Aggregate Scores:\n{result}\n")
        try:
            import pandas as pd
            pd.set_option('display.max_columns', None)
            pd.set_option('display.width', 1000)
            pd.set_option('display.max_colwidth', 60)
            df = result.to_pandas()
            metric_cols = [c for c in ["faithfulness", "answer_relevancy", "context_precision", "context_recall"] if c in df.columns]
            display_cols = [c for c in ["user_input"] + metric_cols if c in df.columns]
            print("📋 Per-Sample Breakdown:")
            print(df[display_cols].to_string(index=True))
            print()
            # Show averages excluding NaN
            print("📈 Column Averages (excluding failed jobs):")
            for col in metric_cols:
                valid = df[col].dropna()
                if len(valid) > 0:
                    print(f"   {col:25s} = {valid.mean():.4f}  ({len(valid)}/{len(df)} samples scored)")
                else:
                    print(f"   {col:25s} = N/A    (all samples failed — see notes below)")
        except Exception as e:
            logger.warning(f"Could not format DataFrame: {e}")
        
        print("\n" + "=" * 64)
        print("ℹ️  Notes on Groq Free Tier limitations:")
        print("   • OTPM limit = 1000 output tokens/min — may cause 429 retries")
        print("   • TPD limit  = 200k tokens/day — budget ~40k per eval run")
        print(f"   • Text truncated to {MAX_ANSWER_CHARS}/{MAX_REFERENCE_CHARS}/{MAX_CONTEXT_CHUNK_CHARS} chars")
        print("     (answer/reference/context) to fit within token budget")
        print("=" * 64)
        
        return result
    except Exception as e:
        logger.error(f"RAGAS evaluation failed: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    run_evaluation()
