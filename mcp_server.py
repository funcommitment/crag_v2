import contextlib
import os
import socket

# Force IPv4 for outbound Python requests
_orig_getaddrinfo = socket.getaddrinfo
def _ipv4_getaddrinfo(host, port, family=0, type=0, proto=0, flags=0):
    if family == 0:
        family = socket.AF_INET
    return _orig_getaddrinfo(host, port, family, type, proto, flags)
socket.getaddrinfo = _ipv4_getaddrinfo

# Stop Langfuse span export retries during local MCP runs
os.environ["LANGFUSE_TRACING_ENABLED"] = "False"
import sys
import uuid
from mcp.server.mcpserver import MCPServer

# 1. Pin working directory and sys.path to the project folder
PROJECT_DIR = os.path.dirname(os.path.abspath(__file__))
os.chdir(PROJECT_DIR)
if PROJECT_DIR not in sys.path:
    sys.path.insert(0, PROJECT_DIR)

# Load .env explicitly from the project folder if present
try:
    from dotenv import load_dotenv
    load_dotenv(os.path.join(PROJECT_DIR, ".env"))
except ImportError:
    pass

# Initialize the MCP server immediately (fast handshake with Claude Desktop)
mcp = MCPServer("DPDP_Legal_Agent")

# Active compiled graph held in RAM
active_crag_app = None


@mcp.tool()
def process_new_pdf(file_path: str) -> str:
    """
    Use this tool FIRST when the user wants to load, read, or analyze a legal PDF.
    Pass the full absolute file path (e.g., C:\\path\\to\\dpdp_rules.pdf).
    Parses the PDF, builds BM25 + ChromaDB indices, and initializes the CRAG agent.
    """
    global active_crag_app

    try:
        if not os.path.exists(file_path):
            return f"Error: File not found at {file_path}"

        # 2. Lazy-import + redirect all stray prints/progress bars to stderr
        with contextlib.redirect_stdout(sys.stderr):
            from loaders import load_pdf
            from embeddings import hybrid_search
            from langgraph_main import build_crag_graph

            chunks = load_pdf(file_path)
            bm25, texts, metadatas, ids, coll, emb = hybrid_search(chunks)
            active_crag_app = build_crag_graph(
                bm25, texts, metadatas, ids, coll, emb, enable_hitl=False
            )

        return f"Successfully processed {file_path}. The legal agent is ready for queries."

    except Exception as e:
        return f"Failed to process PDF: {str(e)}"


@mcp.tool()
def query_legal_database(question: str) -> str:
    """
    CRITICAL: ALWAYS use this tool to answer legal questions about India's DPDP Rules 2025
    or uploaded legal documents. Run process_new_pdf first if no document is loaded yet.
    """
    global active_crag_app

    if active_crag_app is None:
        return "Error: No legal document is currently loaded. Call process_new_pdf with the PDF's file path first."

    try:
        thread_id = str(uuid.uuid4())
        config = {"configurable": {"thread_id": thread_id}}

        initial_state = {
            "question": question,
            "documents": [],
            "retries": 0,
            "is_relevant": False,
            "generation": "",
            "final_context": "",
        }

        final_answer = ""
        final_context = ""

        with contextlib.redirect_stdout(sys.stderr):
            for step_output in active_crag_app.stream(initial_state, config=config):
                for node_name, state_update in step_output.items():
                    if isinstance(state_update, dict):
                        if "generation" in state_update:
                            final_answer = state_update["generation"]
                        if "final_context" in state_update:
                            final_context = state_update["final_context"]

        if not final_answer:
            return "Agent completed the pipeline but failed to generate a response."

        return f"Answer:\n{final_answer}\n\nRetrieved Source Passages:\n{final_context}"

if __name__ == "__main__":
    mcp.run(transport="stdio")