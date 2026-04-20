# app.py
# Giao dien Streamlit cho Agent Tuyen Sinh CMC University

import subprocess
import sys
import threading
import tempfile
import logging
import streamlit as st
from pathlib import Path
from typing import Optional

from config import APP_TITLE, APP_ICON, APP_DESCRIPTION, DATA_DIR, LOG_FORMAT, LOG_LEVEL
from src.engine.chatbot import ChatbotEngine
from src.llm.response_builder import format_for_display
from src.rag.ingest import get_ingest_status

logging.basicConfig(level=LOG_LEVEL, format=LOG_FORMAT)
logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Page config & Custom CSS
# ---------------------------------------------------------------------------

st.set_page_config(
    page_title=APP_TITLE,
    page_icon=APP_ICON,
    layout="wide",
    initial_sidebar_state="expanded",
)

# Professional UI styling
st.markdown("""
<style>
/* --- Global --- */
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');

.stApp {
    font-family: 'Inter', sans-serif;
}

/* --- Header --- */
.agent-header {
    background: linear-gradient(135deg, #1a1a2e 0%, #16213e 50%, #0f3460 100%);
    padding: 1.5rem 2rem;
    border-radius: 16px;
    margin-bottom: 1.5rem;
    color: white;
    box-shadow: 0 4px 20px rgba(0,0,0,0.15);
}
.agent-header h1 {
    font-size: 1.8rem;
    font-weight: 700;
    margin: 0;
    color: white;
}
.agent-header p {
    color: #94a3b8;
    margin: 0.3rem 0 0 0;
    font-size: 0.95rem;
}
.agent-badge {
    display: inline-block;
    background: linear-gradient(135deg, #00d2ff, #3a7bd5);
    color: white;
    padding: 0.2rem 0.75rem;
    border-radius: 20px;
    font-size: 0.75rem;
    font-weight: 600;
    letter-spacing: 0.5px;
    text-transform: uppercase;
    margin-left: 0.5rem;
    vertical-align: middle;
}

/* --- Tool badges --- */
.tool-badges {
    display: flex;
    flex-wrap: wrap;
    gap: 0.4rem;
    margin-top: 0.75rem;
}
.tool-badge {
    background: rgba(255,255,255,0.1);
    border: 1px solid rgba(255,255,255,0.15);
    color: #e0e7ff;
    padding: 0.2rem 0.6rem;
    border-radius: 8px;
    font-size: 0.7rem;
    font-weight: 500;
}

/* --- Status indicator --- */
.status-dot {
    display: inline-block;
    width: 8px;
    height: 8px;
    border-radius: 50%;
    margin-right: 6px;
    animation: pulse 2s ease-in-out infinite;
}
.status-dot.green { background: #22c55e; }
.status-dot.yellow { background: #eab308; }
.status-dot.red { background: #ef4444; }
@keyframes pulse {
    0%, 100% { opacity: 1; }
    50% { opacity: 0.5; }
}

/* --- Agent thinking indicator --- */
.agent-thinking {
    display: flex;
    align-items: center;
    gap: 0.5rem;
    padding: 0.75rem 1rem;
    background: linear-gradient(135deg, #1e293b, #334155);
    border-radius: 12px;
    margin: 0.5rem 0;
    color: #94a3b8;
    font-size: 0.85rem;
}
.agent-thinking .dots {
    display: flex;
    gap: 3px;
}
.agent-thinking .dot {
    width: 6px;
    height: 6px;
    background: #3b82f6;
    border-radius: 50%;
    animation: bounce 1.4s ease-in-out infinite;
}
.agent-thinking .dot:nth-child(2) { animation-delay: 0.2s; }
.agent-thinking .dot:nth-child(3) { animation-delay: 0.4s; }
@keyframes bounce {
    0%, 80%, 100% { transform: translateY(0); }
    40% { transform: translateY(-6px); }
}

/* --- Suggested questions --- */
.suggest-container {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(200px, 1fr));
    gap: 0.5rem;
    margin: 1rem 0;
}

/* --- Sidebar polish --- */
[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #0f172a 0%, #1e293b 100%);
}
[data-testid="stSidebar"] * {
    color: #e2e8f0 !important;
}
[data-testid="stSidebar"] .stMetric label {
    color: #94a3b8 !important;
}

/* --- Stop button --- */
.stop-btn {
    position: fixed;
    bottom: 80px;
    right: 30px;
    z-index: 1000;
    background: #ef4444;
    color: white;
    border: none;
    padding: 0.5rem 1.2rem;
    border-radius: 25px;
    font-size: 0.85rem;
    font-weight: 600;
    cursor: pointer;
    box-shadow: 0 4px 15px rgba(239,68,68,0.4);
    display: flex;
    align-items: center;
    gap: 0.4rem;
}
.stop-btn:hover { background: #dc2626; }
.stop-icon {
    width: 12px;
    height: 12px;
    background: white;
    border-radius: 2px;
}
</style>
""", unsafe_allow_html=True)

# ---------------------------------------------------------------------------
# Load engine
# ---------------------------------------------------------------------------

@st.cache_resource(show_spinner="🔄 Đang khởi tạo Agent...")
def get_engine() -> ChatbotEngine:
    engine = ChatbotEngine()
    engine.initialize()
    return engine


# ---------------------------------------------------------------------------
# Ingest background
# ---------------------------------------------------------------------------

def _run_ingest_subprocess(force: bool = False) -> None:
    st.session_state["ingest_running"] = True
    st.session_state["ingest_result"] = None
    cmd = [sys.executable, "ingest.py"]
    if force:
        cmd.append("--force")
    try:
        result = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8")
        if result.returncode == 0:
            st.session_state["ingest_result"] = {"success": True, "message": "Ingest hoàn tất. Nhấn 'Tải lại index' để áp dụng."}
        else:
            st.session_state["ingest_result"] = {"success": False, "message": f"Ingest thất bại:\n{result.stderr[-500:]}"}
    except Exception as e:
        st.session_state["ingest_result"] = {"success": False, "message": f"Lỗi: {e}"}
    finally:
        st.session_state["ingest_running"] = False


def start_ingest_background(force: bool = False) -> None:
    try:
        from streamlit.runtime.scriptrunner import add_script_run_ctx
    except ImportError:
        add_script_run_ctx = None
    t = threading.Thread(target=_run_ingest_subprocess, args=(force,), daemon=True)
    if add_script_run_ctx:
        add_script_run_ctx(t)
    t.start()


# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------

AGENT_TOOLS = [
    ("🔍", "RAG Search"),
    ("📊", "So sánh ngành"),
    ("📝", "OCR"),
    ("🎯", "Tính điểm"),
    ("🎓", "Danh sách ngành"),
    ("💰", "Học bổng"),
    ("📅", "Lịch tuyển sinh"),
]


def render_sidebar(engine: ChatbotEngine) -> None:
    with st.sidebar:
        st.markdown(f"### {APP_ICON} {APP_TITLE}")
        st.caption("AI Agent hỗ trợ tư vấn tuyển sinh")
        st.divider()

        # System status
        st.markdown("##### ⚙️ Trạng thái hệ thống")
        status = get_ingest_status()

        if engine.is_ready():
            stats = engine.get_index_stats()
            st.markdown('<span class="status-dot green"></span> **Sẵn sàng**', unsafe_allow_html=True)
            col1, col2 = st.columns(2)
            col1.metric("Vectors", f"{stats.get('total_chunks', 0):,}")
            col2.metric("Files", status["total_indexed_files"])
        else:
            st.markdown('<span class="status-dot red"></span> **Chưa khởi tạo**', unsafe_allow_html=True)
            st.info("Chạy `python ingest.py` trước khi sử dụng")

        if status["has_unindexed"] and engine.is_ready():
            st.warning(f"📁 {len(status['unindexed_files'])} file chưa index")

        st.divider()

        # Agent tools list
        st.markdown("##### 🛠️ Agent Tools")
        tool_text = " ".join([f"`{icon} {name}`" for icon, name in AGENT_TOOLS])
        st.markdown(tool_text, unsafe_allow_html=True)

        st.divider()

        # User profile
        st.markdown("##### 👤 Hồ sơ người dùng")
        profile = engine.get_profile_summary()
        if profile == "Chua co thong tin ca nhan.":
            st.caption("Tự động nhận diện qua cuộc hội thoại.")
        else:
            st.info(profile)

        if st.button("🗑️ Xóa hồ sơ", use_container_width=True):
            engine.reset_profile()
            st.rerun()

        st.divider()

        # Document management
        st.markdown("##### 📄 Quản lý tài liệu")
        uploaded_files = st.file_uploader(
            "Thêm PDF hoặc TXT", type=["pdf", "txt"],
            accept_multiple_files=True,
            help="File sẽ được lưu vào data/ rồi index.",
        )

        if uploaded_files:
            DATA_DIR.mkdir(parents=True, exist_ok=True)
            saved = []
            for uf in uploaded_files:
                (DATA_DIR / uf.name).write_bytes(uf.read())
                saved.append(uf.name)
            st.success(f"✅ {', '.join(saved)}")

        ingest_running = st.session_state.get("ingest_running", False)

        col1, col2 = st.columns(2)
        with col1:
            if st.button("📥 Ingest mới", use_container_width=True, disabled=ingest_running):
                start_ingest_background(force=False)
                st.rerun()
        with col2:
            if st.button("🔄 Re-index", use_container_width=True, disabled=ingest_running):
                start_ingest_background(force=True)
                st.rerun()

        ingest_result = st.session_state.get("ingest_result")
        if ingest_running:
            st.info("⏳ Đang xử lý tài liệu...")
        elif ingest_result:
            if ingest_result["success"]:
                st.success(ingest_result["message"])
                if st.button("🔄 Tải lại index", use_container_width=True):
                    get_engine.clear()
                    st.session_state["ingest_result"] = None
                    st.rerun()
            else:
                st.error(ingest_result["message"])

        st.divider()

        if st.button("🆕 Cuộc hội thoại mới", use_container_width=True, type="primary"):
            engine.clear_session()
            st.session_state["messages"] = []
            st.session_state["is_generating"] = False
            st.rerun()


# ---------------------------------------------------------------------------
# Setup guide (no index)
# ---------------------------------------------------------------------------

def render_setup_guide() -> None:
    st.markdown("""
    <div class="agent-header">
        <h1>⚠️ Chưa có index</h1>
        <p>Agent cần dữ liệu để hoạt động. Vui lòng chạy lệnh ingest.</p>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("""
```bash
# Bước 1: Đặt file PDF/TXT vào thư mục data/
# Bước 2: Chạy indexing
python ingest.py

# Bước 3: Khởi động lại app
streamlit run app.py
```
    """)


# ---------------------------------------------------------------------------
# Agent Header
# ---------------------------------------------------------------------------

def render_agent_header():
    tools_html = "".join([
        f'<span class="tool-badge">{icon} {name}</span>'
        for icon, name in AGENT_TOOLS
    ])

    st.markdown(f"""
    <div class="agent-header">
        <h1>{APP_ICON} CMC University Admission Agent <span class="agent-badge">AI Agent</span></h1>
        <p>Hệ thống Agent AI hỗ trợ tư vấn tuyển sinh — Trang bị RAG, Memory, và 7 Tools chuyên biệt</p>
        <div class="tool-badges">{tools_html}</div>
    </div>
    """, unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# Suggested questions
# ---------------------------------------------------------------------------

SUGGESTED_QUESTIONS = [
    "Điểm chuẩn trúng tuyển đợt 1 năm 2023 là bao nhiêu?",
    "Các phương thức xét tuyển năm 2025?",
    "Học phí các ngành như thế nào?",
    "So sánh ngành CNTT và KHMT",
    "Có những chính sách học bổng nào?",
]


def render_suggestions() -> Optional[str]:
    if st.session_state.get("messages"):
        return None

    st.markdown("#### 💡 Câu hỏi gợi ý")
    cols = st.columns(len(SUGGESTED_QUESTIONS))
    for i, (col, q) in enumerate(zip(cols, SUGGESTED_QUESTIONS)):
        with col:
            if st.button(q, key=f"suggest_{i}", use_container_width=True):
                return q
    return None


# ---------------------------------------------------------------------------
# Helper: save uploaded image
# ---------------------------------------------------------------------------

def _save_uploaded_image(uploaded_file) -> str:
    suffix = Path(uploaded_file.name).suffix or ".jpg"
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix, dir=tempfile.gettempdir()) as tmp:
        tmp.write(uploaded_file.getvalue())
        return tmp.name


# ---------------------------------------------------------------------------
# Chat area
# ---------------------------------------------------------------------------

def render_chat_area(engine: ChatbotEngine) -> None:
    if "messages" not in st.session_state:
        st.session_state["messages"] = []
    if "is_generating" not in st.session_state:
        st.session_state["is_generating"] = False
    if "stop_requested" not in st.session_state:
        st.session_state["stop_requested"] = False

    # Render message history
    for msg in st.session_state["messages"]:
        with st.chat_message(msg["role"], avatar="🤖" if msg["role"] == "assistant" else "👤"):
            if msg.get("image_name"):
                st.caption(f"📎 Ảnh: {msg['image_name']}")
            st.markdown(msg["content"])
            if msg.get("warnings"):
                for w in msg["warnings"]:
                    st.info(w, icon="ℹ️")

    # Image upload
    ocr_image = st.file_uploader(
        "📸 Upload ảnh học bạ / bảng điểm (rồi nhập câu hỏi bên dưới)",
        type=["jpg", "jpeg", "png", "bmp", "tiff"],
        key="ocr_uploader",
    )

    send_only_image = False
    if ocr_image:
        st.info("📷 Ảnh đã sẵn sàng! Gõ câu hỏi bên dưới hoặc gửi ảnh trực tiếp.")
        send_only_image = st.button("📤 Phân tích ảnh ngay", type="primary")

    # Chat input — show stop button when generating
    if st.session_state["is_generating"]:
        if st.button("⏹️ Dừng sinh câu trả lời", type="primary", use_container_width=True):
            st.session_state["stop_requested"] = True
            st.session_state["is_generating"] = False

    prompt = st.chat_input(
        "Nhập câu hỏi tuyển sinh..." if not st.session_state["is_generating"] else "⏳ Agent đang trả lời...",
        disabled=st.session_state["is_generating"],
    )

    # --- Handle OCR + question ---
    if (prompt and ocr_image) or send_only_image:
        st.session_state["is_generating"] = True
        st.session_state["stop_requested"] = False
        tmp_path = _save_uploaded_image(ocr_image)
        user_question = prompt if prompt else "Hãy đọc và phân tích nội dung ảnh này."

        with st.chat_message("user", avatar="👤"):
            st.caption(f"📎 Ảnh: {ocr_image.name}")
            st.markdown(user_question)

        st.session_state["messages"].append({
            "role": "user", "content": user_question,
            "image_name": ocr_image.name, "warnings": [],
        })

        with st.chat_message("assistant", avatar="🤖"):
            # Agent thinking indicator
            thinking = st.empty()
            thinking.markdown("""
            <div class="agent-thinking">
                <span>🔧 Agent đang gọi tool OCR...</span>
                <div class="dots"><div class="dot"></div><div class="dot"></div><div class="dot"></div></div>
            </div>
            """, unsafe_allow_html=True)

            try:
                ocr_result, stream_gen = engine.chat_with_image_streaming(
                    image_path=tmp_path, question=user_question,
                )
                thinking.empty()

                if not ocr_result.get("success"):
                    st.warning(f"⚠️ OCR lỗi: {ocr_result.get('error', 'Unknown')}")

                placeholder = st.empty()
                full_text = ""
                for token in stream_gen:
                    if st.session_state.get("stop_requested"):
                        break
                    full_text += token
                    placeholder.markdown(full_text + " ▌")
                placeholder.markdown(full_text)

                engine.memory.add_assistant_message(message=full_text, question=user_question)
                st.session_state["messages"].append({
                    "role": "assistant", "content": full_text, "warnings": [],
                })

            except Exception as e:
                thinking.empty()
                err_msg = f"❌ Lỗi: {e}"
                st.error(err_msg)
                st.session_state["messages"].append({
                    "role": "assistant", "content": err_msg, "warnings": [],
                })

        st.session_state["is_generating"] = False
        try:
            Path(tmp_path).unlink()
        except OSError:
            pass
        st.rerun()

    # --- Handle text-only question ---
    elif prompt and not ocr_image:
        st.session_state["is_generating"] = True
        st.session_state["stop_requested"] = False

        with st.chat_message("user", avatar="👤"):
            st.markdown(prompt)
        st.session_state["messages"].append({
            "role": "user", "content": prompt, "warnings": [],
        })

        with st.chat_message("assistant", avatar="🤖"):
            # Agent thinking indicator
            thinking = st.empty()
            thinking.markdown("""
            <div class="agent-thinking">
                <span>🧠 Agent đang xử lý...</span>
                <div class="dots"><div class="dot"></div><div class="dot"></div><div class="dot"></div></div>
            </div>
            """, unsafe_allow_html=True)

            placeholder = st.empty()
            full_text = ""

            try:
                stream_gen, retrieved_chunks = engine.chat_streaming(prompt)
                thinking.empty()

                for token in stream_gen:
                    if st.session_state.get("stop_requested"):
                        break
                    full_text += token
                    placeholder.markdown(full_text + " ▌")
                placeholder.markdown(full_text)

                response = engine.finalize_streaming_response(
                    full_text=full_text,
                    retrieved_chunks=retrieved_chunks,
                    question=prompt,
                )

                extra = format_for_display(response)[len(full_text):]
                if extra.strip():
                    st.markdown(extra)

                for warning in response.warnings:
                    st.info(warning, icon="ℹ️")

                st.session_state["messages"].append({
                    "role": "assistant",
                    "content": format_for_display(response),
                    "warnings": response.warnings,
                })

            except RuntimeError as e:
                thinking.empty()
                err_msg = f"❌ Lỗi: {e}"
                placeholder.error(err_msg)
                st.session_state["messages"].append({
                    "role": "assistant", "content": err_msg, "warnings": [],
                })

        st.session_state["is_generating"] = False


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    engine = get_engine()
    render_sidebar(engine)

    if not engine.is_ready():
        render_setup_guide()
        return

    render_agent_header()

    suggested = render_suggestions()
    if suggested:
        st.session_state.setdefault("messages", [])
        try:
            response = engine.chat(suggested)
            st.session_state["messages"].append({"role": "user", "content": suggested})
            st.session_state["messages"].append({
                "role": "assistant",
                "content": format_for_display(response),
                "warnings": response.warnings,
            })
        except Exception as e:
            st.session_state["messages"] = [
                {"role": "user", "content": suggested},
                {"role": "assistant", "content": f"Lỗi: {e}", "warnings": []},
            ]
        st.rerun()

    render_chat_area(engine)


if __name__ == "__main__":
    main()
