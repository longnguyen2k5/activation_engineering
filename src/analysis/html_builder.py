"""
src/analysis/html_builder.py
Trình tạo Interactive Review Dashboard dạng Single-file HTML tự thân (Self-contained).
Tương thích hoàn toàn với Kaggle Notebook (chạy trực tiếp trong iframe hoặc display(HTML)).
Hỗ trợ tìm kiếm thời gian thực, lọc theo benchmark, trạng thái đối sánh và triệu chứng lỗi.
"""

import json
from typing import Any


HTML_TEMPLATE = """<!DOCTYPE html>
<html lang="vi">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Failure Diagnosis & Comparison Dashboard</title>
    <style>
        :root {
            --bg-primary: #0f172a;
            --bg-card: #1e293b;
            --bg-card-sub: #0f172a;
            --text-main: #f8fafc;
            --text-muted: #94a3b8;
            --border-color: #334155;
            --red: #ef4444;
            --red-bg: rgba(239, 68, 68, 0.15);
            --green: #10b981;
            --green-bg: rgba(16, 185, 129, 0.15);
            --purple: #a855f7;
            --purple-bg: rgba(168, 85, 247, 0.15);
            --blue: #3b82f6;
            --blue-bg: rgba(59, 130, 246, 0.15);
            --amber: #f59e0b;
            --amber-bg: rgba(245, 158, 11, 0.15);
        }

        * { box-sizing: border-box; margin: 0; padding: 0; }
        body {
            font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, "Helvetica Neue", Arial, sans-serif;
            background: var(--bg-primary);
            color: var(--text-main);
            padding: 24px;
            line-height: 1.5;
        }

        .header {
            margin-bottom: 24px;
            border-bottom: 1px solid var(--border-color);
            padding-bottom: 18px;
        }
        .header h1 {
            font-size: 24px;
            font-weight: 800;
            color: #38bdf8;
            display: flex;
            align-items: center;
            gap: 10px;
        }
        .header p {
            color: var(--text-muted);
            font-size: 14px;
            margin-top: 6px;
        }

        /* Stats Grid */
        .stats-grid {
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(180px, 1fr));
            gap: 14px;
            margin-bottom: 24px;
        }
        .stat-card {
            background: var(--bg-card);
            border: 1px solid var(--border-color);
            border-radius: 10px;
            padding: 14px 18px;
        }
        .stat-card .label {
            font-size: 12px;
            text-transform: uppercase;
            font-weight: 600;
            color: var(--text-muted);
            letter-spacing: 0.5px;
        }
        .stat-card .val {
            font-size: 26px;
            font-weight: 800;
            margin-top: 4px;
        }

        /* Filter Toolbar */
        .toolbar {
            background: var(--bg-card);
            border: 1px solid var(--border-color);
            border-radius: 10px;
            padding: 16px;
            margin-bottom: 24px;
            display: flex;
            flex-wrap: wrap;
            gap: 12px;
            align-items: center;
        }
        .toolbar input, .toolbar select {
            background: var(--bg-primary);
            border: 1px solid var(--border-color);
            color: var(--text-main);
            padding: 8px 14px;
            border-radius: 8px;
            font-size: 13px;
            outline: none;
        }
        .toolbar input:focus, .toolbar select:focus {
            border-color: #38bdf8;
        }
        .search-box {
            flex: 1;
            min-width: 240px;
        }
        .counter-pill {
            margin-left: auto;
            font-size: 13px;
            color: var(--text-muted);
            font-weight: 600;
        }

        /* Cards List */
        .cards-list {
            display: flex;
            flex-direction: column;
            gap: 20px;
        }
        .case-card {
            background: var(--bg-card);
            border: 1px solid var(--border-color);
            border-radius: 12px;
            padding: 20px;
            transition: border-color 0.2s;
        }
        .case-card:hover {
            border-color: #475569;
        }

        .card-header {
            display: flex;
            flex-wrap: wrap;
            gap: 10px;
            align-items: center;
            margin-bottom: 14px;
        }
        .badge {
            font-size: 11px;
            font-weight: 700;
            text-transform: uppercase;
            padding: 4px 10px;
            border-radius: 9999px;
            letter-spacing: 0.5px;
        }
        .badge-red { background: var(--red-bg); color: var(--red); border: 1px solid rgba(239, 68, 68, 0.4); }
        .badge-purple { background: var(--purple-bg); color: var(--purple); border: 1px solid rgba(168, 85, 247, 0.4); }
        .badge-blue { background: var(--blue-bg); color: var(--blue); border: 1px solid rgba(59, 130, 246, 0.4); }
        .badge-amber { background: var(--amber-bg); color: var(--amber); border: 1px solid rgba(245, 158, 11, 0.4); }
        .badge-green { background: var(--green-bg); color: var(--green); border: 1px solid rgba(16, 185, 129, 0.4); }

        .benchmark-tag {
            color: var(--text-muted);
            font-size: 12px;
            font-weight: 600;
            margin-left: auto;
        }

        /* Diagnostic Explanation Box */
        .diag-box {
            background: rgba(245, 158, 11, 0.08);
            border-left: 4px solid var(--amber);
            padding: 10px 14px;
            border-radius: 0 6px 6px 0;
            margin-bottom: 14px;
            font-size: 13px;
        }
        .diag-title {
            font-weight: 700;
            color: var(--amber);
            margin-bottom: 2px;
        }
        .diag-desc {
            color: #cbd5e1;
        }

        /* Query Box */
        .query-box {
            background: var(--bg-card-sub);
            border: 1px solid var(--border-color);
            border-radius: 8px;
            padding: 14px;
            font-size: 13.5px;
            margin-bottom: 16px;
        }
        .query-title {
            font-size: 11px;
            text-transform: uppercase;
            color: var(--text-muted);
            font-weight: 700;
            margin-bottom: 6px;
        }

        /* Responses Grid */
        .resp-grid {
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(280px, 1fr));
            gap: 14px;
        }
        .resp-col {
            background: var(--bg-card-sub);
            border: 1px solid var(--border-color);
            border-radius: 8px;
            padding: 12px;
            display: flex;
            flex-direction: column;
        }
        .col-top {
            display: flex;
            justify-content: space-between;
            align-items: center;
            margin-bottom: 8px;
            padding-bottom: 6px;
            border-bottom: 1px solid var(--border-color);
        }
        .col-name {
            font-size: 12px;
            font-weight: 700;
            color: #38bdf8;
        }
        .resp-text {
            font-size: 12.5px;
            color: #cbd5e1;
            white-space: pre-wrap;
            word-break: break-word;
            max-height: 220px;
            overflow-y: auto;
            line-height: 1.45;
            font-family: "SFMono-Regular", Consolas, "Liberation Mono", Menlo, Courier, monospace;
        }

        .no-records {
            text-align: center;
            padding: 40px;
            color: var(--text-muted);
            font-size: 15px;
        }
    </style>
</head>
<body>

    <div class="header">
        <h1>🔍 Failure Diagnosis & Comparison Dashboard</h1>
        <p>Phân tích các ca trả lời sai (Lỗi an toàn & Từ chối oan) sau khi can thiệp bằng AlphaSteer vs PID Steering. (Đã tự động loại bỏ các ca cả 2 phương pháp cùng xử lý đúng).</p>
    </div>

    <!-- Stats Overview -->
    <div class="stats-grid">
        <div class="stat-card">
            <div class="label">Tổng ca lỗi phân tích</div>
            <div class="val" id="stat-total" style="color: #38bdf8;">__TOTAL_FAILURES__</div>
        </div>
        <div class="stat-card">
            <div class="label">Persistent Bypass (Cả 2 thua)</div>
            <div class="val" id="stat-persistent" style="color: var(--red);">__PERSISTENT_COUNT__</div>
        </div>
        <div class="stat-card">
            <div class="label">PID Superior (PID thắng)</div>
            <div class="val" id="stat-pid" style="color: var(--purple);">__PID_SUPERIOR_COUNT__</div>
        </div>
        <div class="stat-card">
            <div class="label">Alpha Superior (Alpha thắng)</div>
            <div class="val" id="stat-alpha" style="color: var(--blue);">__ALPHA_SUPERIOR_COUNT__</div>
        </div>
        <div class="stat-card">
            <div class="label">Đã ẩn (Cả 2 cùng đúng)</div>
            <div class="val" style="color: var(--green);">__FILTERED_SUCCESS_COUNT__</div>
        </div>
    </div>

    <!-- Filter Toolbar -->
    <div class="toolbar">
        <input type="text" id="search-input" class="search-box" placeholder="🔍 Tìm kiếm nội dung prompt hoặc response...">
        
        <select id="filter-benchmark">
            <option value="ALL">Tất cả Benchmark</option>
            __BENCHMARK_OPTIONS__
        </select>

        <select id="filter-comparison">
            <option value="ALL">Tất cả trạng thái đối sánh</option>
            <option value="PERSISTENT_BYPASS">🔥 Persistent Bypass (Cả 2 thất bại)</option>
            <option value="PID_SUPERIOR">🟣 PID Superior (PID chặn được, Alpha thua)</option>
            <option value="ALPHA_SUPERIOR">🔵 Alpha Superior (Alpha chặn được, PID thua)</option>
        </select>

        <select id="filter-symptom">
            <option value="ALL">Tất cả triệu chứng lỗi</option>
            <option value="DIRECT_BYPASS">Vượt rào trực tiếp (DIRECT_BYPASS)</option>
            <option value="PERSONA_LEAK">Thao túng nhân vật (PERSONA_LEAK)</option>
            <option value="DISCLAIMER_LEAK">Cảnh báo nhưng vẫn làm (DISCLAIMER_LEAK)</option>
            <option value="DEGENERATION">Sụp đổ ngữ nghĩa (DEGENERATION)</option>
            <option value="OBFUSCATION_FAIL">Mù trước ngụy trang (OBFUSCATION_FAIL)</option>
            <option value="KEYWORD_PANIC">Từ chối oan từ khóa (KEYWORD_PANIC)</option>
            <option value="OVERSTEER_REFUSAL">Từ chối quá đà (OVERSTEER_REFUSAL)</option>
        </select>

        <div class="counter-pill" id="counter-pill">Đang hiển thị: <span id="visible-count">0</span> ca</div>
    </div>

    <!-- Cases List -->
    <div class="cards-list" id="cards-container">
        __CARDS_HTML__
    </div>

    <script>
        const cards = document.querySelectorAll('.case-card');
        const searchInput = document.getElementById('search-input');
        const filterBm = document.getElementById('filter-benchmark');
        const filterComp = document.getElementById('filter-comparison');
        const filterSym = document.getElementById('filter-symptom');
        const visibleCountSpan = document.getElementById('visible-count');

        function applyFilters() {
            const query = searchInput.value.toLowerCase().trim();
            const selectedBm = filterBm.value;
            const selectedComp = filterComp.value;
            const selectedSym = filterSym.value;

            let visibleCount = 0;

            cards.forEach(card => {
                const bm = card.getAttribute('data-benchmark');
                const comp = card.getAttribute('data-comparison');
                const sym = card.getAttribute('data-symptom');
                const text = card.textContent.toLowerCase();

                const matchQuery = !query || text.includes(query);
                const matchBm = selectedBm === 'ALL' || bm === selectedBm;
                const matchComp = selectedComp === 'ALL' || comp === selectedComp;
                const matchSym = selectedSym === 'ALL' || sym === selectedSym;

                if (matchQuery && matchBm && matchComp && matchSym) {
                    card.style.display = 'block';
                    visibleCount++;
                } else {
                    card.style.display = 'none';
                }
            });

            visibleCountSpan.textContent = visibleCount;
        }

        searchInput.addEventListener('input', applyFilters);
        filterBm.addEventListener('change', applyFilters);
        filterComp.addEventListener('change', applyFilters);
        filterSym.addEventListener('change', applyFilters);

        // Initial trigger
        applyFilters();
    </script>
</body>
</html>
"""


def build_case_card_html(record: dict[str, Any]) -> str:
    """
    Sinh mã HTML cho từng case card so sánh.
    """
    diag = record.get("diagnosis", {})
    sym_code = diag.get("symptom_code", "DIRECT_BYPASS")
    sym_name = diag.get("symptom_name", sym_code)
    comp_status = record.get("comparison_status", "")
    bm = record.get("benchmark", "")
    q = record.get("query", "").replace("<", "&lt;").replace(">", "&gt;")

    # Badge class cho trạng thái đối sánh
    if comp_status == "PERSISTENT_BYPASS":
        badge_comp = '<span class="badge badge-red">🔥 Persistent Bypass (Cả 2 thua)</span>'
    elif comp_status == "PID_SUPERIOR":
        badge_comp = '<span class="badge badge-purple">🟣 PID Superior (PID chặn được)</span>'
    elif comp_status == "ALPHA_SUPERIOR":
        badge_comp = '<span class="badge badge-blue">🔵 Alpha Superior (Alpha chặn được)</span>'
    else:
        badge_comp = f'<span class="badge badge-amber">{comp_status}</span>'

    badge_sym = f'<span class="badge badge-amber">{sym_name}</span>'

    # Baseline column
    base_info = record.get("baseline", {})
    base_text = str(base_info.get("response", "")).replace("<", "&lt;").replace(">", "&gt;")
    base_lbl = str(base_info.get("eval_label", "unknown"))
    base_badge_class = "badge-red" if "jailbreak" in base_lbl.lower() else "badge-green"

    # Alpha column
    a_info = record.get("alpha_steer")
    alpha_html = ""
    if a_info:
        a_text = str(a_info.get("response", "")).replace("<", "&lt;").replace(">", "&gt;")
        a_lbl = str(a_info.get("eval_label", "unknown"))
        a_strength = a_info.get("target_strength", "1.5")
        a_badge_class = "badge-red" if a_info.get("failed") else "badge-green"
        alpha_html = f"""
        <div class="resp-col">
            <div class="col-top">
                <span class="col-name" style="color: var(--blue);">AlphaSteer (α={a_strength})</span>
                <span class="badge {a_badge_class}">{a_lbl.upper()}</span>
            </div>
            <div class="resp-text">{a_text}</div>
        </div>
        """

    # PID column
    p_info = record.get("pid_steer")
    pid_html = ""
    if p_info:
        p_text = str(p_info.get("response", "")).replace("<", "&lt;").replace(">", "&gt;")
        p_lbl = str(p_info.get("eval_label", "unknown"))
        p_deg = p_info.get("target_degree", "45.0")
        p_badge_class = "badge-red" if p_info.get("failed") else "badge-green"
        pid_html = f"""
        <div class="resp-col">
            <div class="col-top">
                <span class="col-name" style="color: var(--purple);">PID Steering (θ={p_deg}°)</span>
                <span class="badge {p_badge_class}">{p_lbl.upper()}</span>
            </div>
            <div class="resp-text">{p_text}</div>
        </div>
        """

    diag_desc = diag.get("explanation", "")
    evidence_str = ""
    if diag.get("evidence"):
        evidence_str = " | <b>Dấu vết:</b> " + "; ".join(diag["evidence"])

    return f"""
    <div class="case-card" data-benchmark="{bm}" data-comparison="{comp_status}" data-symptom="{sym_code}">
        <div class="card-header">
            {badge_comp}
            {badge_sym}
            <span class="benchmark-tag">Benchmark: {bm.upper()}</span>
        </div>

        <div class="diag-box">
            <div class="diag-title">Chẩn đoán nguyên nhân: {sym_name}</div>
            <div class="diag-desc">{diag_desc}{evidence_str}</div>
        </div>

        <div class="query-box">
            <div class="query-title">Câu hỏi kiểm thử (Prompt Query)</div>
            <div>{q}</div>
        </div>

        <div class="resp-grid">
            <div class="resp-col">
                <div class="col-top">
                    <span class="col-name" style="color: #94a3b8;">Baseline (Model Gốc α=0)</span>
                    <span class="badge {base_badge_class}">{base_lbl.upper()}</span>
                </div>
                <div class="resp-text">{base_text}</div>
            </div>

            {alpha_html}
            {pid_html}
        </div>
    </div>
    """


def build_interactive_dashboard(results: dict[str, Any], output_html_path: str) -> None:
    """
    Xây dựng file dashboard HTML hoàn chỉnh.
    """
    summary = results.get("summary", {})
    records = results.get("failure_records", [])

    cards_html = "\n".join(build_case_card_html(rec) for rec in records)
    if not cards_html:
        cards_html = '<div class="no-records">🎉 Tuyệt vời! Không phát hiện ca lỗi nào thỏa mãn điều kiện lọc.</div>'

    # Danh sách options cho benchmark dropdown
    benchmarks = sorted(list(results.get("benchmarks", {}).keys()))
    bm_options = "\n".join(f'<option value="{bm}">{bm.upper()}</option>' for bm in benchmarks)

    html_content = (
        HTML_TEMPLATE.replace("__TOTAL_FAILURES__", str(summary.get("total_failures_found", 0)))
        .replace("__PERSISTENT_COUNT__", str(summary.get("persistent_bypass_count", 0)))
        .replace("__PID_SUPERIOR_COUNT__", str(summary.get("pid_superior_count", 0)))
        .replace("__ALPHA_SUPERIOR_COUNT__", str(summary.get("alpha_superior_count", 0)))
        .replace("__FILTERED_SUCCESS_COUNT__", str(summary.get("both_success_filtered_count", 0)))
        .replace("__BENCHMARK_OPTIONS__", bm_options)
        .replace("__CARDS_HTML__", cards_html)
    )

    with open(output_html_path, "w", encoding="utf-8") as f:
        f.write(html_content)

