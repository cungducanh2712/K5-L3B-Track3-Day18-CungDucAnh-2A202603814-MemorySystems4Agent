# Báo cáo cá nhân — Day18 Track3: Memory Systems for AI Agent

## Thông tin và cách tái hiện

- **Họ và tên:** Cung Đức Anh
- **MSSV:** `2A202603814`
- **Repo:** `https://github.com/cungducanh2712/K5-L3B-Track3-Day18-CungDucAnh-2A202603814-MemorySystems4Agent` (commit nền trước khi hoàn thiện: `fab9df1`; cập nhật theo commit nộp bài sau khi push)
- **Môi trường thực tế:** Python `3.11.9`, Windows (PowerShell), môi trường ảo `.venv`
- **Lệnh cài đặt và chạy kiểm chứng:**

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r lab/config/requirements.txt
.\.venv\Scripts\python.exe lab/tools/check_frozen.py
.\.venv\Scripts\python.exe lab/tools/test_lab.py lab/tests/autograder -q 2>&1 | Tee-Object lab/results/pytest-core.txt
.\.venv\Scripts\python.exe lab/tools/test_lab.py lab/tests/student -q 2>&1 | Tee-Object lab/results/pytest-student.txt
.\.venv\Scripts\python.exe lab/src/benchmark.py 2>&1 | Tee-Object lab/results/benchmark.txt
.\.venv\Scripts\python.exe lab/tools/test_lab.py -q
```

## Thiết kế CP1–CP3

### Kiến trúc 3 lớp bộ nhớ
1. **Within-session (Short-term):**
   - `BaselineAgent` (`lab/src/agent_baseline.py`) chỉ lưu `SessionState` theo `thread_id` trên RAM (`self.sessions`), không dùng `user_id` để chia sẻ giữa các thread và không tạo `User.md`.
   - `AdvancedAgent` (`lab/src/agent_advanced.py`) lưu các lượt gần nhất của từng thread trong `CompactMemoryManager`.
2. **Persistent Profile (`User.md`):**
   - `UserProfileStore` (`lab/src/memory_store.py`) ánh xạ mỗi `user_id` tới `state/profiles/<safe_user_id>/User.md`.
   - Bảo vệ đường dẫn trong `path_for()`: từ chối `user_id` rỗng hoặc chứa `/`, `\`, `..`, `:` bằng `ValueError`, chuẩn hóa ký tự đặc biệt kèm hash ngắn để tránh va chạm giữa hai user khác nhau, và kiểm tra `candidate.is_relative_to(root_resolved)`.
   - Ghi/đọc file bằng `write_bytes` / `read_bytes` UTF-8 để giữ nguyên LF, đảm bảo `file_size()` khớp chính xác số byte UTF-8 trên cả Windows và Linux.
   - `edit_text()` thay thế đúng 1 lần xuất hiện (`replace(..., 1)`), trả về `False` nếu chuỗi không tồn tại.
   - Định dạng `User.md` lưu dạng key-value có cấu trúc (`- **field**: value`) theo `PROFILE_FIELDS` (`name`, `location`, `profession`, `response_style`, `interests`, `favorite_drink`, `favorite_food`, `pet`).
3. **Compact Memory:**
   - `CompactMemoryManager` (`lab/src/memory_store.py`) giữ tối đa `keep_messages` tin nhắn gần nhất khi tổng token (`summary` + `messages`) vượt `threshold_tokens`.
   - Phần tin nhắn cũ được nén qua `summarize_messages()` kết hợp trích xuất fact ổn định (`pinned_facts`) để không làm mất dữ kiện đầu hội thoại qua nhiều lần nén liên tiếp, đồng thời giới hạn số dòng summary mới để tổng độ dài luôn gọn.

### Bộ đếm token, trích xuất fact và chống nhiễu
- `estimate_tokens(text)`: trả về `0` nếu chuỗi rỗng/chỉ có khoảng trắng; ngược lại trả về `max(1, math.ceil(len(cleaned) / 4))`. Hàm này được dùng thống nhất ở `CompactMemoryManager`, `BaselineAgent`, `AdvancedAgent` và `benchmark.py`.
- `extract_profile_updates(message)`: tách câu bằng `split_sentences()`, bỏ qua câu hỏi (`_is_question`), loại bỏ nhiễu (nơi đi họp, câu đùa, ví dụ cũ, mệnh đề phủ định `"không còn ở..."`, `"không còn làm..."`) và ưu tiên vế khẳng định mới khi có correction (`"chuyển sang..."`, `"thực ra..."`, `"giờ..."`).
- Trong `AdvancedAgent._reply_offline()`, thứ tự xử lý mỗi lượt: trích fact → cập nhật `User.md` → `append` user message vào `CompactMemoryManager` → đo prompt context (`User.md` + `summary` + `recent_messages`, mỗi thành phần đúng 1 lần) → sinh response từ `User.md` → `append` assistant message → cộng `thread_tokens` và `thread_prompt_tokens`.

## Hai bảng benchmark CP4

Kết quả chạy từ `lab/results/benchmark.txt`:

### Standard Benchmark (10 conversations, 101 turns, 14 recall questions)

| Agent    |   Agent tokens only |   Prompt tokens processed |   Cross-session recall |   Response quality |   Memory growth (bytes) |   Compactions |
|----------|---------------------|---------------------------|------------------------|--------------------|-------------------------|---------------|
| Baseline |                2832 |                     12741 |                      0 |             0.5714 |                       0 |             0 |
| Advanced |                2916 |                     22018 |                      1 |             5      |                     412 |             0 |

### Long-Context Stress Benchmark (1 conversation, 16 turns, 3 recall questions)

| Agent    |   Agent tokens only |   Prompt tokens processed |   Cross-session recall |   Response quality |   Memory growth (bytes) |   Compactions |
|----------|---------------------|---------------------------|------------------------|--------------------|-------------------------|---------------|
| Baseline |                2707 |                     22282 |                      0 |                0.5 |                       0 |             0 |
| Advanced |                2713 |                      9575 |                      1 |                5   |                     279 |            18 |

### Định nghĩa phép đo và tính lặp lại
- **Cross-session recall (`recall_points`):** Chuẩn hóa Unicode NFC và `casefold()` trước khi so khớp từng chuỗi trong `expected_contains`. Đủ tất cả = `1.0`, một phần = `0.5`, không có hoặc `expected` rỗng = `0.0`.
- **Response quality (`heuristic_quality`, thang 0–5):**
  $$\text{quality} = \min\big(5.0,\; 3.5 \times \text{recall\_points} + I_{\text{informative}} + I_{\text{concise}}\big)$$
  Trong đó $I_{\text{informative}} = 1.0$ nếu câu trả lời không rỗng và không phải câu báo thiếu thông tin; $I_{\text{concise}} = 0.5$ nếu độ dài nằm trong khoảng $10 \le \text{len} \le 300$ ký tự. Giới hạn: đây là heuristic kiểm tra độ phủ từ khóa và hình thức câu trả lời offline, không đánh giá ngữ nghĩa tự nhiên như LLM/judge thật.
- **Phạm vi cộng token/compact:** `Agent tokens only` cộng ước lượng token của `user + assistant` trên tất cả training threads và recall threads (mỗi câu recall chạy trên 1 thread mới độc lập). `Prompt tokens processed` cộng context thực tế đi vào từng lượt. `Compactions` cộng trên mọi thread của suite. `Memory growth (bytes)` là tổng chênh lệch kích thước `User.md` của các user trong suite.
- **State sạch & đối chiếu hai lần chạy:** Mỗi suite khởi tạo `TemporaryDirectory` riêng qua `dataclasses.replace(config, state_dir=...)` nên không kế thừa state cũ. Chạy `python lab/src/benchmark.py` hai lần liên tiếp cho kết quả giống nhau tuyệt đối ở cả 6 chỉ số.

## Phân tích và test CP5

### Phân tích hành vi và trade-off
- **Recall qua instance mới:** Khi tạo lại `AdvancedAgent` với cùng `state_dir`, `UserProfileStore` đọc lại `User.md` từ đĩa nên recall đạt `1.0000` ở cả Standard và Stress, trong khi `BaselineAgent` quên hoàn toàn khi sang thread recall mới (`0.0000`).
- **Tại sao Advanced tốn prompt token hơn ở hội thoại ngắn (Standard):** Các cuộc hội thoại trong Standard chỉ dài ~10 lượt, chưa vượt `threshold_tokens = 600` (`Compactions = 0`). Do đó `AdvancedAgent` không giảm được lịch sử mà còn phải nạp thêm `User.md` (`412` bytes) ở mỗi lượt, khiến `Prompt tokens processed` tăng từ `12,741` lên `22,018`.
- **Compact thay đổi prompt load ở thread dài (Stress):** Khi hội thoại có 16 lượt rất dài, `AdvancedAgent` kích hoạt nén `18` lần, giữ lại phần recent và summary cô đọng, giúp `Prompt tokens processed` giảm hơn một nửa (`9,575` so với `22,282` của Baseline) mà vẫn giữ recall `1.0000`.
- **Memory growth, rủi ro fact sai và giới hạn offline:** `User.md` tăng lên `412` bytes (Standard) và `279` bytes (Stress). Nếu không có cơ chế ghi đè (correction) hoặc lọc nhiễu, file sẽ phình to và lưu nhầm fact cũ/câu đùa. Ở chiều ngược lại, `summarize_messages` dạng heuristic chỉ giữ các dòng tóm tắt đầu/cuối và fact trích xuất được nên có thể làm rơi chi tiết ngữ cảnh phụ nếu hội thoại quá dài. Ngoài ra, recall so khớp chuỗi (`expected_contains`) chỉ kiểm tra sự có mặt của từ khóa, không tự phát hiện nếu agent trả lời thừa cả giá trị cũ (vì vậy cần test correction kiểm tra phủ định giá trị cũ).

### Test cá nhân và bằng chứng kiểm chứng
- Bốn test trong `lab/tests/student/test_agents.py` đều dùng `tmp_path` độc lập và `force_offline=True`:
  1. `test_user_markdown_read_write_edit`: kiểm tra tạo, đọc, `file_size`, sửa đúng 1 lần xuất hiện, trả `False` khi không thấy chuỗi, và tách biệt 2 user.
  2. `test_compact_trigger`: kiểm tra ngưỡng nén, giữ đúng `keep_messages` gần nhất, bảo toàn fact sớm trong `summary`, và tách biệt thread.
  3. `test_cross_session_recall`: kiểm tra Baseline quên ở thread mới, Advanced nhớ sau khi tạo instance mới, và correction ghi đè nơi ở cũ.
  4. `test_compact_reduces_prompt_load_on_long_thread`: đối chứng `prompt_token_usage` của Advanced nhỏ hơn Baseline trên thread 24 lượt dài.
- **Log đã lưu:** `lab/results/pytest-core.txt` (`27 passed`), `lab/results/pytest-student.txt` (`4 passed`), `lab/results/benchmark.txt`, và toàn bộ suite `test_lab.py -q` (`51 passed`), `check_frozen.py` (`FROZEN OK: 39/39`).
- **Lỗi thực tế đã phát hiện và sửa:**
  1. Trong `extract_profile_updates`, câu `"giờ mình chuyển sang sống ở Huế"` từng bị regex nghề nghiệp bắt nhầm `"sống ở Huế"` làm `profession`; đã sửa bằng cách loại ứng viên bắt đầu bằng `"sống "` / `"ở "` hoặc chứa địa danh đã biết.
  2. Trên Windows, `Path.write_text` mặc định đổi `\n` thành `\r\n`, làm `file_size()` lệch với `len(text.encode("utf-8"))`; đã sửa `UserProfileStore` sang `write_bytes` / `read_bytes` UTF-8 và kiểm chứng lại toàn bộ 51/51 test pass.

## Bonus và tự đánh giá

- **Bonus (B1–B3):** Không thực hiện (tập trung hoàn thiện 100% phần bắt buộc offline).
- **Tự đánh giá phần bắt buộc (100/100):**
  - C1 (5/5), C2 (10/10), C3 (15/15), C4 (10/10), C5 (15/15), C6 (10/10), C7 (10/10), C8 (10/10), C9 (5/5), C10 (10/10).
  - Bonus: 0/10.

## AI, tài liệu tham khảo và khó khăn

- **Công cụ AI hỗ trợ:** Sử dụng Antigravity để rà soát tài liệu đề bài (`docs/contracts.md`, `docs/RUBRIC.md`, `docs/CHECKPOINTS.md`), thiết kế cấu trúc `User.md`, kiểm tra logic trích xuất/nén và đối chiếu log chạy thật.
- **Cách tự kiểm chứng:** Tự đọc lại code ở `lab/src/`, chạy trực tiếp `check_frozen.py`, `pytest` (`autograder` và `student`), chạy `benchmark.py` hai lần để xác nhận tính lặp lại và kiểm tra kết quả từng ca correction/nhiễu.
- **Khó khăn:** Xử lý câu ghép tiếng Việt có cả fact cũ và fact mới (như `"đang ở Đà Nẵng ... dù trước đó có nhắc Huế"`) và đồng bộ byte size giữa Windows CRLF với UTF-8 LF.
