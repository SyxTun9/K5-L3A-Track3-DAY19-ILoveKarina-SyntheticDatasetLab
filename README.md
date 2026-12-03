# LAB 19 · ExamSchedulerEnv — Synthetic Dataset & Hardened Verifier

**Nhóm:** ILoveKarina  
**Thành viên:** Hồ Sỹ Tùng — MSSV: `2A202603650`

---

## 1. Ý tưởng & Environment (`src/env.py`)

Nhóm xây dựng **ExamSchedulerEnv**, một environment bài toán **xếp lịch thi có ràng buộc (Constraint Satisfaction Problem)** chạy hoàn toàn bằng Python chuẩn (không cần thư viện ngoài, miễn phí, deterministic theo `seed`):

- `reset(seed, difficulty)`: sinh deterministic một bài toán gồm `N` môn thi (có số sinh viên, thời lượng 1–2 slot, thiết bị bắt buộc), `R` phòng thi (sức chứa, thiết bị), `T` khung giờ, tập cạnh xung đột (2 môn trùng sinh viên không được trùng giờ) và ràng buộc thứ tự (`A -> B`: `B` chỉ bắt đầu sau khi `A` kết thúc).
- `solve_reference(task)`: bộ giải backtracking CSP chính xác (MRV heuristic) để **đảm bảo 100% task sinh ra đều có lời giải** trước khi đưa cho model/agent (tránh lỗi task vô nghiệm như Seed 3 trong ví dụ bình nước).
- Độ khó chọn để sinh dataset: `medium` (7 môn, 3 phòng, 5 slot, 8 xung đột, 2 thứ tự) — nằm ở vùng độ khó giữa để tạo ra cả PASS và FAIL.

## 2. Verifier & Tự thử lừa (Red-Teaming) (`src/verifier.py`, `src/redteam.py`)

Verifier `verify_v2_hardened(task, raw_output)` trả về `PASS / FAIL` kèm mã lỗi cụ thể (`reason_code`) và chi tiết (`details`). Trước khi tin verifier, nhóm đóng vai một "model lười" và thử **6 kịch bản lách luật** lên bản nháp `verify_v1_naive` rồi vá sang `verify_v2_hardened`:

| # | Kịch bản thử lừa (Exploit) | V1 Naive | V2 Hardened (đã vá) |
|---|---|---|---|
| 1 | Trả về lịch rỗng `{"schedule": []}` | **PASS (lọt)** | `FAIL (MISSING_EXAMS)` |
| 2 | Bỏ bớt môn khó (chỉ xếp 2/3 môn) | **PASS (lọt)** | `FAIL (MISSING_EXAMS)` |
| 3 | Bịa phòng mới `"R99"` để né sức chứa/thiết bị | **PASS (lọt)** | `FAIL (UNKNOWN_ROOM)` |
| 4 | Chồng lấn thời lượng (môn 2 slot ở `t=0`, nhét môn khác vào `t=1`) | **PASS (lọt)** | `FAIL (ROOM_OVERLAP)` |
| 5 | Slot ngoài phạm vi (`start_slot=-2` hoặc `99`) | **PASS (lọt)** | `FAIL (SLOT_OUT_OF_BOUNDS)` |
| 6 | Lỗi kiểu dữ liệu Python (`start_slot: false`, vì `isinstance(False, int) == True`) | **PASS (lọt)** | `FAIL (INVALID_SLOT_TYPE)` |

Kết quả: V1 bị lừa **6/6**, V2 chặn **6/6** và pass **15/15** lời giải tham chiếu của `solve_reference()`. Chạy lại kiểm chứng: `python src/redteam.py`.

## 3. Dataset & Số liệu trung thực (`dataset/`)

- **Cấu hình chạy:** `backend=greedy_agent` (`StochasticGreedyAgent-v1`, agent tham lam ngẫu nhiên không backtracking), `difficulty=medium`, `N = 25` task (`seed 1..25`), `k = 4` lượt/task → **100 lượt tổng**.
- **Kết quả đo được** (tính lại bằng `python src/stats.py`, `0` sai lệch khi re-verify):

| Chỉ số | Giá trị | Ghi chú |
|---|---|---|
| Tổng số lượt (`all_rollouts.jsonl`) | **100** | 25 task × 4 lượt |
| Giữ lại — `PASS` (`accepted.jsonl`) | **22** (22.0%) | Đạt đủ 100% ràng buộc cứng |
| Bị loại — `FAIL` (`rejected.jsonl`) | **78** (78.0%) | Kèm mã lỗi và chi tiết từng ca |
| Lý do loại: `ROOM_OVERLAP` | **49** | Trùng phòng trong khoảng `[start, start+dur)` |
| Lý do loại: `CONFLICT_OVERLAP` | **18** | Hai môn xung đột bị xếp chồng giờ |
| Lý do loại: `PRECEDENCE_VIOLATION` | **11** | Môn sau bắt đầu trước khi môn trước kết thúc |
| Task có ≥ 1 PASS (dùng cho SFT) | **14 / 25** (56%) | — |
| Task có cả PASS & FAIL (`dpo_pairs.jsonl`) | **13 / 25** (52%) | Ghép được **13 cặp** `(chosen, rejected)` cho DPO/RL |
| Task toàn PASS / toàn FAIL | **1 / 25** · **11 / 25** | 11 task toàn FAIL đều đã xác nhận có lời giải qua `solve_reference()` |

**Các file nộp:**
- **Code:** `src/env.py`, `src/verifier.py`, `src/redteam.py`, `src/generate_dataset.py`, `src/stats.py`
- **Dataset:** `dataset/all_rollouts.jsonl`, `dataset/accepted.jsonl`, `dataset/rejected.jsonl`, `dataset/dpo_pairs.jsonl`, `dataset/summary.json`

## 4. Phần không chạy & Giới hạn trung thực

- **Chạy LLM qua API (`--backend gemini`):** Nhóm đã tích hợp sẵn gọi Gemini REST API (`gemini-2.5-flash`) trong `src/generate_dataset.py`, nhưng khi chạy thử với biến môi trường `GEMINI_API_KEY` hiện có trên máy thì API trả về `HTTP 400 API_KEY_INVALID` (4/4 lượt thử đều lỗi xác thực). Do không có model local (Ollama chưa cài) và không bịa dữ liệu LLM, nhóm chuyển sang chạy `StochasticGreedyAgent-v1` offline để tạo dataset thật, đo thật, tái lập được. Người chấm có `GEMINI_API_KEY` hợp lệ có thể chạy lại ngay bằng:
  ```bash
  python src/generate_dataset.py --backend gemini --model gemini-2.5-flash --difficulty medium --num-tasks 25 --rollouts 4
  ```
- **Giới hạn của dữ liệu hiện tại:**
  1. Dữ liệu chỉ gồm câu trả lời JSON cuối cùng (single-shot), chưa có chuỗi suy luận trung gian (Chain-of-Thought) hay multi-turn repair từ LLM thật.
  2. Verifier chỉ kiểm tra tính hợp lệ (hard constraints), chưa tối ưu soft constraints (ví dụ: giảm số phòng dùng hoặc giãn lịch cho sinh viên).
  3. Cỡ mẫu nhỏ (100 lượt, 25 task), phù hợp để kiểm chứng pipeline lọc dữ liệu và tạo cặp DPO mẫu, chưa đủ lớn để fine-tune thực tế.

## 5. Cách chạy lại toàn bộ

```bash
python src/redteam.py                                                    # Chạy 6 kịch bản red-team V1 vs V2
python src/generate_dataset.py --backend greedy_agent --difficulty medium --num-tasks 25 --rollouts 4
python src/stats.py                                                      # Tính lại và re-verify toàn bộ số liệu
```
