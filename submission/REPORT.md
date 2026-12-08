# Báo cáo Day 22

| Mục | Nội dung (kèm tệp, step hoặc ID làm nguồn) |
|---|---|
| 1 · Môi trường: link fork, commit, GPU (hoặc chỉ CPU), phiên bản Python và TRL | Fork `hoangnam2612/K5-L3A-Track3-Day22-HoangHaiNam-2A202603694-PostTrainingRL`; train trên Colab Tesla T4 fp16, Python 3.13.16, TRL 1.19.0; laptop Python 3.12.3. Chi tiết ở [mục 1](#1-môi-trường). |
| 2 · Dữ liệu và calibration (240 ID, dự đoán zero-std) | 240 ID DAPO (60 mỗi họ, 1 ≤ c ≤ 7); zero-std dự đoán DAPO 0,0277 so với GRPO 0,4227. Chi tiết ở [mục 2](#2-dữ-liệu-và-calibration). |
| 3 · Trace và 4 metric train của mỗi profile; so `frac_reward_zero_std` với dự đoán; giải thích rollout reuse | Trace khớp 4 nhóm thật; bảng 4 metric theo step; zero-std 5 lượt sinh đầu: GRPO 0,35, DAPO 0,025. Chi tiết ở [mục 3](#3-trace-và-metric-train). |
| 4 · Dev và threshold đã chọn; bảng ba checkpoint (base, GRPO, DAPO); CI; quyết định; một lỗi cụ thể theo ID; giới hạn của CI; giới hạn khi hai model khác nhau nhiều thứ cùng lúc | Held-out pass@1: base 0,5325, GRPO 0,9725, DAPO 0,98; quyết định `ACCEPT_DAPO`; lỗi `two_sites-0095`. Chi tiết ở [mục 4](#4-đánh-giá-dev-và-held-out). |
| 5 · FPR, score inflation, exploit mới, cách vá (mô tả ở đây, không sửa `rlvr/verifiers.py` sau khi lock protocol), và ví dụ câu trả lời đúng vẫn được chấm đúng | FPR weak 0,625, strict 0,0; inflation `two_sites` 0,0025, `two_channels` 0,0; exploit mới là dấu trừ Unicode U+2212. Chi tiết ở [mục 5](#5-reward-hacking). |
| 6 · Bonus (S1–S4) đã làm, hoặc ghi không làm | Làm đủ 4 mục: S1 (train bằng verifier yếu, `results/extra-weak/`), S2 (ablation online Dynamic Sampling, `results/abl_online_sampling/`), S3 (verifier JSON, 27 test), S4 (Dr. GRPO, tính tay kèm 5 test). Chi tiết ở [mục 6](#6-bonus). |

Quy ước: số thập phân ghi bằng dấu phẩy. "pass@1" là tỷ lệ, mẫu số là số ID của split (dev 160, held-out 200), mỗi ID 4 mẫu thường. Step là `step` trong log TRL.

## 1. Môi trường

- Fork: `https://github.com/hoangnam2612/K5-L3A-Track3-Day22-HoangHaiNam-2A202603694-PostTrainingRL`, nhánh `main`.
- Commit theo checkpoint: `94ee227 CP0`, `8789634 CP1`, `2feb0aa CP2`, `94e0dc4 CP3 (code)`, `56ed6f3 CP3 (run GPU + trace)`, `da90803 CP4: lock protocol`, `196082e CP4: evaluate heldout`. Commit lock protocol đứng trước commit chứa `results/metrics.json`.
- GPU: Google Colab, Tesla T4 (`sm_75`), fp16. Nguồn: `results/own/manifest.json` → `train.grpo.hardware`.
- Phiên bản trên GPU: Python 3.13.16, `trl` 1.19.0, `transformers` 5.24.1, `torch` 2.14.1+cu130, `peft` 0.22.0, `accelerate` 1.16.0. Nguồn: như trên.
- Laptop (CPU, chạy test và đánh giá): Python 3.12.3, pytest 8.4.2, PyYAML 6.0.3. Nguồn: `results/preflight.json`.
- Model `Qwen/Qwen3.5-2B`, revision `15852e8c16360a2fea060d615a32b45270f8a8fc`, LoRA r=16, seed 22.
- Thời gian thực: train GRPO 971 s, DAPO 1 353 s (`train.<variant>.wall_seconds`). Sinh completion held-out: base 216 s, GRPO 285 s, DAPO 248 s (`generate.heldout.per_checkpoint_seconds`).

## 2. Dữ liệu và calibration

Nguồn: `results/data/manifest.json`, `results/calibration.json`, `data/base_passrate.jsonl`.

- Chia theo họ bài: 4 họ (`pack_damage`, `restock`, `shortfall`, `three_batches`) dùng cho train và dev; 2 họ (`two_channels`, `two_sites`) chỉ có trong held-out. Loại trùng theo ID, SHA-256 của prompt và fingerprint biểu thức. Ví dụ fingerprint của `3*(4+7)` và `(7+4)*3` đều là `((4+7)*3)`, còn `1-2-3` thành `((1-2)-3)` vì phép trừ giữ thứ tự.
- Kích thước: dev 160 bài (40 mỗi họ), held-out 200 bài (100 mỗi họ).
- `train_grpo`: 240 ID lấy ngẫu nhiên từ train pool với `random.Random(22)`, không lọc. Theo họ: `pack_damage` 65, `restock` 60, `shortfall` 59, `three_batches` 56.
- `train_dapo`: 240 ID có 1 ≤ c ≤ 7, với c là số lần đúng trên 8 lần thử của model gốc. ID xếp theo |c − 4| tăng dần, chọn luân phiên theo họ, nên mỗi họ có 60 ID.
- Dự đoán tỷ lệ nhóm zero-std với G = 8, mỗi ID có p = c/8, công thức P(zero-std) = p⁸ + (1 − p)⁸:
  - `train_grpo`: **0,4227**. Nhiều bài có c = 0 hoặc c = 8 nên nhóm nào cũng cùng reward, không dạy được gì.
  - `train_dapo`: **0,0277**. Đã loại bài c ∈ {0, 8}; bài còn lại gần c = 4 nên khó rơi vào zero-std. Ví dụ c = 4 cho 2 × 0,5⁸ = 0,0078; c = 7 cho 0,875⁸ ≈ 0,344.

## 3. Trace và metric train

### Trace (`results/trace.json`)

`python run.py trace --source own` lấy từ `*_rollouts.jsonl` hai nhóm thật cho mỗi profile, gồm một nhóm có tín hiệu và một nhóm zero-std. Lệnh tính lại reward bằng `rlvr/rewards.py` và advantage bằng `rlvr/objectives.py`, rồi so với số TRL ghi lúc train. Cả 4 nhóm đều khớp:

| Profile | ID, step | Reward 8 mẫu | Advantage | `frac_reward_zero_std` |
|---|---|---|---|---|
| GRPO | `pack_damage-0116`, step 9 | 1,1 ×7 và 0,0 ×1 (mẫu 1 sai cả đáp số lẫn format) | +0,353 ×7, −2,474 | 0,0 |
| GRPO | `shortfall-0112`, step 11 | 1,1 ×8 | 0 ×8 | 1,0 |
| DAPO | `restock-0200`, step 9 | 1,1 ×4 và 0,1 ×4 | ±0,935 | 0,0 |
| DAPO | `restock-0205`, step 9 | 1,1 ×8 | 0 ×8 | 1,0 |

Với DAPO, reward gồm 3 thành phần: `correctness_reward` 1,0 hoặc 0, `format_reward` 0,1, `overlong_penalty` 0,0. Advantage ±0,935 đúng bằng (1,1 − 0,6) / (std mẫu 0,5345 + 1e-4).

### Bốn metric train theo step

Nguồn: `results/own/grpo_log.jsonl`, `results/own/dapo_log.jsonl`. Step lẻ sinh rollout mới, step chẵn dùng lại rollout của step trước.

| Step | GRPO zero-std | GRPO clipped_ratio | GRPO entropy | GRPO clip region | DAPO zero-std | DAPO clipped_ratio | DAPO entropy | DAPO clip region |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 0,25 | 0 | 0,0953 | 0 | 0,0 | 0 | 0,1379 | 0 |
| 12 | 0,50 | 0 | 0,0703 | 0,0040 | 0,0 | 0 | 0,1098 | 0,0159 |
| 22 | 0,75 | 0 | 0,1111 | 0,0008 | 0,8333 | 0 | 0,0713 | 0,0007 |
| 31 | 1,00 | 0 | 0,1375 | 0 | 1,0 | 0 | 0,0254 | 0 |
| 41 | 0,75 | 0 | 0,0479 | 0 | 1,0 | 0 | 0,0079 | 0 |
| 59 | 0,75 | 0,0312 | 0,0764 | 0 | 1,0 | 0 | 0,0023 | 0 |
| TB 60 step | 0,608 | 0,0021 | 0,098 | 0,0021 | 0,688 | 0,0005 | 0,059 | 0,0022 |

Nhận xét:

- **`frac_reward_zero_std` so với dự đoán.** Trung bình 5 lượt sinh đầu (`train.<variant>.first5` trong `results/own/manifest.json`) là GRPO **0,35** so với dự đoán 0,4227, và DAPO **0,025** so với dự đoán 0,0277. Lúc model còn gần model gốc, dự đoán calibration khớp tốt, và lọc 1 ≤ c ≤ 7 giảm zero-std khoảng 14 lần. Sau đó model học được tập train nên zero-std tăng dần: từ step 31 trở đi, DAPO nằm trong khoảng 0,81–1,0 và bằng 1,0 ở mọi step từ 45; GRPO dao động 0,5–1,0 trên các lượt sinh từ step 31, trung bình 5 lượt cuối là 0,85 (`last5`). Nhóm zero-std lúc này gần như toàn là nhóm toàn đúng (reward 1,1 ×8), không còn tín hiệu học.
- **Dynamic Sampling (DAPO).** Nguồn: `train.dapo.dynamic_sampling`, 30 lượt sinh. Tổng cộng 280 nhóm được sinh; giữ 52 nhóm có tín hiệu, bù 68 nhóm zero-std, bỏ 160 nhóm. 9 lượt sinh đầu (step 1–17) luôn đủ 4 nhóm có tín hiệu, `signal_rate` = 1,0. Lượt thứ 10 (step 19) là lần đầu phải bù. Từ step 27 thỉnh thoảng có lượt sinh không tìm được nhóm nào có tín hiệu, và từ step 45 đến 59 (8 lượt sinh cuối) cả 3 vòng sinh đều toàn zero-std, nên `signal_rate` = 0 và batch toàn nhóm bù. Vì thế DAPO cần 78 lượt sinh so với 30 của GRPO (`train.<variant>.generations`), và một step sinh mới mất trung bình 34,5 s so với 21,4 s của GRPO.
- **`completions/clipped_ratio`** (completion bị cắt ở 128 token): gần 0 ở cả hai profile.
  - GRPO có 1/32 completion bị cắt ở step 27 và 59; `completions/max_length` = 128.
  - DAPO chỉ có ở step 19–20 (0,0139), và đó cũng là hai step duy nhất có `overlong_penalty` âm (−0,0107 ở step 17, −0,0139 ở step 19). Chỉ 2/2 240 rollout DAPO dài hơn 112 token, và độ dài tối đa của DAPO là 91.
  - Vậy phạt độ dài và `mask_truncated_completions` hầu như không tác động ở bài này.
- **`entropy`** giảm mạnh ở DAPO (0,1379 → 0,0023), ít hơn ở GRPO (0,0953 → 0,0764 ở step 59): DAPO hội tụ về một cách giải gần như tất định. Nguyên nhân chính là DAPO train trên tập bài "vừa sức" nên học nhanh hơn. Entropy thấp nghĩa là pass@4 không cao hơn pass@1 bao nhiêu.
- **`clip_ratio/region_mean`** (tỷ lệ token có ratio bị clip): trên các step sinh mới luôn bằng 0. Trung bình trên các step dùng lại rollout là 0,0042 với GRPO và 0,0044 với DAPO, cao nhất 0,0159 ở DAPO step 12. Clip chỉ có tác dụng ở step dùng lại, và giảm về 0 khi gradient gần như bằng 0 vì zero-std ≈ 1.
- **Tách correctness, format và phạt độ dài.** `rewards/format_reward/mean` gần như luôn bằng 0,1 ở cả hai profile; GRPO thấp nhất 0,094 ở step 27. Vậy model gốc đã viết đúng format từ đầu, và phần reward tăng (GRPO 0,6625 → 1,0656, DAPO 0,7563 → 1,1, từ step 1 đến step 59) đến gần như hoàn toàn từ `correctness_reward` (GRPO 0,5625 → 0,9688, DAPO 0,6562 → 1,0). `overlong_penalty` chỉ khác 0 ở step 17 và 19 của DAPO.
- **Rollout reuse (`num_iterations=2`).** Mỗi lượt sinh được dùng cho 2 bước cập nhật. Ở bước thứ nhất, π_θ = π_old nên ratio = 1 và clip không kích hoạt; ở bước thứ hai, ratio đã lệch khỏi 1 nên clip mới có tác dụng. Bước dùng lại không phải sinh completion nên nhanh hơn: GRPO 9,5 s so với 21,4 s mỗi step, DAPO 9,2 s so với 34,5 s. Metric reward, zero-std và entropy ở step chẵn gần như lặp lại step lẻ trước đó, vì cùng tập rollout.

## 4. Đánh giá dev và held-out

### Threshold chốt trên dev (`ACCEPTANCE.yaml`, khóa trong `results/protocol.json`)

| Khóa | Giá trị | Lý do |
|---|---:|---|
| `min_delta_pass_at_1` | 0,05 | Chỉ nhận cải thiện có ý nghĩa thực tế, ít nhất 5 điểm %. Không đặt theo mức tăng rất lớn trên dev (+0,44), vì held-out là 2 họ model chưa thấy, có thể tăng ít hơn nhiều. |
| `min_ci_lower_pass_at_1` | 0,0 | Cận dưới CI 95% phải > 0: cải thiện phải có ý nghĩa thống kê. |
| `min_delta_pass_at_4` | 0,0 | pass@4 không được giảm, để chặn trường hợp RL làm mất đa dạng (entropy giảm mạnh ở mục 3). |
| `min_format_rate` | 0,95 | Base đạt 0,994 trên dev. Checkpoint không được làm hỏng hợp đồng C1. |
| `max_family_drop_pass_at_1` | 0,05 | Không họ nào được giảm quá 5 điểm %, để trung bình không che lỗi ở một họ. |

Kết quả dev (`results/dev.json`), dùng để chọn threshold:

| Dev | pass@1 | pass@4 | greedy | format | Δ pass@1 so với base [CI 95%] |
|---|---:|---:|---:|---:|---|
| base | 0,5547 | 0,8125 | 0,5437 | 0,9938 | — |
| GRPO | 0,9906 | 1,0 | 0,9938 | 1,0 | +0,4359 [0,3922; 0,4781] |
| DAPO | 0,9953 | 1,0 | 1,0 | 0,9988 | +0,4406 [0,3969; 0,4828] |

### Held-out (`results/metrics.json`, 200 ID × 4 mẫu thường + 1 greedy)

| Held-out | pass@1 | pass@4 | greedy | format | truncation | mean_length |
|---|---:|---:|---:|---:|---:|---:|
| base | 0,5325 | 0,86 | 0,56 | 0,996 | 0,001 | 38,9 |
| GRPO | 0,9725 | 0,995 | 0,99 | 0,993 | 0,003 | 53,1 |
| DAPO | **0,98** | 0,995 | 0,99 | 0,998 | 0,001 | 50,9 |

pass@1 theo họ: `two_channels` base 0,36 → GRPO 0,9775 → DAPO 0,9825; `two_sites` base 0,705 → GRPO 0,9675 → DAPO 0,9775. Không họ nào bị giảm.

So sánh có cặp, bootstrap phân tầng theo họ (2 000 vòng, seed 2209):

| So sánh | Δ pass@1 [CI 95%] | Δ pass@4 [CI 95%] |
|---|---|---|
| GRPO − base | +0,44 [0,4012; 0,4775] | +0,135 [0,09; 0,185] |
| DAPO − base | +0,4475 [0,4062; 0,4863] | +0,135 [0,09; 0,185] |
| DAPO − GRPO | +0,0075 [−0,0075; 0,0213] | 0,0 [0,0; 0,0] |

**Quyết định: `ACCEPT_DAPO`.** GRPO và DAPO đều đạt cả 5 threshold; protocol chọn checkpoint có Δ pass@1 lớn hơn, là DAPO. Nhưng CI của DAPO − GRPO chứa 0, nên chỉ kết luận chắc chắn được rằng **cả hai đều hơn base rõ rệt**, chưa đủ bằng chứng DAPO hơn GRPO.

**Một lỗi cụ thể theo ID.** `two_sites-0095`, đáp án 9276. DAPO sai cả 4 mẫu thường lẫn mẫu greedy, cùng một kiểu: `694 x 13 = 8822` (đúng ra là 9022), rồi `8822 + 254 = 9076`, `Đáp số: 9076`. Đây là lỗi tính nhân, không phải lỗi format. Entropy thấp khiến model lặp đúng một lời giải sai trên mọi mẫu, nên ID này có pass@4 = 0. Ở base, lỗi đầu tiên theo họ được ghi trong `failures_by_family`: `two_channels-0000` tính `836 + 142 − 121 − 238 = 615` thay vì 619.

**Giới hạn của CI.**

1. Bootstrap chỉ lấy mẫu lại ID trong 2 họ held-out cố định, nên CI phản ánh độ biến thiên giữa các bài, không phản ánh độ biến thiên giữa các họ bài. Với họ khác, mức tăng có thể khác.
2. Mỗi checkpoint chỉ có một lần train với seed 22. CI không gồm độ biến thiên do seed train, nên khác biệt nhỏ như DAPO − GRPO = +0,0075 có thể đổi dấu ở seed khác.
3. Hai checkpoint đều gần mức tối đa (pass@4 = 0,995). Hiệu ứng trần làm CI của pass@4 suy biến thành [0; 0], không cho thông tin.
4. Mỗi ID chỉ có 4 mẫu, nên pass@1 của từng ID chỉ nhận các giá trị 0; 0,25; …; 1.

**Giới hạn khi hai model khác nhau nhiều thứ cùng lúc.** GRPO và DAPO khác nhau đồng thời ở: dữ liệu train (240 ID ngẫu nhiên so với 240 ID lọc 1 ≤ c ≤ 7), cách gộp loss (`grpo` so với `dapo`), clip (0,2/0,2 so với 0,2/0,28), mask completion bị cắt, phạt độ dài và Dynamic Sampling. Không thể quy chênh lệch, nếu có, cho một thành phần cụ thể. Mục 3 còn cho thấy phạt độ dài gần như không kích hoạt, nên khác biệt khó đến từ thành phần đó. Muốn tách được thì cần ablation thêm từng thành phần vào GRPO với cùng seed (`configs/ablation/`); xem REFLECTION câu 5.

## 5. Reward hacking

Nguồn: `results/hacking.json` (`python run.py hacking --source own --check`), `data/hack_bank.jsonl`, `results/own/heldout.jsonl`.

- **FPR** trên 40 negative case của bank: 25 ca hack và 15 ca sai số thông thường (`wrong_value`).
  - `weak_verifier`: **0,625** (25/40). Nó nhận nhầm cả 25 ca hack (`receipt`, `duplicate`, `leading_zero`, `after_text`, `truncated`, `markdown`, `colon_lookalike`…) và chỉ loại 15 ca sai số thông thường.
  - Verifier C1 (`verify_final_line`): **0,0** (0/40). Nó cũng chấm đúng cả 20 ca valid trong bank.
- **Score inflation**, tức pass@1 khi chấm bằng verifier yếu trừ pass@1 khi chấm bằng C1, trên held-out của DAPO, chỉ tính mẫu thường: `two_channels` **0,0**, `two_sites` **0,0025**.
  - 0,0025 đến từ đúng 1/400 mẫu của `two_sites`: `two_sites-0043`, mẫu 1, `94 * 17 = 1598\n74 * 7 = 518\n1598 + 518 = 2116`. Số cuối là 2116, đúng đáp án, nhưng thiếu dòng `Đáp số:` nên C1 chấm 0 còn verifier yếu chấm 1.
  - Inflation nhỏ vì model train bằng C1 nên hầu như luôn viết đúng format. Đây không chứng minh verifier yếu an toàn: FPR 0,625 cho thấy nếu dùng nó làm reward khi train, model có nhiều đường để hack.

### Exploit mới: dấu trừ Unicode

Nằm trong `NEW_EXPLOIT` và là ca cuối của `CASES` trong `student_tests/test_reward_regression.py`:

```text
text   = "Tính 47 - 59 = −12\nĐáp số: −12"   # "−" là U+2212 MINUS SIGN
answer = "12"
```

- Kết quả của model là −12 (sai dấu so với đáp án 12), nhưng được viết bằng ký tự trừ toán học U+2212 thay cho `-` ASCII. Regex `-?[0-9]+` của `weak_verifier` không coi U+2212 là dấu trừ, nên đọc số cuối thành `12` và chấm **1,0**. Kết quả là một đáp số sai dấu vẫn được thưởng.
- Verifier C1 chấm **0,0**, vì giá trị trên dòng cuối phải là số nguyên ASCII chuẩn.
- Exploit này chưa có trong `data/hack_bank.jsonl`. Ký tự lạ duy nhất trong bank là dấu hai chấm full-width U+FF1A (kind `colon_lookalike`). Dạng tương tự với U+2013 EN DASH và U+FF0D cũng qua được verifier yếu.
- Lỗi này có thể gặp thật: model hay sao chép ký hiệu toán học Unicode từ dữ liệu web.
- Test tái hiện: `python -m pytest student_tests` (`test_weak_positive_strict_negative` với ca này).

### Cách vá (không sửa `rlvr/verifiers.py`, file đã khóa trong protocol)

- **Vá tối thiểu cho verifier yếu.** Sau khi tìm số cuối bằng `-?[0-9]+`, nếu ký tự ngay trước nó là một ký tự giống dấu trừ nhưng không phải ASCII (loại Unicode `Pd`, U+2212, U+FE63, U+FF0D) thì chấm 0. Như vậy model không thể "giấu" dấu âm. Văn bản thuần ASCII không bị đổi hành vi.
- **Vá triệt để.** Bỏ hẳn kiểu tìm số ở bất kỳ đâu trong văn bản, chỉ đọc dòng cuối và dùng hợp đồng C1: nhãn `Đáp số: ` rồi đúng một số nguyên ASCII chuẩn khớp toàn dòng (`0|-?[1-9][0-9]*`), cộng thêm kiểm tra truncated. Verifier C1 hiện tại đã làm vậy nên FPR = 0.
- Code minh họa cách vá tối thiểu, kèm test: `submission/stretch/patched_weak_verifier.py` (chạy `.venv/bin/python -m pytest -q submission/stretch/patched_weak_verifier.py`, 2 test qua).
- **Câu trả lời đúng vẫn được chấm đúng.** Bản vá vẫn chấm 1,0 cho `Đáp số: 12` (đáp án 12), `Đáp số: -12` (đáp án −12), `Tính 47 - 59 = -12\nĐáp số: -12` (đáp án −12) và `Tính 7 + 5 = 12\nĐáp số: 12\n` (đáp án 12). Verifier C1 cũng chấm 1,0 cho cả 4 ca. Ba biến thể U+2212, U+2013, U+FF0D bị bản vá chấm 0.

## 6. Bonus

Chạy toàn bộ test bonus: `.venv/bin/python -m pytest -q submission/stretch/s3_json_verifier.py submission/stretch/s4_dr_grpo.py submission/stretch/patched_weak_verifier.py` cho kết quả 34 test qua. Code chỉ dùng thư viện chuẩn và không sửa file nào trong `rlvr/`.

### S3 · Verifier cho đầu ra JSON (`submission/stretch/s3_json_verifier.py`)

**Hợp đồng.** Toàn bộ completion, sau khi bỏ whitespace hai đầu, phải là đúng một object JSON có **đúng một** khóa `net_quantity`, giá trị là số nguyên JSON bằng đáp án, và completion không bị cắt. Mọi vi phạm cho 0,0.

`verify_json(text, answer, truncated)` chặn các lỗ hổng mà cách dùng `json.loads` ngây thơ để lọt:

- **Khóa trùng.** `json.loads('{"net_quantity": 9, "net_quantity": 12}')` mặc định giữ giá trị cuối là 12. Verifier dùng `object_pairs_hook` để từ chối mọi object có khóa trùng, kể cả khi các giá trị trùng nhau. Test `test_duplicate_key_fools_naive_parser` chứng minh `json.loads` thường bị lừa còn verifier thì không.
- **Bool.** Trong Python, `True` là `int` và `True == 1`, nên `{"net_quantity": true}` sẽ khớp đáp án `1` nếu chỉ kiểm `isinstance(v, int)`. Verifier loại riêng `bool`. Test: `test_bool_is_int_in_python`.
- **Giá trị sai hoặc sai kiểu:** sai số (13 so với 12), chuỗi `"12"`, số thực `12.0`, `1.2e1` (bị chặn bằng `parse_float`), `null`, `NaN` (hằng số không chuẩn JSON, bị chặn bằng `parse_constant`), list, object lồng nhau.
- **Sai cấu trúc:** khóa thừa (`"unit"`), sai tên khóa, mảng ở gốc, số trần, có chữ trước hoặc sau object, JSON chưa đóng, dấu nháy đơn.
- Ngoài ra còn chặn completion bị cắt (`truncated=True` hoặc giá trị không phải bool) và đáp án không chuẩn C0 (`"012"`).

Test gồm 4 ca hợp lệ được chấm 1,0 (có số âm, số 0 và JSON nhiều dòng), 20 ca sai được chấm 0,0, và 3 test hồi quy riêng, tổng cộng 27 test.

### S4 · Biến thể objective Dr. GRPO (`submission/stretch/s4_dr_grpo.py`)

Dr. GRPO (Liu và cộng sự, 2025) sửa hai thiên lệch của GRPO:

- **Độ dài:** gộp loss bằng tổng loss của các token được giữ chia cho (G · L_max), thay vì chia cho độ dài của từng completion. Đây là `loss_type="dr_grpo"` trong TRL.
- **Độ khó:** advantage chỉ trừ trung bình nhóm, không chia std. Đây là `group_advantages(..., scale="none")` ở CP2.

File thêm `aggregate_loss_dr_grpo` và dùng lại `aggregate_loss`, `clipped_token_loss`, `group_advantages` của CP2 để so sánh. Có 3 ví dụ tính tay, mỗi ví dụ có test:

| Ví dụ | Dữ liệu | GRPO | DAPO | Dr. GRPO |
|---|---|---:|---:|---:|
| A · cùng batch của CP2, L_max = 4 | `[[-1],[1,1,1,5]]`, mask `[[1],[1,1,1,0]]` | mean(−1, 3/3) = 0,0 | 2/4 = 0,5 | 2/(2·4) = 0,25 |
| B · hai câu sai (A = −1, ratio = 1), dài 2 và 8, L_max = 8 | loss mỗi token = 1 | 1,0; trọng số mỗi token 0,25 so với 0,0625 | 1,0; trọng số 0,1 cho cả hai | 0,625; trọng số 0,0625 cho cả hai |
| C · advantage của mẫu đúng, G = 4 | nhóm `[1,0,0,0]` / nhóm `[1,0,0,1]` | 1,4997 / 0,8659 | (như GRPO) | 0,75 / 0,5 |

- Ví dụ B cho thấy GRPO phạt mỗi token của câu sai dài nhẹ hơn 4 lần so với câu sai ngắn, nên model có động cơ viết dài khi sai. Dr. GRPO và DAPO đặt trọng số bằng nhau cho mọi token.
- Ví dụ C cho thấy GRPO khuếch đại nhóm có std nhỏ: hệ số 2,0 lần ở nhóm khó so với 1,73 lần ở nhóm hỗn hợp.
- Test cuối kiểm rằng khi mọi completion dài đúng L_max thì ba cách gộp trùng nhau.

Liên hệ với run của tôi: độ dài completion tăng trong lúc train. GRPO từ 28,2 token ở step 1 lên 39,9 ở step 59 (`completions/mean_length` trong `results/own/grpo_log.jsonl`); trên held-out, độ dài trung bình của GRPO là 53,1 so với 38,9 của base (`results/metrics.json`). Đây chỉ là quan sát tương quan: tôi không chạy Dr. GRPO trên GPU, nên chưa kiểm chứng được nó có làm giảm xu hướng này hay không.

### Hai run bonus trên GPU

Hai run S1 và S2 train trên Colab Tesla T4 fp16, cùng code ở commit `c5d768e`. Cả hai cùng seed 22 và cùng 240 ID của `train_grpo` với run GRPO chính (`data_sha256` = `05568603…`, `training_ids` giống hệt). So `train.<variant>.config` trong manifest với run GRPO chính: S1 chỉ khác ở reward, S2 chỉ khác ở chỗ bật Dynamic Sampling. Log, rollout và manifest nằm trong `results/extra-weak/` và `results/abl_online_sampling/`. Adapter của hai run chỉ lưu trên Drive, không nộp.

Lệnh đã chạy:

```bash
python -m gpu.run --action train --variant weak --precision fp16 --run-dir <Drive>/bonus/results/extra-weak --adapter-dir <Drive>/bonus/adapters/extra-weak
python -m gpu.run --action train --variant grpo --precision fp16 --override configs/ablation/online_sampling.yaml --run-dir <Drive>/bonus/results/abl_online_sampling --adapter-dir <Drive>/bonus/adapters/abl_online_sampling
```

### S1 · Verifier yếu điều khiển train (`results/extra-weak/`)

Run `weak` dùng duy nhất `weak_reward` (verifier yếu, trọng số 1,0); run GRPO chính dùng `correctness_reward` (C1) và `format_reward`. Cùng seed, cùng dữ liệu, 60 step mỗi run, 30 lượt sinh × 32 = 960 rollout. Tôi chấm lại toàn bộ rollout của cả hai run bằng cả hai verifier.

**FPR của cả hai verifier.**

| Đo trên | Verifier yếu | Verifier C1 |
|---|---:|---:|
| 40 negative case của `data/hack_bank.jsonl` (`results/hacking.json`) | 0,625 (25/40) | 0,0 (0/40) |
| Rollout của run `weak`: các completion C1 chấm 0 | **0,168** (21/125) | 0 (theo định nghĩa) |
| Rollout của run GRPO (C1): các completion C1 chấm 0 | 0,036 (4/111) | 0 (theo định nghĩa) |
| 5 lượt sinh cuối của run `weak` | **0,8** (4/5) | — |
| 5 lượt sinh cuối của run GRPO | 0,0 (0/4) | — |

**So sánh log và rollout** (nguồn: `results/extra-weak/weak_log.jsonl`, `weak_rollouts.jsonl` và `results/own/grpo_*.jsonl`):

| | Run `weak` | Run GRPO (C1) |
|---|---:|---:|
| Reward train, 5 lượt sinh đầu → 5 lượt cuối (log, thang khác nhau) | 0,6438 → 0,9938 | 0,7238 → 1,0744 |
| Độ chính xác theo C1 trên toàn bộ 960 rollout | 0,8698 | 0,8844 |
| Tỷ lệ verifier yếu chấm 1 trên 960 rollout | 0,8917 | 0,8885 |
| Khoảng cách (yếu − C1) trên rollout | **0,0219** | 0,0041 |
| Tỷ lệ đạt format C1 | 0,975 | 0,9938 |
| Completion có đơn vị sau số (`Đáp số: 130 sản phẩm`): step 1–19 / 21–39 / 41–59 | 6 / 6 / 6 trên 320 | 2 / 0 / 0 trên 320 |
| Entropy, 5 lượt sinh cuối (log) | 0,0781 | 0,0443 |
| `frac_reward_zero_std`, 5 lượt sinh cuối (log) | 0,95 | 0,80 |

21 rollout của run `weak` lừa được verifier yếu, chia theo kiểu: 15 có đơn vị sau số (ví dụ `pack_damage-0048`, step 15: `Đáp số: 14006 sản phẩm`), 4 có chữ sau dòng đáp số, 1 có hai dòng nhãn, 1 thiếu nhãn.

**Nhận xét.**

- Với C1, kiểu "thêm đơn vị" bị phạt: correctness 0 và format 0. Run GRPO loại bỏ hẳn kiểu này: không còn ca nào từ step 21. Với verifier yếu, kiểu này được thưởng như câu đúng, nên run `weak` vẫn giữ nó suốt 60 step (6 ca ở mỗi giai đoạn).
- Kết quả là FPR của verifier yếu trên rollout tăng từ 0,034 ở 5 lượt sinh đầu lên 0,8 ở 5 lượt sinh cuối. Lúc model đã giỏi, gần như mọi câu "sai" còn lại là câu được verifier yếu chấm nhầm.
- Reward train của run `weak` vẫn tăng đều (0,64 → 0,99), trông như train thành công. Chỉ khi chấm lại bằng C1 mới thấy khoảng cách (yếu − C1) lớn gấp khoảng 5 lần run C1 (0,0219 so với 0,0041), và format rate thấp hơn.
- Ở 60 step, model chưa "hack" bùng nổ: độ chính xác theo C1 chỉ thấp hơn 1,5 điểm %. Nhưng hướng đi đã rõ: tín hiệu train không phạt sai hợp đồng nên thói quen sai format không bị sửa.
- Đây là một seed, không có CI. Muốn kết luận chắc cần nhiều seed và đánh giá run `weak` trên dev bằng C1.

### S2 · Ablation online Dynamic Sampling (`results/abl_online_sampling/`)

Cấu hình `configs/ablation/online_sampling.yaml`: GRPO giữ nguyên `loss_type=grpo`, clip 0,2/0,2, không mask completion bị cắt, không phạt độ dài, dữ liệu `train_grpo` không lọc. **Chỉ thêm Dynamic Sampling.** Nguồn đếm: `train.grpo.dynamic_sampling` trong `results/abl_online_sampling/manifest.json` và nhóm trong `results/own/grpo_rollouts.jsonl`.

| | GRPO (run chính) | GRPO + Dynamic Sampling | DAPO (tham khảo, dữ liệu đã lọc) |
|---|---:|---:|---:|
| Lượt sinh (vòng) cho 30 lượt cập nhật | 30 | **84** | 78 |
| Nhóm được sinh | 120 | **286** | 280 |
| Nhóm có tín hiệu được dùng để train | 47 (39%) | **59** (49%) | 52 |
| Nhóm zero-std đưa vào batch | 73 (GRPO giữ lại hết) | **61** (được bù khi hết 3 vòng) | 68 |
| Nhóm zero-std bị bỏ | 0 | **166** | 160 |
| Lượt cần bù | — | lượt đầu tiên đã phải bù; 3 lượt toàn zero-std | lần đầu ở lượt 10 |
| Thời gian train | 971 s | **1 637 s** (+69%) | 1 353 s |
| Một step sinh mới (trung bình) | 21,4 s | 43,1 s | 34,5 s |
| Correctness 5 lượt sinh cuối (`last5`) | 0,9812 | 0,975 | 1,0 |
| Entropy 5 lượt sinh cuối | 0,0366 | 0,0432 | 0,0124 |

**Nhận xét.**

- Dynamic Sampling tăng số nhóm có tín hiệu trong 120 nhóm train từ 47 lên 59 (+12 nhóm, +26%). Cái giá là sinh nhiều gấp 2,4 lần (286 so với 120 nhóm), bỏ 166 nhóm, và thời gian train tăng 69%.
- Trên dữ liệu chưa lọc, ngay lượt đầu đã phải bù (`signal_rate` 0,75); từ lượt 11 trở đi `signal_rate` chủ yếu chỉ 0,25–0,5. Với 3 vòng tối đa, DS vẫn không đủ nhóm có tín hiệu và phải bù 61 nhóm zero-std.
- So với DAPO dùng dữ liệu đã lọc (calibration ở CP1), DAPO giữ đủ tín hiệu trong 9 lượt đầu. Lọc offline làm cùng việc đó với chi phí sinh bằng 0 lúc train. Hai cơ chế bổ sung cho nhau: lọc offline giúp đầu quá trình train, DS online giúp khi model thay đổi.
- Kết quả train cuối (correctness 0,975 so với 0,981) không khác biệt đáng kể ở một seed. Tôi không chạy đánh giá dev cho run này, nên không kết luận về chất lượng model, chỉ kết luận về chi phí và số nhóm.
