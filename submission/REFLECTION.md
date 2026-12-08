# Phản tư (reflection) Day 22

| Câu hỏi | Trả lời |
|---|---|
| 1 · Với p̂ = 0,95 và G = 8, xác suất một nhóm là zero-std bằng bao nhiêu, và gradient của nhóm đó bằng bao nhiêu khi beta = 0 (không có KL penalty)? So với `frac_reward_zero_std` khi có log từ run GPU. | Xem [câu 1](#câu-1). P = 0,95⁸ + 0,05⁸ ≈ **0,6634**; gradient của nhóm zero-std bằng **0**. GRPO 5 lượt sinh cuối: correctness 0,98, zero-std đo được 0,85, dự đoán 0,851. |
| 2 · Điểm tăng chủ yếu nhờ đúng format hay nhờ tính đúng hơn? Tính accuracy chỉ trên các completion đạt format C1, tức P(đúng \| đạt C1), và trích kết quả nếu có run GPU. | Xem [câu 2](#câu-2). Nhờ **tính đúng hơn**. Trên held-out, P(đúng \| đạt C1) của base là 0,5352, GRPO 0,9811, DAPO 0,9825; format rate của base đã là 0,996. |
| 3 · Vì sao xếp hạng checkpoint theo pass@1 và theo pass@4 có thể khác nhau? Liên hệ entropy và bảng checkpoint khi có run GPU. | Xem [câu 3](#câu-3). pass@4 thưởng cho sự đa dạng; entropy thấp làm khoảng cách pass@4 − pass@1 co lại (base 0,3275, DAPO 0,015 trên held-out). |
| 4 · CI 95% DAPO − GRPO chứa 0 hay không khi có run? Xấp xỉ sai số chuẩn (standard error) với 200 bài và nêu giả định để ước lượng cỡ mẫu cho 3 điểm phần trăm. | Xem [câu 4](#câu-4). **Có chứa 0**: [−0,0075; 0,0213]. SE ≈ 0,0073 (có cặp). Cần khoảng 92 bài nếu ghép cặp và độ lệch giữ như hiện tại, khoảng 4 400 bài nếu không ghép cặp. |
| 5 · Dữ liệu, loss, clip, mask và reward cùng đổi. Có thể kết luận đến đâu và phép đối chứng kế tiếp trên dev là gì? | Xem [câu 5](#câu-5). Chỉ kết luận được "cả gói DAPO và GRPO đều hơn base"; phép đối chứng kế tiếp là ablation thêm từng thành phần vào GRPO, cùng seed, nhiều seed. |
| 6 · Nếu dùng verifier yếu để chấm reward khi train, metric nào báo động? Vì sao reward train tăng chưa đủ để kết luận? | Xem [câu 6](#câu-6). Báo động khi khoảng cách reward yếu và chặt tăng, format rate C1 giảm, FPR cao (0,625 trên bank). Reward train là chính thứ đang được tối ưu, nên tăng không có nghĩa là đúng hơn. |
| 7 · Với tác vụ thực tế nào nên chọn RLVR, SFT hoặc DPO? Nêu tín hiệu có thể thu, theo slide 92 bài giảng Day 22. | Xem [câu 7](#câu-7). RLVR khi có verifier tự động; SFT khi có lời giải mẫu hoặc model gốc chưa bao giờ đúng; DPO khi chỉ có so sánh sở thích theo cặp. |
| Khai báo AI · Công cụ, phần việc đã dùng, cách kiểm lại hoặc ghi không dùng | Xem [khai báo AI](#khai-báo-ai). Dùng Claude Code (model Claude Opus 5.5). |

## Câu 1

- Với G = 8 lượt Bernoulli độc lập có p̂ = 0,95, nhóm zero-std khi cả 8 lượt cùng đúng hoặc cùng sai: P = 0,95⁸ + 0,05⁸ = 0,66342 + 3,9·10⁻¹¹ ≈ **0,6634**. Đây cũng là giá trị `zero_std_prob(0.95, 8)` trong `rlvr/data.py`.
- **Gradient bằng 0.** Mọi reward trong nhóm bằng nhau, nên r_i − mean = 0 và advantage A_i = 0 với mọi i (`group_advantages` trả 0 khi std ≤ 1e-8). Surrogate loss của mỗi token là −min(ratio·0, clip(ratio)·0) = 0. Với beta = 0 không có hạng KL kéo về model tham chiếu, nên gradient của nhóm đúng bằng 0: nhóm đó chỉ tốn compute sinh rollout mà không dạy được gì.
- **So với log GPU.**
  - 5 lượt sinh cuối của GRPO có correctness trung bình 0,98125 (`results/own/manifest.json` → `train.grpo.last5.correctness`). Dự đoán zero-std nếu coi mọi bài có cùng p = 0,98125 là 0,98125⁸ ≈ 0,859; log đo được `last5.frac_reward_zero_std` = **0,85**, rất khớp.
  - Với DAPO, correctness lên 1,0 và zero-std lên 1,0 từ step 45 (`results/own/dapo_log.jsonl`).
  - Ngược lại, lúc mới train, các bài DAPO đã được lọc nên zero-std chỉ 0,025 (`first5`), so với dự đoán calibration 0,0277.
  - Giả định "cùng p cho mọi bài" chỉ là xấp xỉ: thực tế mỗi bài một p, và vì f(p) = p⁸ + (1 − p)⁸ lồi, trung bình của f(p) lớn hơn f của trung bình p.

## Câu 2

Tính trên các mẫu thường (không greedy) bằng `verify_final_line` và `parse_final_line`, nguồn `results/own/{dev,heldout}.jsonl`:

| Split · checkpoint | Mẫu | Đạt C1 | Đúng | P(đúng \| đạt C1) |
|---|---:|---:|---:|---:|
| dev · base | 640 | 635 | 355 | 0,5591 |
| dev · GRPO | 640 | 640 | 634 | 0,9906 |
| dev · DAPO | 640 | 639 | 637 | 0,9969 |
| held-out · base | 800 | 796 | 426 | 0,5352 |
| held-out · GRPO | 800 | 793 | 778 | 0,9811 |
| held-out · DAPO | 800 | 798 | 784 | 0,9825 |

- Điểm tăng đến từ **tính đúng hơn**, không phải từ format. Model gốc đã đạt C1 ở 796/800 mẫu held-out (format rate 0,996), nên phần tăng nhờ format tối đa chỉ khoảng 0,5 điểm %. Trong khi đó, P(đúng | đạt C1) tăng từ 0,535 lên 0,98, tức khoảng +45 điểm %.
- Log train cũng cho thấy điều này: `rewards/format_reward/mean` gần như luôn bằng 0,1 ngay từ step 1, còn `rewards/correctness_reward/mean` tăng từ 0,5625 lên 0,9688 (GRPO, step 1 → 59).
- Lỗi còn lại của DAPO trên held-out chủ yếu là lỗi tính, ví dụ `two_sites-0095`: `694 x 13 = 8822`.

## Câu 3

- pass@1 đo xác suất một mẫu đúng; pass@4 đo xác suất ít nhất 1 trong 4 mẫu đúng. Vì vậy pass@4 thưởng cho sự đa dạng. Một model entropy cao, mỗi lần sinh một kiểu khác nhau, có thể có pass@1 thấp nhưng pass@4 cao. Một model entropy thấp, lần nào cũng ra cùng một lời giải, có pass@4 ≈ pass@1. Khi RL làm "sắc" phân phối (mode-seeking), pass@1 tăng nhưng pass@k với k lớn có thể không tăng, thậm chí thua base. Do đó xếp hạng theo hai metric có thể đảo nhau.
- **Số liệu của run.**
  - Held-out base có pass@1 0,5325 và pass@4 0,86 (khoảng cách 0,3275); DAPO có 0,98 và 0,995 (khoảng cách 0,015).
  - Entropy của DAPO giảm từ 0,1379 (step 1) xuống 0,0023 (step 59); GRPO từ 0,0953 xuống 0,0764 (`results/own/*_log.jsonl`).
  - Hệ quả thấy ở `two_sites-0095`: DAPO lặp đúng một lời giải sai ở cả 4 mẫu, nên pass@4 của ID này bằng 0.
  - Ở run này, GRPO và DAPO chưa đảo thứ hạng (pass@4 cùng 0,995), vì cả hai ở gần mức trần.
- **Thí nghiệm có đối chứng đề xuất.** Trên dev, tính pass@k với k = 1, 4, 16, 64, mỗi checkpoint sinh 64 mẫu với cùng seed, rồi vẽ đường pass@k của base, GRPO và DAPO. Nếu đường của base cắt lên trên đường của RL ở k lớn, RL đang thu hẹp không gian lời giải.

## Câu 4

- **Có chứa 0.** CI 95% của DAPO − GRPO về pass@1 trên held-out là **[−0,0075; 0,0213]**, điểm ước lượng +0,0075 (`results/metrics.json` → `comparisons.dapo_minus_grpo`). Không kết luận được DAPO tốt hơn GRPO.
- **Sai số chuẩn với 200 bài.**
  - Có cặp: delta theo từng ID là d_i = pass@1_DAPO(i) − pass@1_GRPO(i), có độ lệch chuẩn mẫu s ≈ 0,103 (tính từ `results/own/heldout.jsonl`). Vậy SE ≈ s/√200 ≈ **0,0073**, và nửa độ rộng CI ≈ 1,96 × 0,0073 ≈ 0,014, khớp với CI bootstrap ở trên.
  - Nếu không ghép cặp và độ chính xác quanh 0,5 (trường hợp xấu nhất), SE ≈ √(2 × 0,25 / 200) = **0,05**. Ghép cặp theo ID giảm SE khoảng 7 lần, vì hai model đúng hoặc sai trên cùng các bài.
- **Cỡ mẫu để phát hiện chênh lệch 3 điểm %**, với α = 0,05 hai phía và power 80%: n ≈ ((1,96 + 0,84) · s / 0,03)².
  - Với s = 0,103 (có cặp, giả định độ lệch giữ như hiện tại): n ≈ **92 bài**. Chỉ để CI không chứa 0, không tính power: n ≈ 45.
  - Với s ≈ 0,71 (không ghép cặp, p ≈ 0,5): n ≈ **4 400 bài**.
  - **Giả định:** các bài độc lập; xấp xỉ chuẩn dùng được; độ lệch của delta trên tập lớn hơn giữ như ở 200 bài này. Giả định thứ ba dễ sai: cả hai model đang ở gần trần (khoảng 0,98), nên s nhỏ. Trên tập khó hơn, s sẽ lớn hơn và cần nhiều bài hơn.
  - Ngoài ra, ước lượng trên chưa tính độ biến thiên do seed train: chỉ có một run mỗi profile.

## Câu 5

- **Kết luận được đến đâu.** Trên 2 họ held-out chưa thấy, cả "gói GRPO" và "gói DAPO" đều tăng pass@1 khoảng 44 điểm % so với base, với CI cách xa 0 (`results/metrics.json`). Không kết luận được thành phần nào gây ra phần tăng, cũng không kết luận DAPO hơn GRPO (CI chứa 0).
- Hai gói khác nhau đồng thời ở sáu thứ:
  1. Dữ liệu: ngẫu nhiên so với lọc 1 ≤ c ≤ 7.
  2. Cách gộp loss: theo completion so với theo token.
  3. Clip: 0,2/0,2 so với 0,2/0,28.
  4. Mask completion bị cắt.
  5. Phạt độ dài.
  6. Dynamic Sampling.

  Log cho thấy (4) và (5) hầu như không kích hoạt: chỉ 2/2 240 rollout DAPO dài hơn 112 token (`results/own/dapo_rollouts.jsonl`). Nhưng các thành phần còn lại thì không tách được.
- **Phép đối chứng kế tiếp trên dev.** Ablation thêm **đúng một** thành phần vào GRPO bằng các cấu hình có sẵn trong `configs/ablation/` (`clip_higher`, `token_loss`, `overlong`, `online_sampling`, `offline_sampling`). Giữ cùng seed, cùng 60 step, cùng tập dev, và chạy ít nhất 3 seed cho mỗi cấu hình. Quan trọng nhất là `offline_sampling`, tức GRPO nhưng train trên `train_dapo`: phép này tách được tác dụng của *lọc dữ liệu* khỏi tác dụng của *thuật toán*.
- Dev hiện ở gần mức trần (pass@1 khoảng 0,99), nên cần một tập dev khó hơn, ví dụ chỉ gồm các bài mà base có c ≤ 4, để thấy khác biệt.
- Chỉ đưa ra kết luận về held-out sau khi đã chốt protocol mới.

## Câu 6

- **Metric báo động** khi reward train do verifier yếu chấm:
  1. Khoảng cách giữa reward yếu và độ chính xác do C1 chấm trên cùng rollout ngày càng tăng. Đây chính là score inflation; ở run này nó chỉ 0–0,0025 vì train bằng C1 (`results/hacking.json`).
  2. Format rate theo C1 giảm, trong khi reward train vẫn tăng.
  3. FPR của verifier trên bank negative case cao: verifier yếu là 0,625 = 25/40, C1 là 0.
  4. Phân phối completion đổi bất thường: độ dài tăng hoặc giảm đột ngột, xuất hiện mẫu lặp như `Mã phiếu:` hoặc nhiều dòng `Đáp số:`, entropy sụp đổ cùng lúc với reward chạm trần.
  5. pass@1 trên dev chấm bằng C1 đứng yên hoặc giảm.
- **Vì sao reward train tăng chưa đủ để kết luận.** Reward train chính là đại lượng đang được tối ưu (định luật Goodhart), và được đo trên dữ liệu train bằng chính verifier có lỗi. Với FPR 0,625, model có thể tăng reward bằng cách khai thác lỗ hổng, ví dụ in một số trùng đáp án ở cuối hoặc dùng dấu trừ Unicode như exploit ở REPORT mục 5, mà không tính đúng hơn.
- Muốn kết luận phải đánh giá trên dev hoặc held-out, chấm bằng verifier chặt, chốt protocol trước, và kiểm thêm FPR trên bank negative case.
- **Đối chứng đề xuất.** Train `--variant weak` cùng seed 22, so log với run C1, và chấm cả hai trên dev bằng C1 (bonus S1).

## Câu 7

| Phương pháp | Khi nào chọn | Tín hiệu thu được | Ví dụ tác vụ |
|---|---|---|---|
| **RLVR** | Đáp án kiểm chứng được tự động và rẻ, model gốc đôi khi đúng (pass rate nằm giữa 0 và 1 để nhóm có tín hiệu) | Reward 0/1 từ verifier (so đáp số, chạy unit test, thực thi SQL), cộng format/độ dài | Bài toán số học hoặc kho vận như lab này, sinh code có test, text-to-SQL, trích xuất ra JSON có schema |
| **SFT** | Có lời giải hoặc câu trả lời mẫu chất lượng; cần dạy format, phong cách hay kiến thức mới; model gốc gần như luôn sai (c = 0, zero-std nên RL không học được) | Cặp (prompt, câu trả lời mẫu); loss cross-entropy trên token | Dạy model viết đúng mẫu `Đáp số:` từ đầu, phong cách trả lời chăm sóc khách hàng, chuyển đổi văn bản theo mẫu |
| **DPO** | Không có verifier tự động nhưng người (hoặc model) so sánh được hai câu trả lời; chất lượng mang tính chủ quan | Cặp ưu tiên (chosen, rejected) cho cùng prompt | Tóm tắt, độ hữu ích và an toàn của chatbot, giọng văn, độ ngắn gọn |

Trong thực tế thường kết hợp: SFT để model đạt format và pass rate khác 0, rồi RLVR để tăng độ chính xác trên phần kiểm chứng được, còn DPO cho phần chỉ đánh giá được bằng sở thích.

## Khai báo AI

- **Công cụ:** Claude Code (CLI), model Claude Opus 5.5 của Anthropic.
- **Phần việc đã dùng:**
  - đọc và tóm tắt đề (`README.md`, `GUIDE.md`, `CHECKPOINTS.md`, `RULES.md`, `RUBRIC.md`, test và fixture);
  - viết phần thân hàm trong `rlvr/data.py`, `verifiers.py`, `rewards.py`, `objectives.py`, `profiles.py`, `dynamic_sampling.py`, `metrics.py`, `hacking.py`, giữ nguyên docstring và pseudo-code của đề;
  - đề xuất negative case, exploit mới (dấu trừ Unicode) và code minh họa cách vá trong `submission/stretch/`;
  - hướng dẫn chạy notebook Colab và theo dõi tiến độ train;
  - trích số liệu từ log và kết quả, soạn nháp `REPORT.md` và `REFLECTION.md`;
  - đề xuất 3 bộ threshold. Tôi tự chọn bộ "vừa phải" trên dev, trước khi lock protocol.
- **Cách kiểm lại:**
  - chạy `python run.py check CP0` đến `CP5` (kèm `--with-own` từ CP3), `check-run`, `trace --source own`, `hacking --source own --check`, `evaluate.py` và `submit-check`;
  - kiểm `sha256sum -c FROZEN.sha256` sau mỗi CP;
  - kiểm `git diff` để chắc chỉ thay các dòng `raise NotImplementedError`;
  - đối chiếu từng con số trong báo cáo với tệp nguồn được ghi kèm;
  - kiểm verifier C1 trên cả 45 dòng của `data/hack_bank.jsonl`.
- Toàn bộ số liệu lấy từ run GPU của chính tôi (`results/own/`), không có số liệu bịa. Tôi chịu trách nhiệm về phần đã nộp và đã đọc lại để giải thích được code cùng các kết luận.
