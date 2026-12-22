# M10 | So sánh 5 diversity loss × 2 cách lấy feature DINO

Bàn giao triển khai và chạy pilot trên repository M10 hiện có. Đây là đặc tả chạy và mẫu báo cáo. Chưa có số đo mới.

## 1. Phạm vi và dữ liệu phải khóa

Chạy đủ 10 cấu hình trên **đúng 20 prompt cũ, mỗi prompt 8 noise cũ theo thứ tự slot 0–7**. Mỗi cấu hình có 160 ảnh, tổng 1.600 đầu ra guided. M0 gồm 160 ảnh unguided dùng chung. Nếu phải tạo lại tất cả thì có 1.760 ảnh cuối. Không chạy M7, không sweep, không thay prompt, không chọn seed theo điểm.

1. Tìm run gốc tại `runs/fmrg20_m0_m7_m10/manifest.jsonl` hoặc bản lưu tương đương. Đối chiếu ID, text, thứ tự, seed, hash tensor noise, commit, checkpoint, scheduler và config thực chạy. Ghi SHA256 vào manifest mới. Nếu thiếu manifest, khôi phục từ log gốc và xác minh đủ 160 slot. Nếu không xác minh được, chỉ làm unit test và báo thiếu dữ liệu. Không lấy 20 prompt mới.
2. Kế thừa sampler [FMRG](https://github.com/jrrhuang/fmrg), correction, preprocessing, checkpoint và evaluator của run gốc. Protocol cũ dùng FLUX.1-dev Flow Map LoRA 512, 512², flow_map1, guidance embedding 3.5, num_steps 16, early_stop 4, warmup_steps 0, warmup_particles 1, unguided_steps 2, step_size 1.0, beta 0.3, ImageReward-v1.0 raw duy nhất. Nếu config thực chạy khác, ưu tiên run thực, ghi diff. Không suy NFE từ num_steps.
3. Tạo thư mục riêng `runs/m10_5loss_20x8/`. Mỗi run bắt đầu từ noise gốc. Không ghi đè cache cũ. Bures CLS là mốc kiểm tra tương đương M10. Giữ mọi thành phần chung ngoài hàm diversity. Nếu code có thêm cosine trong chính diversity term, ghi rõ và giữ nó nhất quán ở cả 10 cấu hình, chỉ đổi phần Bures. Báo riêng gradient của phần thay thế.
4. M0 dùng lại nếu khớp toàn bộ provenance. Nếu thiếu cache hidden hoặc RGB float, replay M0 bằng noise cũ và kiểm tra tái lập trước khi chạy ma trận. Không lấy ảnh winner làm reference.

## 2. Ma trận chạy

| ID CLS | ID mean patch | Hàm thay thế | Tín hiệu từ DINO |
|---|---|---|---|
| BU-C | BU-P | Gram Bures² của M10 | Gram tham chiếu |
| HI-C | HI-P | Squared hinge | Sàn từng cặp |
| LD-C | LD-P | LogDet floor | Sàn thể tích kernel |
| CO-C | CO-P | Contrastive với margin | Margin từng cặp |
| RK-C | RK-P | RKE-2 floor | Sàn effective rank |

Chạy BU-C trước, sau đó BU-P, HI, CO, LD, RK theo từng cặp C/P. Test nhanh trên prompt đầu của manifest rồi resume đủ 20. Chỉ tái dùng kết quả smoke nếu config và hash trùng. Ba loss CO, LD, RK là biến thể có DINO reference cho M10. Không gọi đây là tái lập CNO, DetNO hay SPARKE. Dùng bản thuần hidden sẽ khiến phép so sánh C/P vô nghĩa.

## 3. Cache và biểu diễn

- M0 lưu H0[t] cho mỗi clean lookahead tại correction step t. H[t] lấy từ guided lookahead cùng vị trí. Giữ hook image-token attention joint block 12 theo code cũ, bỏ text, mean trên image tokens rồi L2-normalize từng ảnh. Kiểm tra index block và shape bằng trace.
- DINOv2 ViT-L/14 frozen eval, no_grad, dùng RGB float cuối M0 trước PNG, bicubic antialias 224², RGB [0,1], chuẩn hóa ImageNet. Gọi forward_features một lần cho mỗi microbatch, lấy cả hai feature sau LayerNorm. C = normalize(x_norm_clstoken). P = normalize(x_norm_patchtokens.mean(dim=1)). Không gộp CLS hoặc register vào patch. Kiểm tra 256 patch và hai tensor cuối [8,1024] theo checkpoint chuẩn. Cache detached theo prompt, slot, preprocessing và revision.
- Toàn bộ loss tính FP32 trên đủ 8 ảnh cùng prompt. Gradient chỉ qua H tới latent. DINO không nằm trong graph. Với microbatch 1, freeze z[8], gom H, tính đạo hàm loss theo H toàn nhóm, replay từng slot để lấy VJP và gradient reward, rồi cập nhật đồng thời. Giữ RNG và conditioning giống hai pass.
- Với U gồm 8 hàng đã chuẩn hóa, đặt X(U) = (U − mean_rows(U))/√7, G(U) = X(U) X(U)ᵀ. Dùng H, H0, D tương ứng guided, unguided và C hoặc P. Tất cả so sánh giữa encoder diễn ra qua ma trận 8 × 8 hoặc scalar. Không trừ trực tiếp vector khác hệ tọa độ.

## 4. Công thức triển khai

Các mặc định mới dưới đây là lựa chọn pilot, giữ cố định ở cả hai pooling. Dùng epsilon gốc cho BU. Cho bốn loss mới dùng eps = 1e-8, jitter = 1e-4, rho = 0.90, tau = 0.10. Không tune trên 20 prompt.

**Scale chung.** Tại từng prompt và t, dùng hệ số M10 a² = tr G(H0)/(tr G(D)+eps), detach. Đặt d(U) = clamp(1 − UUᵀ, 0, 2), diagonal bằng 0. Lấy b = mean trên 28 cặp i<j của d(H0). Tính V = d(H)/b và T = a² d(D)/b. V, T là khoảng cách tương đối, T cố định theo reference. Nếu b hoặc tr G(D) ≤ eps, đánh dấu reference suy biến, lưu trace và điều tra trước khi tính kết quả. Không chuẩn hóa bằng mean guided hiện tại vì sẽ xóa tín hiệu co cụm.

Scale này khớp khoảng cách trung bình theo M0, giữ cấu trúc tương đối giữa các cặp DINO. Đây là giả định thực nghiệm. Log Spearman giữa 28 phần tử d(H0) và d(D) từng bước, báo NA với vector hằng. Kiểm tra cả độ lệch score LD/RK của H0 so với D. Hai encoder sau scale vẫn có thể khác hình học.

### BU · Gram Bures

Gọi kernel M10 cũ với A = G(H), B = a² G(D). Giữ nguyên quy ước eps và xử lý null space cũ.

    L = (tr A + tr B − 2 ||sqrt(B) X(H)||_*) / (tr B + eps)

Chuẩn * là tổng singular values. Không áp rho. Không normalize lại sau scale. Phải đối chiếu BU-C với implementation cũ.

### HI · Pairwise squared hinge

    m = rho * T
    L = mean_{i<j} relu(m_ij − V_ij)^2

Ghi tỷ lệ cặp vi phạm và cặp thiếu margin nhiều nhất. Nếu mọi cặp đạt sàn thì gradient diversity bằng 0.

### CO · Contrastive với margin

    q_ij = (rho * T_ij − V_ij) / tau
    L = tau * mean_i logsumexp([0] + [q_ij for j != i])

Loại diagonal trước logsumexp, thêm đúng một logit 0 mỗi hàng. Cặp thiếu margin nhiều được trọng số lớn. CO có thể còn gradient khi HI đã tắt. Không dùng logsumexp thuần bỏ margin.

### LD và RK · Sàn trên score toàn nhóm

Dùng K(W) = exp(−W) theo từng phần tử cho cả V và T. Đây là RBF với bandwidth theo M0, diagonal đúng 1. Không lấy median từ guided. Đối xứng hóa trước Cholesky. J là ma trận 8 × 8 toàn số 1, tương ứng cả nhóm clone.

    S_LD(W) = [logdet(K(W) + jitter I) − logdet(J + jitter I)] / 8
    S_RK(W) = 1 / sum_ij (K(W)_ij / 8)^2 − 1
    L = relu(rho * S(T) − S(V))^2

LD dùng Cholesky và 2 × tổng log đường chéo. RK dùng effective rank bậc hai trừ 1. Cả hai score đều bằng 0 tại clone hoàn toàn. rho đo phần score giữ lại trên mức clone, không diễn giải là 90% determinant. Không nhân rho với logdet âm chưa dịch gốc. Log score, target, slack và trạng thái bật/tắt từng bước.

**Điểm cần kiểm tra.** Với LD và RK, DINO chỉ điều khiển ngưỡng. Khi cùng bật, chuẩn hóa RMS có thể xóa khác biệt độ lớn gradient giữa C và P. Nếu hai run cho ảnh giống nhau, đối chiếu target và chuỗi bật/tắt trước khi kết luận lỗi. Không thay đổi beta hoặc ngưỡng giữa chừng.

## 5. Tích hợp và kiểm thử

Giữ correction M10. Với z là latent ở vị trí lấy gradient của sampler cũ, tính trên toàn nhóm:

    gR = grad(sum(ImageReward), z)
    gD = grad(L_div, z)
    active = L_div > 1e-6 and RMS(gD) > 1e-8
    scale = stopgrad(RMS(gR) / max(RMS(gD), 1e-8)) if active else 0
    direction = gR − beta * scale * gD

Dùng direction đúng một lần trong update FMRG-J cũ. Không thêm reward lần hai. Dừng và lưu trạng thái nếu NaN/Inf. Log gR, gD RMS, cosine(gR,−gD), tỷ lệ norm sau scale, active steps, loss và thành phần phụ nếu có. Ngưỡng chung có thể tắt loss nhỏ, nên báo số lần bị tắt do từng điều kiện.

**Tests trước khi chạy đủ**

- Mock 8 slot, hidden và DINO khác chiều. So full batch với replay microbatch 1/2 về loss và gradient. Gradcheck FP64 ở điểm không suy biến, kiểm tra hoán vị đồng thời, near-clone, exact clone, outlier, reference suy biến và input không hữu hạn. Không yêu cầu exact clone có gradient khác 0.
- Kiểm tra HI bằng 0 khi V ≥ rho T. LD/RK bằng 0 khi đạt sàn. CO giảm nếu tăng mọi khoảng cách ngoài diagonal với target cố định. Đổi reference fixture có cấu trúc khác, xác nhận target thay đổi ở cả 5 loss. Hoán vị DINO riêng không đổi LD/RK vì hai score bất biến hoán vị.
- BU-C chạy song song logic cũ và mới trên cùng tensor, so loss và gradient FP32 với atol 1e-5, rtol 1e-4. Nếu lệch, chẩn đoán kernel, hook, seed và preprocessing trước full run. So ảnh và reward gốc khi có cache. Không gộp kết quả khác phiên bản.
- Lưu code diff, commit, config đã resolve, môi trường, SHA256, lệnh chạy chính xác và resume trong RUN_LOG.md. Mỗi ID có thư mục riêng gồm PNG theo prompt/slot và trace.jsonl. Resume chỉ khi checksum khớp. Kiểm đủ 10 × 20 × 8, không loại clone hoặc ảnh xấu.

## 6. Đánh giá offline và bảng bắt buộc

Chấm PNG cuối bằng evaluator cũ, cùng revision và preprocessing cho mọi run. Đánh giá DINO CLS cố định cho cả C/P, có thể thêm mean patch cho tất cả. Dùng DreamSim distance làm diversity chính để giảm thiên lệch tự chấm bằng DINO. Ghi rõ phiên bản và thành phần encoder của DreamSim.

1. **Group8.csv** có 1 dòng mỗi method × prompt, gồm cả M0. ImageReward min và mean trên 8 ảnh. SAT là tỷ lệ ảnh đạt ngưỡng median của 160 ảnh M0, AllSAT là chỉ báo cả nhóm đạt. Dùng cùng quy ước dấu bằng như code cũ. Tính mean DreamSim, LPIPS-Alex và DINO cosine distance trên 28 cặp, mean và min của 8 nearest-neighbor DreamSim distances. Tính lại trên từng tập bỏ 1 seed, lưu max |D8−D7|. Báo mean PickScore và HPSv3 nếu có.
2. **Top1.csv** khóa winner bằng argmax ImageReward từng nhóm, hòa lấy slot thấp nhất. Sau đó chấm PickScore, HPSv3, CLIP cosine và ImageReward. Báo thắng/hòa/thua theo từng metric so với M0 Bo8. Thiếu evaluator ghi NA và lý do. Không gán diversity cho một ảnh thắng.
3. **Paired.csv** tính delta mỗi ID so BU-C và M0, thêm P−C cho từng loss. Báo mean delta và CI 95% bootstrap theo 20 prompt, 10.000 lần, seed 20261219. Resample cùng chỉ số prompt cho các phương pháp, giữ nguyên 8 slot. Không coi 160 ảnh hoặc 560 cặp là độc lập.
4. **Correlations.csv** báo Spearman DreamSim với min/mean reward và tương quan delta so M0 qua prompt, bỏ vector hằng và báo n hợp lệ. **Costs.csv** ghi GPU, NFE, số forward/backward, giây/prompt, peak VRAM, chi phí M0 và DINO cache riêng, cả chi phí chạy độc lập lẫn phần marginal khi dùng cache.
5. **report.md** sinh tự động từ CSV. Dùng bảng dưới cho từng pooling, thêm bảng delta. In đậm tốt nhất từng metric trong nhóm guided, giữ số đủ chính xác khi xếp hạng. Xuất scatter DreamSim–min reward và 20 contact sheets cùng slot, 11 hàng gồm M0 và 10 ID, 8 cột, đánh dấu winner. Nếu quá dài tách 2 trang C/P với M0 lặp lại.

### Bảng A · Group8, xuất hai bản C và P

| Metric | M0 pool | BU | HI | LD | CO | RK |
|---|---:|---:|---:|---:|---:|---:|
| Min ImageReward ↑ | — | — | — | — | — | — |
| Mean ImageReward ↑ | — | — | — | — | — | — |
| SAT % ↑ | — | — | — | — | — | — |
| AllSAT % ↑ | — | — | — | — | — | — |
| DreamSim distance ↑ | — | — | — | — | — | — |
| Mean NN DreamSim ↑ | — | — | — | — | — | — |
| Min NN DreamSim ↑ | — | — | — | — | — | — |
| LPIPS ↑ | — | — | — | — | — | — |
| DINO CLS distance ↑ | — | — | — | — | — | — |
| PickScore ↑ | — | — | — | — | — | — |
| HPSv3 ↑ | — | — | — | — | — | — |
| Active steps % | NA | — | — | — | — | — |
| Giây/prompt ↓ | — | — | — | — | — | — |
| Peak GiB ↓ | — | — | — | — | — | — |

### Bảng B · Top1, xuất hai bản C và P

| Metric | M0 Bo8 | BU | HI | LD | CO | RK |
|---|---:|---:|---:|---:|---:|---:|
| ImageReward ↑ | — | — | — | — | — | — |
| PickScore ↑ | — | — | — | — | — | — |
| HPSv3 ↑ | — | — | — | — | — | — |
| CLIP cosine ↑ | — | — | — | — | — | — |
| W/T/L ImageReward vs Bo8 | NA | — | — | — | — | — |

### Bảng C · Mean patch trừ CLS, mỗi ô là delta [CI 95%]

| Metric | BU | HI | LD | CO | RK |
|---|---:|---:|---:|---:|---:|
| Min ImageReward | — | — | — | — | — |
| Mean ImageReward | — | — | — | — | — |
| DreamSim | — | — | — | — | — |
| Min NN DreamSim | — | — | — | — | — |
| Top1 PickScore | — | — | — | — | — |

**Kết luận cần trả lời.** Trong 10 cấu hình, ưu tiên min reward cao khi mean DreamSim ≥ 95% M0 theo pilot cũ. Kiểm tra thêm near-clone, held-out, cost và CI. Nếu không đạt, trình bày trade-off. Phân biệt tác động pooling với tác động đổi loss. Một điểm mỗi cấu hình chưa đủ xác lập Pareto frontier. Pilot này không có đối chứng reward-only hoặc hidden-only, nên chưa chứng minh DINO cần thiết. Bo8 dùng cùng seed nhưng khác chi phí. Không tuyên bố ngang compute.
