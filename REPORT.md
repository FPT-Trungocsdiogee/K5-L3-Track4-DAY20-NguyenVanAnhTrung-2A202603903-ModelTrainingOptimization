# Nguyễn Văn Anh Trung · Lab N20

## 1. Bài toán và dữ liệu

**Bài toán.** Phát hiện vật thể (object detection) cho trang bị bảo hộ trên công trường, dùng model `yolo26n` với trọng số pretrained. Dữ liệu là `construction-ppe` của Ultralytics (license CC BY 4.0), gồm 1.000 ảnh và 12 lớp: `helmet`, `gloves`, `vest`, `boots`, `goggles`, `Person`, `no_helmet`, `no_goggle`, `no_gloves`, `no_boots`, `forklift`, `no_vest`.

**Chia dữ liệu.** `tools/prepare_data.py` gộp ảnh nguồn rồi chia lại ngẫu nhiên theo từng ảnh (seed chia = 0):

| Split | Số ảnh | Dùng để |
|---|---:|---|
| train | 600 | học trọng số |
| val | 200 | chọn epoch, kỹ thuật, ngưỡng |
| test | 200 | đo một lần sau khi đã chốt model và ngưỡng |

Không ảnh nào (xét theo tên file) nằm ở hai split. Lần chia này không dùng `--group`, và tôi chưa kiểm các ảnh gần giống nhau hoặc cùng buổi chụp, nên không loại trừ được rò rỉ kiểu đó.

**Metric.** Metric chính là mAP50-95 trên val; metric phụ là recall. mAP50 và precision được ghi kèm để tham khảo.

**Người dùng.** Đội an toàn lao động dùng model để phát hiện người thiếu trang bị bảo hộ. Với họ, bỏ sót (ví dụ không phát hiện `no_helmet`) đắt hơn báo nhầm: báo nhầm chỉ tốn thời gian kiểm tra lại, còn bỏ sót khiến vi phạm không được nhắc nhở. Vì vậy recall được theo dõi cùng mAP50-95.

## 2. Baseline

**Cấu hình `base_s0`.**

| Thiết lập | Giá trị |
|---|---|
| Model | `yolo26n.pt` (pretrained) |
| Epochs / imgsz / batch | 30 / 640 / 16 |
| Seed | 0 |
| Optimizer | AdamW, đặt tay `lr0=0.002` |
| Lịch LR | linear (mặc định của `tools/train.py`) |
| Thiết bị | Google Colab, GPU T4 |
| Thư viện | `ultralytics==8.4.226`, `torch 2.14.1+cu130` |

**LR thật sự.** Optimizer và LR được đặt tay vì với `optimizer=auto`, Ultralytics bỏ qua `lr0` và tự chọn (với 12 lớp và số iteration của bài này: AdamW, lr = 0.002·5/(4+12) = 0.000625). LR đỉnh đo được (cột `lr/pg0` trong `runs/base_s0/results.csv`) là 0.00185 ở epoch 3, thấp hơn `lr0` vì lịch linear đã giảm ngay trong lúc warmup. LR ở epoch 30 là 0.000086.

**Kết quả trên val.**

| Run | mAP50-95 | mAP50 | Precision | Recall | LR đỉnh | Phút |
|---|---:|---:|---:|---:|---:|---:|
| base_s0 | 0.517 | 0.739 | 0.854 | 0.676 | 0.00185 | 7.92 |
| base_s1 | 0.515 | 0.727 | 0.850 | 0.675 | 0.00185 | 7.65 |

**Lệnh chạy lại.**

```bash
python tools/prepare_data.py --source construction-ppe
python tools/train.py --name base_s0 data=data/construction-ppe/data.yaml epochs=30 imgsz=640 batch=16 optimizer=AdamW lr0=0.002 seed=0
python tools/evaluate.py runs/base_s0 --data data/construction-ppe/data.yaml --preview
python tools/plots.py runs/base_s0
```

## 3. Chẩn đoán

### Đường cong huấn luyện (`base_s0`)

![Đường cong train/val của base_s0](runs/base_s0/n20_curves.png)

- **Không thấy overfit.** Val box loss giảm từ 1.847 xuống 1.107 và chưa quay đầu tăng; train box loss cũng giảm từ 1.702 xuống 1.169.
- **Chưa hội tụ hẳn.** Val box loss thấp nhất ở epoch cuối, train box loss vẫn có xu hướng giảm. val mAP50-95 tăng chậm dần và gần đi ngang từ epoch 27 (đạt 0.515, đến epoch 30 là 0.516). Đoạn đi ngang này trùng với lúc LR linear giảm gần về 0, nên chưa thể kết luận model đã học hết.
- **Không thấy dấu hiệu LR quá cao hay pipeline hỏng.** Loss dao động nhỏ, không có gai lớn, và mAP tăng đều.
- Cuối quá trình val box loss thấp hơn train box loss. Train loss được tính trên ảnh đã augmentation nên hai số này không so trực tiếp được; tuy vậy tôi chưa kiểm ảnh gần trùng giữa train và val (mục 1).

### Ảnh lỗi trên val

Ba hình dưới là lưới dự đoán của `base_s0` trên val (ảnh xem trước của Ultralytics). Với mỗi ví dụ, dự đoán được đối chiếu với nhãn của `construction-ppe` (CC BY 4.0).

**Lỗi 1 · bỏ sót đầu bị cắt ở mép ảnh.** Lưới 1, hàng 3, cột 1 (`ultralytics-ppe-nov2026-190.jpg`). Model phát hiện được hai `no_gloves` và một `no_boots`, nhưng không có box cho phần đầu chỉ còn thấy tóc ở mép trên, dù nhãn có box này.

![Lưới dự đoán 1 trên val](figures/selected1.jpeg)

**Lỗi 2 · báo nhầm trên nền lộn xộn.** Lưới 2, hàng 1, cột 4 (`source-6daa6a8b4e8186e0a15ad4dc6715f4d8.jpg`, kho có xe nâng). Model báo `helmet` (confidence 0.3) trên đống đồ trong lồng sắt, nơi không có nhãn `helmet`. Model cũng báo `boots` trên người ở xa trong khi ảnh này không có nhãn `boots`; một phần có thể do nhãn chưa đầy đủ.

![Lưới dự đoán 2 trên val](figures/selected2.jpeg)

**Lỗi 3 · báo nhầm và thiếu tự tin trên người ở xa.** Lưới 3, hàng 4, cột 1 (`source-baa51c2ac69f7c70e92d77f740b0f120.jpg`, công trường nhìn từ trên cao). Model báo `no_helmet` dù ảnh không có nhãn `no_helmet` nào. Nhiều dự đoán `Person`, `helmet`, `boots` có confidence thấp (khoảng 0.3–0.5).

![Lưới dự đoán 3 trên val](figures/selected3.jpeg)

**Mức độ phổ biến.** Đã xem 48 ảnh val, trong đó 21 ảnh có lỗi trên vật nhỏ hoặc ở xa. Ở ảnh cận cảnh, vật lớn thường có confidence cao hơn so với người và trang bị ở xa.



### Giả thuyết cần kiểm

| # | Quan sát | Giả thuyết | Thay đổi để kiểm | Ủng hộ giả thuyết nếu |
|---|---|---|---|---|
| H1 | Báo nhầm, thiếu tự tin trên vật nhỏ ở xa | Ở 640 px vật nhỏ còn quá ít pixel | `imgsz=800` | recall và mAP50-95 trên val tăng |
| H2 | Box loss còn giảm ở epoch cuối | 30 epoch chưa đủ | `epochs=60` | mAP50-95 tăng, val loss không quay đầu tăng |
| H3 | mAP đi ngang khi LR gần 0 | Lịch linear giảm LR quá sớm | `--schedule wsd --decay 0.2` | mAP50-95 cuối cao hơn baseline cùng số epoch |

Mỗi giả thuyết được kiểm bằng một run ở seed 0, chỉ đổi một thiết lập so với `base_s0`.

## 4. Thí nghiệm

Metric chính là mAP50-95, metric phụ là recall, đều đo trên val bằng `best.pt`.

| Run | Thay đổi so với baseline | Giả thuyết kiểm | mAP50-95 (val) | Recall (val) | mAP50 | Precision | Phút | Kết luận |
|---|---|---|---:|---:|---:|---:|---:|---|
| base_s0 | — | — | 0.5167 | 0.6765 | 0.7395 | 0.8540 | 7.92 | mốc so sánh, seed 0 |
| wsd_s0 | `--schedule wsd --decay 0.2` | H3 | 0.5200 | 0.6798 | 0.7418 | 0.8647 | 7.78 | +0.0033 mAP50-95; chưa đủ bằng chứng |
| img800_s0 | `imgsz=800` | H1 | 0.5405 | 0.6972 | 0.7660 | 0.8694 | 9.76 | +0.0238, cao nhất ở seed 0; chọn |
| ep60_s0 | `epochs=60` | H2 | 0.5351 | 0.7029 | 0.7566 | 0.8725 | 14.79 | +0.0185, tốn gần gấp đôi thời gian |
| base_s1 | seed 1 của baseline | — | 0.5146 | 0.6746 | 0.7275 | 0.8499 | 7.65 | mốc so sánh, seed 1 |
| img800_s1 | `imgsz=800`, seed 1 | H1 | 0.5430 | 0.7164 | 0.7674 | 0.8467 | 11.48 | +0.0284 so với base_s1 |

![val mAP50-95 của bốn run seed 0](runs/val_bars.png)

**H1 (`imgsz=800`): kết quả ủng hộ.** Ở cả hai seed, mAP50-95 và recall đều tăng so với baseline cùng seed. Giải thích hợp với giả thuyết là vật nhỏ có thêm pixel. Tuy vậy tôi không đo riêng theo kích thước vật, nên chưa chứng minh được phần tăng đến từ vật nhỏ.

**Ảnh lỗi ở mục 3 khi dùng `img800`: trong ba ảnh, chỉ một ảnh được cải thiện (lỗi 2).** Hình dưới ghép cùng một ô của lưới preview trên val, theo thứ tự `base_s0` | `img800_s0` | nhãn. Nguồn và phần chỉnh sửa ghi ngay dưới hình. Hình tạo bằng `pwsh tools/preview_img800.ps1`, chạy `evaluate.py --preview` trên bản sao checkpoint của `img800_s0`.

- **Lỗi 1 (`ultralytics-ppe-nov2026-190.jpg`): chưa cải thiện.** `img800_s0` vẫn không có box cho phần đầu bị cắt ở mép trên, dù nhãn có box này.
- **Lỗi 2 (`source-6daa6a8b4e8186e0a15ad4dc6715f4d8.jpg`): có cải thiện.** `img800_s0` không còn báo `helmet` trên đống đồ trong lồng sắt và không còn báo `boots` trên người ở xa.

![Lỗi 2: base_s0, img800_s0 và nhãn](figures/img800_error2.jpg)

*Hình lỗi 2 (**ảnh duy nhất được cải thiện**). Ảnh gốc `source-6daa6a8b4e8186e0a15ad4dc6715f4d8.jpg`, bộ dữ liệu `construction-ppe` của Ultralytics, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Đã chỉnh sửa: cắt một ô từ lưới preview, đổi kích thước, ghép ba cột và thêm tên cột; box do model dự đoán hoặc lấy từ nhãn.*

- **Lỗi 3 (`source-baa51c2ac69f7c70e92d77f740b0f120.jpg`): chưa cải thiện.** Trên lưới preview, `img800_s0` vẫn báo `no_helmet` dù ảnh không có nhãn này và không thấy box `boots` dù ảnh có nhãn; dự đoán `no_helmet` này có confidence thấp nên có thể đổi theo cách xử lý ảnh đầu vào.

Đây chỉ là ba ảnh ở seed 0, được chọn vì `base_s0` mắc lỗi, nên không đại diện cho toàn bộ val.

**H2 (`epochs=60`): kết quả ủng hộ ở một seed.** mAP50-95 tăng 0.0185 và recall tăng 0.0264. Val box loss giảm tiếp xuống 1.087 ở epoch 60 (baseline: 1.107 ở epoch 30), không quay đầu tăng. val mAP50-95 theo `results.csv` tăng chậm ở đoạn cuối (0.530 ở epoch 45, 0.535 ở epoch 60).

**H3 (WSD): chưa đủ bằng chứng.** LR được giữ ở 0.002 rồi hạ trong 20% epoch cuối, còn 0.00019 ở epoch 30. Phần tăng 0.0033 mAP50-95 chỉ đo ở một seed và cùng cỡ với chênh lệch giữa hai seed của baseline (0.0020). Vì vậy tôi không kết luận lịch linear giảm LR quá sớm.

**Run không nằm trong bảng.** `smoke` (coco8, 3 epoch, 0.49 phút) chỉ để thử pipeline. `ep60_s1` dừng sau 10/60 epoch, không có `eval_val.json`, nên không dùng để so sánh. Lý do dừng: ô `train_and_eval(BEST, 1)` với `BEST = "ep60"` chạy khoảng 37 phút thì Colab hết điểm điện toán (compute units). `results.csv` ghi khoảng 155 giây train cho 10 epoch; mốc 37 phút là thời gian chạy cả ô, không có trong log.

**Chi phí.** Sáu run trong bảng tốn tổng cộng khoảng 59.4 phút GPU T4 (thời gian train ghi trong `run.json`).

## 5. So sánh công bằng

Baseline: base
Cấu hình chốt: img800

`img800` được chọn theo val mAP50-95 ở seed 0 (0.5405, so với `ep60` 0.5351 và `wsd` 0.5200). Sau đó chạy thêm seed 1 cho `base` và `img800`. Khoảng cách giữa `img800_s0` và `ep60_s0` chỉ là 0.0054 trên một seed, nên chưa thể nói `img800` tốt hơn `ep60`.

```text
$ python tools/compare.py --a "runs/base_s*" --b "runs/img800_s*" --metric map50_95
metric: map50_95 (val)   pairs: 2 seeds [0, 1]
  seed 0:  A 0.5167  B 0.5405  B-A +0.0238
  seed 1:  A 0.5146  B 0.5430  B-A +0.0284
mean B-A +0.0261   [min, max] of 2 paired differences [+0.0238, +0.0284] (too few seeds for a CI)   sign-flip p = 0.500 (smallest possible with n=2: 0.500)
verdict: B better on every seed pair (few seeds: not proof; add seeds, then test once)

$ python tools/compare.py --a "runs/base_s*" --b "runs/img800_s*" --metric recall
metric: recall (val)   pairs: 2 seeds [0, 1]
  seed 0:  A 0.6765  B 0.6972  B-A +0.0207
  seed 1:  A 0.6746  B 0.7164  B-A +0.0419
mean B-A +0.0313   [min, max] of 2 paired differences [+0.0207, +0.0419] (too few seeds for a CI)   sign-flip p = 0.500 (smallest possible with n=2: 0.500)
verdict: B better on every seed pair (few seeds: not proof; add seeds, then test once)
```

- Cả hai khoảng min–max đều nằm trên 0: ở hai seed đã chạy, `img800` không đổi mAP50-95 lấy recall.
- Precision thì không cùng hướng: +0.0155 ở seed 0 và −0.0033 ở seed 1.
- Cặp seed 1 không hoàn toàn công bằng: `img800_s1` chạy với `torch 2.11.0`, còn `base_s1` chạy với `torch 2.14.1`. Cặp seed 0 dùng cùng phiên bản.
- Chi phí train tăng: 9.76 so với 7.92 phút (seed 0) và 11.48 so với 7.65 phút (seed 1). Thời gian suy luận mỗi ảnh chưa đo.
- Với 2 cặp seed, đây là dấu hiệu về hướng, chưa phải bằng chứng. Mức độ tôi tin kết quả: 80%.


## 6. Ngưỡng

Ngưỡng được chọn trên val của `img800_s0` bằng quy tắc F1 lớn nhất (`tools/calibrate.py`). Precision và recall là trung bình trên các lớp.

| Ngưỡng | Precision (val) | Recall (val) | F1 (val) | Ghi chú |
|---:|---:|---:|---:|---|
| 0.17 | 0.739 | 0.751 | 0.745 | điểm tham khảo, ưu tiên recall |
| 0.25 | 0.808 | 0.724 | 0.764 | mặc định của thư viện |
| 0.40 | 0.886 | 0.690 | 0.776 | chọn theo F1, đã khóa trước khi đo test |

![Precision, recall và F1 theo ngưỡng trên val của img800_s0](runs/img800_s0/threshold.png)

So với 0.25, ngưỡng 0.40 tăng precision khoảng 0.078 nhưng giảm recall khoảng 0.034, còn F1 chỉ tăng khoảng 0.012. Điều này ngược với nhu cầu ở mục 1, nơi bỏ sót đắt hơn báo nhầm, nên quy tắc F1 chưa phải lựa chọn tốt nhất cho người dùng này. Ngưỡng 0.17 trong bảng được đọc thêm từ đường cong val, không dùng cho lần đo test.

**Ngưỡng tôi khuyên đội an toàn dùng:** 0.25. So với 0.40, recall trên val cao hơn khoảng 0.034, phù hợp với nhu cầu ở mục 1. So với 0.17, precision cao hơn khoảng 0.069, đổi lại recall thấp hơn khoảng 0.027. Ngưỡng 0.25 chưa được đo trên test.


## 7. Test (một lần)

Model đã chốt là `img800_s0` (`best.pt`, imgsz 800) với ngưỡng 0.4004. Theo `runs/TEST_LOG.txt`, test được đo 1 lần (`2026-12-04 08:40:16  img800_s0  threshold=0.4004`).

| Metric | val | test | test − val |
|---|---:|---:|---:|
| mAP50-95 | 0.540 | 0.555 | +0.015 |
| mAP50 | 0.766 | 0.772 | +0.006 |
| Precision tại ngưỡng 0.40 | 0.886 | 0.877 | −0.009 |
| Recall tại ngưỡng 0.40 | 0.690 | 0.701 | +0.011 |

Test không thấp hơn val về mAP50-95 và recall, và các chênh lệch đều khoảng 0.015 trở xuống. Mỗi split chỉ có 200 ảnh nên thành phần ảnh khác nhau có thể gây chênh lệch cỡ này, nhưng tôi chưa kiểm điều đó. Baseline không được đo trên test, nên kết quả này không cho biết `img800` hơn baseline bao nhiêu trên test. Lần đo test chạy với `torch 2.11.0`, còn `img800_s0` được train và đo val với `torch 2.14.1`.

## 8. Hạn chế và bước tiếp

- **Ít seed.** `img800` và `base` có 2 seed; `ep60` và `wsd` chỉ có 1 seed hoàn tất.
- **Val bị dùng nhiều lần** để chọn epoch, kỹ thuật và ngưỡng, nên số val của cấu hình chốt có thể lạc quan.
- **Dữ liệu nhỏ, một nguồn:** 600 ảnh train, 200 val, 200 test. Chia ngẫu nhiên theo ảnh, chưa kiểm ảnh gần trùng.
- **Môi trường không đồng nhất:** `img800_s1` và lần đo test dùng `torch 2.11.0`, các run còn lại dùng `torch 2.14.1`.
- **Chưa đo:** metric theo từng lớp hoặc theo kích thước vật trong REPORT này, và ms/ảnh ở imgsz 800.
- **Nhãn:** một số dự đoán bị tính là báo nhầm có thể do nhãn thiếu (mục 3, lỗi 2).

**Nếu có thêm 20 giờ GPU hoặc 500 ảnh có nhãn, việc tôi làm trước:** thêm seed cho `img800` và `ep60`, vì chênh lệch 0.0054 mAP50-95 ở seed 0 chưa đủ để nói cấu hình nào tốt hơn.



## 9. Cách chạy lại

Chạy trên Google Colab, GPU Tesla T4, Python 3.13.16, `ultralytics==8.4.226`, `torch 2.14.1+cu130` (riêng `img800_s1` và lần đo test: `2.11.0+cu130`). `run.json` ghi mã ở commit `e077e8a-dirty`. Notebook đã dùng: [`notebooks/n20_colab.ipynb`](notebooks/n20_colab.ipynb).

```bash
pip install -r requirements.txt
python tools/prepare_data.py --source construction-ppe

DATA=data/construction-ppe/data.yaml
COMMON="epochs=30 imgsz=640 batch=16 optimizer=AdamW lr0=0.002"

# baseline và ba kỹ thuật, seed 0 (tham số đặt sau $COMMON ghi đè giá trị trong đó)
python tools/train.py --name base_s0 data=$DATA $COMMON seed=0
python tools/evaluate.py runs/base_s0 --data $DATA --preview
python tools/plots.py runs/base_s0
python tools/train.py --name wsd_s0 --schedule wsd --decay 0.2 data=$DATA $COMMON seed=0
python tools/evaluate.py runs/wsd_s0 --data $DATA
python tools/train.py --name img800_s0 data=$DATA $COMMON imgsz=800 seed=0
python tools/evaluate.py runs/img800_s0 --data $DATA
python tools/train.py --name ep60_s0 data=$DATA $COMMON epochs=60 seed=0
python tools/evaluate.py runs/ep60_s0 --data $DATA
python tools/plots.py runs/base_s0 runs/img800_s0 runs/ep60_s0 runs/wsd_s0 --bars --out runs/val_bars.png

# seed 1 và so sánh ghép cặp
python tools/train.py --name base_s1 data=$DATA $COMMON seed=1
python tools/evaluate.py runs/base_s1 --data $DATA
python tools/train.py --name img800_s1 data=$DATA $COMMON imgsz=800 seed=1
python tools/evaluate.py runs/img800_s1 --data $DATA
python tools/compare.py --a "runs/base_s*" --b "runs/img800_s*" --metric map50_95
python tools/compare.py --a "runs/base_s*" --b "runs/img800_s*" --metric recall

# ngưỡng trên val, rồi test một lần
python tools/calibrate.py runs/img800_s0
python tools/evaluate.py runs/img800_s0 --data $DATA --split test --final --reuse

# hình so sánh ảnh lỗi ở mục 4 (cần PowerShell 7, weights của img800_s0 và ảnh preview của base_s0)
pwsh tools/preview_img800.ps1
cp runs/_val/img800_s0_preview_val/compare_error2.jpg figures/img800_error2.jpg

python verify.py
```
