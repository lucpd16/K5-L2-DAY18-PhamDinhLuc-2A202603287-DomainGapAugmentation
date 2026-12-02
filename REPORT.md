# Báo cáo Day 18

Mã số: 2A202603287
Link fork GitHub: https://github.com/lucpd16/K5-L2-DAY18-PhamDinhLuc-2A202603287-DomainGapAugmentation
Nơi train và thiết bị (CPU/GPU): Kaggle · GPU Tesla T4 (`device: 0`)

## 1. Dữ liệu và rà nhãn

Kết quả kiểm tra nhãn sau khi rà bằng lệnh `python scripts/lab.py labels` (so với nhãn gán sẵn từ YOLO26x):

- Tập `test_real` (24 ảnh): tổng **108 `car`, 23 `person`** — giữ nguyên **120**, chỉnh **5**, thêm **6**, xóa **18**.
- Tập `real_train` (30 ảnh): tổng **134 `car`, 11 `person`** — giữ nguyên **145**, chỉnh **0**, thêm **0**, xóa **32**.

Các lỗi phổ biến của nhãn gán sẵn gồm: gán thừa các vật thể không thuộc quy tắc (như người đang đi xe máy/xe đạp bị gán thành `person`, hoặc box nhiễu ở rìa ảnh/phản chiếu kính lái), bỏ sót một số xe và người ở xa, và một số khung chưa ôm sát phần nhìn thấy của vật thể. Ví dụ, trong `r011.jpg` phải xóa 2 box `person` và 1 box `car` thừa đồng thời thêm 1 `car` bị sót; trong `r019.jpg` và `r020.jpg` phải chỉnh lại tọa độ box của các xe đỗ sát nhau và xóa box gán trùng; trong `r062.jpg` và `r064.jpg` của tập train phải xóa mỗi ảnh 3 box `car` thừa/quá nhỏ.

Trường hợp khó quyết định nhất là các xe đỗ thành hàng dài bị che khuất phần lớn hoặc người đi bộ đứng trong vùng bóng cây tối ở xa (như góc phải ảnh `r020.jpg` và dãy xe bên trái `r019.jpg`), nơi kích thước phần nhìn thấy sát ngưỡng loại bỏ 12×12 pixel nên cần phóng to kiểm tra kỹ để giữ quy tắc nhất quán giữa hai tập. Ngoài ra, tập `real_train` cho thấy sự mất cân bằng lớp rõ rệt (134 `car` nhưng chỉ có 11 `person`) và 100% ảnh đều là cảnh đường phố ban ngày trời quang.

## 2. Baseline và domain gap

Domain gap (điểm AP50): 69.0

| Baseline | AP50 thật | AP50 car (ảnh thật) | AP50 person (ảnh thật) | AP50 synth |
|---|---:|---:|---:|---:|
| real_only | 36.6 | 61.2 | 11.9 | 86.0 |
| synth_only | 26.5 | 38.0 | 15.0 | 95.5 |

Mô hình `synth_only` đạt tới **95.5 AP50** trên tập `test_synth` nhưng tụt mạnh xuống **26.5 AP50** trên `test_real`, tạo ra **domain gap lên tới 69.0 điểm AP50** (Recall trên ảnh thật chỉ đạt 24.4%). Điểm đáng chú ý là `synth_only` lại đạt AP50 lớp `person` (15.0) cao hơn `real_only` (11.9) vì mọi ảnh trong tập synthetic đều có ít nhất 1 người đi bộ, trong khi `real_train` chỉ có 11 mẫu `person`; ngược lại, AP50 lớp `car` của `synth_only` (38.0) thua rất xa `real_only` (61.2).

Quan sát [results/synth_only_misses.jpg](results/synth_only_misses.jpg), mô hình bỏ sót nghiêm trọng trên nhiều ảnh thật:
- Trong `r028.jpg`, `synth_only` bỏ sót toàn bộ **17/17** vật thể, bao gồm cả chiếc SUV/bán tải trắng kích thước lớn ở ngay tiền cảnh bên phải và người đi bộ đang băng qua đường.
- Trong `r020.jpg`, mô hình bỏ sót **10/12** vật thể (chỉ nhận ra 2 xe chạy giữa đường), trượt cả chiếc van trắng bên trái, hàng xe đỗ bên phải và người đứng gần trụ đèn giao thông.
- Trong `r019.jpg`, mô hình bỏ sót **7/10** vật thể gồm xe bán tải chạy trong bóng râm và 3 người đi bộ trên vỉa hè tối.

Khác biệt cốt lõi giữa hai miền dữ liệu nằm ở điều kiện ánh sáng và bối cảnh: ảnh thật từ camera hành trình có độ tương phản nắng gắt – bóng cây sâu, lóa sáng bầu trời, phản chiếu taplo trên kính lái và nhiều xe đỗ chồng lấp, bị che khuất một phần; trong khi ảnh mô phỏng CARLA có bề mặt và ánh sáng CGI đồng đều, bố cục đường thoáng hơn, đồng thời 50% ảnh synthetic là ban đêm (`night=1`), 50% có mưa (`rain=1`) và 25% có sương mù (`fog=1`), hoàn toàn lệch pha với điều kiện ban ngày trời quang của ảnh thật.

## 3. Quá trình thử nghiệm

Dựa trên phân tích baseline và dữ liệu `data/synth.csv` (448 ảnh, trong đó có đúng 112 ảnh ban ngày trời quang `night=0, rain=0, fog=0`), tôi thiết kế 6 thử nghiệm tuần tự, thay đổi từng yếu tố rồi kết hợp các cải tiến có ích:

1. **`exp1_mix200` (trộn 200 ảnh synthetic ngẫu nhiên, `real=1`, chưa lọc, chưa aug):**
   - *Giả thuyết:* Bổ sung 200 ảnh synthetic vào 30 ảnh thật sẽ cung cấp thêm nhiều mẫu `person` và tăng AP50 trên ảnh thật so với `real_only`.
   - *Kết quả:* AP50 thật tăng mạnh từ **36.6 → 43.4** (+6.8 điểm); `car` tăng 61.2 → 64.5, còn `person` gần gấp đôi từ **11.9 → 22.3** (Precision đạt 76.7%).
   - *Quyết định:* Trộn synthetic rõ ràng hiệu quả, nhưng 200 ảnh ngẫu nhiên vẫn chứa nhiều ảnh đêm/mưa/sương và tỉ lệ ảnh thật quá thấp (30/230 ≈ 13%). Lượt sau sẽ lọc thời tiết và giảm số lượng synthetic.

2. **`exp2_mix100_day` (lọc 100 ảnh synthetic ban ngày `night=0, rain=0, fog=0`, tăng `real=3`):**
   - *Giả thuyết:* Loại bỏ ảnh mô phỏng ban đêm, mưa, sương mù để khớp miền thời tiết với ảnh thật, giảm số lượng synthetic từ 200 xuống 100 và lặp ảnh thật 3 lần (90 thật + 100 synth) sẽ giảm domain gap và ngăn ảnh mô phỏng áp đảo ảnh thật.
   - *Kết quả:* AP50 thật tiếp tục nhích lên **43.8** (dù chỉ dùng một nửa số ảnh synthetic), `person` tăng từ 22.3 → **23.8**, Recall tăng 52.7% → 53.4%.
   - *Quyết định:* Giữ nguyên tập dữ liệu đã lọc (90 thật + 100 synth ban ngày) làm nền tảng và bắt đầu thử augmentation từ đơn giản đến nâng cao.

3. **`exp3_simple_aug` (chỉ bật augmentation đơn giản online: `fliplr=0.5, hsv_h=0.015, hsv_s=0.5, hsv_v=0.4, translate=0.1, scale=0.5`):**
   - *Giả thuyết:* Biến đổi màu sắc/độ sáng HSV kết hợp lật ngang, dịch chuyển và thu phóng sẽ giúp mô hình thích nghi tốt hơn với bóng râm, nắng gắt và vật thể cỡ nhỏ mà không làm hỏng bố cục đường.
   - *Kết quả:* AP50 thật nhảy vọt lên **46.9** (+3.1 điểm so với `exp2_mix100_day` và +10.3 điểm so với `real_only`), `car` đạt **66.2**, `person` tăng lên **27.5**, Recall lên 55.0%.
   - *Soát ảnh:* Xem [results/exp3_simple_aug_batch.jpg](results/exp3_simple_aug_batch.jpg) (ví dụ `r061.jpg`, `r052.jpg`, `r057.jpg`, `m068.jpg`), vật thể sau khi lật, đổi sáng và thu phóng vẫn rõ nét, khung box ôm sát đúng vị trí xe và người.
   - *Quyết định:* Giữ bộ augmentation đơn giản này và thử bổ sung augmentation nâng cao.

4. **`exp4_adv_mosaic` (thêm augmentation nâng cao online `mosaic=1.0, mixup=0.1`, tăng `iterations=800`):**
   - *Giả thuyết:* Ghép 4 ảnh bằng `mosaic` và pha trộn `mixup` kèm tăng gấp đôi số bước (800) sẽ tạo nhiều tình huống vật thể nhỏ/bị che khuất hơn.
   - *Kết quả:* AP50 thật đạt **46.4** (giảm nhẹ 0.5 điểm so với `exp3_simple_aug`); Precision tăng từ 71.3% → 75.0% nhưng Recall giảm từ 55.0% → 50.4%. Nguyên nhân là `mixup` làm mờ độ tương phản của các vật thể nhỏ ở xa.
   - *Quyết định:* Bỏ `mixup`, giữ `mosaic=1.0`, và thử nhánh augmentation nâng cao offline (chuyển phong cách màu + dán vật thể).

5. **`exp5_adv_offline` (augmentation nâng cao offline trên ảnh synth: `copies=1, apply_to="synth", style="fda", paste_car=2, paste_person=2, blur=0.8`, giữ `mosaic=1.0`, `iterations=800`):**
   - *Giả thuyết:* Chuyển phổ màu tần số thấp từ ảnh train thật sang ảnh synth bằng FDA kết hợp dán thêm xe/người cỡ nhỏ và làm mờ nhẹ sẽ thu hẹp khoảng cách màu sắc và tăng mật độ mẫu nhỏ.
   - *Kết quả:* AP50 thật tụt mạnh xuống **38.5** (`car` 63.0, `person` giảm sâu từ 27.3 → **13.9**).
   - *Soát ảnh:* Mở [results/exp5_adv_offline_augmented.jpg](results/exp5_adv_offline_augmented.jpg) thấy rõ nguyên nhân thất bại: phép `fda` tạo ra các mảng loang màu xanh dương – vàng bất thường trên mặt đường và bầu trời làm tối sầm vật thể; `paste_car` dán hai chiếc xe đè ngay lên bánh xe buýt CARLA thiếu tự nhiên; thêm `blur=0.8` làm nhòe cạnh của người đi bộ nhỏ; đồng thời tạo 100 bản sao synth đẩy tỉ lệ tổng lên 200 synth so với chỉ 90 thật.
   - *Quyết định:* Bỏ `blur`, tăng tỉ lệ ảnh thật (`real=4`, tức 120 lượt ảnh thật) để cân bằng lại bản sao synth, đồng thời nâng độ phân giải `imgsz=640`, bỏ đóng băng backbone (`freeze=0`) và train 1000 bước để mô hình học đặc trưng vật nhỏ ở xa tốt hơn.

6. **`exp6_best_640` (kết hợp `real=4`, 100 synth ban ngày, offline `fda + paste_car/paste_person` không `blur`, online simple aug + `mosaic=1.0`, `imgsz=640`, `freeze=0`, `iterations=1000`):**
   - *Giả thuyết:* Mở khóa toàn bộ backbone (`freeze=0`) cùng độ phân giải 640 và tăng trọng số ảnh thật sẽ giúp YOLO26n khai thác tốt cả chi tiết nhỏ lẫn sự đa dạng từ dữ liệu trộn và mosaic.
   - *Kết quả:* Đạt kết quả cao nhất toàn bài với **AP50 thật = 49.4** (+12.8 điểm so với `real_only`), `car` đạt **71.6**, `person` đạt **27.3**, Recall đạt **60.3%** và Precision **76.0%**.
   - *Soát ảnh:* Trong [results/exp6_best_640_batch.jpg](results/exp6_best_640_batch.jpg) (`r046.jpg`, `r055.jpg`, `r061.jpg`, `train-s-03-0071.jpg`), ảnh ghép `mosaic` ở cỡ 640 giữ chi tiết xe và người rất sắc nét, box khớp chính xác. Đối chiếu [results/exp6_best_640_misses.jpg](results/exp6_best_640_misses.jpg) với `synth_only_misses.jpg`, số vật bị bỏ sót giảm mạnh: `r028.jpg` giảm từ 17 xuống 11 (nhận được xe SUV trắng tiền cảnh và nhiều xe giữa ảnh), `r020.jpg` giảm từ 10 xuống 5 (nhận được van trắng và dãy xe chạy), `r019.jpg` giảm từ 7 xuống 4 (nhận được xe bán tải trong bóng râm và hai xe trắng bên phải).

## 4. Kết quả và kết luận

| Thử nghiệm | Thật+Synth+Aug | Bước | imgsz | freeze | AP50 thật | car | person | Recall | Precision | AP50 synth |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| real_only | 30+0+0 | 400 | 480 | 10 | 36.6 | 61.2 | 11.9 | 51.1 | 69.8 | 86.0 |
| synth_only | 0+448+0 | 400 | 480 | 10 | 26.5 | 38.0 | 15.0 | 24.4 | 76.2 | 95.5 |
| exp6_best_640 | 120+100+100 | 1000 | 640 | 0 | 49.4 | 71.6 | 27.3 | 60.3 | 76.0 | 99.2 |
| exp3_simple_aug | 90+100+0 | 400 | 480 | 10 | 46.9 | 66.2 | 27.5 | 55.0 | 71.3 | 100.0 |
| exp4_adv_mosaic | 90+100+0 | 800 | 480 | 10 | 46.4 | 65.6 | 27.3 | 50.4 | 75.0 | 100.0 |
| exp2_mix100_day | 90+100+0 | 400 | 480 | 10 | 43.8 | 63.7 | 23.8 | 53.4 | 70.7 | 99.7 |
| exp1_mix200 | 30+200+0 | 400 | 480 | 10 | 43.4 | 64.5 | 22.3 | 52.7 | 76.7 | 99.8 |
| exp5_adv_offline | 90+100+100 | 800 | 480 | 10 | 38.5 | 63.0 | 13.9 | 50.4 | 75.0 | 100.0 |

Cấu hình được chọn là **`exp6_best_640`**, đạt **49.4 AP50** trên tập `test_real`, cải thiện **+12.8 điểm AP50** so với baseline `real_only` (36.6) và **+22.9 điểm AP50** so với `synth_only` (26.5). Cả hai lớp đều tăng rõ rệt (`car`: 61.2 → 71.6, `person`: 11.9 → 27.3), đồng thời Recall tăng từ 51.1% lên 60.3% và Precision tăng từ 69.8% lên 76.0%. Ba yếu tố đóng góp lớn nhất theo chuỗi thử nghiệm là: (1) trộn dữ liệu synthetic đã lọc đúng điều kiện ban ngày trời quang để bổ sung mạnh mẫu `person`, (2) augmentation online đơn giản (`fliplr`, HSV, `translate`, `scale`) kèm `mosaic`, và (3) tăng độ phân giải lên 640 cùng mở khóa backbone (`freeze=0`) để phát hiện vật nhỏ ở xa.

**Giới hạn của bằng chứng:** Toàn bộ quá trình so sánh và chọn cấu hình đều dựa trên cùng một tập `test_real` rất nhỏ gồm **24 ảnh** (108 `car` và chỉ **23 `person`**). Với kích thước mẫu nhỏ như vậy, mỗi box `person` đã ảnh hưởng hơn 4% recall, nên chênh lệch vài điểm AP50 giữa các cấu hình có thể chịu nhiễu từ phương sai huấn luyện (mới chạy với `seed=0`) và rủi ro overfitting gián tiếp vào `test_real` (selection bias). Ngoài ra, do `exp6_best_640` chỉ lọc ảnh ban ngày trời quang, hiệu năng thực tế trên tập chấm riêng của Coach có thể biến động nếu tập chấm chứa cảnh thiếu sáng, mưa hoặc góc camera khác với 24 ảnh đã dùng.
