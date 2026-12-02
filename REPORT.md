# Báo cáo Day 18

Giữ đúng bốn mục dưới đây. Mỗi mục cần ít nhất 80 ký tự văn xuôi. Bảng, tiêu đề và dòng gợi ý không được tính. Thay các dấu `…` ở chỗ cần điền.

Mã số: 2A202604043
Link fork GitHub: https://github.com/minh23012003/K5-L2-DAY18-NguyenVietMinh-2A202604043-DomainGapAugmentation
Nơi train và thiết bị (CPU/GPU): Máy cá nhân, GPU NVIDIA GeForce RTX 3050 Laptop 4 GB (torch 2.14.1+cu126, ultralytics 8.4.214)

## 1. Dữ liệu và rà nhãn

> Ghi số box giữ, chỉnh, thêm và xóa từ lệnh `labels`. Nêu lỗi gán nhãn và một trường hợp khó quyết định. Dẫn ít nhất hai tên ảnh.

| Tập | car | person | Giữ nguyên | Chỉnh | Thêm | Xóa |
|---|---:|---:|---:|---:|---:|---:|
| test_real (24 ảnh) | 103 | 25 | 121 | 5 | 2 | 17 |
| real_train (30 ảnh) | 132 | 14 | 141 | 1 | 4 | 35 |

Lỗi gán nhãn nhiều nhất của YOLO26x nằm ở tập train: model gán nắp capo của chính xe gắn camera thành `car`. Đó là những box rất rộng và dẹt (khoảng 266×31 px) ở mép dưới ảnh. Tôi xóa 28 box như vậy trong 16 ảnh, ví dụ r045, r047, r050 và r053, nên số box xóa ở tập train (35) cao hơn hẳn tập test (17). Lỗi thứ hai là gán người đang đi xe máy hoặc xe đạp thành `person`; theo quy tắc nhãn, những box này phải bỏ.

Trường hợp khó quyết định là vật ở xa có kích thước sát ngưỡng 12×12 px. Ở r060 tôi thêm một car 12×12 và ở r016 thêm một car 14×14. Ngược lại, box có một cạnh dưới 12 px như car 10×19 ở r030 thì tôi xóa.

## 2. Baseline và domain gap

> Lấy số liệu từ hàng `synth_only` trong `compare`. Điền AP50 synth trừ AP50 thật vào dòng dưới, làm tròn đến một chữ số thập phân. Dẫn tên ảnh có vật bị bỏ sót và nêu một khác biệt giữa ảnh thật với ảnh mô phỏng.

Domain gap (điểm AP50): 61.2

| Baseline | AP50 thật | AP50 car (ảnh thật) | AP50 person (ảnh thật) | AP50 synth |
|---|---:|---:|---:|---:|
| real_only | 47.3 | 60.0 | 34.6 | 85.2 |
| synth_only | 35.8 | 43.4 | 28.2 | 97.0 |

`synth_only` đạt 97,0 AP50 trên 24 ảnh mô phỏng nhưng chỉ 35,8 trên 24 ảnh thật, nên domain gap là 97,0 − 35,8 = 61,2 điểm. Ở ngưỡng tin cậy 0,25, model này bỏ sót 72/103 car và 19/25 person của ảnh thật. Recall chỉ 28,9 so với 53,9 của `real_only`, dù precision cao hơn (84,1 so với 67,6): model ít đoán sai nhưng không nhận ra phần lớn vật thật.

Trong `results/synth_only_misses.jpg`, lỗi không chỉ nằm ở vật nhỏ. Ở r015, model bỏ sót cả hai xe lớn (151×116 và 82×157 px) đang đỗ sát nhau và bị che một phần. Ở r028, cảnh ngã tư hoặc bãi đỗ có xe đỗ theo nhiều hướng, model sót 14/15 vật, kể cả một car 131×121. Khác biệt rõ nhất giữa ảnh thật và ảnh mô phỏng là chi tiết bề mặt (texture): xe và người trong CARLA đơn giản, ít chi tiết hơn thực tế. Vì vậy đặc trưng học từ ảnh mô phỏng không khớp với xe thật bị che hay nhìn từ góc lạ.

## 3. Quá trình thử nghiệm

> Với mỗi lượt, ghi giả thuyết, thay đổi, kết quả và quyết định cho lượt sau. Nêu cách lọc và số ảnh mô phỏng đã dùng. Dẫn ảnh để nhận xét vật thể và box sau biến đổi.

Mọi lượt dùng 30 ảnh thật (`real` 1), 400 bước, imgsz 480, freeze 10 và seed 0, trừ khi ghi khác. Mỗi lượt chỉ đổi một yếu tố so với lượt làm nền. Tôi không sửa `scripts/augment.py`.

| Lượt | Nền | Thay đổi | Ảnh synth dùng | AP50 thật | car | person | Chênh so với nền |
|---|---|---|---|---:|---:|---:|---:|
| thu1 | real_only | thêm ảnh synth | 200, không lọc | 50.5 | 63.0 | 38.1 | +3.2 |
| thu2 | thu1 | 200 → 100 ảnh synth | 100, không lọc | 50.2 | 65.7 | 34.7 | −0.3 |
| thu3 | thu2 | `fliplr` 0.5 (đơn giản) | 100, không lọc | 49.2 | 64.8 | 33.7 | −1.0 |
| thu4 | thu1 | lọc `min_car` 1 | 200 trong 231 ảnh có xe | 53.6 | 67.2 | 40.0 | +3.1 |
| thu5 | thu4 | `mosaic` 1.0 (nâng cao) | 200 trong 231 ảnh có xe | 62.6 | 67.5 | 57.7 | +9.0 |
| thu5s1 | thu5 | seed 1 | 200 trong 231 ảnh có xe | 55.9 | 65.5 | 46.2 | −6.7 |
| thu6 | thu5 | 400 → 800 bước | 200 trong 231 ảnh có xe | 57.3 | 64.1 | 50.5 | −5.3 |

**thu1 và thu2: số lượng synthetic.** Giả thuyết của thu1 là thêm 200 ảnh mô phỏng giúp model thấy nhiều vật hơn nên AP50 trên ảnh thật tăng. Kết quả đạt 50,5, hơn `real_only` 3,2 điểm, nhưng mức này vẫn nằm trong khoảng chênh do lấy mẫu. Vì vậy ở thu2 tôi giảm còn 100 ảnh để xem số lượng có quan trọng không. Kết quả 50,2 gần như bằng thu1: car tăng (63,0 → 65,7) còn person giảm (38,1 → 34,7). Quyết định: 100 hay 200 ảnh không tạo khác biệt rõ. Tôi giữ thu2 làm nền để đo riêng tác động của lật ngang.

**thu3: augmentation đơn giản.** Tôi bật `fliplr` 0,5 với giả thuyết lật ngang giúp model thấy xe và người theo cả hai hướng. Trong `results/thu3_batch.jpg`, box vẫn khớp vật sau khi lật và vật vẫn nhận ra tốt, nên phép biến đổi không làm hỏng nhãn. Tuy vậy AP50 giảm 1,0 xuống 49,2. Quyết định: lật ngang không giúp trên tập này nên không giữ ở các lượt sau.

**thu4: chọn lọc synthetic.** Theo `data/synth.csv`, 217/448 ảnh mô phỏng không có xe nào, trong khi tập thật có 103 car và chỉ 25 person. Tôi giữ 200 ảnh như thu1 nhưng chỉ lấy ảnh có ít nhất một xe (`min_car` 1, còn 231 ảnh để chọn). AP50 lên 53,6, hơn thu1 3,1 điểm, và cả car lẫn person đều tăng. Quyết định: giữ bộ lọc này làm nền cho augmentation nâng cao.

**thu5: augmentation nâng cao.** Ở mục 2, ảnh thật có xe đỗ sát nhau, bị che và đỗ theo nhiều hướng (r015, r028). Vì vậy tôi bật `mosaic` 1,0 để ghép 4 ảnh thành khung cảnh dày vật và nhiều cỡ vật hơn. Trong `results/thu5_batch.jpg`, box vẫn khớp vật sau khi ghép mosaic. AP50 đạt 62,6, hơn thu4 9,0 điểm, chủ yếu nhờ person tăng từ 40,0 lên 57,7. Lượt này có 14 epoch nên Ultralytics tắt mosaic ở 3 epoch cuối (`close_mosaic` 3).

Trong `results/thu5_misses.jpg`, ở ngưỡng tin cậy 0,25, thu5 vẫn bỏ sót 45/103 car và 14/25 person (`real_only` sót 41 car và 17 person). Xe lớn 151×116 ở r015 giờ đã tìm được, nhưng car 82×157 ở cùng ảnh vẫn bị sót, và r028 còn sót 11/15 vật. Các vật còn sót chủ yếu là vật nhỏ ở xa, xe đỗ sát nhau hoặc bị che, và người đứng cạnh xe hoặc trong bóng râm. Người bị sót có chiều cao trung vị 28 px, so với 41 px của toàn bộ person.

**thu5s1 và thu6: kiểm độ ổn định và thời gian train.** Chạy lại đúng cấu hình thu5 với seed 1 (seed đổi cả nhóm 200 ảnh synth được chọn) chỉ đạt 55,9, thấp hơn 6,7 điểm. Vậy một phần mức tăng của thu5 đến từ seed, dù cấu hình này vẫn hơn `real_only` 8,6 điểm. Ở thu6, tăng từ 400 lên 800 bước làm AP50 giảm xuống 57,3. Quyết định: giữ 400 bước và chọn thu5.

## 4. Kết quả và kết luận

> Dán bảng từ `python scripts/lab.py compare`. Ghi cấu hình đã chọn, chênh lệch AP50 so với `real_only` và một giới hạn của việc chọn cấu hình trên cùng 24 ảnh thật.

| Thử nghiệm | Thật+Synth+Aug | Bước | imgsz | freeze | AP50 thật | car | person | Recall | Precision | AP50 synth |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| real_only | 30+0+0 | 400 | 480 | 10 | 47.3 | 60.0 | 34.6 | 53.9 | 67.6 | 85.2 |
| synth_only | 0+448+0 | 400 | 480 | 10 | 35.8 | 43.4 | 28.2 | 28.9 | 84.1 | 97.0 |
| thu5 | 30+200+0 | 400 | 480 | 10 | 62.6 | 67.5 | 57.7 | 53.9 | 71.9 | 100.0 |
| thu6 | 30+200+0 | 800 | 480 | 10 | 57.3 | 64.1 | 50.5 | 55.5 | 78.0 | 99.4 |
| thu5s1 | 30+200+0 | 400 | 480 | 10 | 55.9 | 65.5 | 46.2 | 51.6 | 74.2 | 99.8 |
| thu4 | 30+200+0 | 400 | 480 | 10 | 53.6 | 67.2 | 40.0 | 53.9 | 72.6 | 99.8 |
| thu1 | 30+200+0 | 400 | 480 | 10 | 50.5 | 63.0 | 38.1 | 50.8 | 76.5 | 99.8 |
| thu2 | 30+100+0 | 400 | 480 | 10 | 50.2 | 65.7 | 34.7 | 54.7 | 76.1 | 99.8 |
| thu3 | 30+100+0 | 400 | 480 | 10 | 49.2 | 64.8 | 33.7 | 54.7 | 72.9 | 99.8 |

Cấu hình đã chọn: **thu5** (30 ảnh thật, 200 ảnh synth có ít nhất một xe, `mosaic` 1,0, 400 bước). Cấu hình này đạt 62,6 AP50 trên 24 ảnh thật, hơn `real_only` (47,3) 15,3 điểm. Hai thay đổi được giữ lại là lọc ảnh synth có xe (+3,1 so với thu1) và mosaic (+9,0 so với thu4). Mức tăng của mosaic lớn hơn mức lệch 6,7 điểm khi chỉ đổi seed, còn mức tăng của bộ lọc `min_car` nhỏ hơn mức lệch đó nên chưa tách được khỏi nhiễu. Ngược lại, đổi số lượng synth từ 200 xuống 100, lật ngang và tăng số bước đều không cải thiện.

Giới hạn của bằng chứng: tôi so 7 lượt và chọn cấu hình tốt nhất trên cùng 24 ảnh thật, nên con số 62,6 dễ lạc quan hơn kết quả trên ảnh mới. Tập này chỉ có 103 car và 25 person, nên với person, mỗi vật đúng hay sai đã làm recall đổi 4 điểm. Chỉ đổi seed (thu5s1) đã làm AP50 giảm 6,7 điểm. Với hai seed, thu5 hơn `real_only` 15,3 và 8,6 điểm, nhưng `real_only` mới chạy một seed nên chưa đo được độ dao động của baseline. Vì vậy chưa thể nói chính xác mức tăng thật, và cần một tập ảnh thật riêng (như tập chấm của Coach) để xác nhận.
