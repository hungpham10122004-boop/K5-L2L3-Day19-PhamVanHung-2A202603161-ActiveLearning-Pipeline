# Báo cáo Day 19 · Active learning

Giữ các đề mục và điền nội dung vào từng chỗ trống. Nếu chưa có dữ liệu, điền `N/A` và lý do. Giữ thông tin cá nhân ngoài báo cáo.

## 1. Dữ liệu

- **Weight khởi tạo** `yolo26n.pt` (COCO). Mọi vòng dùng cùng weight và cùng cấu hình mặc định của lab: 50 epoch, `imgsz=640`, `freeze=23`, `seed=19`. Tôi chạy `tools/train.py` trên máy bằng CPU thay cho Colab. Notebook và máy dùng cùng phiên bản `ultralytics==8.4.215`.
- **Số ảnh test và số box theo từng lớp** (`car`, `truck`, `pedestrian`) 30 ảnh từ ba đoạn ghi R04, R05, R06 (mỗi đoạn 10 ảnh). Có 99 box: `car` 79, `truck` 9, `pedestrian` 11. Bốn ảnh không có vật đạt tiêu chí và được duyệt với 0 box: d19_035, d19_068, d19_139, d19_267.
- **Cách tôi chọn 20 ảnh vòng 0 và lý do** Tôi dùng `al.py init --seed 42`, chọn ngẫu nhiên có ràng buộc: hai ảnh cùng đoạn ghi phải cách nhau ít nhất 3 giây. Kết quả trải đều trên cả 7 đoạn ghi của pool: R01, R02, R03, R07, R08, R09 mỗi đoạn 3 ảnh, R10 có 2 ảnh. Tôi giữ nguyên danh sách này vì hai lý do. Thứ nhất, tập train đầu tiên cần đủ loại bối cảnh: ngã tư, đường phố có xe đỗ, ngược sáng, bóng râm. Thứ hai, chọn ngẫu nhiên không thiên về loại ảnh nào, nên vòng 0 là mốc khách quan để so với các ảnh do model chọn ở vòng sau. Tập này có 48 box (car 34, truck 7, pedestrian 7) và 4 ảnh không có vật, giúp model học cả ảnh không có gì.
- **Quy ước tôi tự thêm khi gán nhãn** (kèm ID ảnh nếu có)
  - Xe tải chở khung lưới hoặc lồng thép phía sau (xe công trình, xe chở thiết bị) xếp vào `truck`, kể cả khi cabin trông giống pickup. Ví dụ: d19_007, d19_047, d19_113, d19_119 và d19_029.
  - Xe tải đứng sau xe con, chỉ thấy phần thùng phía trên, vẫn gán `truck` nếu nhận ra thùng hàng. Box chỉ ôm phần thấy. Ví dụ: d19_007 (box 5), d19_029 (box 3), d19_119 (box 3).
  - Xe bị che một phần, cao đúng ngưỡng 16 px và không rõ hình xe thì bỏ. Ví dụ: d19_207, d19_239.
  - Xe đỗ ở mép ảnh, chỉ còn một mảnh nhưng vẫn nhận ra là xe con thì vẫn gán, box dừng ở mép ảnh. Ví dụ: d19_210 (box 3), d19_239 (box 8).

## 2. Kết quả từng phase

Dán bảng từ `results/summary.md` sau khi chạy `python3 tools/al.py summary`.

**AP50** đo chất lượng phát hiện của từng lớp ở ngưỡng [IoU](docs/GUIDELINE.md#2-cách-vẽ-box) 0,50. **mAP50** là trung bình AP50 của các lớp có nhãn trong bộ test. Dấu `–` nghĩa là chỉ số chưa xác định, chẳng hạn AP50 của một lớp không có nhãn test.

| Model | Ảnh train | mAP50 | Precision | Recall | F1 | AP50 car | AP50 truck | AP50 pedestrian |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| baseline | 0 | 0.713 | 0.816 | 0.808 | 0.812 | 0.900 | 0.416 | 0.823 |
| round0 | 20 | 0.764 | 0.808 | 0.848 | 0.828 | 0.935 | 0.538 | 0.819 |
| round1 | 35 | 0.761 | 0.824 | 0.848 | 0.836 | 0.938 | 0.562 | 0.782 |
| round2 | 50 | 0.789 | 0.789 | 0.869 | 0.827 | 0.921 | 0.616 | 0.830 |

Số TP, FP và FN theo lớp ở ngưỡng tin cậy 0,25, lấy từ `results/*/metrics.json`:

| Model | car TP / FP / FN | truck TP / FP / FN | pedestrian TP / FP / FN |
|---|---|---|---|
| baseline | 67 / 8 / 12 | 6 / 9 / 3 | 7 / 1 / 4 |
| round0 | 73 / 10 / 6 | 5 / 9 / 4 | 6 / 1 / 5 |
| round1 | 73 / 12 / 6 | 5 / 5 / 4 | 6 / 1 / 5 |
| round2 | 75 / 17 / 4 | 6 / 5 / 3 | 5 / 1 / 6 |

## 3. Từng vòng active learning

Dùng số ảnh trong `selections/roundN.txt` làm mẫu số. Lấy số box từ `labels/roundN.edits.json`. Nếu còn ảnh chưa duyệt, ghi lý do.

| Vòng | Số ảnh đã duyệt / số ảnh được chọn | Số box giữ / chỉnh / đổi lớp / thêm / xóa | ID ảnh bất định tiêu biểu và vì sao model phân vân |
|---|---:|---|---|
| round1 | 15 / 15 | 72 / 2 / 0 / 5 / 5 | **d19_119** (điểm bất định 0,93) và **d19_029** (0,91): một xe chở khung lưới lớn ngay phía trước, cabin giống pickup nhưng thân là thùng chuyên dụng. Model vẽ cả box `car` lẫn `truck` chồng lên nhau, tôi giữ `truck` và xóa box thừa. **d19_177** (0,92): dãy xe đỗ sát nhau ở lề phải, bị che lẫn nhau nên model không chắc nên tách thành mấy xe. |
| round2 | 15 / 15 | 34 / 3 / 1 / 4 / 5 | **d19_088** (0,66): nhiều xe nhỏ ở xa, có cả một truck nhỏ và một người đứng cạnh cột đèn, đều gần ngưỡng kích thước. **d19_022** (0,63): ảnh ngược sáng, tối, có truck ở xa và một xe bị cắt ở mép phải. **d19_071** và **d19_093**: model lại vẽ cặp box `car`/`truck` chồng nhau trên một xe. **d19_057** và **d19_061**: model không có box nào; sau khi rà cả ảnh, tôi duyệt cả hai với 0 box. |

## 4. Phân tích

- **So sánh model sau train với baseline COCO** (dùng AP50 theo từng lớp nếu có)
  - mAP50 tăng từ 0,713 (baseline) lên 0,789 (round2), tức +0,076.
  - Theo từng lớp: `truck` tăng mạnh nhất (0,416 → 0,616, +0,200); `car` tăng ít hơn (0,900 → 0,921, +0,021); `pedestrian` gần như đứng yên (0,823 → 0,830).
  - Recall chung tăng từ 0,808 lên 0,869, còn precision giảm từ 0,816 xuống 0,789. Model round2 bắt được nhiều xe hơn (`car` FN từ 12 còn 4), nhưng cũng sinh nhiều box `car` thừa hơn (FP từ 8 lên 17).
  - Tiến bộ không đều qua các vòng. Round1 gần như không đổi so với round0 (0,761 so với 0,764), round2 mới tăng rõ.
- Lớp nào cải thiện nhiều nhất, lớp nào kém nhất và vì sao?
  - **`truck` cải thiện nhiều nhất.** Model COCO hiểu "truck" khác guideline của lab: nó gọi pickup là truck, nên baseline có 9 FP `truck` và precision lớp này chỉ 0,40. Khi train trên nhãn theo guideline (pickup thường là `car`, xe chở khung hoặc thùng chuyên dụng là `truck`), FP `truck` giảm từ 9 xuống 5 và precision lên 0,55. Ví dụ ở d19_084: baseline gán chiếc pickup đen là `truck` (0,67), còn round2 gán đúng `car` (0,93). Hai vòng active learning chọn đúng những ảnh có xe dễ nhầm car/truck (d19_029, d19_119, d19_071, d19_093), nên được thêm 14 box `truck` vào tập train.
  - **`pedestrian` kém nhất.** AP50 không tăng, recall ở ngưỡng 0,25 còn giảm từ 0,64 xuống 0,45 (FN từ 4 lên 6). Cả tập train chỉ có 12 box người (7 + 4 + 1), trong khi có 136 box `car`. Model chọn ảnh dựa trên độ bất định của box đã dự đoán, nên ưu tiên cảnh nhiều xe, và vòng 2 chỉ thêm đúng 1 người. Sau khi train, độ tin cậy của lớp người bị kéo xuống, nhiều người rơi dưới ngưỡng 0,25. AP50 vẫn giữ được vì AP còn tính cả các dự đoán dưới ngưỡng này.
- **Lỗi theo ID ảnh** (một ví dụ bỏ sót và một ví dụ nhận nhầm nếu có, kèm giả thuyết cho từng lỗi)
  - **Bỏ sót: d19_037, chiếc pickup trắng lớn** ở khoảng (156, 127, 400, 208), nhãn `car`. Baseline gán `truck` (0,89), sai lớp theo guideline. Round2 không có dự đoán nào ≥0,25 cho xe này. Giả thuyết: xe này có giá nóc, đúng loại mà guideline gán `car` còn COCO gán `truck`. Sau khi train, xác suất bị chia giữa hai lớp nên không lớp nào vượt ngưỡng. Tập train có rất ít pickup cỡ lớn ở gần.
  - **Bỏ sót: d19_266, người cúi vào cốp xe** ở khoảng (278, 144, 299, 190). Round2 dự đoán ở đúng vùng này một box `car` (253, 130, 322, 188; 0,39). Giả thuyết: người chồng lên xe, model coi cả cụm là một xe. Tập train gần như không có người đứng sát xe.
  - **Nhận nhầm: d19_084, xe buýt thành phố** bị gán `truck` (246, 73, 424, 189; 0,37). Guideline bỏ xe buýt. Giả thuyết: nhìn từ phía sau, xe buýt giống thùng của box truck. Tập train không có ảnh nào mà xe buýt được đánh dấu là vật cần bỏ, nên model không học được ranh giới này.
  - **Nhận nhầm: d19_253, người đang đạp xe đạp** bị gán `pedestrian` (440, 124, 467, 181; 0,61). Guideline không gán người đang đạp xe. Giả thuyết: model giữ kiến thức "person" của COCO và chỉ có 12 box người để học cách phân biệt người đi bộ với người đạp xe.
- Ảnh model chọn khác gì so với ảnh tôi tự chọn ở vòng 0?
  - Vòng 0 ngẫu nhiên trải đều 7 đoạn ghi, trung bình 2,4 box mỗi ảnh, có 4 ảnh trống.
  - Vòng 1 do model chọn dồn vào R07 (5 ảnh) và R03 (4 ảnh), trung bình 5,3 box mỗi ảnh, không có ảnh trống. Đó là các cảnh đông xe, xe đỗ chồng nhau và xe chở hàng ở gần.
  - Vòng 2 có 2,8 box mỗi ảnh, gồm 2 ảnh trống (theo hạn mức ảnh không có box) và nhiều xe nhỏ ở xa hoặc ngược sáng. Tỉ lệ `truck` tăng (8/42 box), nhưng chỉ có 1 `pedestrian`.
  - Nói cách khác, model tìm đúng chỗ nó yếu về xe (car hay truck, xe nhỏ, xe bị che), nhưng bỏ qua lớp hiếm là người.

Tìm dự đoán theo ID trong `results/roundN/test_predictions.csv`. Trong `preview.jpg`, box xanh là nhãn test và box đỏ là dự đoán. CSV và preview chỉ hiện dự đoán có độ tin cậy từ 0,25. AP50 còn tính dự đoán dưới ngưỡng này.

Nếu `fn = 0` (bỏ sót) hoặc `fp = 0` (nhận nhầm) trong `metrics.json`, ghi `N/A` cho loại lỗi tương ứng, ví dụ `N/A (FP = 0)`.

## 5. Giới hạn

- Bộ test 30 ảnh từ ba đoạn ghi giới hạn cách tôi diễn giải kết quả như thế nào?
  - Cả ba đoạn ghi của test (R04, R05, R06) đều không có trong pool. Vì vậy số đo phản ánh khả năng tổng quát sang đoạn ghi mới, nhưng chỉ trong ba bối cảnh cụ thể.
  - Lớp `truck` chỉ có 9 box, nên một box đúng hay sai làm recall `truck` đổi khoảng 0,11. AP50 `truck` (0,416 → 0,616) dao động rất mạnh và không nên coi là con số chính xác.
  - Lớp `pedestrian` chỉ có 11 box, cũng chịu nhiễu tương tự.
  - Chênh lệch nhỏ như round0 → round1 (−0,003 mAP50) nằm trong mức nhiễu. Tôi chỉ train một lần với một seed, nên không ước lượng được độ dao động giữa các lần train.
  - Tôi không có nhóm đối chứng chọn ngẫu nhiên cùng số ảnh, nên không tách được phần tăng do chọn ảnh bất định với phần tăng chỉ vì có thêm dữ liệu.
- Tôi dừng ở vòng nào, vì sao và sẽ làm gì nếu có thêm hai giờ?
  - Tôi dừng ở round2, là vòng cuối mà rubric yêu cầu. Model đã chọn sẵn danh sách vòng 3 (`selections/round3.txt`, `prelabels/round3.xml`), nhưng vòng 3 là tùy chọn và không cộng điểm, nên tôi dành thời gian cho báo cáo.
  - Nếu có thêm hai giờ, tôi sẽ:
    1. Làm vòng 3.
    2. Train lại round0–round2 với 2–3 seed khác nhau để biết chênh lệch bao nhiêu là nhiễu.
    3. Chạy một nhánh đối chứng chọn ngẫu nhiên cùng 50 ảnh, để so active learning với chọn ngẫu nhiên.
    4. Thử thêm vào điểm chọn ảnh một trọng số ưu tiên lớp hiếm (`pedestrian`, `truck`), vì cách chọn hiện tại gần như bỏ qua người đi bộ.
