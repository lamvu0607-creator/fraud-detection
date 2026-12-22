# Tổng quan đề tài: Fraud Detection Benchmark

Nov 29, 2026 · @Lam Vu

**Benchmark Logistic Regression / Random Forest / LightGBM / XGBoost / MLP trên giao dịch thẻ trực tuyến.** Xây dựng baseline phát hiện gian lận có thể tái lập, đánh giá theo chi phí và ngân sách duyệt tay thay vì theo độ chính xác.

| Hạng mục | Nội dung |
| --- | --- |
| Lĩnh vực | Phân tích rủi ro gian lận (fraud/risk analytics) – Machine Learning có giám sát trên dữ liệu mất cân bằng |
| Dữ liệu | [IEEE-CIS Fraud Detection](https://www.kaggle.com/competitions/ieee-fraud-detection/) (Vesta, Kaggle): 590.540 giao dịch thương mại điện tử, 20.663 giao dịch gian lận (khoảng 3,5%), có nhãn `isFraud` |
| Thời lượng | 6 tuần (0,5 tuần đầu dành cho setup môi trường và tải dữ liệu) |
| Nhân sự | 01 người (tự review theo checklist ở mục 6) hoặc 02 thực tập sinh (chia việc theo mục 7) |
| Phần cứng | Máy cá nhân, GPU RTX 3060 Ti (LightGBM/XGBoost dùng GPU, XGBoost qua `device="cuda"`; RF và LR chạy CPU; MLP TensorFlow chạy CPU trên Windows gốc, muốn dùng GPU phải qua WSL2) |
| Sản phẩm bàn giao | Repository chạy lại được bằng một lệnh, bảng benchmark, báo cáo kỹ thuật, README dạng case study và video demo 10–15 phút cho portfolio |

## 1. Mục tiêu

### 1.1. Mục tiêu tổng quát

Trả lời một câu hỏi nghiệp vụ: **nếu đội duyệt tay chỉ kiểm tra được 1–2% giao dịch mỗi ngày, mô hình nào bắt được nhiều tiền gian lận nhất, và để lọt bao nhiêu?** Baseline này là mốc tham chiếu có thể chạy lại, không phải một bài đua điểm trên bảng xếp hạng Kaggle.

Điểm khác với notebook Kaggle thông thường: chia tập theo thời gian, đặc trưng chỉ dùng thông tin quá khứ, và chọn ngưỡng cảnh báo theo chi phí thay vì mặc định 0,5.

### 1.2. Mục tiêu cụ thể

- **Chuẩn hóa dữ liệu:** ghép hai bảng `train_transaction` và `train_identity`, viết từ điển dữ liệu cho từng nhóm trường, ghi lại mọi quyết định xử lý giá trị thiếu.
- **Thiết kế đặc trưng hành vi:** tự xây tối thiểu 20 đặc trưng (tốc độ giao dịch, độ lệch số tiền so với lịch sử của thẻ, thiết bị/email lần đầu xuất hiện…), tất cả chỉ dùng giao dịch xảy ra trước thời điểm đang xét.
- **Benchmark năm mô hình:** Logistic Regression, Random Forest, LightGBM, XGBoost và MLP (mạng nơ-ron nhiều lớp, TensorFlow/Keras) trên cùng dữ liệu, cùng đặc trưng, cùng cách chia tập.
- **Xử lý mất cân bằng:** so sánh trọng số lớp (class weight), giảm mẫu lớp đa số (undersampling) và SMOTE, chỉ áp dụng trên tập huấn luyện.
- **Định lượng theo nghiệp vụ:** PR-AUC, Recall tại ngân sách cảnh báo, tỷ lệ tiền gian lận bắt được và chi phí kỳ vọng.
- **Hiệu chỉnh và giải thích:** hiệu chỉnh xác suất (calibration) để điểm số đọc được như xác suất thật; dùng SHAP để giải thích từng cảnh báo.
- **Tái lập:** toàn bộ kết quả chạy lại bằng một lệnh, seed cố định, sai lệch chỉ số giữa các lần chạy dưới 1%.
- **Khuyến nghị:** mô hình nào, ngưỡng nào, bao nhiêu cảnh báo mỗi ngày là hợp lý.

### 1.3. Mục tiêu học tập

Sau dự án, trả lời được nành mạch các câu phỏng vấn hay gặp ở vị trí Data Scientist và Fraud/Risk Analyst: vì sao không dùng accuracy, làm sao tránh rò rỉ dữ liệu (data leakage – mô hình vô tình được nhìn thấy thông tin tương lai), chọn ngưỡng thế nào, và trình bày kết quả cho người không làm kỹ thuật.

## 2. Phạm vi đơn giản hóa

Phạm vi được thu hẹp có chủ đích để một người làm xong trong 6 tuần. Các giới hạn dưới đây là quyết định thiết kế, không phải thiếu sót.

### 2.1. Xây dựng dựa trên

| Thành phần | Lựa chọn cố định |
| --- | --- |
| Nguồn dữ liệu | Chỉ `train_transaction.csv` và `train_identity.csv` của IEEE-CIS. Không dùng file test của Kaggle vì nó không có nhãn. |
| Thuật toán | Đúng năm mô hình: `LogisticRegression`, `RandomForestClassifier` (scikit-learn), LightGBM, XGBoost và một MLP đơn giản (TensorFlow/Keras). scikit-learn vẫn dùng cho tiền xử lý, chỉ số và hiệu chỉnh xác suất. |
| Chế độ xử lý | Theo lô (batch) trên dữ liệu tĩnh. Không chấm điểm thời gian thực. |
| Sản phẩm đầu ra | Script/notebook có cấu trúc, file kết quả CSV, biểu đồ, báo cáo. Giao diện demo là phần mở rộng. |

Vì sao không dùng bộ [Credit Card Fraud của ULB](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud) dù nó nổi tiếng hơn: 28 cột của bộ đó đã qua PCA nên không còn gì để làm kỹ thuật đặc trưng, và nó quá quen thuộc với nhà tuyển dụng.

### 2.2. Nằm ngoài phạm vi

- Chấm điểm thời gian thực, học trực tuyến (online learning), đóng gói API.
- Phát hiện đường dây gian lận bằng đồ thị (fraud ring, graph neural network).
- Kiến trúc deep learning phức tạp (TabNet, transformer cho dữ liệu bảng) và ensemble nhiều mô hình để leo bảng xếp hạng. MLP đơn giản nằm trong phạm vi.
- Cố đoán ý nghĩa các trường đã ẩn danh (`V1`–`V339`, `C`, `D`, `M`) ngoài những gì ban tổ chức công bố.
- So sánh điểm với leaderboard Kaggle (cách chia tập khác, không so được).

### 2.3. Giả định và ràng buộc

- **Về nhãn:** `isFraud` dựa trên khiếu nại hoàn tiền (chargeback), nên có độ trễ và có nhiễu. Theo mô tả của ban tổ chức, sau một chargeback thì các giao dịch sau đó của cùng tài khoản cũng bị gắn nhãn gian lận. Hệ quả: mô hình có thể học "nhận ra khách hàng đã từng gian lận" thay vì "nhận ra hành vi gian lận". Phải nêu trong báo cáo và đo bằng ablation (mục 5.6).
- **Về định danh thẻ:** dữ liệu không có mã khách hàng. Phải tự tạo khóa xấp xỉ (`uid`), ví dụ ghép `card1` + `addr1` + ngày mở thẻ suy từ `D1`. Mọi đặc trưng hành vi phụ thuộc chất lượng khóa này, nên phải kiểm tra và ghi rõ cách tạo.
- **Về thời gian:** `TransactionDT` là số giây tính từ một mốc không công bố. Giờ trong ngày và ngày trong tuần chỉ là tương đối.
- **Về chi phí:** không có số liệu chi phí thật. Giả định tổn thất khi bỏ lọt = số tiền giao dịch, chi phí duyệt tay mỗi cảnh báo là một hằng số, rồi phân tích độ nhạy theo hằng số đó.
- **Về tài nguyên:** bảng ghép có 434 cột. Đọc với kiểu dữ liệu thu nhỏ (float32, category) để vừa RAM; nếu vẫn thiếu, bỏ bớt nhóm `V` theo tương quan và ghi lại cách làm.
- **Về giấy phép:** dữ liệu thuộc cuộc thi Kaggle, phải chấp nhận điều lệ cuộc thi để tải. Repository công khai chỉ chứa mã và hướng dẫn tải, không chứa dữ liệu.

## 3. Kế hoạch theo tuần

Tổng thời lượng 6 tuần. Tuần 2 (đặc trưng) và tuần 4 (ngưỡng theo chi phí) là hai tuần quyết định chất lượng dự án; nếu trễ, cắt bớt phần mở rộng ở tuần 6 chứ không cắt hai tuần này. Benchmark năm mô hình làm tuần 3–4 nặng hơn bản ba mô hình; nếu trễ, áp dụng đúng nguyên tắc trên.

| Tuần | Giai đoạn | Nội dung công việc | Đầu ra kiểm chứng được |
| --- | --- | --- | --- |
| 0,5 | Setup | Tạo môi trường (ghim phiên bản thư viện, gồm cả TensorFlow và XGBoost; kiểm tra cài được trên máy mỗi người), tải dữ liệu từ Kaggle, dựng khung repository, file cấu hình và file nhật ký thí nghiệm. | Repository chạy được lệnh nạp dữ liệu; README mục cài đặt. |
| 1 | Hiểu dữ liệu (EDA) | Tỷ lệ gian lận theo ngày, theo `ProductCD`, theo khoảng tiền, theo email domain và loại thiết bị. Tỷ lệ thiếu của từng nhóm cột. Phân bố có trôi theo thời gian không. Thử dựng khóa `uid` và kiểm tra nó có hợp lý không. | Notebook EDA có biểu đồ; từ điển dữ liệu; danh sách quyết định làm sạch kèm lý do; ghi chú kiểm tra `uid`. |
| 2 | Kỹ thuật đặc trưng | Xây ≥20 đặc trưng theo 5 nhóm: số tiền (log, phần lẻ, độ lệch so với trung bình của thẻ), tốc độ (số giao dịch và tổng tiền của `uid` trong 1 giờ/24 giờ/7 ngày trước), mới lạ (email, thiết bị, địa chỉ lần đầu đi với thẻ này), thời gian (giờ tương đối, khoảng cách tới giao dịch trước), tần suất (frequency encoding `card1`, email domain). Mọi đặc trưng chỉ nhìn về quá khứ. | Module đặc trưng có unit test, gồm một test chống rò rỉ; file Parquet; bảng mô tả từng đặc trưng kèm công thức. |
| 3 | Cài đặt mô hình | Khung benchmark chung (một giao diện `fit` / `predict_proba` cho cả năm mô hình). Chia tập theo thời gian: train / validation / test. Cài LR (kèm chuẩn hóa và mã hóa biến phân loại), RF, LightGBM, XGBoost và MLP (dùng chung pipeline chuẩn hóa/mã hóa với LR, biến phân loại nhiều giá trị dùng embedding; bọc mô hình Keras vào giao diện chung). Chạy lần đầu với tham số mặc định và ba mốc tham chiếu. | Khung chạy đầu–cuối; bảng kết quả đầu tiên; nhật ký thí nghiệm. |
| 4 | Đánh giá & tinh chỉnh | So sánh ba cách xử lý mất cân bằng (áp dụng cho cả MLP). Tinh chỉnh vừa phải trên tập validation (tối đa 50 lượt thử mỗi mô hình; MLP dùng early stopping theo PR-AUC validation để giới hạn thời gian). Hiệu chỉnh xác suất. Chọn ngưỡng theo chi phí và theo ngân sách cảnh báo. Lặp lại 5 seed. | Bảng benchmark đầy đủ 5 mô hình × ≥3 cấu hình × 5 seed; đường PR; đường chi phí theo ngưỡng; biểu đồ hiệu chỉnh. |
| 5 | Phân tích lỗi & củng cố | SHAP toàn cục và cho 20 ca cụ thể (TreeExplainer cho RF/LightGBM/XGBoost; GradientExplainer hoặc KernelExplainer trên mẫu nhỏ cho MLP). Review gian lận bị bỏ lọt có số tiền lớn nhất và cảnh báo sai điểm cao nhất. Hiệu năng theo phân khúc. Ablation theo nhóm đặc trưng và ablation bỏ `uid`. Kiểm tra tái lập trên môi trường mới. | Bảng phân tích theo phân khúc; báo cáo review; kết quả ablation; xác nhận chạy lại được. |
| 6 | Báo cáo & portfolio | Hoàn thiện báo cáo kỹ thuật, README dạng case study một trang, quay video demo. Viết dòng mô tả dự án cho CV. | Báo cáo ≥10 trang; README; video 10–15 phút; repository công khai. |

Sơ đồ dưới đây cho thấy các bước nối với nhau thế nào.

*Diagram: Dữ liệu chỉ chảy từ quá khứ sang tương lai; tập test mở một lần (luồng dự án · 6 tuần, chia tập theo thời gian)*

+ CSV gốc · 2 bảng, 434 cột
+ Làm sạch, ghép · Tuần 1
+ Khóa uid · Tuần 1 · tự kiểm tra
+ Đặc trưng · Tuần 2 · chỉ quá khứ
+ Train · \~4 tháng đầu
+ Validation · tháng 5
+ Test · tháng 6
+ Huấn luyện · LR · Random Forest · LightGBM · XGBoost · MLP · + 3 mốc tham chiếu · Tuần 3
+ Tinh chỉnh · chọn ngưỡng theo chi phí · Tuần 4
+ Đánh giá cuối · mở đúng một lần · Tuần 5
+ Báo cáo, portfolio · Tuần 6
+ CSV gốc → Làm sạch, ghép
+ Làm sạch, ghép → Khóa uid
+ Khóa uid → Đặc trưng
+ Train → Huấn luyện
+ Validation → Tinh chỉnh
+ Test → Đánh giá cuối
+ Huấn luyện → Tinh chỉnh
+ Tinh chỉnh → Đánh giá cuối
+ Đánh giá cuối → Báo cáo, portfolio
+ Đặc trưng — Train, Test: chia theo thời gian, không chia ngẫu nhiên

Mô hình học trên train, ngưỡng được chốt trên validation, và chỉ đến tuần 5 mới được nhìn kết quả trên test.

## 4. Tiêu chí hoàn thành

Dự án coi là xong khi đạt đủ 10 tiêu chí bắt buộc. Mỗi tiêu chí kiểm chứng được, không chấm theo cảm tính.

### 4.1. Tiêu chí bắt buộc

| TT | Hạng mục | Điều kiện đạt |
| --- | --- | --- |
| 1 | Tính tái lập | Người khác chạy toàn bộ pipeline trên máy sạch bằng một lệnh theo README, chỉ số sai lệch không quá 1% so với báo cáo. Seed cố định ở mọi bước ngẫu nhiên; với MLP dùng `tf.keras.utils.set_random_seed` và `tf.config.experimental.enable_op_determinism()`. |
| 2 | Pipeline dữ liệu | Từ CSV gốc đến ma trận đặc trưng chạy tự động, có ghi log. Mọi quyết định làm sạch được ghi lại kèm lý do. |
| 3 | Bộ đặc trưng | Tối thiểu 20 đặc trưng tự xây, mỗi cái có tên, công thức, kiểu dữ liệu và ý nghĩa. Có test chứng minh đặc trưng tại thời điểm t chỉ dùng giao dịch trước t. |
| 4 | Bảng benchmark | Đủ 5 mô hình × ≥3 cấu hình, chạy 5 seed, báo cáo trung bình kèm độ lệch chuẩn cho mọi chỉ số. |
| 5 | Bộ chỉ số | Đủ các chỉ số ở mục 5.4, gồm PR-AUC, Recall tại ngân sách, tỷ lệ tiền gian lận bắt được, chi phí kỳ vọng và thời gian chạy. |
| 6 | So sánh với mốc tham chiếu | Năm mô hình được đặt cạnh ba mốc: chấm điểm ngẫu nhiên, một luật đơn giản và LR chỉ dùng trường gốc. |
| 7 | Phân tích lỗi | Review tối thiểu 50 cảnh báo sai và 50 gian lận bị bỏ lọt, có bảng phân loại. Có phân tích hiệu năng theo phân khúc. |
| 8 | Báo cáo kỹ thuật | Tối thiểu 10 trang: dữ liệu, phương pháp, kết quả, phân tích, hạn chế, khuyến nghị. Người ngoài đọc hiểu và làm lại được. |
| 9 | Chất lượng mã nguồn | Cấu trúc thư mục rõ ràng, không hard-code đường dẫn, tham số nằm trong file cấu hình, đã tự review theo checklist ở mục 6. |
| 10 | Trình bày | README case study đọc trong 3 phút hiểu được kết quả; video demo 10–15 phút; trả lời được bộ câu hỏi ở mục 6.3. |

### 4.2. Tiêu chí mở rộng (không bắt buộc)

- Ứng dụng Streamlit nhỏ: nhập một giao dịch, xem điểm rủi ro và lý do (SHAP).
- Thêm CatBoost để mở rộng phổ so sánh nhóm gradient boosting.
- Đánh giá độ trôi: huấn luyện trên tháng 1–2, kiểm thử lần lượt trên các tháng sau để xem hiệu năng giảm nhanh cỡ nào.
- So sánh mô hình có giám sát với Isolation Forest để nối với kinh nghiệm UEBA trước đó.

**Lưu ý:** không đặt ngưỡng tối thiểu cho PR-AUC. Tiêu chí là chất lượng thực nghiệm, không phải con số đẹp. Một con số quá đẹp (ví dụ PR-AUC gần 1) là dấu hiệu cần kiểm tra rò rỉ trước khi vui.

## 5. Phương pháp đánh giá

Khác UEBA, ở đây có nhãn thật, nên thách thức không phải là "đánh giá khi không có nhãn" mà là **đánh giá sao cho không tự lừa mình**: mất cân bằng lớp, rò rỉ thời gian, nhãn có nhiễu, và chỉ số không phản ánh chi phí thật.

### 5.1. Chia tập dữ liệu

Chia theo thời gian, tuyệt đối không chia ngẫu nhiên. Dữ liệu phủ khoảng 6 tháng: khoảng 4 tháng đầu để huấn luyện, tháng thứ 5 để tinh chỉnh và chọn ngưỡng, tháng cuối chỉ mở ra một lần để báo cáo kết quả cuối.

Vì sao: chia ngẫu nhiên cho mô hình "nhìn thấy tương lai" (giao dịch sau của cùng một thẻ nằm trong tập huấn luyện), nên điểm số cao giả. Thực tế, mô hình luôn học từ quá khứ và chấm điểm cho tương lai.

### 5.2. Lớp 1 – Nhãn thật (định lượng chính)

Dùng `isFraud` làm nhãn đánh giá chính, nhưng ghi nhớ hai điểm yếu ở mục 2.3: nhãn lan theo tài khoản, và gian lận không bị khiếu nại thì nằm trong lớp "hợp lệ". Chỉ số thu được vì vậy là ước lượng trên dữ liệu này, không phải cam kết hiệu năng khi triển khai.

### 5.3. Lớp 2 – Mốc tham chiếu

- **Ngẫu nhiên:** PR-AUC của nó xấp xỉ tỷ lệ gian lận (khoảng 0,035). Đây là sàn.
- **Luật đơn giản:** cảnh báo khi số tiền vượt một phân vị cao, hoặc khi thẻ có quá nhiều giao dịch trong 1 giờ. Đây là thứ đội vận hành làm được không cần ML; không vượt được nó thì chưa đáng triển khai.
- **LR trên trường gốc:** đo giá trị gia tăng của bộ đặc trưng tự xây và của mô hình phi tuyến.

### 5.4. Bộ chỉ số

| Chỉ số | Ý nghĩa | Vai trò |
| --- | --- | --- |
| PR-AUC (Average Precision) | Diện tích dưới đường Precision–Recall | Chỉ số chính, vì nó không bị "độn" bởi 96,5% giao dịch hợp lệ như accuracy hay ROC-AUC |
| ROC-AUC | Khả năng phân tách tổng thể hai lớp | Chỉ số phụ, để đối chiếu với tài liệu khác |
| Recall tại ngân sách (1%, 2%, 5% giao dịch mỗi ngày) | Tỷ lệ gian lận bắt được khi chỉ duyệt được chừng ấy giao dịch | Gắn kết quả với năng lực của đội duyệt tay |
| Precision@k | Tỷ lệ cảnh báo đúng trong k cảnh báo điểm cao nhất | Phản ánh trải nghiệm của người duyệt |
| Tỷ lệ tiền gian lận bắt được | Tổng tiền của gian lận bắt được / tổng tiền gian lận | Bắt 10 vụ nhỏ khác bắt 1 vụ lớn |
| Chi phí kỳ vọng | Công thức bên dưới | Căn cứ chọn ngưỡng |
| Brier score / biểu đồ hiệu chỉnh | Điểm 0,8 có thật sự nghĩa là 80% khả năng gian lận không | Cần khi điểm số dùng để ra quyết định |
| Thời gian huấn luyện / suy luận | Đo trên cùng máy | Khả năng mở rộng |

Chi phí kỳ vọng tại một ngưỡng, với c là chi phí duyệt một cảnh báo và amount là số tiền giao dịch:

```latex
\text{Cost} = \sum_{i \in FN} \text{amount}_i + c \cdot (TP + FP)
```

Ngưỡng tốt nhất là ngưỡng làm Cost nhỏ nhất trên tập validation, rồi giữ nguyên khi áp lên tập test.

### 5.5. Lớp 3 – Đánh giá định tính

Xem tay 50 cảnh báo sai có điểm cao nhất và 50 vụ gian lận bị bỏ lọt có số tiền lớn nhất. Phân loại từng ca: (a) mô hình sai thật; (b) nhãn có vẻ sai hoặc đáng ngờ; (c) thiếu thông tin để mô hình nào bắt được. Dùng SHAP để viết một câu lý do cho mỗi ca.

### 5.6. Kiểm soát tính vững

- Lặp mỗi thí nghiệm với 5 seed; báo cáo trung bình ± độ lệch chuẩn.
- Độ nhạy theo chi phí duyệt c: thử nhiều giá trị, xem ngưỡng tối ưu và mô hình thắng có đổi không.
- Ablation theo nhóm đặc trưng (số tiền, tốc độ, mới lạ, thời gian, tần suất) để đo đóng góp.
- Ablation bỏ toàn bộ đặc trưng dựa trên `uid`: nếu điểm tụt mạnh, phần lớn hiệu năng đến từ việc nhận ra tài khoản đã bị gắn nhãn, không phải từ hành vi.
- Phân tích theo phân khúc: `ProductCD`, khoảng tiền, thẻ mới xuất hiện so với thẻ đã có lịch sử.
- Mọi lần chạy ghi vào một file nhật ký chung: thời điểm, mã commit, cấu hình, seed, kết quả.

## 6. Tự kiểm và trình bày cho portfolio

Làm một mình thì không có "người đối trọng" như đề tài hai người, nên thay bằng checklist cố định và một người chạy lại ở cuối dự án.

### 6.1. Nguyên tắc làm việc một mình

- **Chờ một đêm rồi review:** không merge code trong cùng ngày viết; hôm sau đọc lại pull request của chính mình theo checklist 6.2.
- **Nhật ký tuần:** cuối mỗi tuần viết 5 dòng: đã xong gì, quyết định gì và vì sao, còn gì vướng. Nhật ký này là nguyên liệu cho báo cáo và cho phỏng vấn.
- **Khóa tập test:** không nhìn kết quả trên tháng cuối cho đến tuần 4. Nhìn sớm là vô tình tinh chỉnh theo nó.
- **Người chạy lại:** tuần 5, nhờ một người bạn clone repo và chạy theo README. Mọi chỗ họ bị vướng là một lỗi README.

### 6.2. Checklist tự review

- [ ] Đặc trưng mới có dùng thông tin của chính giao dịch đó hoặc giao dịch sau nó không?
- [ ] Thống kê dùng để mã hóa hoặc chuẩn hóa có được tính chỉ trên tập train không?
- [ ] SMOTE hoặc undersampling có bị áp lên tập validation/test không?
- [ ] Ngưỡng có được chọn trên validation rồi giữ nguyên cho test không?
- [ ] Có đường dẫn hoặc tham số nào bị viết cứng trong code không?
- [ ] Kết quả mới đã ghi vào nhật ký thí nghiệm kèm mã commit chưa?

### 6.3. Câu hỏi phỏng vấn phải trả lời được

1. Vì sao accuracy 96,5% của một mô hình luôn đoán "hợp lệ" là vô nghĩa, và bạn dùng chỉ số gì thay thế?
2. Bạn chia tập thế nào, và điều gì xảy ra nếu chia ngẫu nhiên?
3. Nêu một chỗ trong dự án mà rò rỉ dữ liệu có thể xảy ra và cách bạn chặn nó.
4. Bạn chọn ngưỡng cảnh báo bằng cách nào? Nếu chi phí duyệt tay tăng gấp đôi thì ngưỡng đổi ra sao?
5. SMOTE có giúp gì cho LightGBM không? Kết quả của bạn nói gì?
6. Nhãn của bộ dữ liệu có vấn đề gì, và nó ảnh hưởng cách đọc kết quả ra sao?
7. Giải thích một cảnh báo cụ thể cho một người không biết ML.
8. Nếu đưa lên production, bạn sẽ theo dõi gì để biết mô hình đang xuống cấp?
9. Vì sao MLP thường thua gradient boosting trên dữ liệu bảng? Kết quả của bạn có khớp không?
10. LightGBM và XGBoost khác nhau ở đâu, có đáng giữ cả hai trong benchmark không?

### 6.4. Mẫu dòng mô tả trên CV

Viết sau khi có số thật, theo khuôn: *Xây dựng benchmark phát hiện gian lận trên 590 nghìn giao dịch thẻ (IEEE-CIS), chia tập theo thời gian; LightGBM với \[N\] đặc trưng hành vi đạt PR-AUC \[x\] so với \[y\] của luật nền, bắt \[z\]% tiền gian lận khi chỉ duyệt 2% giao dịch.*

## 7. Phân chia công việc cho 2 người (gợi ý)

Nếu làm hai người, công việc được chia theo hạng mục bàn giao, không chia theo tầng. Mỗi người đều đi qua trọn chuỗi dữ liệu → đặc trưng → mô hình → đánh giá, để kết thúc dự án không ai chỉ biết một nửa bài toán.

### 7.1. Nguyên tắc phân chia

- **Chủ trì và đối trọng:** mỗi hạng mục có đúng một người chủ trì, chịu trách nhiệm cuối cùng, và một người đối trọng. Đối trọng review, chạy lại được sản phẩm trên máy mình và chất vấn các lựa chọn thiết kế.
- **Luân phiên ở mọi tầng:** ở mỗi tầng (dữ liệu, đặc trưng, mô hình, đánh giá, phân tích), hai người thay nhau giữ vai chủ trì.
- **Không tự phê duyệt:** không ai merge mã của chính mình; mọi pull request cần người còn lại duyệt theo checklist ở mục 6.2.
- **Làm cặp ở chỗ định hình kiến trúc:** khung benchmark và cách chia tập theo thời gian được làm chung (pair programming), vì mọi thí nghiệm sau đều dựa trên nó.

### 7.2. Bản đồ chủ trì – đối trọng

| Tầng | Hạng mục bàn giao | Chủ trì | Đối trọng |
| --- | --- | --- | --- |
| Dữ liệu | EDA và từ điển dữ liệu bảng `train_transaction` | TTS A | TTS B |
| Dữ liệu | EDA và từ điển dữ liệu bảng `train_identity` | TTS B | TTS A |
| Dữ liệu | Pipeline ghép, làm sạch; dựng và kiểm tra khóa `uid` | TTS B | TTS A |
| Đặc trưng | Nhóm số tiền và tần suất | TTS A | TTS B |
| Đặc trưng | Nhóm tốc độ, mới lạ và thời gian (các nhóm cần `uid`) | TTS B | TTS A |
| Mô hình | Khung benchmark, chia tập theo thời gian, Logistic Regression | Làm chung | Người ngoài chạy lại |
| Mô hình | Random Forest; mốc ngẫu nhiên và luật đơn giản | TTS A | TTS B |
| Mô hình | LightGBM; mốc LR trên trường gốc | TTS B | TTS A |
| Mô hình | XGBoost | TTS A | TTS B |
| Mô hình | MLP (TensorFlow/Keras) | Làm chung | Người ngoài chạy lại |
| Đánh giá | Xử lý mất cân bằng (class weight, undersampling, SMOTE) | TTS A | TTS B |
| Đánh giá | Bộ chỉ số, hàm chi phí, chọn ngưỡng, hiệu chỉnh xác suất | TTS B | TTS A |
| Phân tích | SHAP và phân tích theo phân khúc | TTS A | TTS B |
| Phân tích | Ablation nhóm đặc trưng, ablation bỏ `uid`, kiểm tra tái lập | TTS B | TTS A |
| Chung | Review 50 cảnh báo sai và 50 gian lận bị lọt | Cả hai chấm độc lập rồi đối chiếu | — |
| Chung | Báo cáo, README, demo | Mỗi người viết phần mình chủ trì | Người còn lại đọc duyệt |

### 7.3. Đầu việc theo tuần

| Tuần | TTS A | TTS B | Làm chung |
| --- | --- | --- | --- |
| 0,5 | Dựng khung repo, file cấu hình, file nhật ký thí nghiệm | Tải dữ liệu Kaggle, viết script nạp dữ liệu | Mỗi người cài được môi trường trên máy mình |
| 1 | EDA bảng transaction: tỷ lệ gian lận theo ngày, `ProductCD`, khoảng tiền, email domain; kiểm tra trôi theo thời gian | EDA bảng identity: thiết bị, tỷ lệ thiếu; pipeline ghép hai bảng; dựng và kiểm tra `uid` | Thống nhất danh sách quyết định làm sạch |
| 2 | Nhóm đặc trưng số tiền và tần suất | Nhóm đặc trưng tốc độ, mới lạ, thời gian | Review chéo unit test chống rò rỉ |
| 3 | Random Forest; XGBoost; mốc ngẫu nhiên và luật đơn giản | LightGBM; mốc LR trên trường gốc | Khung benchmark, chia tập theo thời gian, LR, MLP (làm cặp) |
| 4 | Xử lý mất cân bằng; tinh chỉnh Random Forest và XGBoost | Bộ chỉ số, hàm chi phí, chọn ngưỡng, hiệu chỉnh xác suất; tinh chỉnh LightGBM | Tinh chỉnh MLP; chạy 5 seed cho toàn bộ benchmark |
| 5 | SHAP và phân tích theo phân khúc | Ablation và kiểm tra tái lập trên máy sạch | Review độc lập 50 cảnh báo sai + 50 gian lận bị lọt, rồi đối chiếu |
| 6 | Ghép báo cáo kỹ thuật; README case study | Dọn repo; quay video demo | Viết phần mình chủ trì; tập demo trước nghiệm thu |
