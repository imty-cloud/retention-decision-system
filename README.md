# Hệ thống ra quyết định giữ chân khách hàng đa kênh

Dashboard tương tác: <https://retention-decision-system.streamlit.app>

## Giới thiệu

Dự án xây dựng một hệ thống hỗ trợ ra quyết định khép kín cho bài toán: với ngân sách khuyến mãi và số cuộc gọi chăm sóc có hạn,
nên gửi ưu đãi nào, cho khách hàng nào, qua kênh nào để giữ chân khách hàng hiệu quả nhất.

Hệ thống đi qua 8 giai đoạn: thiết kế bài toán và dữ liệu → dự báo xác suất mua lại → giải thích mô hình → ước lượng tác động nhân quả của ưu đãi →
tối ưu phân bổ (Predict-Then-Optimize, SPO+) → giải bài toán tối ưu nguyên MILP → bộ điều phối hành động có ràng buộc an toàn → triển khai và giám sát.
Phần kiểm định ngoài được thực hiện trên bộ dữ liệu thử nghiệm ngẫu nhiên thật (Hillstrom).

Dữ liệu chính: **Online Retail II** (UCI, giấy phép CC BY 4.0), kết hợp lớp can thiệp bán tổng hợp để có đáp án đối chiếu.

## Kết quả chính

Khi kiểm tra trên tập Locked Test (chỉ mở một lần), hệ thống đạt 7 trong 8 tiêu chí của cổng phát hành.
Tiêu chí về mức tổn thất quyết định (G4b) chưa đạt, nên **kết luận là chưa nên triển khai toàn phần**, chỉ nên thí điểm.
Chi tiết từng bảng, từng hình có trong bài tiểu luận và thư mục `outputs/`.

## Cấu trúc thư mục

```
configs/       tham số thiết kế và ngưỡng cổng phát hành
src/           mã nguồn từng giai đoạn (s1 … s8b) và kiểm định ngoài (s9)
tests/         kiểm thử tự động (pytest)
tools/         script sinh bảng và hình phụ trợ
notebooks/     notebook chạy tuần tự các giai đoạn
models/        mô hình đã huấn luyện
data/          dữ liệu thô (online_retail_ii.zip) và dữ liệu đã xử lý
outputs/       bảng, hình, manifest kết quả
retention_streamlit/   mã nguồn dashboard
```

## Chạy thử

Yêu cầu Python 3.11 trở lên.

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python -m pytest -q
```

Chạy dashboard trên máy:

```bash
pip install -r retention_streamlit/requirements.txt
streamlit run retention_streamlit/streamlit_app.py
```

Chạy lại toàn bộ pipeline sẽ ghi đè dữ liệu và mô hình đã có, nên chỉ làm trên bản sao của dự án.

## Dữ liệu và giấy phép

- **Online Retail II** – Chen, D. (2012), UCI Machine Learning Repository, CC BY 4.0: <https://doi.org/10.24432/C5CG6D>. Có trong `data/raw/online_retail_ii.zip`.
- **Hillstrom** – MineThatData E-Mail Analytics And Data Mining Challenge (2008). Không có giấy phép rõ ràng nên không đưa vào kho; script `s9` tự tải khi chạy.
