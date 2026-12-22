# Dự báo doanh số bán lẻ Mỹ trong ba tháng

**Liệu cập nhật xu hướng và mùa vụ có tốt hơn lấy doanh số cùng kỳ năm trước?** Trên 60 mốc đánh giá, Holt-Winters có MAE trung bình 9,48 tỷ USD, thấp hơn 63,1% so với Seasonal Naive. Trên ba tháng giữ riêng, mức giảm là 71,6%.

[Notebook tiếng Việt](notebooks/monthly_sales.ipynb) · [Mã Python](forecast.py) · [Sai số theo từng tháng dự báo](reports/metrics.csv) · [Dự báo CSV](reports/forecast.csv)

![Doanh số quan sát và ba dự báo](reports/forecast.png)

| Tháng | Dự báo điểm (tỷ USD) |
|---|---:|
| 11/2026 | 664,85 |
| 12/2026 | 733,06 |
| 01/2027 | 599,84 |

Mốc dữ liệu cuối là tháng 10/2026. Tháng 11 đã qua tại ngày tải nhưng chưa có trong bản dữ liệu này. Cả ba giá trị đều là dự báo từ cùng một mốc. Mức tăng tháng 12 và giảm tháng 1 phù hợp với [mùa vụ lịch sử](reports/components.png).

## Dữ liệu và cách kiểm tra

U.S. Census Bureau, Retail Sales: Retail Trade, [FRED MRTSSM44000USN](https://fred.stlouisfed.org/series/MRTSSM44000USN). [Bảng nguồn](https://fred.stlouisfed.org/data/MRTSSM44000USN.txt) lưu ngày 22/12/2026 dưới dạng HTML trong data/table.txt. Có 418 tháng liên tiếp từ 01/1992 tới 10/2026, chưa điều chỉnh mùa vụ. Các tệp CSV dùng triệu USD. Đọc bản lưu dưới dạng văn bản, không cần kết nối FRED.

1. Tại 24 mốc hiệu chỉnh trước giai đoạn so sánh, chọn trọng số theo MAE. Giữ cố định các trọng số khi đánh giá. Holt-Winters dùng mùa vụ nhân chu kỳ 12, α = 0,6, β = 0,01 và γ = 0,6.
2. Mở rộng lịch sử từng tháng từ mốc 05/2021 đến 04/2026. Mỗi phương pháp tạo 180 dự báo. Chọn MAE trung bình thấp nhất với trọng số bằng nhau cho ba khoảng. [Nhật ký dự báo](reports/backtest.csv) ghi cả mốc và tháng đích.
3. Dùng dữ liệu đến 07/2026 để [kiểm tra riêng tháng 8–10](reports/test.csv). MAE của Holt-Winters là 10,98 tỷ USD, so với 38,68 tỷ USD của Seasonal Naive.
4. Cập nhật trạng thái đến 10/2026 và tạo ba dự báo. Không dùng số thực tế tương lai để tính bước tiếp theo.

## Kết quả qua 60 mốc

MAE tính bằng tỷ USD. Cột +1, +2, +3 chỉ số tháng tính từ mốc dự báo.

| Phương pháp | +1 | +2 | +3 | Trung bình |
|---|---:|---:|---:|---:|
| Holt-Winters | 9,23 | 9,39 | 9,81 | **9,48** |
| Seasonal Naive | 26,21 | 25,72 | 25,19 | 25,71 |
| SES | 31,79 | 32,82 | 31,54 | 32,05 |
| Holt | 32,28 | 32,83 | 32,97 | 32,69 |
| Trung bình trượt 3 tháng | 34,39 | 35,42 | 34,88 | 34,90 |
| Naive | 34,01 | 43,63 | 41,02 | 39,56 |

![So sánh sáu phương pháp trên cùng dữ liệu](reports/models.png)

Holt-Winters theo sát các đỉnh cuối năm hơn những phương pháp bỏ qua mùa vụ. Sai số tăng dần theo khoảng dự báo. Các cửa sổ đánh giá chồng lấn và chỉ có ba tháng kiểm tra riêng. Số liệu lịch sử có thể đã được điều chỉnh sau công bố. Kết quả hồi cứu không đảm bảo độ chính xác tương lai. Dự báo điểm chưa có khoảng bất định.

## Chạy lại bằng PowerShell

Dùng Python 3.12 tại thư mục gốc dự án. Lần đầu cần mạng để cài thư viện.

~~~powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m ipykernel install --prefix .venv --name python3
.\.venv\Scripts\python.exe forecast.py
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
.\.venv\Scripts\python.exe build_notebook.py
~~~

forecast.py tạo các CSV. build_notebook.py tạo lại notebook, thực thi các ví dụ và xuất biểu đồ trong reports. Sửa nội dung tại build_notebook.py để giữ thay đổi khi tạo lại. Các kiểm thử gắn với bản lưu 418 tháng. Khi đổi dữ liệu, cần cập nhật phạm vi, mã kiểm tra SHA-256, mốc kiểm thử và phần diễn giải kết quả.

