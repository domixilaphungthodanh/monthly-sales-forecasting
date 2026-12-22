"""Tạo và thực thi notebook từ thư mục dự án."""
from pathlib import Path
import nbformat as nb
from nbclient import NotebookClient

book = nb.v4.new_notebook(metadata={"kernelspec":dict(name="python3",display_name="Python 3",language="python")})
def md(s):
    book.cells.append(nb.v4.new_markdown_cell(s.strip()))
def code(s):
    book.cells.append(nb.v4.new_code_cell(s.strip()))

md(r"""# Doanh số bán lẻ Mỹ trong ba tháng tới
**01 · Dữ liệu** — Liệu cập nhật xu hướng và mùa vụ có dự báo tốt hơn lấy lại doanh số cùng kỳ năm trước?

Nguồn [U.S. Census Bureau qua FRED](https://fred.stlouisfed.org/series/MRTSSM44000USN), chuỗi MRTSSM44000USN, tháng 01/1992–10/2026. Bản lưu ngày 22/12/2026. Mỗi quan sát là tổng doanh số bán lẻ một tháng, triệu USD, chưa điều chỉnh mùa vụ. Hàm load kiểm tra tháng thiếu, trùng, giá trị không hợp lệ và phạm vi. Chỉ đổi sang tỷ USD khi vẽ.""")
code("""
%matplotlib inline
from pathlib import Path
import sys
root = Path.cwd()
if root.name == 'notebooks':
    root = root.parent
sys.path.insert(0,str(root))
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import forecast as f
from IPython.display import display
plt.rcParams.update({'figure.figsize':(10,3.6),'axes.spines.top':False,'axes.spines.right':False,
                     'axes.spines.left':False,'axes.grid':True,'grid.alpha':.18,'axes.axisbelow':True})
teal, orange, ink = '#007872','#C44C16','#1B3654'
def save(name):
    plt.tight_layout()
    plt.savefig(f.OUT/(name+'.png'),dpi=150,bbox_inches='tight')
    plt.show()
y = f.load()
print(len(y),'tháng liên tiếp •',y.isna().sum(),'giá trị thiếu')
display(pd.concat([y.head(3),y.tail(3)]).to_frame())
""")
md("""## 02 · Xu hướng, mùa vụ và phần dư
Dành riêng ba tháng cuối. Dùng trung bình trượt 12 tháng đã căn giữa để ước lượng xu hướng. Chia doanh số cho xu hướng rồi lấy trung bình theo tháng và chuẩn hóa để 12 hệ số có trung bình 1. Phần dư là tỷ số thực tế trên tích xu hướng và mùa vụ. Cách phân rã này dùng cả hai phía của mỗi mốc nên chỉ dùng để mô tả.""")
code("""
train = y.iloc[:-3]
trend = train.rolling(12,center=True).mean().rolling(2).mean().shift(-1)
season = (train/trend).groupby(train.index.month).mean()
season /= season.mean()
resid = train/(trend*season.loc[train.index.month].to_numpy())
fig, ax = plt.subplots(3,1,figsize=(10,7))
ax[0].plot(train/1000,color=teal,lw=1,label='Thực tế')
ax[0].plot(trend/1000,color=ink,label='Xu hướng')
ax[0].legend(frameon=False)
ax[0].set_title('Doanh số bán lẻ • tỷ USD',loc='left')
ax[1].bar(season.index,100*(season-1),color=[teal if v>=1 else orange for v in season])
ax[1].set(xticks=range(1,13),xlabel='Tháng',ylabel='Lệch xu hướng (%)')
ax[2].plot(resid,color=ink)
ax[2].axhline(1,color=orange,ls='--')
ax[2].set_ylabel('Phần dư (tỷ số)')
save('components')
print('Mùa vụ mạnh nhất ở tháng',season.idxmax(),'• phần dư thấp nhất',resid.idxmin().strftime('%m/%Y'))
""")
md(r"""Doanh số tăng dài hạn, thường đạt đỉnh tháng 12. Phần dư giảm mạnh vào năm 2020. Biên độ mùa vụ tăng theo mức doanh số gợi ý dùng mùa vụ nhân.

## 03 · Từ tính tay đến Python
$y_t$ là số thực tế tháng $t$, $h=1,2,3$ là số tháng dự báo trước, $\hat y_{t+h|t}$ là dự báo tại cuối tháng $t$. Các số nhỏ dưới đây là ví dụ minh họa. Hàm kiểm tra so sánh cả ba kết quả với sai số tuyệt đối dưới $10^{-6}$.""")
code("""
def check(name,x,hand,*params,m=12):
    result = f.predict(x,name,*params,m=m)
    np.testing.assert_allclose(result,hand,atol=1e-6,rtol=0)
    display(pd.DataFrame({'Tính tay':hand,'Python':result},index=['h=1','h=2','h=3']))
""")
examples=[
(r"""### 1 · Naive
$\hat y_{t+h|t}=y_t$. Giữ nguyên số mới nhất. Với 90, 100, 110 thì cả ba dự báo là 110. Dễ dùng khi mức gần ổn định nhưng bỏ qua chu kỳ cuối năm.""","check('Naive',[90,100,110],[110]*3)"),
(r"""### 2 · Seasonal Naive
$\hat y_{t+h|t}=y_{t+h-m}$ với chu kỳ $m=12$. Nếu năm trước các tháng 1–12 lần lượt đạt 101 đến 112, ba tháng đầu năm sau lần lượt lấy 101, 102, 103. Giữ được mùa vụ nhưng chậm thích ứng khi doanh số tăng.""","check('Seasonal Naive',range(101,113),[101,102,103])"),
(r"""### 3 · Trung bình trượt
$\hat y_{t+1|t}=(y_t+y_{t-1}+y_{t-2})/3$. Đưa dự báo vào cửa sổ khi chưa có số thật. Từ 90, 100, 110 ta có $300/3=100$, rồi $310/3$, rồi $(110+100+310/3)/3=940/9$. Giảm nhiễu ngắn hạn nhưng trễ khi đổi xu hướng.""","check('MA(3)',[90,100,110],[100,310/3,940/9])"),
(r"""### 4 · San bằng mũ đơn (SES)
$\ell_t=\alpha y_t+(1-\alpha)\ell_{t-1}$ và $\hat y_{t+h|t}=\ell_t$. Mức $\ell$ khởi tạo bằng số đầu tiên. Trọng số $\alpha$ lớn đặt nhiều niềm tin vào tháng mới. Với $\alpha=0.5$, mức chuyển từ 90 sang $(90+100)/2=95$ rồi $(95+110)/2=102.5$. Thích hợp khi mức thay đổi chậm, không mô tả mùa vụ.""","check('SES',[90,100,110],[102.5]*3,.5)"),
(r"""### 5 · Holt
$$\ell_t=\alpha y_t+(1-\alpha)(\ell_{t-1}+b_{t-1}),\quad b_t=\beta(\ell_t-\ell_{t-1})+(1-\beta)b_{t-1}$$
$\hat y_{t+h|t}=\ell_t+h b_t$. Độ dốc $b$ ban đầu bằng 0, $\beta$ điều khiển tốc độ cập nhật độ dốc. Với 100, 120 và $\alpha=0.5,\beta=0.2$, mức mới là 110, độ dốc là $0.2(110-100)=2$. Cộng 2 mỗi bước. Phù hợp xu hướng tuyến tính, có thể vượt quá thực tế khi tăng trưởng chững lại.""","check('Holt',[100,120],[112,114,116],.5,.2)"),
(r"""### 6 · Holt-Winters với mùa vụ nhân
$$\ell_t=\alpha y_t/s_{t-m}+(1-\alpha)(\ell_{t-1}+b_{t-1})$$
$$b_t=\beta(\ell_t-\ell_{t-1})+(1-\beta)b_{t-1},\quad s_t=\gamma y_t/\ell_t+(1-\gamma)s_{t-m}$$
$$\hat y_{t+h|t}=(\ell_t+h b_t)s_{t+h-m}$$
$s$ là hệ số mùa vụ, $\gamma$ là trọng số cập nhật nó. Chọn chu kỳ ngắn $m=3$ để tính tay. Từ 80, 100, 120 lấy mức trung bình 100, độ dốc 0, hệ số 0.8, 1, 1.2.

Tháng tiếp theo đạt 96. Với $(\alpha,\beta,\gamma)=(0.5,0.2,0.5)$, bỏ mùa vụ được $96/0.8=120$, mức mới 110, độ dốc 2. Hệ số đầu chu kỳ thành $(96/110+0.8)/2=46/55$. Ba dự báo là $112\times1$, $114\times1.2$, $116\times46/55$. Cách này giữ được biến động theo tỷ lệ nhưng cần mức dương và chu kỳ tương đối ổn định.""","check('Holt-Winters',[80,100,120,96],[112,136.8,116*46/55],.5,.2,.5,m=3)")]
for body,example in examples:
    md(body)
    code(example)
md(r"""## 04 · So sánh trên cùng các tháng
Dùng 24 mốc trước giai đoạn so sánh để chọn trọng số theo MAE. Thử $\alpha$ trong 0.1, 0.3, 0.6, 0.9, $\beta$ trong 0.01, 0.1, 0.3 và $\gamma$ trong 0.1, 0.3, 0.6. Cố định trọng số rồi cập nhật trạng thái trên lịch sử mở rộng tại 60 mốc từ 05/2021 đến 04/2026.

Với $e_i=\hat y_i-y_i$ và $n=60$ cho từng khoảng dự báo, $MAE=\sum |e_i|/n$ đo sai lệch tuyệt đối trung bình và $RMSE=\sqrt{\sum e_i^2/n}$ phạt nặng sai lệch lớn. Chọn MAE trung bình ba khoảng nhỏ nhất. Các cửa sổ chồng lấn nên sai số có thể phụ thuộc nhau.""")
code("""
# Ghi lại toàn bộ bảng và dự báo để đối chiếu.
from contextlib import redirect_stdout
import io
with redirect_stdout(io.StringIO()):
    y,p,log,scores,rank,test,future = f.run()
print(p)
display(scores.unstack().loc[rank.index].round(1))
print('Đơn vị bảng: triệu USD')
ax = (rank[::-1]/1000).plot.barh(color=[ink]*5+[teal],width=.62)
ax.bar_label(ax.containers[0],fmt='%.2f',padding=4)
ax.set(xlim=(0,45),ylabel='',xlabel='MAE trung bình • tỷ USD')
ax.set_title('Sai số qua 60 mốc dự báo',loc='left')
save('comparison')
""")
md("""Holt-Winters đứng đầu cả ba khoảng dự báo. Seasonal Naive đứng thứ hai. So sánh hai cách này tại mốc cuối tháng 7/2026, giữ nguyên mô hình đã chọn.""")
code("""
display(test.round(1))
errors = test.iloc[:,1:].sub(test.actual,axis=0)
display(pd.DataFrame({'MAE':errors.abs().mean(),'RMSE':(errors**2).mean()**.5}).round(2))
fig,axes = plt.subplots(2,3,figsize=(11,5),sharey=True)
for ax,name in zip(axes.flat,f.NAMES):
    sub = log[(log.model==name)&(log.h==1)].tail(24)
    ax.plot(sub.month,sub.actual/1000,color=ink,label='Thực tế')
    ax.plot(sub.month,sub.prediction/1000,color=orange,ls='--',label='Dự báo')
    ax.set_title(name)
    ax.set_xticks(sub.month.iloc[::10],sub.month.iloc[::10].dt.strftime('%m/%y'))
axes[0,0].legend(fontsize=8,frameon=False)
fig.suptitle('Dự báo trước một tháng • 24 mốc cuối • tỷ USD')
save('models')
""")
md("""## 05 · Dự báo từ cuối tháng 10/2026
Cập nhật trạng thái với cả ba tháng vừa kiểm tra. Dự báo đồng thời ba tháng từ cùng một mốc. Bảng dùng triệu USD, biểu đồ dùng tỷ USD.""")
code("""
display(future.round(1).to_frame())
past = y.tail(24)/1000
ax = past.plot(color=ink,label='Thực tế',marker='.',lw=2)
# Vẽ trên trục số tháng của pandas.
ax.plot(pd.concat([past.tail(1),future/1000]).index.to_period('M').asi8,
        pd.concat([past.tail(1),future/1000]).values,color=orange,ls='--',marker='o',label=future.name)
for t,v in future.items():
    ax.annotate(f'{v/1000:.1f}',(t.to_period('M').ordinal,v/1000),xytext=(-5,10),textcoords='offset points',ha='center')
ax.set_ylim(480,780)
ax.set_xlim(past.index[0].to_period('M').ordinal-1,future.index[-1].to_period('M').ordinal+2)
ax.set_title('Doanh số bán lẻ Mỹ • tỷ USD',loc='left')
ax.legend(frameon=False)
save('forecast')
""")
md("""Mô hình dự báo tháng 12 tăng rồi tháng 1 giảm. Trong ba tháng giữ riêng, MAE giảm khoảng 72% so với cùng kỳ năm trước. Ba điểm kiểm tra quá ít để kết luận mức cải thiện này sẽ lặp lại. Dự báo điểm chưa phản ánh bất định, biến động giá hay cú sốc ngoài lịch sử. FRED có thể điều chỉnh dữ liệu nên đây là đánh giá hồi cứu trên một bản lưu.""")
path = Path('notebooks/monthly_sales.ipynb')
NotebookClient(book,kernel_name="python3",timeout=120,resources={"metadata":{"path":"notebooks"}}).execute()
nb.write(book,path)


alts = iter(["Xu hướng, mùa vụ và phần dư doanh số Mỹ", "MAE trung bình của sáu mô hình", "Dự báo trước một tháng và doanh số thực tế", "Doanh số lịch sử và dự báo ba tháng"])
for cell in book.cells:
    for output in cell.get("outputs", []):
        if "image/png" in output.get("data", {}):
            output.metadata["image/png"] = {"alt": next(alts)}
nb.write(book,path)
from nbconvert import HTMLExporter
html, _ = HTMLExporter().from_notebook_node(book)
Path("reports/monthly_sales.html").write_text(html,encoding="utf8")
