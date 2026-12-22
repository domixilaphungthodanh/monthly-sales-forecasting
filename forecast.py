"""Dự báo ba tháng, chỉ sử dụng dữ liệu trước từng mốc."""
from pathlib import Path
from itertools import product
import re
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "reports"
NAMES = ["Naive", "Seasonal Naive", "MA(3)", "SES", "Holt", "Holt-Winters"]
H = 3


def load():
    raw = (ROOT/"data/table.txt").read_text(encoding="utf8")
    rows = re.findall(r'<th[^>]*scope="row"[^>]*>(\d{4}-\d\d-\d\d)</th>\s*<td[^>]*>\s*([\d.]+)\s*</td>', raw)
    if len(rows) != 418:
        raise ValueError(f"Bản lưu phải có 418 tháng, đọc được {len(rows)}")
    dates, values = zip(*rows)
    idx = pd.to_datetime(list(dates))
    if not idx.equals(pd.date_range("1992-01-01", periods=418, freq="MS")):
        raise ValueError("Thiếu, trùng hoặc sai thứ tự tháng")
    y = pd.Series(np.array(values, float), index=idx, name="sales")
    if not (np.isfinite(y) & (y > 0)).all():
        raise ValueError("Mùa vụ nhân cần doanh số dương")
    return y.asfreq("MS")


def predict(x, name, a=0.3, b=0., g=0., m=12):
    """a, b, g là trọng số mức, xu hướng và mùa vụ."""
    x = list(map(float, x))
    if name == "Naive":
        return np.repeat(x[-1], H)
    if name == "Seasonal Naive":
        return np.array(x[-m:][:H])
    if name == "MA(3)":
        for _ in range(H):
            x.append(sum(x[-3:])/3)
        return np.array(x[-H:])
    if name not in NAMES[3:]:
        raise ValueError(name)
    seasonal = name == "Holt-Winters"
    start = m if seasonal else 1
    level, trend = sum(x[:start])/start, 0.
    factors = [v/level for v in x[:m]] if seasonal else [1.]*m
    for t in range(start, len(x)):
        j = t % m
        old = level
        level = a*x[t]/factors[j] + (1-a)*(old+trend)
        if name != "SES":
            trend = b*(level-old)+(1-b)*trend
        if seasonal:
            factors[j] = g*x[t]/level+(1-g)*factors[j]
    return np.array([(level+h*trend)*factors[(len(x)+h-1) % m] for h in range(1,H+1)])


def tune(x):
    # Chỉ hiệu chỉnh trên 24 mốc trước giai đoạn so sánh.
    params = {n: () for n in NAMES[:3]}
    for name, dim in zip(NAMES[3:], [1,2,3]):
        def loss(p):
            return np.mean([abs(predict(x[:i],name,*p)-x[i:i+H])
                            for i in range(len(x)-H-23,len(x)-H+1)])
        params[name] = min(product(*[[.1,.3,.6,.9],[.01,.1,.3],[.1,.3,.6]][:dim]), key=loss)
    return params


def evaluate(y):
    x = y.to_numpy()
    end = len(x)-H  # ba tháng cuối dành riêng cho kiểm tra
    first = end-H-59
    params = tune(x[:first])
    rows = []
    for i in range(first,end-H+1):
        for n in NAMES:
            for h,v in enumerate(predict(x[:i],n,*params[n]),1):
                rows.append((y.index[i-1],n,h,y.index[i+h-1],v,x[i+h-1]))
    log = pd.DataFrame(rows,columns=["origin","model","h","month","prediction","actual"])
    err = log.prediction-log.actual
    scores = log.assign(MAE=err.abs(),RMSE=err**2).groupby(["model","h"])[["MAE","RMSE"]].mean()
    scores.RMSE = scores.RMSE**.5
    rank = scores.MAE.unstack().mean(axis=1).sort_values()
    best = rank.index[0]
    test = pd.DataFrame({"actual": x[end:]},index=y.index[end:])
    for n in dict.fromkeys([best,"Seasonal Naive"]):
        test[n] = predict(x[:end],n,*params[n])
    dates = pd.date_range(y.index[-1],periods=4,freq="MS")[1:]
    future = pd.Series(predict(x,best,*params[best]),index=dates,name=best)
    return params,log,scores,rank,test,future


def run():
    OUT.mkdir(exist_ok=True)
    y = load()
    p,log,scores,rank,test,future = evaluate(y)
    for name,obj in zip(["sales","backtest","metrics","mae","test","forecast"],
                        [y,log,scores,rank.rename("MAE"),test,future]):
        obj.to_csv(OUT/f"{name}.csv",index=name!="backtest",float_format="%.6f")
    print(p,rank,scores,test,future,sep="\n")
    print((test.iloc[:,1:].sub(test.actual,axis=0)).abs().mean())
    return y,p,log,scores,rank,test,future


if __name__ == "__main__":
    run()
