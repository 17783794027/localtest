"""
数据获取模块 - 使用 East Money API 直接获取 ETF 历史数据
"""

import json
import time
import requests
import pandas as pd
import numpy as np
from pathlib import Path


CACHE_DIR = Path(__file__).resolve().parent.parent / "cache"
_SESSION = requests.Session()
_SESSION.headers.update({
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36",
    "Referer": "https://quote.eastmoney.com/",
})


def _ensure_cache():
    CACHE_DIR.mkdir(parents=True, exist_ok=True)


def list_etf() -> list[dict]:
    """获取A股ETF列表（使用预置list，保证稳定）"""
    return _get_default_etf_list()


def _get_default_etf_list() -> list[dict]:
    codes = [
        # 宽基指数
        ("510300", "沪深300ETF"), ("510050", "上证50ETF"), ("510500", "中证500ETF"),
        ("159915", "创业板ETF"), ("512100", "中证1000ETF"), ("159949", "创业板50"),
        ("588000", "科创50ETF"), ("588200", "科创芯片ETF"), ("563300", "中证2000ETF"),
        ("159845", "中证1000ETF"), ("510880", "红利ETF"),
        # 海外市场
        ("513100", "纳指ETF"), ("513500", "标普500ETF"), ("513520", "日经ETF"),
        ("513030", "德国ETF"), ("518880", "黄金ETF"), ("513090", "香港证券ETF"),
        ("513330", "恒生互联"), ("513180", "恒指科技"), ("510900", "恒生中国ETF"),
        # 行业ETF - 科技
        ("512480", "半导体ETF"), ("159995", "芯片ETF"), ("515880", "通信ETF"),
        ("515050", "5GETF"), ("512710", "军工龙头"), ("512660", "军工ETF"),
        ("159869", "游戏ETF"), ("159852", "软件ETF"),
        # 行业ETF - 金融
        ("512880", "证券ETF"), ("512800", "银行ETF"), ("512070", "证券保险ETF"),
        # 行业ETF - 消费
        ("512690", "酒ETF"), ("159928", "消费ETF"), ("515170", "食品饮料ETF"),
        # 行业ETF - 医药
        ("512010", "医药ETF"), ("512170", "医疗ETF"), ("159992", "创新药ETF"),
        # 行业ETF - 新能源
        ("515790", "光伏ETF"), ("515030", "新汽车ETF"), ("159755", "电池ETF"),
        ("516160", "新能源ETF"),
        # 行业ETF - 周期
        ("515220", "煤炭ETF"), ("512400", "有色ETF"), ("159870", "化工ETF"),
        ("515210", "钢铁ETF"), ("159985", "豆粕ETF"),
        # 行业ETF - 其他
        ("159766", "旅游ETF"), ("159865", "养殖ETF"), ("512200", "地产ETF"),
        ("159981", "能源化工ETF"),
        # 商品ETF
        ("159980", "有色期货ETF"),
    ]
    return [{"code": c[0], "name": c[1], "market": "SH" if c[0].startswith(("51", "58")) else "SZ"} for c in codes]


def _fetch_em(code: str, market: str, start: str, end: str) -> pd.DataFrame | None:
    """从东方财富API获取ETF日K线"""
    secid = f"1.{code}" if market == "SH" else f"0.{code}"
    start_fmt = start.replace("-", "")
    end_fmt = end.replace("-", "")

    url = ("https://push2his.eastmoney.com/api/qt/stock/kline/get"
           f"?secid={secid}"
           "&fields1=f1,f2,f3,f4,f5,f6"
           "&fields2=f51,f52,f53,f54,f55,f56,f57,f58,f59,f60,f61"
           "&klt=101&fqt=1"  # 日K, 前复权
           f"&beg={start_fmt}&end={end_fmt}")

    try:
        resp = _SESSION.get(url, timeout=15)
        if resp.status_code != 200:
            return None
        data = resp.json()
        klines = data.get("data", {}).get("klines", [])
        if not klines:
            return None

        rows = []
        for line in klines:
            parts = line.split(",")
            rows.append({
                "date": parts[0],
                "open": float(parts[1]),
                "close": float(parts[2]),
                "high": float(parts[3]),
                "low": float(parts[4]),
                "volume": int(parts[5]),
                "amount": float(parts[6]),
                "amplitude": float(parts[7]) if parts[7] else 0,
                "pct_chg": float(parts[8]) if parts[8] else 0,
                "change": float(parts[9]) if parts[9] else 0,
                "turnover": float(parts[10]) if parts[10] else 0,
            })
        df = pd.DataFrame(rows)
        df["date"] = pd.to_datetime(df["date"])
        df = df.sort_values("date")
        return df
    except Exception as e:
        print(f"  {code}: 请求失败 - {e}")
        return None


def download_history(codes: list[tuple[str, str]], start: str, end: str,
                     use_cache: bool = True) -> dict[str, pd.DataFrame]:
    """批量下载ETF日线数据"""
    _ensure_cache()
    result = {}
    start_dt = pd.Timestamp(start)
    end_dt = pd.Timestamp(end)

    for i, (code, market) in enumerate(codes):
        cache_file = CACHE_DIR / f"{code}.csv"
        df = None

        # 尝试读缓存
        if use_cache and cache_file.exists():
            try:
                df = pd.read_csv(cache_file, parse_dates=["date"])
                df = df[(df["date"] >= start_dt) & (df["date"] <= end_dt)]
                if len(df) > 0:
                    result[code] = df
                    continue
            except:
                df = None

        # 下载
        print(f"下载 {code} ({i+1}/{len(codes)})...")
        df = _fetch_em(code, market, start, end)
        time.sleep(0.3)  # 避免请求过快

        if df is not None and len(df) > 0:
            df.to_csv(cache_file, index=False)
            result[code] = df

    return result


def get_price_df(df_dict: dict[str, pd.DataFrame], codes: list[str],
                 field: str = "close") -> pd.DataFrame:
    """将多个ETF数据合并为价格矩阵"""
    pivot = pd.DataFrame()
    for code in codes:
        if code in df_dict:
            series = df_dict[code][["date", field]].set_index("date")
            series = series.rename(columns={field: code})
            if pivot.empty:
                pivot = series
            else:
                pivot = pivot.join(series, how="outer")
    return pivot.sort_index()
