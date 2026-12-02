from futu import *
import pandas as pd
import numpy as np
import time

pd.set_option('display.max_rows', None)       # 显示全部行
pd.set_option('display.max_columns', None)    # 显示全部列（可选）
pd.set_option('display.width', None)          # 自动调整列宽
pd.set_option('display.max_colwidth', None)   # 显示完整列内容（可选）

def institution_loss_at_price(S, df):
    """计算到期价格为 S 时的机构总损失（内部辅助函数）"""
    total_loss = 0.0
    for _, row in df.iterrows():
        K = row['option_strike_price']
        oi = row['option_open_interest']
        typ = row['option_type']
        if typ == 'CALL':
            payoff = max(S - K, 0) * oi
        else:   # PUT
            payoff = max(K - S, 0) * oi
        total_loss += payoff
    return total_loss

def compute_min_loss_for_stocks_and_expiries(stock_codes, expiry_dates, host='127.0.0.1', port=11111):
    """
    计算多个股票在多个到期日下的期权卖方最小损失。
    
    参数:
        stock_codes (list): 股票代码列表，如 ['HK.09988', 'HK.01810']
        expiry_dates (list): 到期日列表，格式 'YYYY-MM-DD'，如 ['2026-05-28', '2026-05-22']
        host (str): Futu OpenD 主机地址
        port (int): Futu OpenD 端口
    
    返回:
        pd.DataFrame: 包含列 '股票代码', '到期日', '最小损失(港元)', '最小损失价格(港元)'
    """
    results = []
    
    for code in stock_codes:
        for exp_date in expiry_dates:
            quote_ctx = None
            try:
                print(f"正在处理: {code} {exp_date}")
                quote_ctx = OpenQuoteContext(host=host, port=port)
                
                # 1. 获取期权链
                ret, chain = quote_ctx.get_option_chain(code, start=exp_date, end=exp_date)
                if ret != RET_OK:
                    print(f"  获取期权链失败: {chain}")
                    continue
                if chain.empty:
                    print(f"  无期权合约")
                    continue
                
                # 2. 批量获取快照（含持仓量）
                option_codes = chain['code'].tolist()
                ret, snapshot = quote_ctx.get_market_snapshot(option_codes)
                if ret != RET_OK:
                    print(f"  获取快照失败: {snapshot}")
                    continue

                # 3. 提取有效字段，过滤零持仓
                selected = snapshot[['option_strike_price', 'option_type', 'option_open_interest']].copy()
                selected = selected[selected['option_open_interest'] > 0]
                if selected.empty:
                    print(f"  无有效持仓数据")
                    continue
                
                # 4. 计算最小损失（加密网格法）
                min_strike = selected['option_strike_price'].min()
                max_strike = selected['option_strike_price'].max()
                price_min = min_strike - 5
                price_max = max_strike + 5
                fine_prices = np.linspace(price_min, price_max, 500)   # 500个点足够精确
                fine_losses = [institution_loss_at_price(p, selected) for p in fine_prices]
                min_loss = min(fine_losses)
                min_price = fine_prices[fine_losses.index(min_loss)]
                
                results.append({
                    '股票代码': code,
                    '到期日': exp_date,
                    '最小损失(港元)': min_loss,
                    '最小损失价格(港元)': min_price
                })
                print(f"  完成: 最小损失 {min_loss:.0f} 港元 @ {min_price:.2f} 港元")
                
            except Exception as e:
                print(f"  处理异常: {e}")
            finally:
                if quote_ctx:
                    quote_ctx.close()
    
    return pd.DataFrame(results)


# ==================== 使用示例 ====================
if __name__ == "__main__":
    # 股票名称与代码对应（已定义）
    number = 3
    if number is 1:
        stock_names = ['腾讯']
        stocks = ['HK.00700']
    elif number is 2:
        stock_names = ['阿里']
        stocks = ['HK.09988']
    elif number is 3:
        stock_names = ['快手']
        stocks = ['HK.01024']
    elif number is 4:
        stock_names = ['小米']
        stocks = ['HK.01810']
    elif number is 5:
        stock_names = ['中芯']
        stocks = ['HK.00981']
    elif number is 6:
        stock_names = ['bili']
        stocks = ['HK.09626']
    elif number is 7:
        stock_names = ['小鹏']
        stocks = ['HK.09868']
    elif number is 8:
        stock_names = ['恒生科技指数']
        stocks = ['HK.800700']
    elif number is 9:
        stock_names = ['恒生指数']
        stocks = ['HK.800000']
    elif number is 10:
        stock_names = ['美巴']
        stocks = ['US.BABA']
    
    if number < 10:
        expiries = ['2026-06-29', '2026-07-30', '2026-08-28', '2026-09-11', '2026-09-18', '2026-09-29', '2026-11-6', '2026-11-27', '2026-12-30', '2027-01-28', '2027-02-25', '2027-03-30', '2027-06-29']
    else:
        # # 美股
        expiries = ['2026-06-18', '2026-07-17']


    # 调用函数获得结果（假设 result_df 已存在）
    result_df = compute_min_loss_for_stocks_and_expiries(stocks, expiries)

    # 按股票分组，打印股票名字
    for idx, stock_code in enumerate(stocks):
        stock_name = stock_names[idx]                     # 获取对应的中文名称
        print(f"\n===== {stock_name} 各到期日最小损失 =====")
        stock_data = result_df[result_df['股票代码'] == stock_code]
        if stock_data.empty:
            print("  无数据")
            continue
        # 只显示到期日、最小损失价格和损失金额（不再重复显示股票代码列）
        print(stock_data[['到期日', '最小损失价格(港元)', '最小损失(港元)']].to_string(index=False))