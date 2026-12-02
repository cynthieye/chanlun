from futu import *
import pandas as pd
import pandas_ta_classic as ta


# 设置显示选项
pd.set_option('display.max_rows', None)
pd.set_option('display.width', None)

quote_ctx = OpenQuoteContext(host='127.0.0.1', port=11111)

# 请求日K线数据（注意：日期范围建议包含足够的历史数据，例如前200个交易日）
stock_code = 'HK.00700'  # 示例股票，请替换为实际代码  2024-01-22
# stock_code = 'HK.01024' # 快手 2025-10-02
# stock_code = 'HK.09988' # 阿里 2025？-10-02   2024-01-22
# stock_code = 'US.BABA'
# stock_code = 'HK.01810' # 小米 2025-06-27
stock_code = 'HK.800700' # 恒生科技 2025-10-02
# stock_code = 'HK.09660' # 地平线机器人 2025-09-18

ret, data, page_req_key = quote_ctx.request_history_kline(
    stock_code,
    start='2020-07-22',
    # start='2026-09-01',
    end='2026-11-25',
    ktype=KLType.K_WEEK       # 日K线
    # ktype=KLType.K_WEEK
)
#                 time_key     open    close     high      low  volume      turnover  MACDh_12_26_9       MA5      MA10       MA20         MA30         MA60        MA120  MA250
if ret == RET_OK:
    # 确保按日期升序排列（富途返回可能是降序）
    data = data.sort_values(by='time_key', ascending=True)
    
    # 计算日线MACD（使用默认参数 12, 26, 9）
    macd_df = ta.macd(data['close'], fast=12, slow=26, signal=9)
    # 合并到原数据框
    data = pd.concat([data, macd_df], axis=1)
    
    data['MA5'] = data['close'].rolling(window=5).mean()
    data['MA10'] = data['close'].rolling(window=10).mean()
    data['MA20'] = data['close'].rolling(window=20).mean()
    data['MA30'] = data['close'].rolling(window=30).mean()
    data['MA60'] = data['close'].rolling(window=60).mean()
    data['MA120'] = data['close'].rolling(window=120).mean()
    data['MA250'] = data['close'].rolling(window=250).mean()
    # 展示结果（仅显示关键列）
    # print(data)
    print(data[['time_key', 'open', 'close', 'high', 'low', 'volume', 'turnover', 'MACDh_12_26_9', 'MA5', 'MA10', 'MA20', 'MA30', 'MA60', 'MA120', 'MA250']])
else:
    print('error:', data)

quote_ctx.close()

exit()
if ret == RET_OK:
    # 计算移动平均线
    data['MA5'] = data['close'].rolling(window=5).mean()
    data['MA10'] = data['close'].rolling(window=10).mean()
    data['MA20'] = data['close'].rolling(window=20).mean()
    
    # 计算 MACD（示例：快线12、慢线26、信号线9）
    exp1 = data['close'].ewm(span=12, adjust=False).mean()
    exp2 = data['close'].ewm(span=26, adjust=False).mean()
    data['MACD'] = exp1 - exp2
    data['Signal'] = data['MACD'].ewm(span=9, adjust=False).mean()
    data['Histogram'] = data['MACD'] - data['Signal']
    
    print(data[['time_key', 'close', 'MA5', 'MA10', 'MA20', 'MACD']].tail())
else:
    print('获取数据失败:', data)



quote_ctx.close()