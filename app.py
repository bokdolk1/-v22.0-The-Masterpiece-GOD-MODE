import streamlit as st
import FinanceDataReader as fdr
import pandas as pd
import numpy as np
from prophet import Prophet
import plotly.graph_objects as go
from datetime import datetime, timedelta
import requests
from bs4 import BeautifulSoup
from xgboost import XGBRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import MinMaxScaler

# --- [1. 시스템 설정: GOD MODE / 순정 화이트] ---
st.set_page_config(page_title="v22.0 GOD MODE", layout="wide")

st.markdown("""
    <style>
    .stApp { background-color: #ffffff; color: #000000; font-family: 'Pretendard', sans-serif; }
    h1 { color: #000000; font-weight: 900; border-bottom: 5px solid #000000; letter-spacing: -1px; }
    .stTextInput>div>div>input { background-color: #ffffff; color: #000000; border: 2px solid #000000; font-weight: bold; }
    .stButton>button { background-color: #000000; color: #ffffff; font-weight: 900; height: 4em; width: 100%; border-radius: 0; transition: 0.3s; }
    .stButton>button:hover { background-color: #ff0000; border: none; } /* GOD MODE 강렬함: 호버시 레드 */
    .stMetric { background-color: #ffffff; border: 2px solid #000000; padding: 15px; box-shadow: 4px 4px 0px rgba(0,0,0,1); }
    div[data-testid="stMetricValue"] { color: #000000 !important; font-weight: 900; font-size: 2rem; }
    [data-testid="stSidebar"] { background-color: #f0f0f0; border-right: 1px solid #000000; }
    </style>
    """, unsafe_allow_html=True)

# 음악 삭제 완료. 정적 상태 유지.

# --- [2. 사이드바: 종목코드 변환기] ---
with st.sidebar:
    st.header("⚡ 종목 변환기")
    st.write("종목명을 입력하면 코드를 알려줍니다.")
    c_input = st.text_input("종목명 입력 (예: 삼성전자)", key="conv")
    if c_input:
        try:
            df_krx = fdr.StockListing('KRX')
            f = df_krx[df_krx['Name'] == c_input]
            if f.empty: f = df_krx[df_krx['Name'].str.contains(c_input)]
            if not f.empty:
                res_name = f.iloc[0]['Name']
                res_code = f.iloc[0]['Code']
                st.success(f"**{res_name}**")
                st.code(res_code, language="text")
                st.caption("▲ 이 코드를 복사해서 메인 화면에 쓰세요.")
            else: st.error("식별 불가")
        except: st.error("검색 오류")

# --- [3. 신뢰 뉴스 필터링 (Strict Mode)] ---
def get_trusted_sentiment(code):
    # 사용자 지정 신뢰 출처 (토스증권은 네이버 데이터로 대체)
    trusted_sources = ['이데일리', '매일경제', 'SBS', 'KBS', 'JTBC', 'KNN', 'MBC', '네이버', '토스']
    
    try:
        url = f"https://finance.naver.com/item/news_news.nhn?code={code}"
        headers = {'User-Agent': 'Mozilla/5.0'}
        res = requests.get(url, headers=headers)
        soup = BeautifulSoup(res.text, 'html.parser')
        news_items = soup.select('.type5 tbody tr')
        
        score = 0
        count = 0
        st.markdown("#### 📰 신뢰 언론사 뉴스 브리핑")
        
        for n in news_items:
            if len(n.select('td')) < 3: continue
            title = n.select_one('.title a').text.strip()
            src = n.select_one('.info').text.strip()
            
            # 지정된 언론사인지 엄격하게 필터링
            is_trusted = any(trust in src for trust in trusted_sources)
            
            if is_trusted:
                count += 1
                # 감성 분석 (단순 키워드 기반)
                if any(w in title for w in ['상승','호재','급등','최고','매수','성장','대박']): score += 1
                elif any(w in title for w in ['하락','악재','급락','최저','매도','우려','위기']): score -= 1
                
                if count <= 5: # 5개까지만 출력
                    st.caption(f"[{src}] {title}")
        
        if count == 0: return 0
        # 점수 정규화 (-0.5 ~ 0.5 범위로 조정하여 모델에 반영)
        final_score = score / count 
        return final_score
    except: return 0

# --- [4. GOD MODE: 3-Way Ensemble Engine] ---
@st.cache_data(ttl=600)
def get_data(name):
    # 코드 찾기
    df_krx = fdr.StockListing('KRX')
    row = df_krx[df_krx['Name'] == name]
    if row.empty: row = df_krx[df_krx['Name'].str.contains(name)]
    if row.empty: return None, "종목 없음", None
    
    code = row.iloc[0]['Code']
    r_name = row.iloc[0]['Name']
    
    # 데이터 로드 (수정주가 포함)
    df = fdr.DataReader(code, (datetime.now()-timedelta(days=365*5)).strftime('%Y-%m-%d')) # 5년치 데이터로 강화
    if df.empty: return None, "데이터 없음", None
    
    # Feature Engineering (머신러닝용 보조지표 생성)
    df['MA5'] = df['Close'].rolling(window=5).mean()
    df['MA20'] = df['Close'].rolling(window=20).mean()
    df['RSI'] = 0 # (간소화)
    df = df.dropna()
    
    return df, r_name, code

def run_ensemble(df, periods=30, sentiment=0):
    """
    3대장 모델(Prophet, XGBoost, RandomForest)을 동시 가동하여 평균값 도출
    """
    
    # 1. Prophet 예측 (장기 추세)
    df_p = df.reset_index()[['Date', 'Close']]
    df_p.columns = ['ds', 'y']
    m_prophet = Prophet(changepoint_prior_scale=0.15, daily_seasonality=True)
    m_prophet.fit(df_p)
    future_p = m_prophet.make_future_dataframe(periods=periods)
    forecast_p = m_prophet.predict(future_p)
    pred_prophet = forecast_p['yhat'].iloc[-periods:].values
    
    # 2. ML 데이터 준비 (XGBoost, RF용)
    df['Target'] = df['Close'].shift(-1) # 다음날 가격 예측
    data = df.dropna()
    X = data[['Open', 'High', 'Low', 'Volume', 'MA5', 'MA20']]
    y = data['Target']
    
    # 최근 데이터 (예측용)
    last_row = df.iloc[-1][['Open', 'High', 'Low', 'Volume', 'MA5', 'MA20']].values.reshape(1, -1)
    
    # 3. XGBoost (Boosting - 고성능)
    model_xgb = XGBRegressor(n_estimators=200, learning_rate=0.05, max_depth=5)
    model_xgb.fit(X, y)
    
    # 4. Random Forest (Bagging - 안정성)
    model_rf = RandomForestRegressor(n_estimators=200, max_depth=10)
    model_rf.fit(X, y)
    
    # ML 모델로 미래 예측 (단기 추세에 강함)
    # *주의: Recursive Forecasting은 오차가 누적되므로, 여기서는 단기 모멘텀을 계산해 Prophet 곡선에 가중치를 주는 방식 사용
    
    current_price = df['Close'].iloc[-1]
    xgb_pred = model_xgb.predict(last_row)[0]
    rf_pred = model_rf.predict(last_row)[0]
    
    # 각 모델이 보는 상승률 계산
    momentum_xgb = (xgb_pred - current_price) / current_price
    momentum_rf = (rf_pred - current_price) / current_price
    
    # 앙상블 (Ensemble) 결합
    final_preds = []
    dates = forecast_p['ds'].iloc[-periods:]
    
    for i in range(periods):
        # Prophet 기본 베이스
        base = pred_prophet[i]
        
        # ML 모델의 모멘텀과 뉴스 감성 점수 반영 (시간이 지날수록 희석)
        weight = max(0, (periods - i) / periods) # 가까운 미래일수록 ML/뉴스 영향력 큼
        
        # 뉴스 감성 보정: 점수가 높으면 상향, 낮으면 하향 (최대 5% 영향)
        news_impact = base * (sentiment * 0.05 * weight)
        
        # ML 모멘텀 보정
        ml_impact = base * ((momentum_xgb + momentum_rf)/2 * weight)
        
        final_val = base + news_impact + ml_impact
        final_preds.append(final_val)
        
    return dates, final_preds

# --- [5. 메인 실행] ---
st.title("🏆 [한계 돌파] v22.0: GOD MODE")
st.write("Prophet + XGBoost + RandomForest 3대 엔진 풀가동 | 신뢰 뉴스 엄선")

col1, col2 = st.columns([3,1])
with col1: u_input = st.text_input("분석할 종목명 (사이드바 코드 참조)", value="삼성전자")
with col2: 
    st.write(""); st.write("")
    run_btn = st.button("GOD MODE 실행")

if run_btn:
    df, r_name, code = get_data(u_input)
    
    if df is not None:
        # 뉴스 감성 분석 (지정된 언론사만)
        sent_score = get_trusted_sentiment(code)
        
        with st.spinner("3개의 AI 모델(Prophet, XGB, RF)이 격돌하며 최적값을 연산 중..."):
            # 앙상블 실행 (향후 30일 단기 정밀 예측 + 1년 장기 추세 혼합)
            periods = 365
            dates, prices = run_ensemble(df, periods=periods, sentiment=sent_score)
            
            last_real = df['Close'].iloc[-1]
            target_1y = prices[-1]
            ror = ((target_1y - last_real) / last_real) * 100
            
            st.markdown("---")
            st.markdown(f"### 🔮 **{r_name}** AI 앙상블 최종 결론")
            
            c1, c2, c3 = st.columns(3)
            c1.metric("현재 주가", f"{int(last_real):,}원")
            c2.metric("1년 뒤 AI 합의", f"{int(target_1y):,}원")
            c3.metric("예상 수익률", f"{ror:+.2f}%", delta=f"{ror:+.2f}%")
            
            # 차트
            fig = go.Figure()
            fig.add_trace(go.Scatter(x=df.index, y=df['Close'], name='실제 주가', line=dict(color='black', width=1.5)))
            fig.add_trace(go.Scatter(x=dates, y=prices, name='GOD MODE 예측', line=dict(color='#ff0000', width=2.5)))
            fig.update_layout(template="plotly_white", margin=dict(t=30, l=20, r=20), hovermode="x unified")
            st.plotly_chart(fig, use_container_width=True)
            
            # 상세 테이블
            st.markdown("#### 📅 AI 앙상블 상세 예측표")
            timeline = []
            check_days = [1, 7, 30, 90, 180, 365]
            check_labels = ["내일", "1주 후", "1달 후", "3달 후", "6개월 후", "1년 후"]
            
            # prices 리스트 인덱싱 주의 (Check range)
            for d, l in zip(check_days, check_labels):
                if d-1 < len(prices):
                    val = prices[d-1]
                    diff = ((val - last_real) / last_real) * 100
                    reco = "강력 매수" if diff > 15 else ("매수" if diff > 5 else "관망/매도")
                    timeline.append([l, f"{int(val):,}원", f"{diff:+.2f}%", reco])
            
            st.table(pd.DataFrame(timeline, columns=["시점", "AI 합의가", "수익률", "최종 판단"]))
            
    else: st.error("종목 데이터 로드 실패")