import streamlit as st
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans
import altair as alt

st.set_page_config(page_title="MBTI 기반 국가 클러스터링", layout="wide")

st.title("🌍 MBTI 분포 기반 국가 클러스터링")
st.markdown("""
이 앱은 국가별 MBTI 유형 분포 데이터를 기반으로, 국가들을 **유사한 성격 유형 특성**을 가진 그룹으로 클러스터링합니다.
- 데이터는 16가지 MBTI 유형 비율을 포함합니다.
- PCA를 통해 시각화 가능하게 2차원으로 축소합니다.
- K-Means를 사용하여 그룹화합니다.
""")

# 데이터 업로드
uploaded_file = st.file_uploader("📁 CSV 파일 업로드", type=["csv"])
if uploaded_file:
    df = pd.read_csv(uploaded_file)

    # 기본 정보
    st.subheader("🔎 데이터 미리보기")
    st.dataframe(df.head())

    # MBTI 타입 컬럼만 추출
    mbti_cols = [col for col in df.columns if col != 'Country']
    X = df[mbti_cols]

    # 정규화
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    # PCA
    pca = PCA(n_components=2)
    X_pca = pca.fit_transform(X_scaled)

    # 클러스터 개수 선택
    st.sidebar.subheader("⚙️ 클러스터 수 설정")
    n_clusters = st.sidebar.slider("KMeans 클러스터 수", 2, 10, 4)

    # KMeans 클러스터링
    kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init="auto")
    clusters = kmeans.fit_predict(X_pca)

    # 시각화용 데이터프레임
    vis_df = pd.DataFrame({
        "Country": df["Country"],
        "PC1": X_pca[:, 0],
        "PC2": X_pca[:, 1],
        "Cluster": clusters.astype(str)
    })

    st.subheader("📊 국가 클러스터링 결과 (PCA 2D 시각화)")
    chart = alt.Chart(vis_df).mark_circle(size=100).encode(
        x='PC1',
        y='PC2',
        color='Cluster:N',
        tooltip=['Country', 'Cluster']
    ).interactive().properties(width=800, height=600)

    st.altair_chart(chart, use_container_width=True)

    with st.expander("📋 클러스터링 데이터 테이블 보기"):
        st.dataframe(vis_df)

else:
    st.info("먼저 MBTI CSV 파일을 업로드해주세요. 예: `countriesMBTI_16types.csv`")

