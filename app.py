
from pathlib import Path
import hashlib
import io
import html

import altair as alt
import joblib
import pandas as pd
import numpy as np
import streamlit as st

from preprocessing import prepare_features


# ==========================================
# 1. CAU HINH DU AN
# ==========================================

BASE = Path(__file__).resolve().parent

DATA = BASE / "data"
MODELS = BASE / "models"
RESULTS = BASE / "results"

TARGET = "Accident_severity"

LABELS = {
    "Slight Injury": "Thương tích nhẹ",
    "Serious Injury": "Thương tích nghiêm trọng",
    "Fatal injury": "Tử vong"
}

LABEL_ORDER = list(LABELS.values())

COLORS = [
    "#0d9488",
    "#d97706",
    "#dc5260"
]

MODEL_NAMES = {
    "Decision_Tree_Basic": "Basic",
    "Decision_Tree_Balanced": "Balanced",
    "Decision_Tree_Optimized": "Optimized"
}

FEATURE_NAMES = {
    "Day_of_week": "Ngày trong tuần",
    "Age_band_of_driver": "Nhóm tuổi người lái",
    "Sex_of_driver": "Giới tính người lái",
    "Educational_level": "Trình độ học vấn",
    "Vehicle_driver_relation": "Quan hệ với chủ xe",
    "Driving_experience": "Kinh nghiệm lái xe",
    "Type_of_vehicle": "Loại phương tiện",
    "Owner_of_vehicle": "Chủ sở hữu phương tiện",
    "Service_year_of_vehicle": "Số năm sử dụng xe",
    "Defect_of_vehicle": "Tình trạng phương tiện",
    "Area_accident_occured": "Khu vực tai nạn",
    "Lanes_or_Medians": "Làn đường / dải phân cách",
    "Road_allignment": "Hình dạng tuyến đường",
    "Types_of_Junction": "Loại nút giao",
    "Road_surface_type": "Loại mặt đường",
    "Road_surface_conditions": "Tình trạng mặt đường",
    "Light_conditions": "Điều kiện ánh sáng",
    "Weather_conditions": "Điều kiện thời tiết",
    "Type_of_collision": "Loại va chạm",
    "Number_of_vehicles_involved": "Số phương tiện liên quan",
    "Vehicle_movement": "Trạng thái di chuyển",
    "Pedestrian_movement": "Hoạt động người đi bộ",
    "Hour": "Giờ xảy ra tai nạn",
    "Time": "Thời điểm"
}

GROUPS = {
    "Người lái": [
        "Age_band_of_driver",
        "Sex_of_driver",
        "Educational_level",
        "Vehicle_driver_relation",
        "Driving_experience"
    ],

    "Phương tiện": [
        "Type_of_vehicle",
        "Owner_of_vehicle",
        "Service_year_of_vehicle",
        "Defect_of_vehicle",
        "Number_of_vehicles_involved",
        "Vehicle_movement"
    ],

    "Đường và môi trường": [
        "Area_accident_occured",
        "Lanes_or_Medians",
        "Road_allignment",
        "Types_of_Junction",
        "Road_surface_type",
        "Road_surface_conditions",
        "Light_conditions",
        "Weather_conditions"
    ],

    "Thời điểm và va chạm": [
        "Day_of_week",
        "Hour",
        "Type_of_collision",
        "Pedestrian_movement"
    ]
}

VI_VALUES = {
    "Unknown": "Không rõ",
    "Normal": "Bình thường",
    "Daylight": "Ban ngày",
    "Dry": "Khô ráo",
    "Wet or damp": "Ướt / ẩm",
    "Raining": "Có mưa",
    "Fog": "Sương mù",
    "Male": "Nam",
    "Female": "Nữ",
    "Monday": "Thứ Hai",
    "Tuesday": "Thứ Ba",
    "Wednesday": "Thứ Tư",
    "Thursday": "Thứ Năm",
    "Friday": "Thứ Sáu",
    "Saturday": "Thứ Bảy",
    "Sunday": "Chủ nhật",
    "Automobile": "Ô tô",
    "No defect": "Không có hư hỏng",
    "Darkness - no lighting": "Ban đêm, không có đèn",
    "Darkness - lights lit": "Ban đêm, có đèn"
}


# ==========================================
# 2. CAU HINH STREAMLIT
# ==========================================

st.set_page_config(
    page_title="Traffic Insight | Phân tích tai nạn giao thông",
    page_icon="🚗",
    layout="wide",
    initial_sidebar_state="expanded"
)


# ==========================================
# 3. THIET KE GIAO DIEN CSS
# ==========================================

st.markdown("""
<style>

.block-container {
    max-width: 1440px;
    padding-top: 2.1rem;
    padding-bottom: 2rem;
}

[data-testid="stSidebar"] {
    background: #122238;
    border-right: 1px solid #263c55;
}

[data-testid="stSidebar"] [data-testid="stMarkdownContainer"],
[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p,
[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] h1,
[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] h2,
[data-testid="stSidebar"] [role="radiogroup"] label {
    color: #eff6ff !important;
}

[data-testid="stSidebar"] [role="radiogroup"] {
    gap: 6px;
}

[data-testid="stSidebar"] [role="radiogroup"] label {
    padding: 10px;
    border-radius: 8px;
    margin: 0;
}

[data-testid="stSidebar"] [role="radiogroup"] label:hover {
    background: #233b56;
}

[data-testid="stSidebar"] [role="radiogroup"] label:has(input:checked) {
    background: #1c5366;
}

[data-testid="stSidebar"] [data-testid="stCaptionContainer"] p {
    color: #a8bcd0 !important;
}

.brand {
    display: flex;
    align-items: center;
    gap: 12px;
    margin: 12px 0 6px;
}

.brand-mark {
    width: 45px;
    height: 45px;
    flex-shrink: 0;
    background: #24b8ab;
    border-radius: 12px;
    display: flex;
    align-items: center;
    justify-content: center;
    color: #10263b;
    font-size: 25px;
    font-weight: 800;
}

.brand-title {
    font-weight: 800;
    font-size: 20px;
    color: #ffffff;
    line-height: 1.1;
}

.brand-sub {
    font-size: 12px;
    color: #b4c8da;
    margin-top: 5px;
}

.hero {
    background: linear-gradient(
        115deg,
        #122238 0%,
        #17485b 68%,
        #146c70 100%
    );
    padding: 30px 34px;
    border-radius: 18px;
    color: #f8fafc;
    margin-bottom: 24px;
    overflow: hidden;
}

.hero .kicker {
    color: #a2e7db;
    font-size: 12px;
    font-weight: 700;
    letter-spacing: .12em;
    text-transform: uppercase;
    margin-bottom: 10px;
}

.hero h1 {
    font-size: clamp(25px, 3vw, 38px);
    line-height: 1.2;
    letter-spacing: -.03em;
    font-weight: 800;
    color: #ffffff !important;
    margin: 0 0 12px;
    padding: 0;
}

.hero p {
    font-size: 15px;
    color: #d1e6e9;
    line-height: 1.6;
    margin: 0;
    max-width: 850px;
}

[data-testid="stMetric"] {
    border: 1px solid rgba(120,145,165,.25);
    border-radius: 14px;
    padding: 18px;
    box-shadow: 0 3px 12px rgba(20,40,60,.05);
}

[data-testid="stMetricValue"] {
    font-size: clamp(25px, 3vw, 35px);
    font-weight: 750;
    letter-spacing: -.04em;
}

[data-testid="stMetricLabel"] {
    font-weight: 600;
}

[data-testid="stVerticalBlockBorderWrapper"] {
    border-radius: 15px;
}

.stButton button[kind="primary"],
.stFormSubmitButton button[kind="primary"] {
    background: #087f80;
    border-color: #087f80;
    color: white;
    font-weight: 700;
    border-radius: 9px;
    min-height: 44px;
}

.stButton button[kind="primary"]:hover,
.stFormSubmitButton button[kind="primary"]:hover {
    background: #096c70;
    border-color: #096c70;
    color: white;
}

.stDownloadButton button {
    border-radius: 9px;
    font-weight: 650;
}

.result {
    padding: 22px 24px;
    border-radius: 14px;
    margin: 18px 0;
    border: 1px solid;
}

.result small {
    font-size: 13px;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: .07em;
}

.result strong {
    font-size: 28px;
    display: block;
    margin: 5px 0;
    line-height: 1.2;
}

.result p {
    margin: 0;
    font-size: 14px;
}

@media(max-width:700px) {

    .hero {
        padding: 22px 20px;
    }

    .block-container {
        padding-top: 1.2rem;
    }

}

</style>
""", unsafe_allow_html=True)


# ==========================================
# 4. CAC HAM HO TRO
# ==========================================

def fmt_int(n):
    return f"{int(n):,}".replace(",", ".")


def fmt_pct(x):
    return f"{float(x)*100:.2f}%".replace(".", ",")


# Ham banner da sua loi hien thi HTML
def banner(title, subtitle, section):

    st.markdown(
        f'<div class="hero">'
        f'<div class="kicker">{html.escape(section)}</div>'
        f'<h1>{html.escape(title)}</h1>'
        f'<p>{html.escape(subtitle)}</p>'
        f'</div>',
        unsafe_allow_html=True
    )


@st.cache_data(show_spinner=False)
def read_csv_cached(path, mtime):
    return pd.read_csv(path)


def read_csv(path):

    return read_csv_cached(
        str(path),
        path.stat().st_mtime_ns
    )


@st.cache_resource(show_spinner=False)
def load_model(path, mtime):
    return joblib.load(path)


@st.cache_data(show_spinner=False)
def prepare_reference(path, mtime):
    return prepare_features(pd.read_csv(path))


def optional_csv(filename):

    path = RESULTS / filename

    if not path.exists():

        st.info(
            f"Chưa có {filename}. "
            "Hãy chạy chương trình tạo kết quả tương ứng."
        )

        return None

    try:

        return read_csv(path)

    except Exception as exc:

        st.warning(
            f"Không đọc được {filename}: {exc}"
        )

        return None


def show_image(filename):

    path = RESULTS / filename

    if path.exists():

        st.image(
            str(path),
            use_container_width=True
        )

    else:

        st.info(
            f"Chưa có biểu đồ {filename}."
        )


def table(df, height=340):

    st.dataframe(
        df,
        use_container_width=True,
        hide_index=True,
        height=height
    )


# ==========================================
# 5. HAM TRUC QUAN HOA DU LIEU
# ==========================================

def counts_frame(series):

    labels = (
        series.dropna()
        .astype(str)
        .map(lambda x: LABELS.get(x, x))
    )

    counts = labels.value_counts().reindex(
        LABEL_ORDER,
        fill_value=0
    )

    return counts.rename_axis(
        "Mức độ"
    ).reset_index(
        name="Số mẫu"
    )


def severity_chart(counts, percent=False):

    df = counts.copy()

    total = df["Số mẫu"].sum()

    df["Tỷ lệ"] = (
        df["Số mẫu"] / total
        if total
        else 0
    )

    axis = "Tỷ lệ" if percent else "Số mẫu"

    chart = alt.Chart(df).mark_bar(
        cornerRadiusEnd=6,
        size=27
    ).encode(

        y=alt.Y(
            "Mức độ:N",
            sort=LABEL_ORDER,
            title=None,
            axis=alt.Axis(labelLimit=250)
        ),

        x=alt.X(
            f"{axis}:Q",
            title=None,
            axis=alt.Axis(
                format=".0%" if percent else ",d"
            )
        ),

        color=alt.Color(
            "Mức độ:N",
            scale=alt.Scale(
                domain=LABEL_ORDER,
                range=COLORS
            ),
            legend=None
        ),

        tooltip=[
            alt.Tooltip("Mức độ:N"),
            alt.Tooltip("Số mẫu:Q", format=",d"),
            alt.Tooltip("Tỷ lệ:Q", format=".2%")
        ]

    ).properties(height=180)

    st.altair_chart(
        chart,
        use_container_width=True
    )


# ==========================================
# 6. HAM DU DOAN HANG LOAT
# ==========================================

def validate_predictions(source, model):

    X = prepare_features(source)

    required = list(
        model.feature_names_in_
    )

    missing = [
        c for c in required
        if c not in X.columns
    ]

    if missing:

        raise ValueError(
            "Thiếu thuộc tính: "
            + ", ".join(missing)
        )

    X = X[required]

    if X.empty:
        raise ValueError(
            "File không có dòng dữ liệu."
        )

    labels = model.predict(X)

    scores = model.predict_proba(X)

    result = source.copy()

    result["Predicted_severity"] = labels

    result["Muc_do_du_doan"] = [
        LABELS.get(v, v)
        for v in labels
    ]

    result["Prediction_score"] = (
        scores.max(axis=1)
    )

    return result


# Ham hien thi ket qua da sua loi HTML
def show_score(label, score):

    color, bg = {
        "Slight Injury": (
            "#087f6c", "#e3faf4"
        ),

        "Serious Injury": (
            "#995708", "#fff4d9"
        ),

        "Fatal injury": (
            "#b42c43", "#ffe9ed"
        )

    }.get(
        label,
        ("#26415e", "#e6eef8")
    )

    vn = LABELS.get(label, label)

    st.markdown(
        f'<div class="result" style="background:{bg};'
        f'color:{color};border-color:{color}55">'
        f'<small>Kết quả phân loại</small>'
        f'<strong>{html.escape(vn)}</strong>'
        f'<p>Điểm dự đoán: {fmt_pct(score)}'
        f' · {html.escape(str(label))}</p>'
        f'</div>',
        unsafe_allow_html=True
    )


# ==========================================
# 7. DOC DU LIEU
# ==========================================

try:

    train_path = DATA / "train.csv"

    test_path = DATA / "test.csv"

    train = read_csv(train_path)

    test = read_csv(test_path)

    if TARGET not in train:

        raise ValueError(
            f"train.csv thiếu cột {TARGET}"
        )

except Exception as exc:

    st.error(
        f"Không thể đọc dữ liệu của dự án: {exc}"
    )

    st.info(
        "Đặt app.py cùng cấp với preprocessing.py, "
        "data/, models/ và results/."
    )

    st.stop()


# ==========================================
# 8. TAI MO HINH
# ==========================================

model_path = MODELS / "decision_tree.pkl"

model = None

model_error = ""

if model_path.exists():

    try:

        model = load_model(
            str(model_path),
            model_path.stat().st_mtime_ns
        )

    except Exception as exc:

        model_error = str(exc)

else:

    model_error = (
        "Không tìm thấy models/decision_tree.pkl."
    )


# ==========================================
# 9. SIDEBAR - DA SUA LOI HTML
# ==========================================

with st.sidebar:

    st.markdown(
        '<div class="brand">'
        '<div class="brand-mark">↗</div>'
        '<div>'
        '<div class="brand-title">Traffic Insight</div>'
        '<div class="brand-sub">Phân tích tai nạn giao thông</div>'
        '</div>'
        '</div>',
        unsafe_allow_html=True
    )

    st.divider()

    menu = st.radio(

        "Điều hướng",

        [
            "Tổng quan",
            "Phân tích dữ liệu",
            "Tiền xử lý dữ liệu",
            "Đánh giá mô hình",
            "Dự đoán tai nạn",
            "Dự đoán hàng loạt"
        ],

        label_visibility="collapsed",

        format_func=lambda v: {

            "Tổng quan":
                "🏠  Tổng quan",

            "Phân tích dữ liệu":
                "📊  Phân tích dữ liệu",

            "Tiền xử lý dữ liệu":
                "🧹  Tiền xử lý dữ liệu",

            "Đánh giá mô hình":
                "🌳  Đánh giá mô hình",

            "Dự đoán tai nạn":
                "🚗  Dự đoán tai nạn",

            "Dự đoán hàng loạt":
                "📁  Dự đoán hàng loạt"

        }[v]
    )

    st.divider()

    st.markdown(
        "**Trạng thái mô hình**"
    )

    if model is not None:

        st.caption(
            "🟢 Sẵn sàng dự đoán"
        )

    else:

        st.caption(
            "🔴 Chưa tải được mô hình"
        )

    st.caption(
        "Decision Tree · CART · Python"
    )

    st.divider()

    st.caption(
        "Đại học Kiến trúc Hà Nội"
    )

    st.caption(
        "Khoa Công nghệ thông tin"
    )

    st.caption(
        "Kho dữ liệu và khai phá dữ liệu"
    )


# ==========================================
# 10. TRANG TONG QUAN
# ==========================================

if menu == "Tổng quan":

    banner(
        "Phân loại mức độ nghiêm trọng "
        "của tai nạn giao thông",

        "Khám phá dữ liệu, đánh giá cây quyết định "
        "CART và dự đoán mức độ thương tích.",

        "Tổng quan"
    )

    c1, c2, c3, c4 = st.columns(4)

    c1.metric(
        "Tổng số bản ghi",
        fmt_int(len(train) + len(test))
    )

    c2.metric(
        "Dữ liệu có nhãn",
        fmt_int(len(train))
    )

    c3.metric(
        "Dữ liệu chưa có nhãn",
        fmt_int(len(test))
    )

    c4.metric(
        "Số lớp",
        train[TARGET].nunique()
    )

    st.write("")

    counts = counts_frame(train[TARGET])

    left, right = st.columns(
        [1.65, 1],
        gap="large"
    )

    with left:

        with st.container(border=True):

            st.subheader(
                "Phân bố mức độ thương tích"
            )

            severity_chart(counts)

            st.caption(
                "Di chuột lên các cột "
                "để xem số mẫu và tỷ lệ."
            )

    with right:

        with st.container(border=True):

            st.subheader(
                "Cơ cấu dữ liệu"
            )

            for row in counts.to_dict("records"):

                share = (
                    row["Số mẫu"] / len(train)
                    if len(train)
                    else 0
                )

                st.write(
                    f"{row['Mức độ']} · "
                    f"**{fmt_int(row['Số mẫu'])} "
                    f"({fmt_pct(share)})**"
                )

                st.progress(float(share))

    comp_path = RESULTS / "model_comparison.csv"

    if comp_path.exists():

        comp = read_csv(comp_path)

        opt = comp[
            comp["Model"]
            == "Decision_Tree_Optimized"
        ]

        if not opt.empty:

            row = opt.iloc[0]

            st.subheader(
                "Kết quả mô hình được triển khai"
            )

            c1, c2, c3 = st.columns(3)

            c1.metric(
                "Accuracy",
                fmt_pct(row["Accuracy"])
            )

            c2.metric(
                "Macro F1",
                f"{row['F1_macro']:.4f}"
            )

            c3.metric(
                "Recall Macro",
                fmt_pct(row["Recall_macro"])
            )

            st.caption(
                "Kết quả của mô hình Optimized "
                "trên tập kiểm thử giữ riêng, "
                "không phải trên test.csv."
            )

    with st.expander(
        "Xem dữ liệu mẫu",
        expanded=False
    ):

        table(train.head(100))


# ==========================================
# 11. TRANG PHAN TICH DU LIEU
# ==========================================

elif menu == "Phân tích dữ liệu":

    banner(
        "Khám phá dữ liệu",

        "Quan sát phân bố lớp, dữ liệu thiếu "
        "và các điều kiện hiện trường.",

        "Phân tích dữ liệu"
    )

    tab1, tab2, tab3 = st.tabs([

        "Phân bố lớp",

        "Dữ liệu thiếu",

        "Môi trường và hiện trường"
    ])

    with tab1:

        st.subheader(
            "Mức độ nghiêm trọng theo nhãn thực tế"
        )

        severity_chart(
            counts_frame(train[TARGET])
        )

        counts = counts_frame(
            train[TARGET]
        )

        counts["Tỷ lệ (%)"] = (
            counts["Số mẫu"]
            / len(train) * 100
        ).round(2)

        table(counts, 200)

        st.info(
            "Lớp thiểu số có ít mẫu. "
            "Cần xem cả Macro F1 và Recall "
            "từng lớp khi đánh giá."
        )

    with tab2:

        missing = train.isna().sum()

        missing = missing.sort_values(
            ascending=False
        )

        missing = missing[
            missing > 0
        ].rename_axis(
            "Thuộc tính"
        ).reset_index(
            name="Số giá trị thiếu"
        )

        missing["Tỷ lệ"] = (
            missing["Số giá trị thiếu"]
            / len(train)
        )

        if not missing.empty:

            chart = alt.Chart(
                missing
            ).mark_bar(
                color="#0d9488",
                cornerRadiusEnd=4
            ).encode(

                y=alt.Y(
                    "Thuộc tính:N",
                    sort="-x",
                    title=None,
                    axis=alt.Axis(
                        labelLimit=280
                    )
                ),

                x=alt.X(
                    "Số giá trị thiếu:Q",
                    title="Số giá trị thiếu"
                ),

                tooltip=[
                    "Thuộc tính",
                    "Số giá trị thiếu",

                    alt.Tooltip(
                        "Tỷ lệ:Q",
                        format=".2%"
                    )
                ]

            ).properties(
                height=max(
                    250,
                    27 * len(missing)
                )
            )

            st.altair_chart(
                chart,
                use_container_width=True
            )

        else:

            st.success(
                "Không có ô trống được Pandas nhận diện."
            )

        table(missing)

        st.caption(
            "Thống kê trên dữ liệu gốc. "
            "Các ký hiệu na hoặc ? "
            "được xử lý ở bước làm sạch."
        )

    with tab3:

        options = [
            v for v in [

                "Light_conditions",

                "Weather_conditions",

                "Road_surface_conditions",

                "Type_of_collision",

                "Day_of_week",

                "Type_of_vehicle",

                "Driving_experience"

            ]

            if v in train
        ]

        if options:

            field = st.selectbox(
                "Chọn thuộc tính phân tích",

                options,

                format_func=lambda x:
                    FEATURE_NAMES.get(x, x)
            )

            normalized = st.toggle(
                "Hiển thị tỷ trọng trong từng nhóm",
                value=False
            )

            df = train[
                [field, TARGET]
            ].fillna(
                "Unknown"
            ).copy()

            df["Mức độ"] = (
                df[TARGET]
                .map(LABELS)
                .fillna(df[TARGET])
            )

            df["Nhóm"] = (
                df[field].astype(str)
            )

            df = df.groupby(
                ["Nhóm", "Mức độ"],
                observed=True
            ).size().reset_index(
                name="Số mẫu"
            )

            df["Tỷ lệ"] = (
                df["Số mẫu"]
                / df.groupby(
                    "Nhóm"
                )["Số mẫu"].transform("sum")
            )

            chart = alt.Chart(df).mark_bar(
            ).encode(

                y=alt.Y(
                    "Nhóm:N",
                    sort="-x",
                    title=None,
                    axis=alt.Axis(
                        labelLimit=240
                    )
                ),

                x=alt.X(
                    "Tỷ lệ:Q" if normalized
                    else "Số mẫu:Q",

                    stack="zero",

                    axis=alt.Axis(
                        format=".0%" if normalized
                        else ",d"
                    )
                ),

                color=alt.Color(
                    "Mức độ:N",

                    scale=alt.Scale(
                        domain=LABEL_ORDER,
                        range=COLORS
                    ),

                    legend=alt.Legend(
                        orient="bottom"
                    )
                ),

                tooltip=[
                    "Nhóm",
                    "Mức độ",
                    "Số mẫu",

                    alt.Tooltip(
                        "Tỷ lệ:Q",
                        format=".2%"
                    )
                ]

            ).properties(
                height=max(
                    300,
                    28 * df["Nhóm"].nunique()
                )
            )

            st.altair_chart(
                chart,
                use_container_width=True
            )

            st.caption(
                "Phân bố quan sát trong dữ liệu, "
                "không phải bằng chứng về nguyên nhân."
            )

    with st.expander(
        "Bảng thống kê thuộc tính"
    ):

        summary = optional_csv(
            "data_summary.csv"
        )

        if summary is not None:

            table(summary)


# ==========================================
# 12. TRANG TIEN XU LY DU LIEU
# ==========================================

elif menu == "Tiền xử lý dữ liệu":

    banner(
        "Tiền xử lý dữ liệu",

        "Từ dữ liệu thô đến đặc trưng "
        "sử dụng cho cây quyết định.",

        "Tiền xử lý dữ liệu"
    )

    ref = prepare_reference(
        str(train_path),
        train_path.stat().st_mtime_ns
    )

    encoded = optional_csv(
        "encoded_features.csv"
    )

    c1, c2, c3, c4 = st.columns(4)

    c1.metric(
        "Cột dữ liệu ban đầu",
        train.shape[1]
    )

    c2.metric(
        "Thuộc tính đầu vào",
        ref.shape[1]
    )

    c3.metric(
        "Đặc trưng mã hóa",

        len(encoded)
        if encoded is not None
        else "—"
    )

    c4.metric(
        "Tỷ lệ lấy mẫu",
        "80 : 20"
    )

    st.subheader(
        "Quy trình xử lý"
    )

    stages = st.columns(4)

    stage_data = [

        (
            "Làm sạch",

            "Chuẩn hóa chuỗi, giá trị thiếu "
            "và dữ liệu sai kiểu."
        ),

        (
            "Lựa chọn thuộc tính",

            "Bỏ mã bản ghi, thuộc tính hậu quả "
            "và trích xuất giờ."
        ),

        (
            "Mã hóa",

            "Điền Unknown / Median "
            "và One-Hot Encoding."
        ),

        (
            "Huấn luyện",

            "Chia phân tầng và khảo sát trọng số lớp."
        )

    ]

    for col, (title, description) in zip(
        stages,
        stage_data
    ):

        with col:

            with st.container(border=True):

                st.markdown(
                    f"**{title}**"
                )

                st.write(description)

    t1, t2 = st.tabs([

        "Dữ liệu đã làm sạch",

        "Đặc trưng sau mã hóa"

    ])

    with t1:

        data = optional_csv(
            "cleaned_data.csv"
        )

        if data is not None:

            st.caption(
                f"Hiển thị tối đa 500 trên "
                f"{fmt_int(len(data))} bản ghi; "
                "chưa phải ma trận đã mã hóa."
            )

            table(data.head(500))

            st.download_button(

                "Tải dữ liệu đã làm sạch",

                data.to_csv(
                    index=False
                ).encode("utf-8-sig"),

                "cleaned_data.csv",

                "text/csv"
            )

    with t2:

        if encoded is not None:

            table(encoded, 450)


# ==========================================
# 13. TRANG DANH GIA MO HINH
# ==========================================

elif menu == "Đánh giá mô hình":

    banner(
        "Đánh giá cây quyết định",

        "So sánh Basic, Balanced và Optimized "
        "trên cùng tập kiểm thử có nhãn.",

        "Thực nghiệm"
    )

    comp = optional_csv(
        "model_comparison.csv"
    )

    if comp is not None and not comp.empty:

        c1, c2, c3 = st.columns(3)

        accuracy = comp.loc[
            comp["Accuracy"].idxmax()
        ]

        f1 = comp.loc[
            comp["F1_macro"].idxmax()
        ]

        recall = comp.loc[
            comp["Fatal_recall"].idxmax()
        ]

        c1.metric(

            "Accuracy cao nhất",

            fmt_pct(accuracy["Accuracy"]),

            MODEL_NAMES.get(
                accuracy["Model"],
                accuracy["Model"]
            ),

            delta_color="off"
        )

        c2.metric(

            "Macro F1 cao nhất",

            f"{f1['F1_macro']:.4f}",

            MODEL_NAMES.get(
                f1["Model"],
                f1["Model"]
            ),

            delta_color="off"
        )

        c3.metric(

            "Recall tử vong cao nhất",

            fmt_pct(recall["Fatal_recall"]),

            MODEL_NAMES.get(
                recall["Model"],
                recall["Model"]
            ),

            delta_color="off"
        )

        st.caption(
            "Kết quả trên tập kiểm thử 20%. "
            "Mô hình triển khai là Optimized "
            "được lựa chọn theo kiểm định chéo."
        )

        tab1, tab2, tab3 = st.tabs([

            "So sánh mô hình",

            "Chi tiết phân lớp",

            "Cây và đặc trưng"

        ])

        # Tab so sanh mo hinh

        with tab1:

            st.subheader(
                "So sánh các độ đo"
            )

            metrics = {

                "Accuracy": "Accuracy",

                "Precision_macro":
                    "Precision Macro",

                "Recall_macro":
                    "Recall Macro",

                "F1_macro":
                    "F1 Macro",

                "Fatal_recall":
                    "Recall tử vong"
            }

            df = comp[
                ["Model", *metrics]
            ].rename(
                columns=metrics
            ).melt(

                "Model",

                var_name="Độ đo",

                value_name="Điểm"
            )

            df["Mô hình"] = (
                df["Model"]
                .map(MODEL_NAMES)
                .fillna(df["Model"])
            )

            chart = alt.Chart(df).mark_bar(
                cornerRadiusEnd=4
            ).encode(

                x=alt.X(
                    "Độ đo:N",
                    sort=list(metrics.values()),
                    title=None,

                    axis=alt.Axis(
                        labelAngle=0,
                        labelLimit=160
                    )
                ),

                xOffset="Mô hình:N",

                y=alt.Y(
                    "Điểm:Q",

                    scale=alt.Scale(
                        domain=[0, 1]
                    ),

                    axis=alt.Axis(
                        format=".0%"
                    )
                ),

                color=alt.Color(
                    "Mô hình:N",

                    scale=alt.Scale(

                        domain=[
                            "Basic",
                            "Balanced",
                            "Optimized"
                        ],

                        range=[
                            "#6084a6",
                            "#0d9488",
                            "#6955aa"
                        ]
                    ),

                    legend=alt.Legend(
                        orient="bottom"
                    )
                ),

                tooltip=[
                    "Mô hình",
                    "Độ đo",

                    alt.Tooltip(
                        "Điểm:Q",
                        format=".4f"
                    )
                ]

            ).properties(height=340)

            st.altair_chart(
                chart,
                use_container_width=True
            )

            shown = comp.copy()

            shown["Model"] = (
                shown["Model"]
                .map(MODEL_NAMES)
                .fillna(shown["Model"])
            )

            table(
                shown.round(4),
                220
            )

            path = RESULTS / "best_parameters.txt"

            if path.exists():

                with st.expander(
                    "Tham số GridSearchCV"
                ):

                    st.code(
                        path.read_text(
                            encoding="utf-8-sig"
                        ),

                        language="text"
                    )

        # Tab bao cao phan lop

        with tab2:

            chosen = st.selectbox(

                "Chọn mô hình",

                list(MODEL_NAMES),

                index=2,

                format_func=lambda x:
                    MODEL_NAMES[x]
            )

            selected = comp[
                comp["Model"] == chosen
            ]

            if not selected.empty:

                row = selected.iloc[0]

                cols = st.columns(4)

                for col, name, key in zip(

                    cols,

                    [
                        "Accuracy",
                        "Precision Macro",
                        "Recall Macro",
                        "Macro F1"
                    ],

                    [
                        "Accuracy",
                        "Precision_macro",
                        "Recall_macro",
                        "F1_macro"
                    ]

                ):

                    col.metric(

                        name,

                        fmt_pct(row[key])

                        if key == "Accuracy"

                        else f"{row[key]:.4f}"
                    )

            a, b = st.columns(
                [1, 1.15],
                gap="large"
            )

            with a:

                st.subheader(
                    "Ma trận nhầm lẫn"
                )

                show_image(
                    chosen + "_confusion_matrix.png"
                )

            with b:

                st.subheader(
                    "Báo cáo phân lớp"
                )

                report = optional_csv(
                    chosen + "_report.csv"
                )

                if report is not None:

                    table(
                        report.round(4),
                        300
                    )

            st.caption(
                "Hàng: nhãn thực tế. "
                "Cột: nhãn dự đoán. "
                "Đường chéo chính là dự đoán đúng."
            )

        # Tab cay quyet dinh

        with tab3:

            st.subheader(
                "Cấu trúc cây Optimized"
            )

            show_image(
                "decision_tree.png"
            )

            st.subheader(
                "Đặc trưng quan trọng"
            )

            imp = optional_csv(
                "feature_importance.csv"
            )

            if (
                imp is not None
                and imp.shape[1] >= 2
            ):

                df = imp.iloc[:15, :2].copy()

                df.columns = [
                    "Đặc trưng",
                    "Độ quan trọng"
                ]

                df["Đặc trưng"] = (
                    df["Đặc trưng"]
                    .astype(str)
                    .str.replace(
                        r"^(categorical|numerical)__",
                        "",
                        regex=True
                    )
                )

                chart = alt.Chart(
                    df
                ).mark_bar(

                    color="#0d9488",

                    cornerRadiusEnd=5

                ).encode(

                    y=alt.Y(

                        "Đặc trưng:N",

                        sort="-x",

                        title=None,

                        axis=alt.Axis(
                            labelLimit=300
                        )
                    ),

                    x=alt.X(

                        "Độ quan trọng:Q",

                        axis=alt.Axis(
                            format=".0%"
                        )
                    ),

                    tooltip=[

                        "Đặc trưng",

                        alt.Tooltip(
                            "Độ quan trọng:Q",
                            format=".2%"
                        )
                    ]

                ).properties(height=410)

                st.altair_chart(

                    chart,

                    use_container_width=True
                )

            st.caption(
                "Độ quan trọng phản ánh vai trò "
                "trong cây, không chứng minh "
                "quan hệ nhân quả."
            )

            path = RESULTS / "decision_rules.txt"

            if path.exists():

                with st.expander(
                    "Xem luật phân lớp"
                ):

                    st.code(

                        path.read_text(
                            encoding="utf-8-sig"
                        ),

                        language="text"
                    )


# ==========================================
# 14. TRANG DU DOAN TUNG VU TAI NAN
# ==========================================

elif menu == "Dự đoán tai nạn":

    banner(

        "Dự đoán một vụ tai nạn",

        "Nhập thông tin đã ghi nhận tại hiện trường "
        "để chạy mô hình CART.",

        "Dự đoán"
    )

    if model is None:

        st.error(model_error)

        st.info(
            "Kiểm tra file mô hình đã lưu "
            "hoặc chạy train_model.py nếu file bị mất."
        )

        st.stop()

    ref = prepare_reference(

        str(train_path),

        train_path.stat().st_mtime_ns
    )

    required = list(
        model.feature_names_in_
    )

    missing = [

        c for c in required

        if c not in ref
    ]

    if missing:

        st.error(
            "Dữ liệu không có các thuộc tính "
            "mô hình cần: "
            + ", ".join(missing)
        )

        st.stop()

    assigned = set()

    groups = []

    for name, cols in GROUPS.items():

        active = [
            v for v in cols
            if v in required
        ]

        assigned.update(active)

        if active:

            groups.append(
                (name, active)
            )

    extra = [

        v for v in required

        if v not in assigned
    ]

    if extra:

        groups.append(
            ("Thông tin bổ sung", extra)
        )

    inputs = {}

    with st.form(

        "traffic_prediction",

        clear_on_submit=False

    ):

        for group, fields in groups:

            st.subheader(group)

            cols = st.columns(3)

            for i, col in enumerate(fields):

                series = ref[col]

                label = FEATURE_NAMES.get(

                    col,

                    col.replace("_", " ")
                )

                with cols[i % 3]:

                    if col == "Hour":

                        inputs[col] = st.slider(

                            label,

                            min_value=0,

                            max_value=23,

                            value=12,

                            key="single_" + col
                        )

                    elif pd.api.types.is_numeric_dtype(
                        series
                    ):

                        median = series.median()

                        if pd.isna(median):

                            median = 1

                        if col == "Number_of_vehicles_involved":

                            inputs[col] = st.number_input(

                                label,

                                min_value=1,

                                value=max(
                                    1,
                                    int(median)
                                ),

                                step=1,

                                key="single_" + col
                            )

                        else:

                            inputs[col] = st.number_input(

                                label,

                                value=float(median),

                                key="single_" + col
                            )

                    else:

                        values = (
                            series.dropna()
                            .astype(str)
                        )

                        options = sorted(
                            values.unique().tolist()
                        )

                        default = (

                            values.mode().iloc[0]

                            if not values.empty

                            else "Unknown"
                        )

                        if "Unknown" not in options:

                            options.append(
                                "Unknown"
                            )

                        inputs[col] = st.selectbox(

                            label,

                            options,

                            index=options.index(
                                default
                            ),

                            format_func=lambda x:
                                VI_VALUES.get(x, x),

                            key="single_" + col
                        )

            st.divider()

        submitted = st.form_submit_button(

            "🔍 THỰC HIỆN DỰ ĐOÁN",

            type="primary",

            use_container_width=True
        )

    if submitted:

        try:

            X = pd.DataFrame(
                [inputs]
            )[required]

            label = model.predict(X)[0]

            scores = model.predict_proba(X)[0]

            index = list(
                model.classes_
            ).index(label)

            show_score(
                label,
                scores[index]
            )

            st.subheader(
                "Điểm dự đoán theo lớp"
            )

            df = pd.DataFrame({

                "Mức độ": [

                    LABELS.get(x, x)

                    for x in model.classes_
                ],

                "Điểm": scores
            })

            df["Mức độ"] = pd.Categorical(

                df["Mức độ"],

                categories=LABEL_ORDER,

                ordered=True
            )

            df = df.sort_values(
                "Mức độ"
            )

            for row in df.to_dict("records"):

                st.write(

                    f"{row['Mức độ']} · "

                    f"**{fmt_pct(row['Điểm'])}**"
                )

                st.progress(
                    float(row["Điểm"])
                )

            chart = alt.Chart(df).mark_bar(
                cornerRadiusEnd=6,
                size=30
            ).encode(

                y=alt.Y(
                    "Mức độ:N",
                    sort=LABEL_ORDER,
                    title=None
                ),

                x=alt.X(
                    "Điểm:Q",

                    scale=alt.Scale(
                        domain=[0, 1]
                    ),

                    axis=alt.Axis(
                        format=".0%"
                    )
                ),

                color=alt.Color(

                    "Mức độ:N",

                    scale=alt.Scale(
                        domain=LABEL_ORDER,
                        range=COLORS
                    ),

                    legend=None
                ),

                tooltip=[
                    "Mức độ",

                    alt.Tooltip(
                        "Điểm:Q",
                        format=".2%"
                    )
                ]

            ).properties(height=200)

            st.altair_chart(
                chart,
                use_container_width=True
            )

            with st.expander(
                "Thông tin đầu vào"
            ):

                table(X, 140)

        except Exception as exc:

            st.error(
                f"Không thể dự đoán: {exc}"
            )

    st.caption(
        "Chỉ phục vụ học tập và nghiên cứu. "
        "Điểm dự đoán chưa được hiệu chỉnh "
        "thành xác suất thực tế. "
        "Không sử dụng để quyết định cấp cứu."
    )


# ==========================================
# 15. TRANG DU DOAN HANG LOAT
# ==========================================

elif menu == "Dự đoán hàng loạt":

    banner(

        "Dự đoán theo tệp CSV",

        "Phân loại nhiều bản ghi bằng mô hình "
        "đã huấn luyện và tải kết quả về máy.",

        "Dự đoán"
    )

    if model is None:

        st.error(model_error)

        st.stop()

    source = st.radio(

        "Nguồn dữ liệu",

        [
            "test.csv có sẵn",
            "Tải CSV mới"
        ],

        horizontal=True
    )

    data = None

    signature = None

    if source == "test.csv có sẵn":

        data = test.copy()

        signature = (
            f"test:{test_path.stat().st_mtime_ns}"
        )

    else:

        uploaded = st.file_uploader(

            "Chọn file CSV có các cột giống dữ liệu gốc",

            type=["csv"]
        )

        if uploaded is not None:

            content = uploaded.getvalue()

            signature = hashlib.sha256(
                content
            ).hexdigest()

            try:

                data = pd.read_csv(
                    io.BytesIO(content)
                )

            except Exception as exc:

                st.error(
                    f"Không đọc được CSV: {exc}"
                )

    signature = (

        (
            signature,
            model_path.stat().st_mtime_ns
        )

        if signature

        else None
    )

    if signature != st.session_state.get(
        "batch_signature"
    ):

        st.session_state.pop(
            "batch_result",
            None
        )

        st.session_state.pop(
            "batch_signature",
            None
        )

    if data is not None:

        st.metric(

            "Số bản ghi đầu vào",

            fmt_int(len(data))
        )

        with st.expander(
            "Xem dữ liệu đầu vào"
        ):

            table(data.head(100))

        if st.button(

            "🚀 Dự đoán tất cả bản ghi",

            type="primary",

            use_container_width=True

        ):

            st.session_state.pop(
                "batch_result",
                None
            )

            try:

                with st.spinner(
                    "Đang tiền xử lý và dự đoán..."
                ):

                    st.session_state[
                        "batch_result"
                    ] = validate_predictions(
                        data,
                        model
                    )

                    st.session_state[
                        "batch_signature"
                    ] = signature

            except Exception as exc:

                st.error(
                    f"Không thể dự đoán: {exc}"
                )

    if "batch_result" in st.session_state:

        result = st.session_state[
            "batch_result"
        ]

        st.success(
            f"Đã phân loại "
            f"{fmt_int(len(result))} bản ghi."
        )

        counts = counts_frame(
            result["Predicted_severity"]
        )

        cols = st.columns(3)

        for col, row in zip(
            cols,
            counts.to_dict("records")
        ):

            col.metric(

                row["Mức độ"],

                fmt_int(row["Số mẫu"])
            )

        severity_chart(counts)

        st.subheader(
            "Kết quả dự đoán"
        )

        front = [

            c for c in [

                "Num",

                "Muc_do_du_doan",

                "Predicted_severity",

                "Prediction_score"
            ]

            if c in result
        ]

        table(

            result[

                front + [

                    c for c in result

                    if c not in front
                ]
            ],

            440
        )

        st.download_button(

            "⬇ Tải toàn bộ kết quả CSV",

            result.to_csv(
                index=False
            ).encode("utf-8-sig"),

            "detailed_predictions.csv",

            "text/csv",

            type="primary",

            use_container_width=True
        )

        if "Num" in result:

            submission = pd.DataFrame({

                "Num": result["Num"],

                "Accident_severity":
                    result["Predicted_severity"]
            })

            st.download_button(

                "Tải CSV chỉ gồm mã và nhãn",

                submission.to_csv(
                    index=False
                ).encode("utf-8-sig"),

                "predictions.csv",

                "text/csv",

                use_container_width=True
            )

        st.caption(
            "Nếu không có nhãn thực tế, "
            "không thể tính Accuracy "
            "từ các dự đoán này."
        )


# ==========================================
# 16. FOOTER
# ==========================================

st.divider()

st.caption(
    "Traffic Insight · "
    "Đại học Kiến trúc Hà Nội · "
    "Kho dữ liệu và khai phá dữ liệu · "
    "CART / Streamlit"
)
