
import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path


# ============================================================
# PAGE CONFIG
# ============================================================

st.set_page_config(
    page_title="Market Basket Analysis",
    page_icon="🛒",
    layout="wide",
    initial_sidebar_state="expanded"
)


# ============================================================
# BLUE + BLACK + GREEN THEME
# Uses CSS only for styling; all visible content uses native
# Streamlit components so HTML is never shown to the user.
# ============================================================

st.markdown(
    """
    <style>
    /* ---------- Global ---------- */
    .stApp {
        background: #f4f8fb;
        color: #111827;
    }

    .block-container {
        max-width: 1450px;
        padding-top: 2rem;
        padding-bottom: 3rem;
    }

    /* ---------- Sidebar ---------- */
    [data-testid="stSidebar"] {
        background: #07111f;
        border-right: 1px solid #17324d;
    }

    [data-testid="stSidebar"] * {
        color: #f8fafc !important;
    }

    [data-testid="stSidebar"] .stRadio label {
        font-size: 15px;
    }

    /* ---------- Headings ---------- */
    h1 {
        color: #0b1f33 !important;
        font-weight: 800 !important;
        letter-spacing: -0.5px;
    }

    h2, h3 {
        color: #0b1f33 !important;
        font-weight: 700 !important;
    }

    p, li, label, .stMarkdown, .stCaption {
        color: #334155;
    }

    /* ---------- Metric cards ---------- */
    [data-testid="stMetric"] {
        background: #ffffff;
        border: 1px solid #d8e4ee;
        border-left: 5px solid #0b74b8;
        border-radius: 14px;
        padding: 18px 20px;
        box-shadow: 0 4px 14px rgba(15, 23, 42, 0.06);
    }

    [data-testid="stMetricLabel"] {
        color: #475569 !important;
        font-weight: 600 !important;
    }

    [data-testid="stMetricValue"] {
        color: #0b1f33 !important;
        font-weight: 800 !important;
    }

    /* ---------- Buttons ---------- */
    .stButton > button,
    .stDownloadButton > button,
    .stLinkButton > a {
        border-radius: 9px !important;
        border: 1px solid #0b74b8 !important;
        background: #0b74b8 !important;
        color: white !important;
        font-weight: 650 !important;
    }

    .stButton > button:hover,
    .stDownloadButton > button:hover,
    .stLinkButton > a:hover {
        background: #075985 !important;
        border-color: #075985 !important;
    }

    /* ---------- Select boxes ---------- */
    div[data-baseweb="select"] > div {
        background: #ffffff !important;
        border: 1px solid #b9cad8 !important;
        border-radius: 9px !important;
    }

    div[data-baseweb="select"] * {
        color: #111827 !important;
    }

    /* ---------- Tabs ---------- */
    button[data-baseweb="tab"] {
        color: #334155 !important;
        font-weight: 650 !important;
    }

    button[data-baseweb="tab"][aria-selected="true"] {
        color: #087f5b !important;
    }

    /* ---------- Tables ---------- */
    [data-testid="stDataFrame"] {
        border: 1px solid #d8e4ee;
        border-radius: 10px;
        overflow: hidden;
        background: white;
    }

    /* ---------- Info / success / warning ---------- */
    [data-testid="stAlert"] {
        border-radius: 10px;
    }

    /* ---------- Divider ---------- */
    hr {
        border-color: #d8e4ee !important;
    }

    /* ---------- Small project badge ---------- */
    .project-badge {
        color: #087f5b;
        font-weight: 700;
        font-size: 14px;
        letter-spacing: 0.3px;
    }

    /* ---------- Footer ---------- */
    .footer-text {
        text-align: center;
        color: #64748b;
        font-size: 13px;
        margin-top: 35px;
    }
    </style>
    """,
    unsafe_allow_html=True
)


# ============================================================
# FILE PATHS
# ============================================================

BASE_DIR = Path(__file__).resolve().parent

DATA_FILE = BASE_DIR / "data" / "processed" / "groceries_cleaned.csv"
RULES_FILE = BASE_DIR / "output" / "deployment_rules.csv"
TOP_PRODUCTS_FILE = BASE_DIR / "output" / "top_products.csv"


# ============================================================
# LOAD DATA
# ============================================================

@st.cache_data
def load_files():
    data = pd.read_csv(DATA_FILE)
    rules = pd.read_csv(RULES_FILE)
    top_products = pd.read_csv(TOP_PRODUCTS_FILE)
    return data, rules, top_products


try:
    data, rules, top_products = load_files()
except FileNotFoundError as error:
    st.error(
        "Some required project files are missing. "
        "Make sure these files exist:\n\n"
        "• data/processed/groceries_cleaned.csv\n"
        "• output/deployment_rules.csv\n"
        "• output/top_products.csv"
    )
    st.stop()
except Exception as error:
    st.error(f"Unable to load the project data: {error}")
    st.stop()


# ============================================================
# CLEAN / NORMALIZE LOADED DATA
# ============================================================

if "itemDescription" in data.columns:
    data["itemDescription"] = (
        data["itemDescription"]
        .astype(str)
        .str.strip()
        .str.lower()
    )

for column in ["antecedents", "consequents"]:
    if column in rules.columns:
        rules[column] = (
            rules[column]
            .astype(str)
            .str.strip()
            .str.lower()
        )

if "lift" in rules.columns:
    rules["lift"] = pd.to_numeric(rules["lift"], errors="coerce")

if "confidence" in rules.columns:
    rules["confidence"] = pd.to_numeric(
        rules["confidence"], errors="coerce"
    )

if "support" in rules.columns:
    rules["support"] = pd.to_numeric(
        rules["support"], errors="coerce"
    )

rules = rules.dropna(
    subset=["antecedents", "consequents", "support", "confidence", "lift"]
).copy()

# Positive rules = lift > 1
positive = rules[rules["lift"] > 1].copy()
positive = positive.sort_values("lift", ascending=False).reset_index(drop=True)


# ============================================================
# PROJECT METRICS
# ============================================================

customers = data["Member_number"].nunique() if "Member_number" in data.columns else 0
products = data["itemDescription"].nunique() if "itemDescription" in data.columns else 0
baskets = data["BasketID"].nunique() if "BasketID" in data.columns else 0
records = len(data)

avg_basket = records / baskets if baskets else 0


# ============================================================
# HELPER FUNCTIONS
# ============================================================

def page_header(title, description):
    st.title(title)
    st.caption(description)
    st.divider()


def clean_product_name(value):
    return str(value).strip().title()


def make_bar_chart(
    frame,
    label_col,
    value_col,
    title,
    x_label,
    horizontal=True,
    top_n=10
):
    if frame.empty:
        st.info("No data available for this chart.")
        return

    plot = frame[[label_col, value_col]].copy()
    plot = plot.dropna()
    plot[value_col] = pd.to_numeric(plot[value_col], errors="coerce")
    plot = plot.dropna(subset=[value_col])
    plot = plot.sort_values(value_col, ascending=True).tail(top_n)

    if plot.empty:
        st.info("No numeric values are available for this chart.")
        return

    fig, ax = plt.subplots(figsize=(10, 5.4))

    if horizontal:
        ax.barh(
            plot[label_col].astype(str),
            plot[value_col],
            color="#0b74b8",
            edgecolor="#075985",
            linewidth=0.7
        )
        ax.set_xlabel(x_label)
        ax.set_ylabel("")
    else:
        ax.bar(
            plot[label_col].astype(str),
            plot[value_col],
            color="#087f5b",
            edgecolor="#056b4b",
            linewidth=0.7
        )
        ax.set_ylabel(x_label)
        ax.set_xlabel("")
        ax.tick_params(axis="x", rotation=35)

    ax.set_title(title, fontsize=15, fontweight="bold", color="#0b1f33")
    ax.grid(axis="x", alpha=0.18)
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    plt.tight_layout()
    st.pyplot(fig, use_container_width=True)
    plt.close(fig)


def rule_table(frame):
    if frame.empty:
        st.info("No association rules match the current selection.")
        return

    table = frame[
        ["antecedents", "consequents", "support", "confidence", "lift"]
    ].copy()

    table.columns = [
        "Product Purchased",
        "Recommended Product",
        "Support",
        "Confidence",
        "Lift"
    ]

    table["Product Purchased"] = table["Product Purchased"].map(
        clean_product_name
    )
    table["Recommended Product"] = table["Recommended Product"].map(
        clean_product_name
    )
    table["Support"] = table["Support"].map(lambda x: f"{x:.2%}")
    table["Confidence"] = table["Confidence"].map(lambda x: f"{x:.2%}")
    table["Lift"] = table["Lift"].map(lambda x: f"{x:.2f}")

    st.dataframe(
        table,
        use_container_width=True,
        hide_index=True
    )


# ============================================================
# SIDEBAR
# ============================================================

with st.sidebar:
    st.markdown("##  Market Basket")
    st.caption("Association Analysis Dashboard")
    st.divider()

    page = st.radio(
        "Navigate",
        [
            "Dashboard",
            "Recommendations",
            "Rules & Insights",
            "About Developer"
        ],
        label_visibility="visible"
    )

    st.divider()

    st.markdown("### Project")
    st.write("**Algorithm:** Apriori")
    st.write("**Analysis:** Association Rule Mining")
    st.write("**Dataset:** Groceries Dataset")

    st.divider()

    st.caption("B.Tech Information Technology")
    st.caption("Meenakshi College of Engineering")


# ============================================================
# DASHBOARD
# ============================================================

if page == "Dashboard":

    page_header(
        "Market Basket Analysis",
        "Discover grocery purchasing patterns and product relationships "
        "using association rule mining."
    )

    st.markdown(
        '<div class="project-badge">DATA ANALYTICS • APRIORI • PRODUCT ASSOCIATION</div>',
        unsafe_allow_html=True
    )

    st.write("")

    # KPI row
    c1, c2, c3, c4 = st.columns(4)

    c1.metric("Customers", f"{customers:,}")
    c2.metric("Products", f"{products:,}")
    c3.metric("Baskets", f"{baskets:,}")
    c4.metric("Positive Rules", f"{len(positive):,}")

    st.write("")

    # Main dashboard charts
    left, right = st.columns([1.65, 1])

    with left:
        st.subheader("Top 10 Most Purchased Products")

        if (
            not top_products.empty
            and "product" in top_products.columns
            and "purchases" in top_products.columns
        ):
            make_bar_chart(
                top_products,
                "product",
                "purchases",
                "Most Purchased Products",
                "Number of Purchases",
                horizontal=True,
                top_n=10
            )
        else:
            st.warning(
                "top_products.csv must contain 'product' and 'purchases' columns."
            )

    with right:
        st.subheader("Dataset Snapshot")

        st.metric("Purchase Records", f"{records:,}")
        st.metric("Average Products / Basket", f"{avg_basket:.2f}")

        if not rules.empty:
            st.metric("Highest Lift", f"{rules['lift'].max():.2f}")

        st.write("")
        st.info(
            "The dashboard summarizes the cleaned grocery transaction "
            "data and the positive association rules discovered by Apriori."
        )

    st.divider()

    # Second row
    st.subheader("What the Analysis Tells Us")

    a, b, c = st.columns(3)

    with a:
        st.success(
            f"**{products:,} unique products**\n\n"
            "The dataset contains a wide range of grocery items."
        )

    with b:
        st.info(
            f"**{baskets:,} baskets**\n\n"
            "Each customer-date combination is treated as one basket."
        )

    with c:
        if not positive.empty:
            best = positive.iloc[0]
            st.success(
                f"**Highest lift: {best['lift']:.2f}**\n\n"
                f"{clean_product_name(best['antecedents'])} → "
                f"{clean_product_name(best['consequents'])}"
            )
        else:
            st.warning("No positive association rules available.")

    st.divider()

    st.subheader("How to Use This Dashboard")

    st.write(
        """
        **1. Recommendations** — Select a product and see related products
        based on the association rules.

        **2. Rules & Insights** — Explore support, confidence, lift and
        business recommendations.

        **3. About Developer** — View project methodology and developer
        information.
        """
    )


# ============================================================
# RECOMMENDATIONS
# ============================================================

elif page == "Recommendations":

    page_header(
        "Product Recommendations",
        "Choose a product with a discovered positive association to see "
        "the products recommended by the model."
    )

    if positive.empty:
        st.warning(
            "No positive association rules are available. "
            "A positive rule requires lift greater than 1."
        )
        st.stop()

    # Only antecedents that actually have positive rules
    available_products = sorted(
        positive["antecedents"].dropna().unique().tolist()
    )

    selected = st.selectbox(
        "Choose a product",
        available_products,
        format_func=clean_product_name
    )

    recs = positive[
        positive["antecedents"] == selected
    ].sort_values(
        ["lift", "confidence"],
        ascending=False
    ).copy()

    st.write("")

    if recs.empty:
        st.warning("No recommendation is available for this product.")
    else:

        best = recs.iloc[0]

        # Recommendation summary
        st.subheader(
            f"Recommended with {clean_product_name(selected)}"
        )

        r1, r2, r3 = st.columns(3)

        r1.metric(
            "Best Recommended Product",
            clean_product_name(best["consequents"])
        )

        r2.metric(
            "Confidence",
            f"{best['confidence']:.2%}"
        )

        r3.metric(
            "Lift",
            f"{best['lift']:.2f}"
        )

        st.write("")

        # Recommendation cards using native containers
        for _, row in recs.head(5).iterrows():

            with st.container(border=True):
                col_a, col_b, col_c = st.columns([2.3, 1, 1])

                with col_a:
                    st.markdown(
                        f"### {clean_product_name(row['consequents'])}"
                    )
                    st.write(
                        f"Associated with **{clean_product_name(row['antecedents'])}**"
                    )

                with col_b:
                    st.metric(
                        "Confidence",
                        f"{row['confidence']:.2%}"
                    )

                with col_c:
                    st.metric(
                        "Lift",
                        f"{row['lift']:.2f}"
                    )

        st.divider()

        st.subheader("Recommendation Details")
        rule_table(recs.head(10))

        # Recommendation chart
        st.subheader("Recommendation Strength")

        chart = recs.head(5).copy()
        chart["product"] = chart["consequents"].map(clean_product_name)

        make_bar_chart(
            chart,
            "product",
            "lift",
            "Recommended Products Ranked by Lift",
            "Lift",
            horizontal=True,
            top_n=5
        )


# ============================================================
# RULES & INSIGHTS
# ============================================================

elif page == "Rules & Insights":

    page_header(
        "Rules & Insights",
        "Explore positive associations and understand what the metrics mean "
        "for retail decision-making."
    )

    tab_rules, tab_insights = st.tabs(
        ["Association Rules", "Business Insights"]
    )

    # --------------------------------------------------------
    # RULES TAB
    # --------------------------------------------------------

    with tab_rules:

        if positive.empty:
            st.warning("No positive association rules are available.")
        else:

            max_lift = max(1.2, float(positive["lift"].max()))

            selected_lift = st.slider(
                "Minimum Lift",
                min_value=1.0,
                max_value=round(max_lift + 0.05, 2),
                value=1.0,
                step=0.01
            )

            filtered = positive[
                positive["lift"] >= selected_lift
            ].sort_values(
                "lift",
                ascending=False
            ).copy()

            st.caption(
                f"{len(filtered)} positive rules found. "
                "Lift > 1 indicates a positive association."
            )

            rule_table(filtered)

            st.write("")

            chart = filtered.head(10).copy()

            if not chart.empty:
                chart["rule"] = (
                    chart["antecedents"].map(clean_product_name)
                    + " → "
                    + chart["consequents"].map(clean_product_name)
                )

                make_bar_chart(
                    chart,
                    "rule",
                    "lift",
                    "Top Positive Association Rules",
                    "Lift",
                    horizontal=True,
                    top_n=10
                )

    # --------------------------------------------------------
    # INSIGHTS TAB
    # --------------------------------------------------------

    with tab_insights:

        if positive.empty:
            st.warning("No positive association rules are available.")
        else:

            best_lift = positive.loc[
                positive["lift"].idxmax()
            ]

            best_confidence = positive.loc[
                positive["confidence"].idxmax()
            ]

            best_support = positive.loc[
                positive["support"].idxmax()
            ]

            i1, i2, i3 = st.columns(3)

            with i1:
                st.metric(
                    "Highest Lift",
                    f"{best_lift['lift']:.2f}"
                )
                st.caption(
                    f"{clean_product_name(best_lift['antecedents'])} → "
                    f"{clean_product_name(best_lift['consequents'])}"
                )

            with i2:
                st.metric(
                    "Highest Confidence",
                    f"{best_confidence['confidence']:.2%}"
                )
                st.caption(
                    f"{clean_product_name(best_confidence['antecedents'])} → "
                    f"{clean_product_name(best_confidence['consequents'])}"
                )

            with i3:
                st.metric(
                    "Highest Support",
                    f"{best_support['support']:.2%}"
                )
                st.caption(
                    f"{clean_product_name(best_support['antecedents'])} → "
                    f"{clean_product_name(best_support['consequents'])}"
                )

            st.divider()

            st.subheader("Business Recommendations")

            with st.container(border=True):
                st.markdown("### Cross-Selling")
                st.write(
                    "Recommend associated products when a customer views "
                    "or purchases the antecedent product."
                )

            with st.container(border=True):
                st.markdown("### Product Bundling")
                st.write(
                    "Use positively associated products to design "
                    "bundle offers and increase combined purchases."
                )

            with st.container(border=True):
                st.markdown("### Store Layout")
                st.write(
                    "Consider placing associated products closer together "
                    "to make related purchases easier."
                )

            with st.container(border=True):
                st.markdown("### Targeted Promotions")
                st.write(
                    "Use association patterns to support relevant "
                    "promotions and recommendation strategies."
                )

            st.divider()

            st.subheader("Metric Interpretation")

            m1, m2, m3 = st.columns(3)

            with m1:
                st.info(
                    "**Support**\n\n"
                    "Shows how frequently an itemset occurs across all baskets."
                )

            with m2:
                st.info(
                    "**Confidence**\n\n"
                    "Shows how often the consequent appears when the antecedent is purchased."
                )

            with m3:
                st.success(
                    "**Lift**\n\n"
                    "Lift above 1 indicates the products occur together more often "
                    "than expected under independence."
                )


# ============================================================
# ABOUT DEVELOPER
# ============================================================

elif page == "About Developer":

    page_header(
        "About the Project & Developer",
        "Project methodology, technology stack and developer profile."
    )

    project_tab, developer_tab = st.tabs(
        ["Project", "About Developer"]
    )

    # --------------------------------------------------------
    # PROJECT
    # --------------------------------------------------------

    with project_tab:

        st.subheader("Market Basket Analysis")

        st.write(
            """
            This project analyzes grocery transaction data to identify
            products that are purchased together. The Apriori algorithm
            is used to discover frequent itemsets and generate association
            rules. These patterns can support product recommendation,
            cross-selling, product bundling and promotional decisions.
            """
        )

        st.divider()

        st.subheader("Project Workflow")

        workflow = [
            "Data Collection",
            "Data Cleaning",
            "Exploratory Data Analysis",
            "Basket Construction",
            "One-Hot Encoding",
            "Frequent Itemset Mining using Apriori",
            "Association Rule Generation",
            "Evaluation using Support, Confidence and Lift",
            "Business Insights",
            "Streamlit Deployment"
        ]

        for number, step in enumerate(workflow, 1):
            st.write(f"**{number}.** {step}")

        st.divider()

        st.subheader("Technology Stack")

        tech1, tech2, tech3, tech4 = st.columns(4)

        tech1.info("**Python**\n\nCore programming language")
        tech2.info("**Pandas**\n\nData cleaning and analysis")
        tech3.info("**Mlxtend**\n\nApriori and association rules")
        tech4.info("**Streamlit**\n\nInteractive web application")

        st.divider()

        st.subheader("Project Statistics")

        s1, s2, s3, s4 = st.columns(4)

        s1.metric("Customers", f"{customers:,}")
        s2.metric("Products", f"{products:,}")
        s3.metric("Baskets", f"{baskets:,}")
        s4.metric("Positive Rules", f"{len(positive):,}")

    # --------------------------------------------------------
    # DEVELOPER
    # --------------------------------------------------------

    with developer_tab:

        st.subheader("Valli Deivanai M")

        st.markdown(
            "**Final-Year B.Tech Information Technology Student**  \n"
            "**Aspiring AI & Full-Stack Developer**"
        )

        st.write(
            """
            I am an Information Technology student interested in
            Artificial Intelligence, Machine Learning, Data Analytics
            and Full-Stack Development. I enjoy building practical
            applications that combine software development with
            data-driven problem solving.
            """
        )

        st.divider()

        st.subheader("Education")

        e1, e2 = st.columns([1.5, 1])

        with e1:
            st.write("**B.Tech Information Technology**")
            st.write("Meenakshi College of Engineering, Chennai")
            st.write("2023 – 2027")

        with e2:
            st.metric("CGPA", "7.9")
            st.caption("Current academic record")

        st.divider()

        st.subheader("Technical Skills")

        skill1, skill2, skill3, skill4 = st.columns(4)

        skill1.write(
            "**Programming**\n\n"
            "Python\n\nJava\n\nSQL"
        )

        skill2.write(
            "**Web Development**\n\n"
            "HTML\n\nCSS\n\nJavaScript\n\nMERN Stack"
        )

        skill3.write(
            "**AI & Data**\n\n"
            "Artificial Intelligence\n\n"
            "Data Analytics\n\n"
            "Machine Learning"
        )

        skill4.write(
            "**Tools**\n\n"
            "Git & GitHub\n\n"
            "VS Code\n\n"
            "Streamlit"
        )

        st.divider()

        st.subheader("Projects & Experience")

        with st.container(border=True):
            st.markdown("### Market Basket Analysis")
            st.write(
                "Apriori-based grocery product association and "
                "recommendation dashboard using Python and Streamlit."
            )

        with st.container(border=True):
            st.markdown("### Customer Churn Prediction")
            st.write(
                "Machine learning project for predicting customer churn "
                "using classification models and Streamlit deployment."
            )

        with st.container(border=True):
            st.markdown("### Payroll Management System")
            st.write(
                "MERN Stack web application developed during internship "
                "experience, including payroll analysis and reporting."
    
            )

        st.divider()

        st.subheader("Connect With Me")

        c1, c2, c3 = st.columns(3)

        with c1:
            st.link_button(
                "GitHub",
                "https://github.com/vallideivanai-hub",
                use_container_width=True
            )

        with c2:
            st.link_button(
                "LinkedIn",
                "https://www.linkedin.com/in/vallideivanai",
                use_container_width=True
            )

        with c3:
            st.write("**Email**")
            st.code("vallideivanai0603@gmail.com")

        st.divider()

        st.subheader("Career Focus")

        st.success(
            "AI • Machine Learning • Data Analytics • Full-Stack Development"
        )


# ============================================================
# FOOTER
# ============================================================

st.markdown(
    '<div class="footer-text">'
    'Market Basket Analysis • Apriori Association Rule Mining • '
    'Built with Python & Streamlit'
    '</div>',
    unsafe_allow_html=True
)
