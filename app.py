"""
AI-Based Lost and Found Matching System (Streamlit App)
-------------------------------------------------------
Interactive web application that helps users report lost/found items and
automatically surfaces ranked matches using a hybrid NLP + metadata AI engine
(TF-IDF cosine similarity + category, color, location, and date proximity).

Run locally:
    streamlit run app.py
"""

import os
from datetime import date
import pandas as pd
import streamlit as st

from data_generator import generate_sample_data
from matcher import LostFoundMatcher

# ---------------------------------------------------------------------------
# Page Configuration & Styling
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="AI Lost & Found Matcher",
    page_icon="🔍",
    layout="wide",
    initial_sidebar_state="expanded",
)

CATEGORIES = [
    "Electronics",
    "Wallet",
    "Keys",
    "Bag",
    "Accessories",
    "Jewelry",
    "Clothing",
    "Bottle",
    "Documents",
    "Other",
]

LOST_PATH, FOUND_PATH = generate_sample_data(force=False)


# ---------------------------------------------------------------------------
# Data Helpers
# ---------------------------------------------------------------------------
def load_data() -> tuple[pd.DataFrame, pd.DataFrame]:
    lost_df = pd.read_csv(LOST_PATH)
    found_df = pd.read_csv(FOUND_PATH)
    return lost_df, found_df


def save_item(item: dict, item_type: str) -> None:
    path = LOST_PATH if item_type == "Lost" else FOUND_PATH
    df = pd.read_csv(path)
    df = pd.concat([df, pd.DataFrame([item])], ignore_index=True)
    df.to_csv(path, index=False)


def next_id(df: pd.DataFrame, prefix: str) -> str:
    if df.empty:
        return f"{prefix}-101"
    nums = []
    for val in df["id"].astype(str):
        parts = val.split("-")
        if len(parts) == 2 and parts[1].isdigit():
            nums.append(int(parts[1]))
    nxt = (max(nums) + 1) if nums else 101
    return f"{prefix}-{nxt}"


def render_match_card(row: pd.Series) -> None:
    """Display a clean match result card with confidence badge and score breakdown."""
    badge_color = (
        "green" if row["match_label"] == "High Match"
        else "orange" if row["match_label"] == "Medium Match"
        else "gray"
    )
    with st.container(border=True):
        c1, c2 = st.columns([4, 1])
        with c1:
            st.markdown(f"### {row['item_name']}  `{row['id']}`")
            st.caption(
                f"**Category:** {row['category']}  |  **Color:** {row['color']}  |  "
                f"**Brand:** {row.get('brand', 'N/A')}  |  **Date:** {row['date']}"
            )
            st.write(f"📍 **Location:** {row['location']}")
            st.write(f"📝 {row['description']}")
            st.caption(f"Contact: `{row.get('contact', 'N/A')}`")
        with c2:
            st.metric("AI Match Score", f"{row['match_score']:.1f}%")
            st.markdown(f":{badge_color}[**{row['match_label']}**]")
            st.progress(min(max(float(row["match_score"]) / 100.0, 0.0), 1.0))
            st.caption(
                f"Text: {row['text_sim']:.0f}% · Loc: {row['location_sim']:.0f}% · Date: {row['date_sim']:.0f}%"
            )


# ---------------------------------------------------------------------------
# Sidebar Controls
# ---------------------------------------------------------------------------
lost_df, found_df = load_data()

with st.sidebar:
    st.title("🔍 Lost & Found AI")
    st.caption("Hybrid TF-IDF + Metadata Matching Engine")
    st.divider()

    top_k = st.slider("Max matches to display", 1, 10, 5)
    min_score = st.slider("Minimum score threshold (%)", 0, 80, 20, step=5)

    with st.expander("Tune AI Weights"):
        w_text = st.slider("Text Similarity", 0.0, 1.0, 0.50, 0.05)
        w_cat = st.slider("Category Match", 0.0, 1.0, 0.20, 0.05)
        w_color = st.slider("Color Match", 0.0, 1.0, 0.10, 0.05)
        w_loc = st.slider("Location Similarity", 0.0, 1.0, 0.12, 0.05)
        w_date = st.slider("Date Proximity", 0.0, 1.0, 0.08, 0.02)

    raw_sum = w_text + w_cat + w_color + w_loc + w_date
    if raw_sum == 0:
        weights = None
    else:
        weights = {
            "text": w_text / raw_sum,
            "category": w_cat / raw_sum,
            "color": w_color / raw_sum,
            "location": w_loc / raw_sum,
            "date": w_date / raw_sum,
        }

    st.divider()
    st.metric("Lost Reports", len(lost_df))
    st.metric("Found Reports", len(found_df))

matcher = LostFoundMatcher(weights=weights)

# ---------------------------------------------------------------------------
# Main Interface
# ---------------------------------------------------------------------------
st.title("AI-Based Lost & Found Matching System")
st.write(
    "Automatically match lost and found item reports using natural language similarity, "
    "location context, category/color alignment, and date proximity."
)

tab_search, tab_report, tab_auto, tab_data, tab_analytics = st.tabs([
    "🔎 Find Matches",
    "➕ Report Item",
    "⚡ Auto-Match Scanner",
    "📋 Browse Database",
    "📊 Analytics",
])

# --- TAB 1: Find Matches ---
with tab_search:
    st.subheader("Search for Potential Matches")
    mode = st.radio(
        "Search Mode",
        ["Select an existing report", "Describe a custom item"],
        horizontal=True,
    )

    if mode == "Select an existing report":
        col_a, col_b = st.columns([1, 2])
        with col_a:
            search_type = st.selectbox("I am checking a:", ["Lost Item", "Found Item"])
        source_df = lost_df if search_type == "Lost Item" else found_df
        target_df = found_df if search_type == "Lost Item" else lost_df

        options = {
            f"{r['id']} — {r['item_name']} ({r['color']}, {r['location']})": i
            for i, r in source_df.iterrows()
        }
        with col_b:
            selected_label = st.selectbox("Choose report:", list(options.keys()))

        query_row = source_df.iloc[options[selected_label]].to_dict()
        with st.expander("Selected Report Details", expanded=False):
            st.json(query_row)

        if st.button("Run AI Match", type="primary"):
            matches = matcher.find_matches(
                query_row, target_df, top_k=top_k, min_score=min_score / 100.0
            )
            if matches.empty:
                st.warning("No matches met the current score threshold. Try lowering it in the sidebar.")
            else:
                st.success(f"Found {len(matches)} potential match(es):")
                for _, row in matches.iterrows():
                    render_match_card(row)
    else:
        c1, c2, c3 = st.columns(3)
        with c1:
            q_target = st.selectbox("Search inside:", ["Found Items", "Lost Items"])
            q_name = st.text_input("Item Name", placeholder="e.g., Black Leather Wallet")
            q_brand = st.text_input("Brand (optional)", placeholder="e.g., Fossil")
        with c2:
            q_cat = st.selectbox("Category", CATEGORIES)
            q_color = st.text_input("Color", placeholder="e.g., Black")
        with c3:
            q_loc = st.text_input("Location", placeholder="e.g., Central Metro Station")
            q_date = st.date_input("Date Lost/Found", value=date.today())
        q_desc = st.text_area(
            "Description",
            placeholder="Describe distinguishing features, stickers, contents, or scratches...",
        )

        if st.button("Find AI Matches", type="primary"):
            target_df = found_df if q_target == "Found Items" else lost_df
            query_dict = {
                "item_name": q_name,
                "category": q_cat,
                "color": q_color,
                "brand": q_brand,
                "location": q_loc,
                "date": str(q_date),
                "description": q_desc,
            }
            matches = matcher.find_matches(
                query_dict, target_df, top_k=top_k, min_score=min_score / 100.0
            )
            if matches.empty:
                st.warning("No matches found above the threshold. Try adding more details or lowering the threshold.")
            else:
                st.success(f"Top {len(matches)} match(es):")
                for _, row in matches.iterrows():
                    render_match_card(row)

# --- TAB 2: Report New Item ---
with tab_report:
    st.subheader("Submit a New Lost or Found Report")
    with st.form("report_form", clear_on_submit=True):
        item_type = st.radio("Report Type", ["Lost", "Found"], horizontal=True)
        col1, col2, col3 = st.columns(3)
        with col1:
            r_name = st.text_input("Item Name *")
            r_brand = st.text_input("Brand")
        with col2:
            r_cat = st.selectbox("Category *", CATEGORIES)
            r_color = st.text_input("Primary Color *")
        with col3:
            r_loc = st.text_input("Location *")
            r_date = st.date_input("Date *", value=date.today())
        r_desc = st.text_area("Detailed Description *")
        r_contact = st.text_input("Contact Email / Phone *")
        submitted = st.form_submit_button("Submit & Check Matches", type="primary")

    if submitted:
        if not (r_name.strip() and r_color.strip() and r_loc.strip() and r_desc.strip()):
            st.error("Please fill in all required fields marked with *.")
        else:
            prefix = "L" if item_type == "Lost" else "F"
            current_df = lost_df if item_type == "Lost" else found_df
            new_record = {
                "id": next_id(current_df, prefix),
                "item_name": r_name.strip(),
                "category": r_cat,
                "color": r_color.strip(),
                "brand": r_brand.strip() or "Unknown",
                "location": r_loc.strip(),
                "date": str(r_date),
                "description": r_desc.strip(),
                "contact": r_contact.strip() or "N/A",
                "status": "Open",
            }
            save_item(new_record, item_type)
            st.success(f"Saved {item_type} report **{new_record['id']}**!")

            target_df = found_df if item_type == "Lost" else lost_df
            instant_matches = matcher.find_matches(
                new_record, target_df, top_k=3, min_score=min_score / 100.0
            )
            if not instant_matches.empty:
                st.info(f"Instant AI check found {len(instant_matches)} possible match(es):")
                for _, row in instant_matches.iterrows():
                    render_match_card(row)

# --- TAB 3: Auto-Match Scanner ---
with tab_auto:
    st.subheader("Automated Lost ↔ Found Pair Scanner")
    st.write("Scan the entire database to identify the highest-confidence pairs across all open reports.")
    pair_threshold = st.slider("Pair confidence threshold (%)", 20, 85, 45, step=5)
    pairs_df = matcher.find_all_pairs(lost_df, found_df, threshold_pct=float(pair_threshold))
    if pairs_df.empty:
        st.info("No pairs met the selected threshold.")
    else:
        st.dataframe(pairs_df, use_container_width=True, hide_index=True)

# --- TAB 4: Browse Database ---
with tab_data:
    st.subheader("Lost & Found Records")
    cat_filter = st.multiselect("Filter by Category", CATEGORIES, default=[])
    view_choice = st.radio("Dataset", ["Lost Items", "Found Items"], horizontal=True)
    df_view = lost_df if view_choice == "Lost Items" else found_df
    if cat_filter:
        df_view = df_view[df_view["category"].isin(cat_filter)]
    st.dataframe(df_view, use_container_width=True, hide_index=True)
    st.download_button(
        label=f"Download {view_choice} CSV",
        data=df_view.to_csv(index=False).encode("utf-8"),
        file_name=f"{view_choice.lower().replace(' ', '_')}.csv",
        mime="text/csv",
    )

# --- TAB 5: Analytics ---
with tab_analytics:
    st.subheader("Dataset Overview & Match Insights")
    m1, m2, m3 = st.columns(3)
    m1.metric("Total Lost Items", len(lost_df))
    m2.metric("Total Found Items", len(found_df))
    all_pairs = matcher.find_all_pairs(lost_df, found_df, threshold_pct=45.0)
    m3.metric("High/Med Match Pairs (≥45%)", len(all_pairs))

    col_left, col_right = st.columns(2)
    with col_left:
        st.markdown("**Lost Items by Category**")
        st.bar_chart(lost_df["category"].value_counts())
    with col_right:
        st.markdown("**Found Items by Category**")
        st.bar_chart(found_df["category"].value_counts())
