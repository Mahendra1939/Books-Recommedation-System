# ==================================================
# BOOK RECOMMENDATION SYSTEM WEB APP
# ==================================================

import streamlit as st
import pickle
import numpy as np

# ==================================================
# LOAD SAVED FILES
# ==================================================

popular_df = pickle.load(open('popular.pkl', 'rb'))

book_pivot = pickle.load(open('book_pivot.pkl', 'rb'))

books = pickle.load(open('books.pkl', 'rb'))

similarity = pickle.load(open('similarity.pkl', 'rb'))

model = pickle.load(open('model.pkl', 'rb'))


# ==================================================
# PAGE TITLE
# ==================================================

st.title("📚 AI-Powered Book Recommendation System")

st.write("Get personalized book recommendations using Machine Learning and NLP")


# ==================================================
# BOOK LIST
# ==================================================

book_list = books['title'].values


# ==================================================
# BOOK SELECTION
# ==================================================

selected_book = st.selectbox(
    "Select a Book",
    book_list
)


# ==================================================
# HYBRID RECOMMENDATION FUNCTION
# ==================================================

def hybrid_recommend(book_name):

    recommendations = []

    # ---------------------------------------------
    # Collaborative Filtering
    # ---------------------------------------------

    if book_name in book_pivot.index:

        book_id = np.where(book_pivot.index == book_name)[0][0]

        distances, suggestions = model.kneighbors(
            book_pivot.iloc[book_id, :].values.reshape(1,-1),
            n_neighbors=6
        )

        for i in suggestions[0][1:]:

            recommendations.append(book_pivot.index[i])



    # ---------------------------------------------
    # Content-Based Filtering
    # ---------------------------------------------

    selected_book_data = books[books['title'] == book_name]

    if not selected_book_data.empty:

        book_index = selected_book_data.index[0]

        similarity_scores = list(enumerate(similarity[book_index]))

        sorted_books = sorted(
            similarity_scores,
            key=lambda x: x[1],
            reverse=True
        )

        for book in sorted_books[1:6]:

            similar_book_index = book[0]

            similar_book_title = books.iloc[similar_book_index]['title']

            recommendations.append(similar_book_title)



    # ---------------------------------------------
    # Remove Duplicates
    # ---------------------------------------------

    final_recommendations = []

    for book in recommendations:

        if book not in final_recommendations and book != book_name:

            final_recommendations.append(book)

    return final_recommendations


# ==================================================
# RECOMMEND BUTTON
# ==================================================

if st.button("Recommend Books"):

    recommended_books = hybrid_recommend(selected_book)

    st.subheader("Recommended Books")

    for book in recommended_books:

        st.write(book)
